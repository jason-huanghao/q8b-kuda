#!/usr/bin/env python3
"""OpenAI-compatible chat server for the q4e engine (Qwen4-35B-A3B on the Radxa Q8B's Adreno 690).  Standard library only.

  python3 moe/server/q4server.py                       # http://127.0.0.1:8080 (web page and /v1/chat/completions)
  python3 moe/server/q4server.py --host 0.0.0.0 --api-key KEY      # reachable from the LAN

One model, one conversation state: requests are answered one at a time.  A request that continues the previous one (or shares its system
prompt) only runs the new tokens."""
import argparse, collections, hmac, json, os, random, signal, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import chat
from tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

class EngineError(RuntimeError):
    pass

class Engine:
    """The q4e --serve process (see moe/engine/serve.h for the protocol)."""
    def __init__(self, args):
        cmd = [os.path.join(ROOT, 'build-llm-vk', 'q4e'), args.model, args.image, '--serve', '--ctx', str(args.ctx),
               '--layers', str(args.layers)]
        if not args.no_mtp: cmd += ['--mtp'] + (['--draft-vocab', args.draft_vocab] if args.draft_vocab else [])
        # q4e's default cap (22 GiB) is sized for a 2048-token context; a longer context's KV cache would push the last expert layer
        # out to slow host streaming, and MTP refuses to run then.  The cap follows the GPU heap.
        cmd += ['--cap-gb', str(args.cap_gb or args.gpu_heap_gb)]
        if not args.no_guard: cmd = ['bash', os.path.join(ROOT, 'scripts', 'gpu-run.sh'), '--'] + cmd
        env = dict(os.environ); env.setdefault('Q4E_MARGIN_GB', '2')
        # Turnip's heap is 3/4 of RAM (23.02 GiB on 32 GB); port/heapshim.c raises it for the engine process only
        shim = os.path.join(ROOT, 'build-llm-vk', 'heapshim.so')
        if args.gpu_heap_gb > 23.0:
            if not os.path.exists(shim): raise EngineError('%s not found (gcc -O2 -shared -fPIC -o %s port/heapshim.c -ldl)' % (shim, shim))
            env['Q4E_GPU_HEAP_GB'] = str(args.gpu_heap_gb)
            env['LD_PRELOAD'] = (shim + ' ' + env['LD_PRELOAD']) if env.get('LD_PRELOAD') else shim
        self.log = open(args.engine_log, 'ab')
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        self.write_lock = threading.Lock()
        line = self.read()
        if line[0] != 'READY': raise EngineError(' '.join(line))
        self.ctx, self.mtp = int(line[1]), line[2] == '1'

    def send(self, line):
        with self.write_lock:
            try: self.proc.stdin.write(line.encode() + b'\n'); self.proc.stdin.flush()
            except (BrokenPipeError, ValueError): raise EngineError('the engine has exited, see the engine log')

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            self.proc.wait()
            raise EngineError('the engine has exited (code %s): %s' % (self.proc.returncode, self.last_error()))
        return line.decode().split()

    def last_error(self):
        """Last lines of the engine log, which say why it stopped."""
        try:
            with open(self.log.name, 'rb') as f: lines = f.read()[-4000:].decode('utf-8', 'replace').splitlines()
        except OSError: return 'see the engine log'
        return ' | '.join(l for l in lines[-3:] if l.strip())

    def close(self):
        if self.proc.poll() is None:
            try: self.send('QUIT'); self.proc.wait(30)
            except (EngineError, subprocess.TimeoutExpired): self.proc.kill()

class App:
    def __init__(self, args, tok, engine):
        self.args, self.tok, self.engine = args, tok, engine
        self.started = time.time()
        self.lock = threading.Lock()
        self.replies = collections.OrderedDict()   # reply_key -> (reasoning, ids after <think>), to replay a reply exactly

    def replay(self, message):
        return self.replies.get(chat.reply_key(message))

    def prepare(self, body):
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise chat.ChatError('messages must be a non-empty list of objects')
        tools = body.get('tools') if body.get('tool_choice') != 'none' else None
        effort = body.get('reasoning_effort') or self.args.effort
        effort = {'none': 'off', 'minimal': 'low', 'medium': 'high'}.get(effort, effort)
        kwargs = body.get('chat_template_kwargs') or {}
        if kwargs.get('enable_thinking') is False or body.get('enable_thinking') is False: effort = 'off'
        items, n_system = chat.render(messages, tools, effort, self.replay)
        ids = chat.to_ids(items, self.tok)
        mark = len(chat.to_ids(items[:n_system], self.tok))
        room = self.engine.ctx - len(ids) - 8
        if room < 1: raise chat.ChatError('context_length_exceeded: the prompt has %d tokens, the context %d' % (len(ids), self.engine.ctx))
        def number(key, default):
            v = body.get(key)
            if v is None: return default
            if isinstance(v, bool) or not isinstance(v, (int, float)): raise chat.ChatError('%s must be a number' % key)
            return v
        limit = int(number('max_completion_tokens', number('max_tokens', room)))
        stops = body.get('stop') or []
        if isinstance(stops, str): stops = [stops]
        sampling = (float(number('temperature', self.args.temperature)), int(number('top_k', 20)), float(number('top_p', 0.95)),
                    int(number('seed', random.getrandbits(32))) & 0xffffffffffff)
        return dict(ids=ids, mark=mark, tools=tools, effort=effort, stops=stops, max_new=max(1, min(limit, room)), sampling=sampling)

    def generate(self, job, emit):
        """Run one request; emit(event) gets the parser's events and ('progress', done, total).  Returns the summary.
        emit may raise OSError (client gone): the engine is then told to stop and the rest of its output is drained."""
        temp, top_k, top_p, seed = job['sampling']
        parser = chat.ReplyParser(self.tok, job['tools'], job['effort'] != 'off', job['stops'])
        with self.lock:
            ids = job['ids']
            self.engine.send('GEN %d %g %d %g %d %d %d %s' % (job['max_new'], temp, top_k, top_p, seed, job['mark'], len(ids), ' '.join(map(str, ids))))
            generated, gone, stop_sent = [], False, False
            def stop():
                nonlocal stop_sent
                if not stop_sent: self.engine.send('STOP'); stop_sent = True
            def out(events):
                nonlocal gone
                for e in events:
                    if gone: break
                    try: emit(e)
                    except OSError: gone = True; stop()
            while True:
                line = self.engine.read()
                if line[0] == 'T':
                    token = int(line[1])
                    if not parser.stopped:
                        generated.append(token); out(parser.feed(token))
                        if parser.stopped: stop()
                elif line[0] == 'P': out([('progress', int(line[1]), int(line[2]))])
                elif line[0] == 'D': break
                elif line[0] == 'E': raise EngineError(' '.join(line[1:]))
        out(parser.finish())
        why, n_gen, cached, prefill_s, gen_s, drafts, accepted = line[1:8]
        reason = 'tool_calls' if parser.calls else 'length' if why == 'length' else 'stop'
        message = {'role': 'assistant', 'content': parser.out['content']}
        if parser.calls:
            message['tool_calls'] = [{'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': n, 'arguments': a}} for n, a in parser.calls]
        if parser.out['reasoning']: message['reasoning_content'] = parser.out['reasoning']
        if why in ('eos', 'length') and not job['stops']:
            after_think = ([self.tok.special['</think>']] if job['effort'] == 'off' else []) + generated
            self.replies[chat.reply_key(message)] = (parser.out['reasoning'], after_think)
            while len(self.replies) > 256: self.replies.popitem(last=False)
        usage = {'prompt_tokens': len(ids), 'completion_tokens': int(n_gen), 'total_tokens': len(ids) + int(n_gen),
                 'prompt_tokens_details': {'cached_tokens': int(cached)}}
        timings = {'prefill_seconds': float(prefill_s), 'generate_seconds': float(gen_s), 'drafts': int(drafts), 'drafts_accepted': int(accepted)}
        new = len(ids) - int(cached)
        print('request: prompt %d tokens (%d cached), prefill %d in %.2f s, generated %s in %.2f s (%.1f tok/s), drafts %s accepted %s, %s'
              % (len(ids), int(cached), new, float(prefill_s), n_gen, float(gen_s), max(0, int(n_gen) - 1) / max(float(gen_s), 1e-9), drafts, accepted, why), flush=True)
        return message, reason, usage, timings

class Handler(BaseHTTPRequestHandler):
    app = None
    protocol_version = 'HTTP/1.1'
    server_version = 'q4server'

    def log_message(self, fmt, *args):
        pass

    def handle(self):
        try: super().handle()
        except (BrokenPipeError, ConnectionResetError): pass   # the client went away before the answer

    def send_body(self, code, data, ctype):
        self.send_response(code)
        self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        if code >= 400: self.send_header('Connection', 'close'); self.close_connection = True
        self.end_headers(); self.wfile.write(data)

    def send_json(self, code, obj):
        self.send_body(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json')

    def error(self, code, message):
        self.send_json(code, {'error': {'message': message, 'type': 'invalid_request_error' if code < 500 else 'server_error', 'code': code}})

    def allowed(self):
        args = self.app.args
        if args.host in ('127.0.0.1', 'localhost', '::1'):   # a web page must not reach a local server through a DNS name of its own
            host = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]')
            if host not in ('127.0.0.1', 'localhost', '::1'): self.error(403, 'unexpected Host header'); return False
        if args.api_key and self.path.split('?')[0] != '/' and not hmac.compare_digest((self.headers.get('Authorization') or '').encode(), ('Bearer ' + args.api_key).encode()):
            self.error(401, 'missing or wrong API key'); return False
        return True

    def do_GET(self):
        if not self.allowed(): return
        if self.path == '/favicon.ico': self.send_response(204); self.send_header('Content-Length', '0'); self.end_headers(); return
        if self.path.split('?')[0] == '/':
            with open(os.path.join(HERE, 'index.html'), 'rb') as f: return self.send_body(200, f.read(), 'text/html; charset=utf-8')
        if self.path == '/health': return self.send_json(200, {'status': 'ok', 'context': self.app.engine.ctx, 'mtp': self.app.engine.mtp, 'busy': self.app.lock.locked()})
        if self.path == '/v1/models':
            ctx = self.app.engine.ctx   # the real window, for clients that read it (vLLM / llama.cpp style fields)
            return self.send_json(200, {'object': 'list', 'data': [{'id': self.app.args.name, 'object': 'model', 'owned_by': 'local', 'created': int(self.app.started),
                                                                    'context_length': ctx, 'max_model_len': ctx, 'meta': {'n_ctx': ctx}}]})
        self.error(404, 'not found')

    def do_POST(self):
        if not self.allowed(): return
        if self.path != '/v1/chat/completions': return self.error(404, 'not found')
        if (self.headers.get('Content-Type') or '').split(';')[0].strip() != 'application/json': return self.error(415, 'Content-Type must be application/json')
        try:
            length = int(self.headers.get('Content-Length') or 0)
            if not 0 < length <= 16 << 20: return self.error(413, 'bad request size')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict): raise chat.ChatError('the body must be an object')
            job = self.app.prepare(body)
        except (chat.ChatError, ValueError, TypeError, KeyError, AttributeError) as e:
            return self.error(400, str(e))
        head = {'id': 'chatcmpl-' + uuid.uuid4().hex, 'created': int(time.time()), 'model': self.app.args.name}
        try:
            if body.get('stream'): self.stream(body, job, head)
            else:
                message, reason, usage, timings = self.app.generate(job, lambda e: None)
                self.send_json(200, dict(head, object='chat.completion', choices=[{'index': 0, 'message': message, 'finish_reason': reason}], usage=usage, timings=timings))
        except EngineError as e:
            print('engine error: %s' % e, file=sys.stderr, flush=True)
            try: self.error(500, str(e))
            except OSError: pass
            if self.app.engine.proc.poll() is not None: threading.Thread(target=self.server.shutdown, daemon=True).start()
        except OSError:
            self.close_connection = True

    def stream(self, body, job, head):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache'); self.send_header('Connection', 'close')
        self.end_headers(); self.close_connection = True
        def write(data):
            self.wfile.write(data); self.wfile.flush()
        def chunk(delta, finish=None, **more):
            write(b'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=[{'index': 0, 'delta': delta, 'finish_reason': finish}], **more), ensure_ascii=False).encode() + b'\n\n')
        def emit(e):
            if e[0] == 'progress': write(b': prefill %d/%d\n\n' % (e[1], e[2]))   # an SSE comment: keeps the connection and notices a client that left
            elif e[0] == 'reasoning': chunk({'reasoning_content': e[1]})
            elif e[0] == 'content': chunk({'content': e[1]})
            else: chunk({'tool_calls': [{'index': e[1], 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': e[2], 'arguments': e[3]}}]})
        chunk({'role': 'assistant', 'content': ''})
        message, reason, usage, timings = self.app.generate(job, emit)
        chunk({}, reason, timings=timings)
        if (body.get('stream_options') or {}).get('include_usage'):
            write(b'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=[], usage=usage)).encode() + b'\n\n')
        write(b'data: [DONE]\n\n')

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf'), help='GGUF file (default: %(default)s)')
    ap.add_argument('--image', default=os.path.join(ROOT, 'build-vk-turnip', 'ops_vkk.q8b'), help='compiled kernel image')
    ap.add_argument('--draft-vocab', default=os.path.join(ROOT, 'moe', 'engine', 'draft-vocab.bin'))
    ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--api-key', default=os.environ.get('Q4_API_KEY'), help='required for a non-local --host (or env Q4_API_KEY)')
    ap.add_argument('--ctx', type=int, default=16384, help='context in tokens, up to 32768 (default: %(default)s)')
    ap.add_argument('--effort', default='high', choices=['xhigh', 'high', 'low', 'off'], help='default reasoning effort')
    ap.add_argument('--temperature', type=float, default=1.0, help='default temperature, 0 = greedy (default: %(default)s)')
    ap.add_argument('--name', default='qwen4-35b-a3b', help='model name in the API')
    ap.add_argument('--no-mtp', action='store_true', help='no speculative decoding')
    ap.add_argument('--layers', type=int, default=40, help='testing only: fewer layers give meaningless text')
    ap.add_argument('--gpu-heap-gb', type=float, default=24.0, help='GPU heap offered by Turnip (its own limit: 3/4 of RAM); at most RAM - 5 GiB (default: %(default)s)')
    ap.add_argument('--cap-gb', type=float, help='testing only: GPU memory cap, the other experts are streamed (needs --no-mtp)')
    ap.add_argument('--no-guard', action='store_true', help='do not start the engine through scripts/gpu-run.sh')
    ap.add_argument('--engine-log', default=os.path.join(ROOT, 'logs', 'server-engine.log'))
    return ap.parse_args(argv)

def main():
    args = parse_args()
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not args.api_key:
        sys.exit('refusing to listen on %s without --api-key' % args.host)
    for path in (args.model, args.image):
        if not os.path.exists(path): sys.exit('%s not found' % path)
    t0 = time.time()
    tok = Tokenizer(args.model)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)   # bind first: fail before loading 21 GB
    print('loading the model (engine log: %s) ...' % args.engine_log, flush=True)
    try: engine = Engine(args)
    except EngineError as e: sys.exit('engine did not start: %s' % e)
    Handler.app = App(args, tok, engine)
    def on_signal(*_): raise KeyboardInterrupt   # SIGTERM, and SIGINT also when started in the background (where it is ignored): QUIT the engine cleanly
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, on_signal)
    print('ready in %.0f s: http://%s:%d  (context %d, MTP %s)' % (time.time() - t0, args.host, args.port, engine.ctx, 'on' if engine.mtp else 'off'), flush=True)
    try: httpd.serve_forever()
    except KeyboardInterrupt: pass
    finally: engine.close()

if __name__ == '__main__':
    main()
