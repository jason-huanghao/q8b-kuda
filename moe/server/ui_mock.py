#!/usr/bin/env python3
"""UI development only: serves index.html and a fake streaming /v1/chat/completions (no GPU, no model), so the page can be checked
while the board is busy.  python3 moe/server/ui_mock.py [PORT]   (default 8090, 127.0.0.1 only)"""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REASONING = 'The user wants a short demonstration. I should show a heading, a list, a table and a code block so the renderer is exercised.'
ANSWER = '''## Merging intervals

Sort by start, then sweep once and **extend** the last interval whenever the next one overlaps:

1. sort the intervals by their start
2. keep a list `out`
   - if the next start is `<=` the last end, merge
   - otherwise append

```python
def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, end in sorted(intervals):  # O(n log n)
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out
```

| input | output |
|---|---|
| `[(1,3),(2,6),(8,10)]` | `[(1,6),(8,10)]` |
| `[(1,4),(4,5)]` | `[(1,5)]` |

> Runs in *O(n log n)* time. 中文也可以正常显示。'''

class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass
    def js(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.split('?')[0] == '/':
            b = open(os.path.join(HERE, 'index.html'), 'rb').read(); self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b); return
        if self.path == '/health': return self.js({'status': 'ok', 'context': 32768, 'mtp': True, 'busy': False})
        if self.path == '/v1/models': return self.js({'object': 'list', 'data': [{'id': 'qwen4-35b-a3b', 'object': 'model', 'context_length': 32768}]})
        self.js({'error': {'message': 'not found'}}, 404)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Connection', 'close'); self.end_headers(); self.close_connection = True
        def w(s): self.wfile.write(s.encode()); self.wfile.flush()
        def chunk(delta, **more): w('data: ' + json.dumps({'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': more.pop('finish', None)}], **more}) + '\n\n')
        try:
            for d in range(0, 900, 300): w(': prefill %d/900\n\n' % d); time.sleep(.25)
            chunk({'role': 'assistant', 'content': ''})
            if body.get('reasoning_effort') != 'off':
                for word in REASONING.split(' '): chunk({'reasoning_content': word + ' '}); time.sleep(.03)
            text = ANSWER
            for i in range(0, len(text), 4): chunk({'content': text[i:i + 4]}); time.sleep(.02)
            chunk({}, finish='stop', timings={'prefill_seconds': 0.8, 'generate_seconds': 9.6, 'drafts': 120, 'drafts_accepted': 97})
            w('data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 912, 'completion_tokens': 164, 'prompt_tokens_details': {'cached_tokens': 640}}}) + '\n\n')
            w('data: [DONE]\n\n')
        except OSError: pass

if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
    print('mock UI server: http://127.0.0.1:%d' % port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
