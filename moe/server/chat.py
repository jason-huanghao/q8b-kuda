"""Chat format of Qwen4: the GGUF's Jinja template rewritten as Python, and the parser of the model's reply.

render() returns a list of items: ('T', '<|im_end|>') for a control token written by the template, ('S', text) for ordinary text and
('I', ids) for ids that are inserted as they are.  Message text is only ever ordinary text, so it can never become a control token.
test_template.py checks the result against llama.cpp's Jinja engine."""
import json, re

MARKERS = re.compile(r'(<\|im_start\|>|<\|im_end\|>|<think>|</think>|<tool_call>|</tool_call>)')

TOOLS_HEAD = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
TOOLS_TAIL = ('</tools>\n\nIf you choose to call a function, use exactly this format:\n'
              '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>')

class ChatError(ValueError):
    pass

def dumps(x):
    return json.dumps(x, ensure_ascii=False)

def text_of(content):
    if content is None: return ''
    if isinstance(content, str): return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str): out.append(part)
            elif isinstance(part, dict) and part.get('type') == 'text': out.append(part.get('text') or '')
            else: raise ChatError('only text content is supported')
        return ''.join(out)
    return dumps(content)

def call_parts(call):
    """(name, arguments dict or None) of one entry of tool_calls."""
    f = call.get('function') if isinstance(call.get('function'), dict) else call
    args = f.get('arguments')
    if isinstance(args, str):
        if not args.strip(): args = None
        else:
            try: args = json.loads(args)
            except json.JSONDecodeError: raise ChatError('tool call arguments are not valid JSON')
    if args is not None and not isinstance(args, dict): raise ChatError('tool call arguments must be an object')
    return f.get('name', ''), args

def reasoning_of(message):
    return text_of(message.get('reasoning_content', message.get('reasoning'))).strip()

def reply_key(message):
    """Identifies an assistant message, to find the exact ids it was generated as."""
    calls = [call_parts(c) for c in message.get('tool_calls') or []]
    return (text_of(message.get('content')).strip(), dumps(calls))

def order_tool_results(messages):
    """Sort each run of tool results into the order of the calls they answer (only if every tool_call_id resolves)."""
    out, ids, run = [], [], []
    def flush():
        if run:
            if all(m.get('tool_call_id') in ids for m in run): run.sort(key=lambda m: ids.index(m.get('tool_call_id')))
            out.extend(run); run.clear()
    for m in messages:
        if m.get('role') == 'tool': run.append(m); continue
        flush()
        if m.get('role') == 'assistant': ids = [c.get('id') for c in m.get('tool_calls') or [] if c.get('id') is not None]
        out.append(m)
    flush()
    return out

def render(messages, tools=None, effort='high', replay=None):
    """-> (items, n_system_items).  replay(message) may return (reasoning, ids of everything after <think>) for a reply we generated."""
    if effort not in ('xhigh', 'high', 'low', 'off'): raise ChatError('reasoning effort must be xhigh, high, low or off')
    items = []
    def lit(s):
        for k, piece in enumerate(MARKERS.split(s)):
            if piece: items.append(('T' if k & 1 else 'S', piece))
    def data(s):
        if s: items.append(('S', s))
    lit('<|im_start|>'); data('system\nReasoning effort is set to %s.' % effort)
    if tools:
        data('\n\n'); data(TOOLS_HEAD)
        for t in tools:
            if not isinstance(t, dict): raise ChatError('each tool must be an object')
            if t.get('type') == 'function' and 'function' in t: data(dumps(t))
            else: data(dumps({'type': 'function', 'function': t.get('function', t)}))
            data('\n')
        lit(TOOLS_TAIL)
    lit('<|im_end|>'); data('\n')
    n_system, leading = len(items), True
    for m in order_tool_results(messages):
        role = 'system' if m.get('role') == 'developer' else m.get('role')
        if role in ('system', 'user'):
            lit('<|im_start|>'); data(role + '\n' + text_of(m.get('content'))); lit('<|im_end|>'); data('\n')
        elif role == 'assistant':
            lit('<|im_start|>'); data('assistant\n'); lit('<think>')
            reasoning, known = reasoning_of(m), replay(m) if replay else None
            if known and reasoning in ('', known[0]):
                items.append(('I', known[1])); lit('<|im_end|>')
            else:
                content = text_of(m.get('content')).strip()
                if effort == 'off' and not reasoning: lit('</think>')
                else: data(reasoning); lit('</think>')
                data(content)
                for call in m.get('tool_calls') or []:
                    name, args = call_parts(call)
                    lit('<tool_call>'); data('\n<function=%s>\n' % name)
                    for k, v in (args or {}).items():
                        data('<parameter=%s>\n' % k); data(v if isinstance(v, str) else dumps(v)); data('\n</parameter>\n')
                    data('</function>\n'); lit('</tool_call>')
                lit('<|im_end|>')
            data('\n')
        elif role == 'tool':
            lit('<|im_start|>'); data('tool\n' + text_of(m.get('content')) + '\n'); lit('<|im_end|>'); data('\n')
        else:
            raise ChatError('unsupported message role %r' % m.get('role'))
        leading = leading and role == 'system'
        if leading: n_system = len(items)
    lit('<|im_start|>'); data('assistant\n'); lit('<think>')
    if effort == 'off': lit('</think>')
    return items, n_system

def to_text(items, decode):
    return ''.join(decode(v) if kind == 'I' else v for kind, v in items)

def to_ids(items, tok):
    """Same ids as tokenizing the rendered string with the control tokens split off."""
    ids, buf = [], []
    def flush():
        if buf: ids.extend(tok.encode(''.join(buf))); buf.clear()
    for kind, v in items:
        if kind == 'S': buf.append(v); continue
        flush()
        if kind == 'T': ids.append(tok.special[v])
        else: ids.extend(v)
    flush()
    return ids

def convert(value, schema):
    """Tool call parameters arrive as text; give them the type the tool's schema asks for."""
    kind = (schema or {}).get('type')
    if kind in (None, 'string'): return value
    try: return json.loads(value)
    except json.JSONDecodeError:
        if kind == 'boolean' and value.strip().lower() in ('true', 'false'): return value.strip().lower() == 'true'
        return value

def parse_tool_call(body, tools):
    """'\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n</function>\\n' -> (name, arguments) or None."""
    m = re.search(r'<function=([^>\n]+)>', body)
    if not m: return None
    name = m.group(1).strip(); schema = {}
    for t in tools or []:
        f = t.get('function', t)
        if f.get('name') == name: schema = (f.get('parameters') or {}).get('properties') or {}
    args = {}
    for p in re.finditer(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', body, re.S):
        args[p.group(1)] = convert(p.group(2), schema.get(p.group(1)))
    return name, args

class ReplyParser:
    """Turns generated token ids into reasoning text, content text and tool calls, as they arrive."""
    def __init__(self, tok, tools, thinking, stops=()):
        self.tok, self.tools = tok, tools
        self.state = 'reasoning' if thinking else 'content'
        self.stops = [s for s in stops if s]
        self.end_think, self.call_open, self.call_close = (tok.special[s] for s in ('</think>', '<tool_call>', '</tool_call>'))
        self.out = {'reasoning': '', 'content': ''}
        self.calls, self.raw, self.call_ids, self.stopped = [], bytearray(), [], False
        self.pending = ''   # trailing white space (the template trims it) or a possible start of a stop string

    def _decode(self):
        """Complete UTF-8 prefix of the buffered bytes."""
        cut = len(self.raw)
        for back in range(1, min(4, cut) + 1):
            b = self.raw[-back]
            if b & 0xC0 != 0x80:
                need = 4 if b >= 0xF0 else 3 if b >= 0xE0 else 2 if b >= 0xC0 else 1
                if need > back: cut -= back
                break
        text = bytes(self.raw[:cut]).decode('utf-8', 'replace'); del self.raw[:cut]
        return text

    def _text(self, text, final=False):
        kind = self.state if self.state != 'call' else 'content'
        text = self.pending + text; self.pending = ''
        if not self.out[kind]: text = text.lstrip()
        for s in self.stops if kind == 'content' else ():
            at = (self.out[kind] + text).find(s)
            if at >= 0:
                text = text[:max(0, at - len(self.out[kind]))]; self.stopped = True; final = True
        keep = len(text) - len(text.rstrip())
        if not final and kind == 'content':
            for s in self.stops:
                for k in range(min(len(s) - 1, len(text)), keep, -1):
                    if s.startswith(text[-k:]): keep = k; break
        if final: text = text.rstrip()
        elif keep: text, self.pending = text[:-keep], text[-keep:]
        if not text: return []
        self.out[kind] += text
        return [(kind, text)]

    def _flush(self):
        text = self.raw.decode('utf-8', 'replace'); self.raw.clear()
        ev = self._text(text, final=True); self.pending = ''
        return ev

    def feed(self, token):
        """-> list of ('reasoning', text) / ('content', text) / ('tool_call', index, name, arguments_json)."""
        if self.stopped: return []
        if self.state == 'call':
            if token != self.call_close: self.call_ids.append(token); return []
            call = parse_tool_call(self.tok.decode(self.call_ids), self.tools)
            body, self.call_ids, self.state = self.call_ids, [], 'content'
            if call is None: return self._text(self.tok.decode(body))
            self.calls.append((call[0], dumps(call[1])))
            return [('tool_call', len(self.calls) - 1) + self.calls[-1]]
        if token == self.end_think and self.state == 'reasoning':
            ev = self._flush(); self.state = 'content'; return ev
        if token == self.call_open:
            ev = self._flush(); self.state = 'call'; return ev
        self.raw += self.tok.token_bytes(token)
        return self._text(self._decode())

    def finish(self):
        if self.stopped: return []
        if self.state == 'call':   # cut off inside a tool call: show what there is
            self.state = 'content'; self.raw += self.tok.decode(self.call_ids).encode(); self.call_ids = []
        return self._flush()
