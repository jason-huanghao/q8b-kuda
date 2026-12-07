"""Byte-level BPE tokenizer of Qwen4 GGUF files (tokenizer.ggml.model gpt2, pre qwen4), stdlib only.

It follows llama.cpp (src/llama-vocab.cpp, src/unicode.cpp), which the engine's quality was measured against:
  1. text is split on added tokens (always on user-defined ones, on control tokens only with special=True),
  2. the rest is cut into words by the qwen35 pre-tokenizer rule
     (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
  3. a word that is itself a token is emitted whole (ignore_merges), otherwise BPE with the merge ranks.
Check: test_tokenizer.py compares the ids with llama-tokenize."""
import mmap, re, struct, unicodedata
from functools import lru_cache

def read_gguf_kv(path, wanted):
    """Return {key: value} for the wanted metadata keys; strings stay bytes."""
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m[:4] != b'GGUF': raise ValueError('%s: not a GGUF file' % path)
        pos = 4
        def u(n):
            nonlocal pos
            v = int.from_bytes(m[pos:pos + n], 'little'); pos += n; return v
        def s():
            nonlocal pos
            n = u(8); v = m[pos:pos + n]; pos += n; return v
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def val(t, keep):
            nonlocal pos
            if t == 8: return s()
            if t == 9:
                et = u(4); n = u(8)
                if et != 8 and not keep: pos += n * size[et]; return None
                return [val(et, keep) for _ in range(n)]
            raw = m[pos:pos + size[t]]; pos += size[t]
            return struct.unpack('<f', raw)[0] if t == 6 else int.from_bytes(raw, 'little', signed=t in (1, 3, 5, 11))
        u(4); u(8); out = {}
        for _ in range(u(8)):
            key = s().decode(); t = u(4); v = val(t, key in wanted)
            if key in wanted: out[key] = v
        return out

WHITESPACE = frozenset(map(chr, [*range(0x9, 0xe), 0x20, 0x85, 0xa0, 0x1680, *range(0x2000, 0x200b), 0x2028, 0x2029, 0x202f, 0x205f, 0x3000]))

@lru_cache(maxsize=1 << 16)
def _kind(c):
    """'L' letter, 'M' mark, 'N' number, 'S' white space, 'O' other, '' unassigned or out of range."""
    if not c: return ''
    if c in WHITESPACE: return 'S'
    cat = unicodedata.category(c)
    if cat == 'Cn': return ''
    return cat[0] if cat[0] in 'LMN' else 'O'

def split_words(text):
    n = len(text); i = 0; out = []
    ch = lambda p: text[p] if p < n else ''
    kind = lambda p: _kind(text[p]) if p < n else ''
    while i < n:
        c = text[i]; k = _kind(c); start = i
        if c == "'" and i + 1 < n:
            a = text[i + 1].lower()
            if a in ('s', 't', 'm', 'd'): out.append(text[i:i + 2]); i += 2; continue
            if i + 2 < n and a + text[i + 2].lower() in ('re', 've', 'll'): out.append(text[i:i + 3]); i += 3; continue
        if c not in '\r\n' and k != 'N' and (k in ('L', 'M') or kind(i + 1) in ('L', 'M')):
            i += 1
            while kind(i) in ('L', 'M'): i += 1
            out.append(text[start:i]); continue
        if k == 'N': out.append(c); i += 1; continue
        k2 = kind(i + 1) if c == ' ' else k
        if k2 not in ('S', 'L', 'M', 'N') and k != '':
            i += c == ' '
            while k2 not in ('S', 'L', 'M', 'N', ''):
                i += 1; k2 = kind(i)
            while ch(i) in ('\r', '\n'): i += 1
            out.append(text[start:i]); continue
        ws = 0; newline_end = 0
        while kind(i + ws) == 'S':
            if text[i + ws] in '\r\n': newline_end = i + ws + 1
            ws += 1
        if newline_end: i = newline_end
        elif ws > 1 and i + ws < n: i += ws - 1
        elif ws: i += ws
        else: i += 1
        out.append(text[start:i])
    return out

def _byte_table():
    """GPT-2 byte <-> printable character table."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {}, 0
    for b in range(256):
        if b in keep: table[b] = chr(b)
        else: table[b] = chr(256 + extra); extra += 1
    return table

class Tokenizer:
    def __init__(self, gguf_path):
        kv = read_gguf_kv(gguf_path, {'tokenizer.ggml.model', 'tokenizer.ggml.pre', 'tokenizer.ggml.tokens',
                                      'tokenizer.ggml.token_type', 'tokenizer.ggml.merges', 'general.name'})
        if kv['tokenizer.ggml.model'] != b'gpt2' or kv['tokenizer.ggml.pre'] not in (b'qwen4', b'qwen35'):
            raise ValueError('unsupported tokenizer %r / %r' % (kv['tokenizer.ggml.model'], kv['tokenizer.ggml.pre']))
        self.whole_word_first = kv['tokenizer.ggml.pre'] == b'qwen4'
        self.model_name = kv.get('general.name', b'qwen4').decode('utf-8', 'replace')
        self.tokens = [t.decode('utf-8', 'replace') for t in kv['tokenizer.ggml.tokens']]
        types = kv['tokenizer.ggml.token_type']
        self.vocab = {t: i for i, t in enumerate(self.tokens) if types[i] == 1}
        self.special = {t: i for i, t in enumerate(self.tokens) if types[i] in (3, 4) and t}
        self.control = {i for i in range(len(self.tokens)) if types[i] == 3}
        self.ranks = {tuple(m.decode('utf-8').split(' ', 1)): r for r, m in enumerate(kv['tokenizer.ggml.merges'])}
        self.byte_char = _byte_table()
        self.char_byte = {c: b for b, c in self.byte_char.items()}
        alt = lambda names: re.compile('(' + '|'.join(map(re.escape, sorted(names, key=len, reverse=True))) + ')') if names else None
        self.re_all = alt(list(self.special))
        self.re_user = alt([t for t, i in self.special.items() if i not in self.control])
        self._word = lru_cache(maxsize=1 << 17)(self._encode_word)

    def _encode_word(self, word):
        mapped = ''.join(self.byte_char[b] for b in word.encode('utf-8', 'replace'))
        if self.whole_word_first and mapped in self.vocab: return (self.vocab[mapped],)
        parts = list(mapped)
        while len(parts) > 1:
            best, at = None, -1
            for j in range(len(parts) - 1):
                r = self.ranks.get((parts[j], parts[j + 1]))
                if r is not None and (best is None or r < best): best, at = r, j
            if best is None: break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self.vocab[p] for p in parts if p in self.vocab)

    def encode(self, text, special=False):
        """special=True: control tokens written in the text (<|im_start|> ...) become those tokens.  Use it only on template text."""
        pattern = self.re_all if special else self.re_user
        ids = []
        for k, piece in enumerate(pattern.split(text) if pattern else [text]):
            if k & 1: ids.append(self.special[piece]); continue
            for w in split_words(piece): ids.extend(self._word(w))
        return ids

    def token_bytes(self, i):
        if i >= len(self.tokens): return b''
        t = self.tokens[i]
        if i in self.control or (t in self.special and self.special[t] == i): return t.encode('utf-8')
        try: return bytes(self.char_byte[c] for c in t)
        except KeyError: return t.encode('utf-8')

    def decode(self, ids):
        return b''.join(map(self.token_bytes, ids)).decode('utf-8', 'replace')
