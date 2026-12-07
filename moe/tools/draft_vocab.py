#!/usr/bin/env python3
"""Draft vocabulary for the MTP draft head (q4e --draft-vocab): the tokens whose logits the draft computes.

The draft only proposes a token; the target model verifies it, so a smaller draft vocabulary never changes the output,
it only loses the drafts whose token falls outside the set.  Selection (step 28), from local files only:
  * the 16384 most frequent tokens of a local corpus (Chinese UI strings from /usr/share/locale/zh_*/*.mo,
    llama.cpp Markdown, C/C++, Python stdlib, JS/TS/shell/JSON), tokenized with llama-tokenize (vocab only);
    domains weighted zh 1, en 1, C 0.4, Python 0.3, misc 0.3;
  * every pure-ASCII token with id < 50000 and every ASCII+CJK token with id < 131072 (BPE ids follow merge order,
    so low ids are frequent), other Latin/symbol tokens with id < 20000, all special/control tokens;
  * then the next most frequent tokens until the count is a multiple of 32 (q8_0p_gemv reads whole 32-row groups).
Output: a bitmap of n_vocab bits (bit i of byte i>>3 set = token i drafted).

usage: draft_vocab.py MODEL.gguf LLAMA_TOKENIZE OUT.bin [--corpus-dir DIR] [--eval FILE...]
  --eval: files of token ids (q4e logs 'gen N: id X', or comma lists) to report the coverage on."""
import os, re, struct, sys, mmap, glob, subprocess, collections, tempfile

def gguf_vocab(path):
    f = open(path, 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); p = [4]
    def u(n): v = int.from_bytes(m[p[0]:p[0] + n], 'little'); p[0] += n; return v
    def s(): n = u(8); v = m[p[0]:p[0] + n]; p[0] += n; return v
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def val(t):
        if t == 8: return s()
        if t == 9:
            et = u(4); n = u(8)
            if et == 8: return [s() for _ in range(n)]
            v = m[p[0]:p[0] + n * SZ[et]]; p[0] += n * SZ[et]; return v
        v = m[p[0]:p[0] + SZ[t]]; p[0] += SZ[t]; return v
    u(4); u(8); nkv = u(8); kv = {}
    for _ in range(nkv):
        k = s().decode(); t = u(4); kv[k] = val(t)
    toks = [x.decode('utf-8', 'replace') for x in kv['tokenizer.ggml.tokens']]
    types = list(struct.unpack('<%di' % len(toks), kv['tokenizer.ggml.token_type']))
    return toks, types

def categories(toks, types):
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}
    cjk = lambda c: 0x4e00 <= c <= 0x9fff or 0x3400 <= c <= 0x4dbf or 0x3000 <= c <= 0x303f or 0xff00 <= c <= 0xffef or 0x2000 <= c <= 0x206f
    out = []
    for t, ty in zip(toks, types):
        if ty != 1: out.append('special'); continue
        try: s = bytes(dec[c] for c in t).decode('utf-8')
        except (KeyError, UnicodeDecodeError): out.append('other'); continue
        o = [ord(c) for c in s]
        if all(c < 128 for c in o): out.append('ascii')
        elif all(c < 128 or cjk(c) for c in o): out.append('cjk')
        elif all(c < 0x250 or 0x2000 <= c < 0x2c00 for c in o): out.append('latin')
        else: out.append('other')
    return out

def mo_strings(paths):
    out = []
    for pth in paths:
        d = open(pth, 'rb').read()
        if len(d) < 28: continue
        e = '<' if struct.unpack('<I', d[:4])[0] == 0x950412de else '>'
        _, N, O, T = struct.unpack(e + '4I', d[4:20])
        for i in range(N):
            l, o = struct.unpack(e + '2I', d[T + 8 * i:T + 8 * i + 8]); s = d[o:o + l].decode('utf-8', 'ignore')
            if s and not s.startswith('Project-Id'): out.append(s.replace('\x00', '\n'))
    return '\n'.join(out)

def cat_files(paths, limit=300):
    out = []
    for pth in sorted(paths)[:limit]:
        try: out.append(open(pth, encoding='utf-8', errors='ignore').read())
        except OSError: pass
    return '\n'.join(out)

def corpus(root):
    L = os.path.join(root, 'src/llama.cpp')
    walk = lambda d, ext: [os.path.join(a, f) for a, _, fs in os.walk(d) if 'node_modules' not in a for f in fs if f.endswith(ext)]
    return {
        'zh': (1.0, mo_strings(glob.glob('/usr/share/locale/zh_CN/LC_MESSAGES/*.mo') + glob.glob('/usr/share/locale/zh_TW/LC_MESSAGES/*.mo'))),
        'en': (1.0, cat_files(walk(L, '.md'), 400)),
        'c': (0.4, cat_files(walk(L + '/src', ('.cpp', '.h')) + walk(L + '/common', ('.cpp', '.h')) + walk(L + '/tools', ('.cpp', '.h')))),
        'py': (0.3, cat_files(glob.glob('/usr/lib/python3*/*.py'))),
        'misc': (0.3, cat_files(walk(L, ('.js', '.ts', '.sh', '.json')))),
    }

def tokenize(tool, model, text):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f: f.write(text); name = f.name
    r = subprocess.run([tool, '-m', model, '-f', name, '--ids', '--no-bos', '--log-disable'], capture_output=True, text=True); os.unlink(name)
    return [int(x) for x in re.findall(r'\d+', r.stdout)]

def main():
    a = sys.argv[1:]; model, tool, out = a[:3]; ev = a[a.index('--eval') + 1:] if '--eval' in a else []
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    toks, types = gguf_vocab(model); V = len(toks); C = categories(toks, types)
    score = [0.0] * V
    for name, (w, text) in corpus(root).items():
        ids = tokenize(tool, model, text); c = collections.Counter(ids); tot = sum(c.values())
        print('corpus %-4s %8d tokens, weight %.1f' % (name, tot, w))
        for i, n in c.items(): score[i] += w * n / tot
    order = sorted(range(V), key=lambda i: (-score[i], i))
    sel = set(order[:16384])
    sel |= {i for i in range(V) if C[i] == 'special' or (C[i] == 'ascii' and i < 50000) or (C[i] == 'cjk' and i < 131072) or (C[i] == 'latin' and i < 20000)}
    for i in order:
        if len(sel) % 32 == 0: break
        sel.add(i)
    bm = bytearray((V + 7) // 8)
    for i in sel: bm[i >> 3] |= 1 << (i & 7)
    open(out, 'wb').write(bm)
    print('draft vocabulary: %d of %d tokens (%.1f %%) -> %s' % (len(sel), V, 100 * len(sel) / V, out))
    for f in ev:
        t = open(f).read(); g = re.findall(r'gen \d+: id (\d+)', t); ids = [int(x) for x in (g or re.findall(r'\d+', t))]
        print('coverage %6.2f %% of %d ids in %s' % (100 * sum(i in sel for i in ids) / max(1, len(ids)), len(ids), f))

main()
