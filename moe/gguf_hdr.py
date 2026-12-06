#!/usr/bin/env python3 -I
"""Parse a GGUF header (metadata + tensor infos) from a file prefix. usage: gguf_hdr.py file [--tensors]"""
import struct, sys
f = open(sys.argv[1], 'rb'); d = f.read()
p = 0
def rd(fmt):
    global p
    v = struct.unpack_from('<' + fmt, d, p); p += struct.calcsize('<' + fmt); return v[0] if len(v) == 1 else v
def rstr():
    global p
    n = rd('Q'); s = d[p:p + n].decode('utf8', 'replace'); p += n; return s
SC = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rval(t):
    if t in SC: return rd(SC[t])
    if t == 8: return rstr()
    if t == 9:
        et = rd('I'); n = rd('Q'); return [rval(et) for _ in range(n)]
    raise ValueError(t)
assert d[:4] == b'GGUF'; p = 4
ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
md = {}
for _ in range(nkv):
    k = rstr(); t = rd('I'); md[k] = rval(t)
tens = []
for _ in range(nt):
    name = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); off = rd('Q'); tens.append((name, dims, ty, off))
data_start = (p + 31) // 32 * 32
print('version', ver, 'tensors', nt, 'kv', nkv, 'header bytes', p, 'data_start', data_start)
for k, v in md.items():
    if isinstance(v, list): print(f'{k} = list[{len(v)}] {str(v[:6])[:80]}')
    else: print(f'{k} = {str(v)[:120]}')
if '--tensors' in sys.argv:
    for t in tens: print(t)
import json; json.dump({'md': {k: v for k, v in md.items() if not isinstance(v, list) or len(v) < 64}, 'tensors': tens, 'data_start': data_start}, open(sys.argv[1] + '.json', 'w'))
