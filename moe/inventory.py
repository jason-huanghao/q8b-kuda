#!/usr/bin/env python3 -I
"""Tensor inventory from the json written by gguf_hdr.py. usage: inventory.py model.gguf.json
Groups tensors by name with the layer index replaced by N; prints type mix and bytes."""
import json, re, sys, collections
# ggml type -> (name, block elems, block bytes)
T = {0:('F32',1,4),1:('F16',1,2),2:('Q4_0',32,18),3:('Q4_1',32,20),6:('Q5_0',32,22),7:('Q5_1',32,24),8:('Q8_0',32,34),
     10:('Q2_K',256,84),11:('Q3_K',256,110),12:('Q4_K',256,144),13:('Q5_K',256,176),14:('Q6_K',256,210),30:('BF16',1,2)}
d = json.load(open(sys.argv[1]))
g = collections.OrderedDict()
tot = 0
for name, dims, ty, off in d['tensors']:
    n = 1
    for x in dims: n *= x
    tn, be, bb = T.get(ty, ('T%d' % ty, 1, 0))
    nb = n // be * bb
    tot += nb
    key = re.sub(r'\.(\d+)\.', '.N.', name)
    e = g.setdefault(key, {'cnt': 0, 'dims': set(), 'types': set(), 'bytes': 0})
    e['cnt'] += 1; e['dims'].add(tuple(dims)); e['types'].add(tn); e['bytes'] += nb
print('tensors', len(d['tensors']), 'total bytes %.3f GB' % (tot / 1e9))
for k, e in g.items():
    ds = sorted(e['dims'])
    print('%-44s x%-3d %-14s %8.1f MB  dims=%s' % (k, e['cnt'], '/'.join(sorted(e['types'])), e['bytes'] / 1e6, ds[0] if len(ds) == 1 else ds))
