#!/usr/bin/env python3 -I
"""Write the raw bytes of selected GGUF tensors to OUTDIR/<name>.bin.
usage: extract_weights.py MODEL.gguf MODEL.gguf.json OUTDIR REGEX"""
import json, os, re, sys
model, js, out, rx = sys.argv[1:5]
J = json.load(open(js)); DS = J['data_start']
T = {0:(1,4),1:(1,2),6:(32,22),8:(32,34),12:(256,144),13:(256,176),14:(256,210),30:(1,2)}
os.makedirs(out, exist_ok=True)
order = sorted(J['tensors'], key=lambda t: t[3])
with open(model, 'rb') as f:
    for name, dims, ty, off in order:
        if not re.search(rx, name): continue
        n = 1
        for d in dims: n *= d
        be, bb = T[ty]; nb = n // be * bb
        f.seek(DS + off); data = f.read(nb)
        assert len(data) == nb
        open(f'{out}/{name}.bin', 'wb').write(data)
        print(name, dims, ty, nb)
