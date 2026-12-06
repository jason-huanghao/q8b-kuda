#!/usr/bin/env python3
"""P1+P2 (P2: tok_is_spm(E.tok) with E.tok==NULL for tokenizer-less synthetic models):
P1: libs/engine/src/llm.c weights_upload()/ref list dereference &w_X[l] for arrays that weights_bind() (non-Gemma path)
never allocates (w_inp_gate, w_proj, w_ple_post_norm, w_layer_scale are only calloc'd in weights_bind4()).
On EwokOS the NULL page may be readable; on Linux it SEGVs. Patch: guard NULL base arrays. Output = patched COPY; reference tree untouched."""
import re, sys
src, dst = sys.argv[1:3]
t = open(src).read()
n = 0
def guard(m):
    global n; n += 1
    return f'({m.group(1)} ? &{m.group(1)}[l] : NULL)'
t = re.sub(r'(weight \*arr\[\] = \{)(.*?)(\};)',
           lambda m: m.group(1) + re.sub(r'&(w_\w+)\[l\]', guard, m.group(2)) + m.group(3), t, flags=re.S)
t, k = re.subn(r'if \(arr\[k\]->ti == ti', 'if (arr[k] && arr[k]->ti == ti', t)
t, k2 = re.subn(r'first_piece && tok_is_spm\(E\.tok\)', 'first_piece && E.tok && tok_is_spm(E.tok)', t)
open(dst, 'w').write(t)
print(f'guarded {n} array refs, {k} loop tests, {k2} tok_is_spm(NULL) sites')
