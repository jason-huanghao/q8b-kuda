#!/usr/bin/env python3
"""convert_shaders.py - KUDA Q8B GLSL ES 3.10 kernels -> Vulkan GLSL 450 (buffer_reference + push constants).

Re-runnable. Inputs : <shader-dir>/*.comp (EwokOS originals, untouched), ops.json (record table dumped from
                      the author's ops.q8b by bench/ir3/q8b_dump: authoritative pointer/scalar/null-mask mapping).
Outputs: <out>/<name>.comp (Vulkan GLSL), <out>/<name>.spv (glslc, spirv-val'ed), <out>/ops.vkk (KVK1 image).

Mapping (per kernel):
  SSBO binding i            -> push-constant member `<Blk> P<i>` (64-bit device address), in binding order
  `uniform int|float pK`    -> push-constant member (4 B) after the pointers, in ordinal order
  `uniform int q8b_null_mask` -> push-constant member (bit i set => pointer i was NULL; backend substitutes a dummy buffer)
  array use  `name[`        -> `pc.P<i>.name[`   (regex on the subscripted identifier; scalars: whole-word `pK` -> `pc.pK`)
"""
import json, os, re, struct, subprocess, sys

src_dir, ops_json, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
recs = json.load(open(ops_json))
import copy
for spec in filter(None, os.environ.get('EXTRA_KERNELS', '').split(',')):   # "new:old": add a kernel cloning old's record signature
    new_name, old_name = spec.split(':')
    c = copy.deepcopy(next(r for r in recs if r['name'] == old_name)); c['name'] = new_name; recs.append(c)
if os.environ.get('SLIM_IMAGE') == '1':   # drop kernels whose shader source was removed from src_dir (build-vk-ops-turnip.sh SLIM=1) unless a native replacement exists
    nat_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'native')
    recs = [r for r in recs if os.path.exists(f"{src_dir}/{r['name']}.comp") or os.path.exists(f"{nat_dir}/{r['name']}.comp")]

BLK = re.compile(r'layout\(std430,\s*binding\s*=\s*(\d+)\)\s*((?:readonly|writeonly)\s+)?buffer\s+(\w+)\s*\{\s*(\w+)\s+(\w+)\[\]\s*;\s*\}\s*;')
UNI = re.compile(r'^\s*uniform\s+(int|float)\s+(\w+)\s*;\s*$', re.M)

def convert(rec):
    name = rec['name']
    text = open(f'{src_dir}/{name}.comp').read()
    assert text.startswith('#version 310 es'), name
    blocks = {}   # binding -> (qual, blockname, elemtype, arrayname)
    for m in BLK.finditer(text):
        blocks[int(m.group(1))] = ((m.group(2) or '').strip(), m.group(3), m.group(4), m.group(5))
    assert sorted(blocks) == list(range(len(rec['pointers']))), (name, sorted(blocks), rec['pointers'])
    unis = {m.group(2): m.group(1) for m in UNI.finditer(text)}
    body = BLK.sub('', text)
    body = UNI.sub('', body)
    body = body.replace('#version 310 es', '', 1)
    # push-constant layout: pointers (8 B each, binding order), then scalars by ordinal, then null mask
    members, push_off = [], {}
    off = 0
    decl = []
    for i in range(len(rec['pointers'])):
        qual, bname, et, an = blocks[i]
        align = 16 if et == 'vec4' else 4
        decl.append(f'layout(buffer_reference, std430, buffer_reference_align = {4}) {qual} buffer KB{i} {{ {et} {an}[]; }};')
        members.append(f'    KB{i} P{i};'); off += 8
    scal_off = {}
    # Scalars come from the declared uniforms (the author's record lists only those the compiler kept live;
    # a dead uniform is harmless to carry, and the engine still passes its KUDA param).
    psize = {p['o']: p['size'] for p in rec['params']}
    for o in sorted(int(k[1:]) for k in unis if re.fullmatch(r'p\d+', k)):
        pn = f'p{o}'
        assert psize.get(o) == 4, (name, pn, psize)
        members.append(f'    {unis[pn]} {pn};'); scal_off[o] = off; off += 4
    null_off = 0xffff
    if rec['null_mask']:
        assert 'q8b_null_mask' in unis, name
        members.append('    int q8b_null_mask;'); null_off = off; off += 4
    assert set(unis) <= {f'p{o}' for o in scal_off} | {'q8b_null_mask'}, (name, unis)
    assert off <= 128, (name, off)
    for i in range(len(rec['pointers'])):
        qual, bname, et, an = blocks[i]
        body = re.sub(r'(?<![\w.])' + re.escape(an) + r'\[', f'pc.P{i}.{an}[', body)
        assert not re.search(r'(?<![\w.])' + re.escape(an) + r'\s*\.\s*length', body), (name, an)
    for o in scal_off:
        body = re.sub(rf'(?<![\w.])p{o}(?!\w)', f'pc.p{o}', body)
    if rec['null_mask']:
        body = re.sub(r'(?<![\w.])q8b_null_mask(?!\w)', 'pc.q8b_null_mask', body)
    head = ('#version 450\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_buffer_reference2 : require\n'
            + '\n'.join(decl) + '\nlayout(push_constant) uniform PC {\n' + '\n'.join(members) + '\n} pc;\n')
    full = head + body
    if os.environ.get('CONVERT_HOOK'):   # experiment hook: module with patch(name, text) -> text (applied to the final GLSL)
        import importlib.util
        sp = importlib.util.spec_from_file_location('hook', os.environ['CONVERT_HOOK']); hk = importlib.util.module_from_spec(sp); sp.loader.exec_module(hk)
        full = hk.patch(name, full)
    open(f'{out_dir}/{name}.comp', 'w').write(full)
    # a regenerated variant may change rows-per-group / shared size: the shader text is authoritative when it says so
    m_loc = re.search(r'local_size_x\s*=\s*(\d+)', text)
    if m_loc: rec['local'] = [int(m_loc.group(1)), 1, 1]
    m_rpg = re.search(r'//\s*q8b_rows_per_group\s+(\d+)', text)
    if m_rpg: rec['rows_per_group'] = int(m_rpg.group(1))
    sh = sum(int(n) * 4 for n in re.findall(r'^\s*shared\s+(?:float|uint|int)\s+\w+\[(\d+)\]', text, re.M))
    if sh: rec['shared'] = sh
    return dict(push_bytes=off, scal_off=scal_off, null_off=null_off)

meta = {}
for r in recs:
    meta[r['name']] = convert(r)
    spv = f"{out_dir}/{r['name']}.spv"
    nat = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'native', r['name'] + '.comp')
    if os.path.exists(nat) and os.environ.get('USE_NATIVE', '1') == '1':   # hand-written native Vulkan kernel replaces the converted text
        open(f"{out_dir}/{r['name']}.comp", 'w').write(open(nat).read())
        meta[r['name']]['native'] = True
        nt = open(nat).read()
        r['local'] = [int(re.search(r'local_size_x\s*=\s*(\d+)', nt).group(1)), 1, 1]
        m_rg = re.search(r'//\s*q8b_rows_per_group\s+(\d+)', nt)
        if m_rg: r['rows_per_group'] = int(m_rg.group(1))
        m_sh = re.search(r'//\s*q8b_shared\s+(\d+)', nt)
        if m_sh: r['shared'] = int(m_sh.group(1))
    subprocess.run(['glslc', '--target-env=vulkan1.2', '-O', f"{out_dir}/{r['name']}.comp", '-o', spv], check=True)
    subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', spv], check=True)

# ---- KVK1 image ----
MAXP, MAXPTR = 32, 8
REC = '<128s' + 'II' + '3I' + 'IIIHHHHHHHH' + f'{MAXP*4}H' + f'{MAXPTR}B' + f'{MAXP*2}H'
def pack_rec(r, m, spv_off, spv_bytes):
    params = []
    for p in r['params']: params += [p['o'], p['off'], p['size'], p['flags']]
    params += [0] * (MAXP * 4 - len(params))
    ptrs = list(r['pointers']) + [0] * (MAXPTR - len(r['pointers']))
    scal = []
    for o in sorted(m['scal_off']): scal += [o, m['scal_off'][o]]
    scal += [0] * (MAXP * 2 - len(scal))
    return struct.pack(REC, r['name'].encode(), spv_off, spv_bytes, *r['local'],
        r['shared'], m['push_bytes'], r['param_total'], len(r['params']), len(r['pointers']), len(m['scal_off']),
        m['null_off'], r['rows_per_group'], 0, 0, 0, *params, *ptrs, *scal)
rsz = struct.calcsize(REC)
hdr = struct.calcsize('<5I')
blobs, recs_b, off = [], [], hdr + rsz * len(recs)
for r in recs:
    spv = open(f"{out_dir}/{r['name']}.spv", 'rb').read()
    off = (off + 3) & ~3
    recs_b.append(pack_rec(r, meta[r['name']], off, len(spv))); blobs.append((off, spv)); off += len(spv)
img = bytearray(off)
struct.pack_into('<5I', img, 0, 0x314b564b, 1, hdr, off, len(recs))   # 'KVK1'
for i, rb in enumerate(recs_b): img[hdr + i * rsz: hdr + (i + 1) * rsz] = rb
for o, s in blobs: img[o:o + len(s)] = s
open(f'{out_dir}/ops.vkk', 'wb').write(img)
print(f'{len(recs)} kernels converted, ops.vkk {off} bytes, record {rsz} B')
