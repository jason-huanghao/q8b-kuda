#!/usr/bin/env python3
"""Phase 3: per-kernel ir3 stats, EwokOS toolchain (ops.q8b) vs Turnip/Mesa 26.2.7 (IR3_SHADER_DEBUG=disasm)."""
import csv, re, sys
ewok = {r['kernel']: r for r in csv.DictReader(open(sys.argv[1]))}
txt = open(sys.argv[2], errors='replace').read()
secs = re.split(r'##### KERNEL (\w+) #####', txt)
tu = {}
for i in range(1, len(secs), 2):
    name, body = secs[i], secs[i + 1]
    d = {}
    for line in body.splitlines():
        line = line.replace('MESA: info: ', '')
        m = re.match(r'; CL prog \d+/\d+: (\d+) instr, (\d+) nops, (\d+) non-nops, (\d+) mov, (\d+) cov, (\d+) dwords', line)
        if m: d.update(instr=int(m[1]), nops=int(m[2]), nonnop=int(m[3]), dwords=int(m[6]))
        m = re.match(r'; CL prog \d+/\d+: \d+ last-baryf, \d+ last-helper, (\d+) half, (\d+) full, (\d+) constlen', line)
        if m: d.update(half=int(m[1]), full=int(m[2]), constlen=int(m[3]))
        m = re.match(r'; CL prog \d+/\d+: (\d+) max_waves, (\d+) double_threadsize', line)
        if m: d.update(max_waves=int(m[1]), dbl=int(m[2]))
        m = re.match(r'shared_size: (\d+)', line)
        if m: d['shared'] = int(m[1])
    tu[name] = d
hdr = ['kernel','ewok_dw','tu_dw','dw_ratio','ewok_regs','tu_regs','ewok_const','tu_const','ewok_shared','tu_shared','ewok_dbl','tu_dbl','tu_waves']
rows = []
for k, e in ewok.items():
    t = tu.get(k, {})
    if 'dwords' not in t: rows.append([k] + ['MISSING'] * 12); continue
    edw = int(e['instr64']) * 2
    rows.append([k, edw, t['dwords'], f"{t['dwords']/edw:.2f}", e['max_reg'], t['full'], e['constlen'], t['constlen'],
                 e['shared_B'], t.get('shared', 0), e['double_thr'], t['dbl'], t['max_waves']])
w = csv.writer(sys.stdout); w.writerow(hdr); w.writerows(rows)
