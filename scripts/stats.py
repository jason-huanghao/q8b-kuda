#!/usr/bin/env python3
"""stats.py v1 v2 ... -> mean, sample stddev, n (for t/s lists)."""
import sys, statistics as s
v = [float(x) for x in sys.argv[1:]]
print(f"n={len(v)} mean={s.mean(v):.3f} sd={s.stdev(v) if len(v)>1 else 0:.3f} min={min(v):.3f} max={max(v):.3f}")
