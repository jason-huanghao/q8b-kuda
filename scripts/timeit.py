#!/usr/bin/env python3
# usage: timeit.py OUTFILE cmd args...   (stdout/stderr pass through; writes "wall_s=.. maxrss_kb=.. exit=.." to OUTFILE)
import sys, time, subprocess, resource
out = sys.argv[1]; t = time.monotonic()
rc = subprocess.call(sys.argv[2:])
w = time.monotonic() - t
open(out, "w").write("wall_s=%.3f maxrss_kb=%d exit=%d\n" % (w, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, rc))
sys.exit(rc)
