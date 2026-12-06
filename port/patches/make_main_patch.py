#!/usr/bin/env python3
"""P3: bin/llm/llm.c selftest() - allow skipping the Gemma-4 family (LLM_SELFTEST_SKIP_G4=1).
Reason: Gemma-4 paths (k_scale, g4_ple_prepare) under LLM_HOST dereference device pointers on the host; with Vulkan
buffer-device-addresses that is invalid. Gemma-4 is out of scope for this port. Output = patched COPY."""
import sys
src, dst = sys.argv[1:3]
t = open(src).read()
old = '    for (int q = 0; q < 2; q++) {\n        const char *path = "llm_selftest_gemma4.gguf";'
assert t.count(old) == 1
t = t.replace(old, '    if (!getenv("LLM_SELFTEST_SKIP_G4"))\n' + old)
open(dst, 'w').write(t)
print('P3 applied')
