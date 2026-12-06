# DIAGNOSTIC ONLY (wrong math): alias x reads into the first 4096 floats (mask applied once, loads stay contiguous/vectorizable).
import re
def patch(name, text):
    if name != 'q4k_gemv': return text
    text = text.replace('float xl0 = pc.P1.x[xo + 0u];', 'uint xq = xo & 4095u;\n                float xl0 = pc.P1.x[xq + 0u];')
    return re.sub(r'pc\.P1\.x\[xo \+ (\d+)u\]', r'pc.P1.x[xq + \1u]', text)
