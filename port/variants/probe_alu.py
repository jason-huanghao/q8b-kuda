# DIAGNOSTIC ONLY (wrong math): keeps all loads, removes nibble unpack ALU work in q4k_gemv3, to test ALU- vs memory-bound.
import re
def patch(name, text):
    if name != 'q4k_gemv3': return text
    text = re.sub(r'float t0 = .*?;\n', 'float t0 = uintBitsToFloat(q) * xl0 + xl1;\n', text)
    text = re.sub(r'float t1 = .*?;\n', 'float t1 = uintBitsToFloat(q) * xh0 + xh1;\n', text)
    return text
