import re
def patch(name, text):
    # declare 16-byte alignment on readonly uint weight arrays (Q4_K rows are multiples of 144 B = 9*16, tensors are 256-aligned)
    return re.sub(r'buffer_reference_align = 4\) (readonly buffer KB\d+ \{ uint )', r'buffer_reference_align = 16) \1', text)
