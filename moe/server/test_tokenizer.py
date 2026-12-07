#!/usr/bin/env python3
"""Compare tokenizer.py with llama.cpp's llama-tokenize.   usage: test_tokenizer.py MODEL.gguf LLAMA_TOKENIZE [FILE...]
Every FILE is cut into chunks; built-in edge cases are always tested.  Exit code 1 on any difference."""
import os, random, re, subprocess, sys, tempfile, time
from tokenizer import Tokenizer

CASES = ["Hello, world!", "I'm sure you'll see they've done it; it's the '90s and DON'T stop", "  leading and   many   spaces   ",
         "tabs\there\t\tand\r\nwindows\r\n\r\nlines\n\n\n", "def f(x):\n    return x**2  # square\n", "1234567890 3.14159 1,000,000",
         "请用中文解释什么是混合专家模型（MoE），以及为什么它更快？", "日本語のテキストと한국어 텍스트", "Ünïcödé café naïve résumé",
         "é combining and नमस्ते दुनिया and مرحبا بالعالم", "emoji 😀👨‍👩‍👧 🇩🇪 ∑∫≤≥ → ← …", "a　b c d\x0be\x0cf", " ", "\n", "x",
         "<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think>\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>", "trailing   ", "!!!???...\n\n  \n x",
         "https://example.com/a?b=1&c=%20#frag  user@host:~$ ls -la /tmp | grep '^d'", "ǅ ǈ ʰ ˮ ① Ⅻ ½ ²"]

def reference(tool, model, text, special):
    with tempfile.NamedTemporaryFile('wb', suffix='.txt', delete=False) as f: f.write(text.encode()); name = f.name
    cmd = [tool, '-m', model, '-f', name, '--ids', '--no-bos', '--log-disable', '--no-escape'] + ([] if special else ['--no-parse-special'])
    r = subprocess.run(cmd, capture_output=True, text=True, check=True); os.unlink(name)
    return [int(x) for x in re.findall(r'\d+', r.stdout)]

def main():
    model, tool, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    t0 = time.time(); tok = Tokenizer(model); print('loaded vocabulary: %d tokens, %.1f s' % (len(tok.tokens), time.time() - t0))
    cases = [(c, s) for c in CASES for s in (True, False)]
    rng = random.Random(1)
    for path in files:
        text = open(path, encoding='utf-8', errors='ignore', newline='').read().replace('\x00', '')
        for _ in range(4):
            a = rng.randrange(max(1, len(text) - 6000)); cases.append((text[a:a + 6000], False))
    alphabet = ' \n\t\r\'"abcXYZ019.,!?_-()[]{}<>|/\\混合专家é́　😀…的了'
    cases += [(''.join(rng.choice(alphabet) for _ in range(rng.randrange(1, 200))), False) for _ in range(100)]
    bad = total = 0; spent = 0.0
    for text, special in cases:
        if not text: continue
        want = reference(tool, model, text, special); t = time.time(); got = tok.encode(text, special); spent += time.time() - t; total += len(want)
        if got != want:
            bad += 1
            if bad <= 5:
                k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                print('DIFF special=%s at id %d: ours %s %r  llama.cpp %s %r  in %r' % (special, k, got[k:k + 4], tok.decode(got[k:k + 4]), want[k:k + 4], tok.decode(want[k:k + 4]), text[:80]))
        elif tok.decode(got) != text and '�' not in tok.decode(got):
            bad += 1; print('ROUNDTRIP differs for %r' % text[:80])
    print('%d cases, %d tokens, %d differ; our encoding speed %.0f tokens/s' % (len(cases), total, bad, total / max(spent, 1e-9)))
    sys.exit(1 if bad else 0)

main()
