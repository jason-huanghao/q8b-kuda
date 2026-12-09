#!/usr/bin/env python3 -I
"""Prompts for the prompt-lookup draft test (logs/moe/lookup/prompts.ids): two edits that re-emit most of the input (code, JSON config), one
edit of a German/English text table, and one prose prompt without repetition as a control.  Chat template with reasoning off.
usage: lookup_prompts.py MODEL.gguf OUT.ids"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'server'))
from tokenizer import Tokenizer
from chat import render, to_ids
CODE = '''import csv
from collections import defaultdict
from datetime import datetime


def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def parse_amount(text):
    text = text.strip().replace(",", "")
    if text.startswith("(") and text.endswith(")"):
        return -float(text[1:-1])
    return float(text)


def monthly_totals(rows):
    totals = defaultdict(float)
    for row in rows:
        day = datetime.strptime(row["date"], "%Y-%m-%d")
        key = (day.year, day.month, row["category"])
        totals[key] += parse_amount(row["amount"])
    return dict(totals)


def report(totals):
    lines = []
    for (year, month, category), value in sorted(totals.items()):
        lines.append(f"{year}-{month:02d} {category:<16} {value:>10.2f}")
    return "\\n".join(lines)


def main(path):
    rows = load_rows(path)
    totals = monthly_totals(rows)
    print(report(totals))
'''
CONFIG = '''{
  "server": {"host": "0.0.0.0", "port": 8080, "workers": 4, "timeout_s": 30},
  "model": {"path": "/models/qwen.gguf", "ctx": 8192, "mtp": true, "temperature": 0.7, "top_k": 20, "top_p": 0.95},
  "logging": {"level": "info", "file": "/var/log/llm/server.log", "rotate_mb": 64, "keep": 5},
  "limits": {"max_new_tokens": 2048, "max_prompt_tokens": 6144, "requests_per_minute": 30},
  "cache": {"prompt_snapshots": 2, "system_prefix": true},
  "users": [
    {"name": "alice", "role": "admin", "quota": 100000},
    {"name": "bob", "role": "user", "quota": 20000},
    {"name": "carol", "role": "user", "quota": 20000},
    {"name": "dave", "role": "viewer", "quota": 5000}
  ]
}'''
TABLE = '''| English | German |
|---|---|
| memory bandwidth | Speicherbandbreite |
| prefill | Vorbefüllung |
| decode step | Dekodierschritt |
| weight quantization | Gewichtsquantisierung |
| expert routing | Expertenzuweisung |
| attention cache | Aufmerksamkeitscache |
| speculative decoding | spekulatives Dekodieren |
| draft model | Entwurfsmodell |
| acceptance rate | Annahmequote |
| throughput | Durchsatz |'''
P = [
    'Rename the function `monthly_totals` to `totals_by_month` everywhere in this file and add type hints to every function. Output the complete file only, no explanation.\n\n```python\n' + CODE + '```',
    'In this config, change the port to 9090, set "level" to "debug", and give bob the role "admin". Output the complete JSON only.\n\n```json\n' + CONFIG + '\n```',
    'Add a third column "Chinese" to this table with the Chinese term for each row. Output the complete table only.\n\n' + TABLE,
    'Explain in plain language why decoding speed on a small board is limited by memory bandwidth, and how mixture-of-experts models change that.',
]
tok = Tokenizer(sys.argv[1])
with open(sys.argv[2], 'w') as f:
    for p in P:
        items, _ = render([{'role': 'user', 'content': p}], effort='off')
        items = items[:-2] + [('T', '<think>'), ('S', '\n\n'), ('T', '</think>'), ('S', '\n\n')]   # same no-think tail as logs/moe/attn/prompts-s32.ids
        ids = to_ids(items, tok)
        f.write(','.join(map(str, ids)) + '\n'); print(len(ids), 'tokens')
