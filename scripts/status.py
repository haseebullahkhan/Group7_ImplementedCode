#!/usr/bin/env python3
"""Read-only progress summary; safe to run while inference is active."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import ROOT, load_config, read_jsonl
from calibration.methods import parse_scores

directory = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'results/main')
for model in load_config()['models']:
    path = directory / 'raw' / f"{model['name']}.jsonl"
    rows = read_jsonl(path) if path.exists() else []
    invalid = sum(parse_scores(row['text'], row['family']) is None for row in rows)
    tokens = sum(row['prompt_tokens'] + row['completion_tokens'] for row in rows)
    reasons = Counter(row['finish_reason'] for row in rows)
    print(f"{model['name']} saved={len(rows)} invalid={invalid} tokens={tokens} finish={dict(reasons)}")
