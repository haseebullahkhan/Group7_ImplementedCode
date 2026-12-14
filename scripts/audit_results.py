#!/usr/bin/env python3
"""Validate dataset hashes, request provenance, completeness, and score parsing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import ROOT, load_config, read_jsonl, write_json
from calibration.experiment import load_reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial', action='store_true', help='Inspect progress without claiming completion')
    args = parser.parse_args()
    config = load_config()
    directory = ROOT / 'results/main'
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    pairs = []
    for name in config['datasets']:
        path = ROOT / f'data/{name}.jsonl'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]['processed_sha256'], 'Dataset changed'
        pairs.extend(read_jsonl(path))
    assert len({p['id'] for p in pairs}) == len(pairs)
    assert all(p['label'] in ('a', 'b', 'tie') for p in pairs)
    audit = {'expected_pairs': len(pairs), 'models': {}, 'complete': True}
    for model in config['models']:
        path = directory / 'raw' / f"{model['name']}.jsonl"
        records = read_jsonl(path) if path.exists() else []
        assert len({r['cache_key'] for r in records}) == len(records), 'Duplicate cached request'
        assert all(r['model'] == model['id'] for r in records), 'Wrong model in result file'
        grouped, missing = load_reviews(config, model, pairs, directory)
        current = [r for group in grouped.values() for r in group.values()]
        assert len(current) == len(records), 'Unexpected/stale requests in main results'
        invalid = [r for r in current if r['scores'] is None]
        audit['models'][model['name']] = {
            'expected': len(pairs)*10, 'saved': len(records), 'missing': len(missing),
            'invalid_with_current_parser': len(invalid),
            'invalid_by_finish_reason': dict(Counter(r['finish_reason'] for r in invalid)),
            'prompt_tokens': sum(r['prompt_tokens'] for r in records),
            'completion_tokens': sum(r['completion_tokens'] for r in records),
            'attempts_for_successful_requests': sum(r['attempts'] for r in records),
            'first_response_utc': min((r['created_utc'] for r in records), default=None),
            'last_response_utc': max((r['created_utc'] for r in records), default=None),
            'raw_sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
        }
        audit['complete'] &= not missing
    print(json.dumps(audit, indent=2))
    if audit['complete']:
        write_json(directory / 'audit.json', audit)
    elif not args.allow_partial:
        raise SystemExit('Incomplete run: audit has not been saved as final.')


if __name__ == '__main__':
    main()
