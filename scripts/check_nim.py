#!/usr/bin/env python3
"""Verify credentials and model access without displaying any key."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.backend import NIMJudge
from calibration.common import ROOT, load_config, write_json
import requests

config = load_config()
judge = NIMJudge(config)
available = judge.models()
write_json(ROOT / 'results/nim_catalog.json', available)
for model in config['models']:
    print(model['id'], 'listed=' + str(model['id'] in available), flush=True)
    try:
        result = judge.generate(model['id'], [{'role': 'user', 'content': 'Reply with just the word READY.'}], 0, 32, 5316)
        print('  access verified:', result['text'].strip(), flush=True)
    except RuntimeError as error:
        print(str(error), flush=True)
        response = requests.post(judge.url + '/chat/completions', headers=judge.headers,
            json={'model': model['id'], 'messages': [{'role': 'user', 'content': 'Say READY.'}],
                  'max_tokens': 32, 'stream': False}, timeout=60)
        key = judge.headers['Authorization'].removeprefix('Bearer ')
        print('  minimal probe:', response.status_code, response.text.replace(key, '[REDACTED]')[:1000], flush=True)
