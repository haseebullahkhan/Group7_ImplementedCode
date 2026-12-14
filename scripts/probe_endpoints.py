#!/usr/bin/env python3
"""Small availability probe; prints status only, never credentials or request headers."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import load_credentials


def probe(model):
    start = time.monotonic()
    try:
        response = requests.post('https://integrate.api.nvidia.com/v1/chat/completions',
            headers={'Authorization': 'Bearer ' + load_credentials()},
            json={'model': model, 'messages': [{'role': 'user', 'content': 'Say READY.'}],
                  'max_tokens': 64, 'temperature': 0, 'stream': False,
                  'chat_template_kwargs': {'enable_thinking': False}}, timeout=(10, 40))
        status = str(response.status_code)
        if response.status_code == 200:
            status += ' ' + repr(response.json()['choices'][0]['message'].get('content'))[:100]
        elif response.status_code == 429:
            status += ' retry-after=' + str(response.headers.get('Retry-After'))
            status += ' ' + response.text.replace(load_credentials(), '[REDACTED]')[:800]
    except requests.RequestException as error:
        status = type(error).__name__
    print(model, status, f'{time.monotonic()-start:.1f}s', flush=True)


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(probe, sys.argv[1:] or ['google/gemma-4-31b-it',
        'nvidia/nemotron-3.5-lightning-30b-a3b', 'nvidia/nemotron-3.5-bolt-e4b']))
