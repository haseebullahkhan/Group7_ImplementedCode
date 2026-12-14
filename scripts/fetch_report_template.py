#!/usr/bin/env python3
"""Download the official IEEEtran class from CTAN, preserving its license header."""
from pathlib import Path
import hashlib
import requests

root = Path(__file__).resolve().parents[1]
output = root / 'report'
output.mkdir(exist_ok=True)
url = 'https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/IEEEtran.cls'
response = requests.get(url, timeout=90)
response.raise_for_status()
if b'ProvidesClass{IEEEtran}' not in response.content:
    raise ValueError('Expected the IEEEtran class, not a webpage')
(output / 'IEEEtran.cls').write_bytes(response.content)
(output / 'TEMPLATE_SOURCE.txt').write_text(url + '\nSHA256: ' + hashlib.sha256(response.content).hexdigest() + '\n')
print('Downloaded official IEEEtran class.')
