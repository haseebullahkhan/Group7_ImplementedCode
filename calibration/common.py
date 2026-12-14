"""Small file, hashing, and credential helpers shared by the commands."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stable_seed(*parts):
    return int(digest(parts)[:8], 16) % (2**31 - 1)


def load_config(path=None):
    return json.loads(Path(path or ROOT / 'configs/experiment.json').read_text())


def load_credentials():
    """Read only known keys, without evaluating shell code or printing secrets."""
    path = ROOT / '.env'
    if path.exists():
        for line in path.read_text().splitlines():
            key, separator, value = line.strip().partition('=')
            if separator and key in {'NVIDIA_API_KEY', 'NIM_API_KEY'}:
                os.environ.setdefault(key, value.strip().strip('\"\''))
    return os.environ.get('NVIDIA_API_KEY') or os.environ.get('NIM_API_KEY')
