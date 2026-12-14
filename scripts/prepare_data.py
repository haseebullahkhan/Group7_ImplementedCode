#!/usr/bin/env python3
"""Fetch the human-only MT-Bench source and normalize both datasets.

Run from the repository root: .venv/bin/python scripts/prepare_data.py
Source revisions and expected checksums come from data/manifest.json.
"""
import collections
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import ROOT, read_jsonl, write_jsonl


def faireval(manifest):
    source = ROOT / 'vendor/FairEval'
    revision = manifest['faireval']['commit']
    if not source.exists():
        source.parent.mkdir(exist_ok=True)
        subprocess.run(['git', 'clone', 'https://github.com/i-Eval/FairEval.git', str(source)], check=True)
        subprocess.run(['git', '-C', str(source), 'checkout', '--detach', revision], check=True)
    if subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() != revision:
        raise ValueError('Expected FairEval revision ' + revision)
    questions = read_jsonl(source / 'question.jsonl')
    answers = [{r['question_id']: r['text'] for r in read_jsonl(source / f'answer/answer_{name}.jsonl')}
               for name in ('gpt35', 'vicuna-13b')]
    labels = (source / 'review/review_gpt35_vicuna-13b_human.txt').read_text().splitlines()
    assert len(questions) == len(labels) == 80
    # Fixed, label-independent split. No test labels used to tune the gate.
    ids = sorted(q['question_id'] for q in questions)
    random.Random(5316).shuffle(ids)
    development = set(ids[:24])
    label_map = {'CHATGPT': 'a', 'VICUNA13B': 'b', 'TIE': 'tie'}
    rows = []
    for question, label in zip(questions, labels):
        qid = question['question_id']
        rows.append(dict(id=f'faireval-{qid:03}', question_id=qid,
                         question=question['text'], category=question['category'],
                         answer_a=answers[0][qid], answer_b=answers[1][qid],
                         model_a='gpt35', model_b='vicuna-13b', label=label_map[label.strip()],
                         split='dev' if qid in development else 'test', dataset='faireval'))
    write_jsonl(ROOT / 'data/faireval.jsonl', rows)


def mtbench(manifest):
    import requests
    import pyarrow.parquet as parquet
    raw = ROOT / 'data/raw/mtbench'
    raw.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for entry in manifest['mtbench']['sources']:
        url = entry['url']
        destination = raw / Path(url).name
        if not destination.exists():
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            destination.write_bytes(response.content)
        if hashlib.sha256(destination.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('MT-Bench source checksum mismatch')
        all_rows.extend(parquet.read_table(destination).to_pylist())

    # Use first-turn judgments only. Canonicalize identities before majority voting.
    groups = collections.defaultdict(list)
    for row in all_rows:
        if row['turn'] != 1:
            continue
        a, b = row['model_a'], row['model_b']
        ca, cb = row['conversation_a'], row['conversation_b']
        if len(ca) < 2 or len(cb) < 2 or ca[0]['content'] != cb[0]['content']:
            raise ValueError('Inconsistent conversation question')
        winner = row['winner']
        label = {'model_a': 'a', 'model_b': 'b', 'tie': 'tie', 'tie (bothbad)': 'tie'}.get(winner)
        if label is None:
            raise ValueError(f'Unknown human label: {winner}')
        if a > b:
            a, b, ca, cb = b, a, cb, ca
            label = {'a': 'b', 'b': 'a', 'tie': 'tie'}[label]
        key = (row['question_id'], a, b)
        groups[key].append((label, ca[0]['content'], ca[1]['content'], cb[1]['content']))

    candidates = collections.defaultdict(list)
    for (qid, a, b), votes in groups.items():
        counts = collections.Counter(v[0] for v in votes)
        label, count = counts.most_common(1)[0]
        # No arbitrary tie-breaking for the human gold label.
        if count <= len(votes) / 2:
            continue
        assert len({v[1:] for v in votes}) == 1, 'Different responses grouped together'
        candidates[qid].append(dict(question_id=qid, question=votes[0][1],
                                   answer_a=votes[0][2], answer_b=votes[0][3],
                                   model_a=a, model_b=b, label=label,
                                   human_votes=dict(counts), annotators=len(votes)))
    # One pair per question prevents correlated question repeats in the test set.
    # Select before viewing model outputs; 40 unique questions are a transfer check.
    rng = random.Random(5316)
    qids = sorted(candidates)
    rng.shuffle(qids)
    selected = []
    for qid in qids[:40]:
        options = sorted(candidates[qid], key=lambda r: (r['model_a'], r['model_b']))
        row = dict(rng.choice(options), id=f'mtbench-{qid}', category='mtbench-first-turn',
                   split='test', dataset='mtbench')
        selected.append(row)
    if len(selected) != 40:
        raise ValueError(f'Expected 40 independent questions, found {len(selected)}')
    write_jsonl(ROOT / 'data/mtbench.jsonl', selected)


if __name__ == '__main__':
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    for name, prepare in [('faireval', faireval), ('mtbench', mtbench)]:
        prepare(manifest)
        path = ROOT / f'data/{name}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]['processed_sha256']:
            raise ValueError(f'{name} does not match the archived inputs')
        print(f"{name}: {manifest[name]['n']} pairs verified")
