"""Collect reusable, auditable judgments. Analysis never calls the model again."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import threading

from .backend import NIMJudge
from .common import ROOT, digest, read_jsonl, stable_seed, write_json
from .methods import PARSER_VERSION, canonical_scores, parse_scores
from .prompts import messages


def generation_specs():
    """Ten completions support all baselines and every gate threshold per pair."""
    for order in (0, 1):
        yield 'vanilla', order, 0
        yield 'ec', order, 0
        for sample in range(3):
            yield 'mec', order, sample


def make_request(config, model, pair, family, order, sample):
    style = 'vanilla' if family == 'vanilla' else 'evidence'
    return dict(model=model['id'], messages=messages(pair, order, style),
                temperature=config['mec_temperature'] if family == 'mec' else 0,
                max_tokens=config['max_tokens'], enable_thinking=config.get('enable_thinking', False),
                seed=stable_seed(config['seed'], model['id'], pair['id'], family, order, sample))


def load_reviews(config, model, pairs, directory):
    """Validate cache provenance against current inputs before accepting a result."""
    path = Path(directory) / 'raw' / f"{model['name']}.jsonl"
    records = read_jsonl(path) if path.exists() else []
    by_key = {r['cache_key']: r for r in records}
    grouped, missing = {}, []
    for pair in pairs:
        grouped[pair['id']] = {}
        for family, order, sample in generation_specs():
            request = make_request(config, model, pair, family, order, sample)
            key = digest(request)
            if key in by_key:
                record = by_key[key]
                style = 'vanilla' if family == 'vanilla' else 'evidence'
                # Raw text is immutable evidence. Reparse consistently during analysis,
                # including older caches collected before a formatting-only parser fix.
                scores = canonical_scores(parse_scores(record['text'], style), order)
                grouped[pair['id']][family, order, sample] = dict(record, scores=scores, parser_version=PARSER_VERSION)
            else:
                missing.append((pair, family, order, sample, request, key))
    return grouped, missing


def run(config, directory, model_names=None, limit=None):
    if config['mec_samples'] != 3:
        raise ValueError('This study fixes k=3; update methods and tests before changing k.')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pairs = [row for dataset in config['datasets'] for row in read_jsonl(ROOT / f'data/{dataset}.jsonl')]
    if limit:
        pairs = pairs[:limit]
    write_json(directory / 'config.json', config)
    write_json(directory / 'run_manifest.json', {
        'config_sha256': digest(config), 'dataset_sha256': digest(pairs),
        'pair_ids': [p['id'] for p in pairs],
        'started_or_resumed_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'pilot' if limit else 'full',
    })
    judge = None  # A fully cached run needs neither credentials nor network access.
    raw = directory / 'raw'
    raw.mkdir(exist_ok=True)
    for model in config['models']:
        if model_names and model['name'] not in model_names:
            continue
        _, missing = load_reviews(config, model, pairs, directory)
        total = len(pairs) * 10
        done = total - len(missing)
        print(f"{model['name']}: {done}/{total} cached; {len(missing)} remaining", flush=True)
        if not missing:
            continue
        if judge is None:
            judge = NIMJudge(config)
        lock = threading.Lock()

        def collect(task):
            pair, family, order, sample, request, key = task
            result = judge.generate(**request)
            style = 'vanilla' if family == 'vanilla' else 'evidence'
            scores = canonical_scores(parse_scores(result['text'], style), order)
            record = dict(result, cache_key=key, pair_id=pair['id'], dataset=pair['dataset'],
                          model=model['id'], family=family, order=order, sample=sample,
                          scores=scores, temperature=request['temperature'], seed=request['seed'],
                          parser_version=PARSER_VERSION,
                          max_tokens=request['max_tokens'],
                          created_utc=datetime.now(timezone.utc).isoformat())
            with lock:
                with (raw / f"{model['name']}.jsonl").open('a') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    stream.flush()
            return record

        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            pending = [pool.submit(collect, task) for task in missing]
            try:
                for future in as_completed(pending):
                    record = future.result()
                    done += 1
                    if done % 10 == 0 or record['scores'] is None:
                        print(f"{model['name']} {done}/{total} | {record['pair_id']} {record['family']} "
                              f"order={record['order']} scores={record['scores']} "
                              f"tokens={record['completion_tokens']}", flush=True)
            except BaseException:
                judge.stop_event.set()
                for future in pending:
                    future.cancel()
                raise
    print('Judgment collection complete. Run the analyze command next.', flush=True)
