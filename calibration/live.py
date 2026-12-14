"""Execute the confidence gate online: the second request is genuinely conditional."""
from datetime import datetime, timezone
import json
from pathlib import Path
from .backend import NIMJudge
from .common import ROOT, read_jsonl, stable_seed, write_json
from .experiment import make_request
from .methods import canonical_scores, decide, needs_reverse, parse_scores


def live_gate(judge, config, model, pair, threshold, order=0):
    reviews = {}

    def query(position):
        request = make_request(config, model, pair, 'ec', position, 0)
        result = judge.generate(**request)
        result['scores'] = canonical_scores(parse_scores(result['text'], 'evidence'), position)
        reviews['ec', position, 0] = result

    query(order)
    if needs_reverse(reviews['ec', order, 0]['scores'], threshold):
        query(1 - order)
    decision = decide(reviews, 'gated', order, threshold)
    return {'decision': decision,
            'reviews': [{'order': key[1], **value} for key, value in reviews.items()]}


def demonstrate_live(config, args):
    model = next(m for m in config['models'] if m['name'] == args.model)
    pairs = [p for dataset in config['datasets'] for p in read_jsonl(ROOT / f'data/{dataset}.jsonl')]
    pair = next(p for p in pairs if p['id'] == args.pair)
    threshold = args.threshold
    if threshold is None:
        selected = json.loads((ROOT / 'results/main/selected_thresholds.json').read_text())
        threshold = selected[args.model]['threshold']
    order = stable_seed(config['seed'], pair['id'], 'start-order') % 2
    result = live_gate(NIMJudge(config), config, model, pair, threshold, order)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = ROOT / 'results/live' / f'{timestamp}-{args.model}-{args.pair}.json'
    write_json(path, dict(result, model=model, pair_id=pair['id'], threshold=threshold,
                          start_order=order, human_label=pair['label']))
    print(f"Live requests made: {len(result['reviews'])}")
    print(json.dumps(result['decision'], indent=2))
    print('Saved:', path)
