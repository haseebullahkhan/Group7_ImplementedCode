"""An offline demonstration using the actual saved model outputs."""
import json
from pathlib import Path
from .common import ROOT, read_jsonl, stable_seed
from .experiment import load_reviews
from .methods import decide, needs_reverse


def demonstrate(config, args):
    models = {m['name']: m for m in config['models']}
    if args.model not in models:
        raise ValueError('Choose a configured model: ' + ', '.join(models))
    pairs = [p for dataset in config['datasets'] for p in read_jsonl(ROOT / f'data/{dataset}.jsonl')]
    threshold = args.threshold
    threshold_source = 'manual demonstration override' if threshold is not None else 'development-selected'
    if threshold is None:
        selected = Path(args.output) / 'selected_thresholds.json'
        threshold = json.loads(selected.read_text())[args.model]['threshold']
    candidates = [
        pair for pair in pairs
        if (pair['id'] == args.pair if args.pair else
            pair['dataset'] == 'faireval' and pair['split'] == 'test')
    ]
    if not candidates:
        raise ValueError(f'Unknown pair: {args.pair}')

    reviews, missing = load_reviews(config, models[args.model], candidates, args.output)
    incomplete = {item[0]['id'] for item in missing}
    available = [pair for pair in candidates if pair['id'] not in incomplete]
    if not available:
        raise RuntimeError('No complete reviews for this selection. Check --output.')

    # With no explicit pair, prefer an example that uses both orders.
    pair = available[0]
    for candidate in available:
        order = stable_seed(config['seed'], candidate['id'], 'start-order') % 2
        scores = reviews[candidate['id']]['ec', order, 0]['scores']
        if scores is not None and needs_reverse(scores, threshold):
            pair = candidate
            break
    order = stable_seed(config['seed'], pair['id'], 'start-order') % 2
    first = reviews[pair['id']]['ec', order, 0]
    decision = decide(reviews[pair['id']], 'gated', order, threshold)
    print('\nConfidence-gated calibration | cached example')
    print(f"Judge: {models[args.model]['id']} | Pair: {pair['id']}")
    print(f"Question: {pair['question']}")
    print(f"A = {pair['model_a']} | B = {pair['model_b']} | Human label = {pair['label']}")
    print('\n1. Judge the initial order:', 'A then B' if order == 0 else 'B then A')
    print('   Scores mapped back to [A, B]:', first['scores'])
    margin = None if first['scores'] is None else abs(first['scores'][0] - first['scores'][1])
    print(f'2. Confidence = absolute score margin = {margin}; {threshold_source} threshold = {threshold}')
    if margin is None:
        print('3. Missing score. Request the reverse review and mark the pair invalid.')
    elif decision['calls'] == 2:
        print('3. Margin at or below threshold. Average both orders.')
    else:
        print('3. Margin above threshold. Keep the first judgment.')
    if decision['calls'] == 2:
        print('   Reversed scores mapped back to [A, B]:', reviews[pair['id']]['ec', 1-order, 0]['scores'])
    print('4. Final scores:', decision['scores'], '| prediction:', decision['prediction'])
    print(f"   Calls: {decision['calls']} versus 2 for full BPC; correct: {decision['prediction'] == pair['label']}")
    print('\nBASELINE COMPARISON FOR THE SAME EXAMPLE')
    for method in ('vanilla', 'ec', 'mec', 'bpc', 'mec_bpc'):
        result = decide(reviews[pair['id']], method, order)
        print(f"  {method:8} prediction={result['prediction']:7} calls={result['calls']} scores={result['scores']}")
    if args.show_reviews:
        for key in decision['used_keys']:
            print('\nRAW JUDGMENT:', key)
            print(reviews[pair['id']][tuple(key)]['text'])
    print('\nReplayed from the saved judgments. No API calls made.')
