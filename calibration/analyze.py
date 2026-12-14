"""Evaluate baselines, select gates on dev only, and export held-out results."""
import csv
import statistics
from collections import Counter
from pathlib import Path
from .common import ROOT, digest, read_jsonl, stable_seed, write_json, write_jsonl
from .experiment import load_reviews
from .methods import PARSER_VERSION, decide, verdict
from .metrics import paired_bootstrap, summarize

BASELINES = ['vanilla', 'ec', 'mec', 'bpc', 'mec_bpc']


def evaluate(pairs, reviews, method, seed, threshold=None, start_orders=None, require_all=True):
    rows = []
    for pair in pairs:
        # Randomized, reproducible start order; identical for every model/method.
        order = stable_seed(seed, pair['id'], 'start-order') % 2 if start_orders is None else start_orders[pair['id']]
        kwargs = {'threshold': threshold} if threshold is not None else {}
        decision = decide(reviews[pair['id']], method, order, require_all=require_all, **kwargs)
        opposite = decide(reviews[pair['id']], method, 1-order, require_all=require_all, **kwargs)
        rows.append(dict(decision, id=pair['id'], dataset=pair['dataset'], split=pair['split'],
                         category=pair['category'], label=pair['label'], method=method,
                         threshold=threshold, start_order=order, opposite_prediction=opposite['prediction']))
    return rows


def paper_style_order_averages(pairs, reviews, seed, threshold, repeats=100):
    """Replicate the paper's random-order averaging using already collected scores.

    Standard deviations describe initial-order sensitivity, not uncertainty about
    population accuracy. No extra inference or test-set threshold fitting occurs.
    """
    results = []
    for method in BASELINES + ['gated']:
        measurements = []
        for repeat in range(repeats):
            orders = {p['id']: stable_seed(seed, p['id'], 'paper-order', repeat) % 2 for p in pairs}
            rows = evaluate(pairs, reviews, method, seed, threshold if method == 'gated' else None, orders, require_all=False)
            measurements.append(summarize(rows))
        result = dict(method=method, repeats=repeats, n=len(pairs), aggregation='available_scores_upstream')
        for metric in ['accuracy', 'kappa', 'calls_per_pair', 'coverage']:
            values = [m[metric] for m in measurements if m[metric] is not None]
            result[metric + '_mean'] = statistics.mean(values) if values else None
            result[metric + '_order_sd'] = statistics.pstdev(values) if values else None
        results.append(result)
    return results


def choose_threshold(dev_curves, bpc_accuracy, tolerance):
    """Cheapest dev gate within the predeclared accuracy tolerance of dev BPC."""
    eligible = [row for row in dev_curves if row['accuracy'] >= bpc_accuracy - tolerance]
    if not eligible:
        raise ValueError('Full-BPC endpoint must be eligible; inspect threshold grid.')
    return min(eligible, key=lambda r: (r['calls_per_pair'], -r['accuracy'], r['threshold']))['threshold']


def random_budget_control(pairs, reviews, gate_rows, seed):
    """Random reversal at the gate's exact realized budget, without using gold labels.

    Missing initial scores must reverse in either policy. Among the rest, choose
    a hash-random subset. This separates confidence targeting from merely saving calls.
    """
    mandatory, optional = [], []
    for pair in pairs:
        order = stable_seed(seed, pair['id'], 'start-order') % 2
        (mandatory if reviews[pair['id']]['ec', order, 0]['scores'] is None else optional).append(pair['id'])
    reversals = sum(row['calls'] == 2 for row in gate_rows)
    optional.sort(key=lambda pair_id: stable_seed(seed, pair_id, 'random-budget'))
    chosen = set(mandatory + optional[:reversals-len(mandatory)])
    rows = []
    for pair in pairs:
        row = evaluate([pair], reviews, 'gated', seed, 9 if pair['id'] in chosen else -1)[0]
        row['method'] = 'random_gate'
        row['threshold'] = None
        rows.append(row)
    assert sum(r['calls'] for r in rows) == sum(r['calls'] for r in gate_rows)
    return rows


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(config, directory):
    directory = Path(directory)
    pairs = [r for name in config['datasets'] for r in read_jsonl(ROOT / f'data/{name}.jsonl')]
    counts = Counter(p['label'] for p in pairs if p['dataset']=='faireval' and p['split']=='dev')
    majority_label = min(counts, key=lambda label: (-counts[label], label))
    majority = []
    for dataset in config['datasets']:
        subset = [p for p in pairs if p['dataset']==dataset and p['split']=='test']
        rows = [dict(p, method='majority', prediction=majority_label, opposite_prediction=majority_label,
                     calls=0, prompt_tokens=0, completion_tokens=0, seconds=0, attempts=0) for p in subset]
        majority.append(dict(dataset=dataset, split='test', selected_on='faireval-dev',
                             label=majority_label, **summarize(rows)))
    summaries, curves, predictions, selected, comparisons, diagnostics = [], [], [], {}, [], []
    paper_averages = []
    parsed_judgments = []
    for model in config['models']:
        reviews, missing = load_reviews(config, model, pairs, directory)
        if missing:
            raise RuntimeError(f"{model['name']}: {len(missing)} missing generations. Complete the run before reporting results.")
        for group in reviews.values():
            for record in group.values():
                fields = ['cache_key', 'pair_id', 'model', 'family', 'order', 'sample',
                          'scores', 'parser_version', 'finish_reason', 'prompt_tokens', 'completion_tokens']
                parsed_judgments.append({key: record.get(key) for key in fields})
        dev = [p for p in pairs if p['dataset'] == 'faireval' and p['split'] == 'dev']
        bpc_dev = summarize(evaluate(dev, reviews, 'bpc', config['seed']))
        dev_curves = []
        for threshold in config['thresholds']:
            summary = summarize(evaluate(dev, reviews, 'gated', config['seed'], threshold))
            dev_curves.append(dict(summary, threshold=threshold))
        threshold = choose_threshold(dev_curves, bpc_dev['accuracy'], config['accuracy_tolerance'])
        selected[model['name']] = dict(threshold=threshold, development_n=len(dev),
                                       bpc_dev_accuracy=bpc_dev['accuracy'], candidates=dev_curves)
        fair_questions = {p['question'].strip().lower() for p in pairs if p['dataset'] == 'faireval'}
        groups = [('faireval', 'dev'), ('faireval', 'test'), ('faireval', 'all'), ('mtbench', 'test'), ('mtbench', 'test_no_overlap')]
        for dataset, split in groups:
            subset = [p for p in pairs if p['dataset'] == dataset and
                      (split == 'all' or p['split'] == split or
                       (split == 'test_no_overlap' and p['split'] == 'test' and p['question'].strip().lower() not in fair_questions))]
            if not subset:
                continue
            metadata = dict(model=model['name'], parameters_b=model['parameters_b'], dataset=dataset, split=split)
            if split in ('all', 'test'):
                paper_averages.extend(dict(metadata, **r) for r in
                    paper_style_order_averages(subset, reviews, config['seed'], threshold))
            evaluated = {}
            for method in BASELINES + ['gated']:
                rows = evaluate(subset, reviews, method, config['seed'], threshold if method == 'gated' else None)
                evaluated[method] = rows
                summaries.append(dict(metadata, method=method, threshold=threshold if method == 'gated' else None, **summarize(rows)))
                predictions.extend(dict(row, model=model['name'], evaluation_split=split) for row in rows)
            control = random_budget_control(subset, reviews, evaluated['gated'], config['seed'])
            summaries.append(dict(metadata, method='random_gate', threshold=None, **summarize(control)))
            predictions.extend(dict(row, model=model['name'], evaluation_split=split) for row in control)
            for gate in config['thresholds']:
                rows = evaluate(subset, reviews, 'gated', config['seed'], gate)
                curves.append(dict(metadata, method='gated', threshold=gate, **summarize(rows)))
            if split == 'test':
                comparisons.append(dict(metadata, comparison='gated-minus-bpc',
                    **paired_bootstrap(evaluated['gated'], evaluated['bpc'], config['bootstrap_samples'], config['seed'])))
                comparisons.append(dict(metadata, comparison='gated-minus-random',
                    **paired_bootstrap(evaluated['gated'], control, config['bootstrap_samples'], config['seed'])))
            # Directly test the hypothesis that low first-order margin predicts flips.
            for pair in subset:
                order = stable_seed(config['seed'], pair['id'], 'start-order') % 2
                first = reviews[pair['id']]['ec', order, 0]['scores']
                second = reviews[pair['id']]['ec', 1-order, 0]['scores']
                diagnostics.append(dict(metadata, id=pair['id'],
                    margin=None if first is None else abs(first[0]-first[1]),
                    conflict=None if first is None or second is None else verdict(first) != verdict(second)))
    write_json(directory / 'selected_thresholds.json', selected)
    write_json(directory / 'majority_baseline.json', majority)
    write_json(directory / 'summary.json', summaries)
    write_json(directory / 'curves.json', curves)
    write_json(directory / 'paired_comparisons.json', comparisons)
    write_json(directory / 'paper_style_100_orders.json', paper_averages)
    save_csv(directory / 'paper_style_100_orders.csv', paper_averages)
    write_jsonl(directory / 'predictions.jsonl', predictions)
    write_jsonl(directory / 'parsed_judgments.jsonl', parsed_judgments)
    write_jsonl(directory / 'margin_diagnostics.jsonl', diagnostics)
    save_csv(directory / 'summary.csv', summaries)
    save_csv(directory / 'curves.csv', curves)
    write_json(directory / 'analysis_manifest.json', {
        'config_sha256': digest(config), 'dataset_sha256': digest(pairs),
        'summary_sha256': digest(summaries), 'curves_sha256': digest(curves),
        'complete_expected_generations': len(pairs) * 10 * len(config['models']),
        'parser_version': PARSER_VERSION,
    })
    for row in summaries:
        if row['split'] == 'test':
            kap = 'N/A' if row['kappa'] is None else f"{row['kappa']:.3f}"
            print(f"{row['model']:9} {row['dataset']:8} {row['method']:8} "
                  f"accuracy={row['accuracy']:.3f} kappa={kap} calls={row['calls_per_pair']:.2f} coverage={row['coverage']:.3f}")
    return summaries
