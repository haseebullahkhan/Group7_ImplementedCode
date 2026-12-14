"""Full offline analysis on explicitly synthetic temporary fixtures only."""
import json
from pathlib import Path
from calibration import analyze as module
from calibration.common import digest, write_jsonl
from calibration.experiment import generation_specs, make_request


def test_full_analysis_exports_and_keeps_threshold_off_test_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    config = {'seed': 5316, 'datasets': ['faireval', 'mtbench'],
              'models': [{'name': 'test-stub', 'id': 'unit-test-only', 'parameters_b': 0}],
              'thresholds': [-1, 0, 1, 9], 'accuracy_tolerance': .025,
              'mec_temperature': 1, 'max_tokens': 100, 'bootstrap_samples': 20}
    pairs = []
    for dataset in config['datasets']:
        rows = []
        for i in range(6):
            rows.append(dict(id=f'{dataset}-{i}', question=f'{dataset} Q{i}',
                             answer_a='A', answer_b='B', label='a' if i % 2 == 0 else 'b',
                             category='test-fixture', dataset=dataset,
                             split='dev' if dataset == 'faireval' and i < 3 else 'test'))
        write_jsonl(tmp_path / f'data/{dataset}.jsonl', rows)
        pairs.extend(rows)
    records = []
    model = config['models'][0]
    for pair in pairs:
        for family, order, sample in generation_specs():
            request = make_request(config, model, pair, family, order, sample)
            records.append(dict(cache_key=digest(request), scores=[8, 7] if order == 0 else [6, 9],
                                text='Score of the Assistant 1: 8\nScore of the Assistant 2: 7' if order == 0 else 'Score of the Assistant 1: 9\nScore of the Assistant 2: 6',
                                prompt_tokens=10, completion_tokens=10, attempts=1, seconds=1))
    output = tmp_path / 'synthetic-results'
    write_jsonl(output / 'raw/test-stub.jsonl', records)
    module.analyze(config, output)
    original = json.loads((output / 'selected_thresholds.json').read_text())
    for dataset in config['datasets']:
        rows = [dict(p, label='tie' if p['split'] == 'test' else p['label']) for p in pairs if p['dataset'] == dataset]
        write_jsonl(tmp_path / f'data/{dataset}.jsonl', rows)
    module.analyze(config, output)
    assert json.loads((output / 'selected_thresholds.json').read_text()) == original
    assert (output / 'analysis_manifest.json').exists()
    summaries = json.loads((output / 'summary.json').read_text())
    for dataset in config['datasets']:
        gate = next(r for r in summaries if r['dataset'] == dataset and r['split'] == 'test' and r['method'] == 'gated')
        control = next(r for r in summaries if r['dataset'] == dataset and r['split'] == 'test' and r['method'] == 'random_gate')
        assert gate['calls_per_pair'] == control['calls_per_pair']
