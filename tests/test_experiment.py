from calibration.common import load_config
from calibration.experiment import generation_specs, make_request, load_reviews
from calibration.common import digest, write_jsonl
from calibration.analyze import evaluate, random_budget_control
from test_methods import reviews


def test_full_request_cache_invalidates_when_prompt_changes(tmp_path):
    config = load_config()
    model = config['models'][0]
    pair = {'id': 'test-only', 'question': 'Q', 'answer_a': 'A', 'answer_b': 'B'}
    cached = []
    for family, order, sample in generation_specs():
        request = make_request(config, model, pair, family, order, sample)
        cached.append({'cache_key': digest(request), 'scores': [8, 7],
                       'text': 'Score of the Assistant 1: 8\nScore of the Assistant 2: 7'})
    write_jsonl(tmp_path / 'raw' / f"{model['name']}.jsonl", cached)
    grouped, missing = load_reviews(config, model, [pair], tmp_path)
    assert len(grouped[pair['id']]) == 10
    assert not missing
    changed = dict(pair, answer_a='DIFFERENT ANSWER')
    assert len(load_reviews(config, model, [changed], tmp_path)[1]) == 10
    assert len(load_reviews(dict(config, max_tokens=2048), model, [pair], tmp_path)[1]) == 10


def test_no_human_label_in_request_and_label_does_not_change_cache():
    config = load_config()
    pair = {'id': 'test-only', 'question': 'Q', 'answer_a': 'A', 'answer_b': 'B', 'label': 'a'}
    a = make_request(config, config['models'][0], pair, 'ec', 0, 0)
    b = make_request(config, config['models'][0], dict(pair, label='b'), 'ec', 0, 0)
    assert a == b
    assert 'label' not in a


def test_random_control_matches_budget_without_using_labels():
    pairs = [dict(id=str(i), dataset='test', split='test', category='test', label='a') for i in range(10)]
    data = {p['id']: reviews() for p in pairs}
    gates = evaluate(pairs, data, 'gated', 5316, 1)
    control = random_budget_control(pairs, data, gates, 5316)
    assert sum(r['calls'] for r in control) == sum(r['calls'] for r in gates)
    changed = [dict(p, label='b') for p in pairs]
    other = random_budget_control(changed, data, gates, 5316)
    assert [r['used_keys'] for r in control] == [r['used_keys'] for r in other]
