import pytest
from calibration.methods import parse_scores, canonical_scores, verdict, decide, needs_reverse
from calibration.analyze import choose_threshold
from calibration.metrics import kappa, wilson, paired_bootstrap
from calibration.prompts import messages


def record(scores):
    return {'scores': scores, 'prompt_tokens': 100, 'completion_tokens': 20, 'seconds': 1, 'attempts': 1}


def reviews():
    result = {}
    for order in (0, 1):
        result['vanilla', order, 0] = record([9, 7] if order == 0 else [6, 8])
        result['ec', order, 0] = record([8, 7] if order == 0 else [6, 9])
        for sample in range(3):
            result['mec', order, sample] = record([8, 7] if order == 0 else [6, 9])
    return result


@pytest.mark.parametrize('text,style,expected', [
    ('8 7\nExplanation with 99 numbers', 'vanilla', [8, 7]),
    ('9, 10\nFine', 'vanilla', [9, 10]),
    ('Assistant 1: 4 Assistant 2: 7\nExplanation', 'vanilla', [4, 7]),
    ('Evaluation evidence: both are good.\nScore of the Assistant 1: 8\nScore of the Assistant 2: 7', 'evidence', [8, 7]),
    ('The score of Assistant 1: 8.5\nThe score of Assistant 2: 8', 'evidence', [8.5, 8]),
    ('## Score of the Assistant 1: 9\n\n## Score of the Assistant 2: 8', 'evidence', [9, 8]),
    ('**Score of the Assistant 1:** 9\n**Score of the Assistant 2:** 8', 'evidence', [9, 8]),
    ('**Assistant 1: 9**\n**Assistant 2: 8**', 'evidence', [9, 8]),
    ('Both are helpful. Score of the Assistant 1: 7 Score of the Assistant 2: 8', 'evidence', [7, 8]),
    ('Score of the Assistant 1: 9\nScore of the Assistant 2: 8\nScore of the Assistant 1: 9\nScore of the Assistant 2: 8', 'evidence', [9, 8]),
    ('Assistant 1 mentions 8 things and Assistant 2 mentions 7.', 'evidence', None),
    ('Score of the Assistant 1: 11\nScore of the Assistant 2: 7', 'evidence', None),
    ('Score of the Assistant 1: 8\nScore of the Assistant 2: NaN', 'evidence', None),
    ('Score of the Assistant 1: 8\nScore of the Assistant 1: 9\nScore of the Assistant 2: 7', 'evidence', None),
    ('8 70', 'vanilla', None),
    ('Score of the Assistant 1: 9/100\nScore of the Assistant 2: 8', 'evidence', None),
    ('Score of the Assistant 1: 9.2.3\nScore of the Assistant 2: 8', 'evidence', None),
])
def test_parser(text, style, expected):
    assert parse_scores(text, style) == expected


def test_scores_follow_identity_not_position():
    assert canonical_scores([9, 4], 1) == [4, 9]
    assert verdict(canonical_scores([9, 4], 1)) == 'b'


def test_bpc_averages_identity_scores_and_is_symmetric():
    forward = decide(reviews(), 'bpc', 0)
    backward = decide(reviews(), 'bpc', 1)
    assert forward['scores'] == backward['scores'] == [7, 8]
    assert forward['prediction'] == 'b'
    assert forward['calls'] == 2


def test_gate_boundary_and_endpoints():
    data = reviews()
    assert not needs_reverse([8, 7], 0.5)
    assert needs_reverse([8, 7], 1)
    for order in (0, 1):
        assert decide(data, 'gated', order, -1)['scores'] == decide(data, 'ec', order)['scores']
        assert decide(data, 'gated', order, 9)['scores'] == decide(data, 'bpc', order)['scores']
    assert decide(data, 'gated', 0, 1)['calls'] == 2
    assert decide(data, 'gated', 0, 0.5)['calls'] == 1


def test_generation_costs_and_mec_aggregation():
    result = decide(reviews(), 'mec_bpc')
    assert result['scores'] == [7, 8]
    assert result['calls'] == result['attempts'] == 6
    assert result['prompt_tokens'] == 600
    assert decide(reviews(), 'mec')['calls'] == 3


def test_invalid_never_becomes_tie_or_silently_dropped():
    data = reviews()
    data['ec', 0, 0] = record(None)
    assert decide(data, 'gated', 0, -1)['calls'] == 2
    assert decide(data, 'bpc')['prediction'] == 'invalid'
    assert verdict(None) == 'invalid'


def test_explicit_upstream_sensitivity_matches_valid_score_average():
    data = reviews()
    data['ec', 0, 0] = record(None)
    assert decide(data, 'bpc', require_all=False)['scores'] == [6, 9]
    data['ec', 1, 0] = record(None)
    assert decide(data, 'bpc', require_all=False)['prediction'] == 'invalid'


def test_threshold_uses_cost_then_accuracy():
    curves = [{'threshold': 0, 'accuracy': .6, 'calls_per_pair': 1.2},
              {'threshold': 1, 'accuracy': .75, 'calls_per_pair': 1.4},
              {'threshold': 9, 'accuracy': .75, 'calls_per_pair': 2}]
    assert choose_threshold(curves, .75, .025) == 1


def test_metrics_known_values():
    assert kappa(['a', 'b', 'tie'], ['a', 'b', 'tie']) == 1
    assert kappa(['a', 'b'], ['b', 'a']) == -1
    assert kappa(['a', 'b'], ['invalid', 'invalid']) == 0
    lo, hi = wilson(5, 10)
    assert lo < .5 < hi
    rows = [{'id': '1', 'label': 'a', 'prediction': 'a'}, {'id': '2', 'label': 'b', 'prediction': 'b'}]
    assert paired_bootstrap(rows, rows)['ci95'] == [0, 0]


def test_prompt_swap_preserves_question():
    pair = {'question': 'Q', 'answer_a': 'ANSWER_A', 'answer_b': 'ANSWER_B'}
    text = messages(pair, 1, 'evidence')[1]['content']
    assert text.index('ANSWER_B') < text.index('ANSWER_A')
    assert '[Question]\nQ' in text
