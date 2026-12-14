"""Synthetic stub outputs are used only for testing the control flow."""
from calibration.live import live_gate


class StubJudge:
    def __init__(self):
        self.calls = 0

    def generate(self, **request):
        self.calls += 1
        return {'text': 'Score of the Assistant 1: 9\nScore of the Assistant 2: 7',
                'prompt_tokens': 10, 'completion_tokens': 10, 'seconds': 0, 'attempts': 1}


def test_live_gate_actually_skips_call():
    judge = StubJudge()
    config = {'seed': 1, 'mec_temperature': 1, 'max_tokens': 100}
    pair = {'id': 'test-only', 'question': 'Q', 'answer_a': 'A', 'answer_b': 'B'}
    model = {'id': 'unit-test-stub'}
    result = live_gate(judge, config, model, pair, threshold=1)
    assert judge.calls == result['decision']['calls'] == 1
    assert result['decision']['prediction'] == 'a'


def test_live_gate_actually_calls_reverse_and_maps_identity():
    judge = StubJudge()
    config = {'seed': 1, 'mec_temperature': 1, 'max_tokens': 100}
    pair = {'id': 'test-only', 'question': 'Q', 'answer_a': 'A', 'answer_b': 'B'}
    result = live_gate(judge, config, {'id': 'unit-test-stub'}, pair, threshold=2)
    assert judge.calls == result['decision']['calls'] == 2
    assert result['decision']['scores'] == [8, 8]
    assert result['decision']['prediction'] == 'tie'
