"""Metrics with explicit invalid-output handling and paired uncertainty."""
from collections import Counter
import math
import numpy as np


def accuracy(gold, predictions):
    return sum(a == b for a, b in zip(gold, predictions)) / len(gold)


def kappa(gold, predictions):
    observed = accuracy(gold, predictions)
    g, p = Counter(gold), Counter(predictions)
    expected = sum(g[label] * p[label] for label in set(g) | set(p)) / len(gold)**2
    return None if abs(1 - expected) < 1e-12 else (observed - expected) / (1 - expected)


def wilson(correct, total):
    if total == 0:
        return [None, None]
    z = 1.96
    p = correct / total
    denominator = 1 + z*z / total
    center = (p + z*z / (2*total)) / denominator
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total**2)) / denominator
    return [center-radius, center+radius]


def summarize(rows):
    gold = [r['label'] for r in rows]
    pred = [r['prediction'] for r in rows]
    correct = sum(a == b for a, b in zip(gold, pred))
    n = len(rows)
    # A flip is meaningful only when both orientations produce valid predictions.
    valid = [r for r in rows if r['prediction'] != 'invalid' and r['opposite_prediction'] != 'invalid']
    balanced = rows[0]['method'] in ('bpc', 'mec_bpc', 'majority')
    return dict(n=n, accuracy=correct/n, accuracy_ci95=wilson(correct, n),
                kappa=kappa(gold, pred), coverage=sum(p != 'invalid' for p in pred)/n,
                conflict_rate=None if balanced or not valid else sum(r['prediction'] != r['opposite_prediction'] for r in valid)/len(valid),
                conflict_n=0 if balanced else len(valid),
                calls_per_pair=sum(r['calls'] for r in rows)/n,
                prompt_tokens_per_pair=sum(r['prompt_tokens'] for r in rows)/n,
                completion_tokens_per_pair=sum(r['completion_tokens'] for r in rows)/n,
                replay_seconds_per_pair=sum(r['seconds'] for r in rows)/n,
                attempts_per_pair=sum(r['attempts'] for r in rows)/n)


def paired_bootstrap(rows_a, rows_b, samples=2000, seed=5316):
    """CI for accuracy(A)-accuracy(B), resampling the same questions jointly."""
    assert [r['id'] for r in rows_a] == [r['id'] for r in rows_b]
    differences = np.array([int(a['prediction'] == a['label']) - int(b['prediction'] == b['label'])
                            for a, b in zip(rows_a, rows_b)])
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(0, len(differences), size=(samples, len(differences)))].mean(axis=1)
    return {'difference': float(differences.mean()), 'ci95': np.quantile(means, [0.025, 0.975]).tolist()}
