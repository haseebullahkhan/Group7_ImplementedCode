"""Parse and combine scores in answer identity order. Missing scores stay invalid."""
import math
import re

PARSER_VERSION = 5


def parse_scores(text, style):
    """Accept explicit labeled scores, or the vanilla first-line score pair."""
    # Formatting is not a scientific failure. Remove Markdown emphasis, then
    # accept explicitly labeled scores (never infer scores from prose numbers).
    text = text.replace('**', '').replace('__', '')
    number = r'([-+]?(?:\d+(?:\.\d+)?|\.\d+))'
    if style == 'vanilla':
        first = next((line.strip().strip('`') for line in text.splitlines() if line.strip()), '')
        match = re.fullmatch(r'\s*' + number + r'\s*[, ]\s*' + number + r'\s*', first)
        if match is None:
            match = re.fullmatch(r'Assistant\s+1\s*:\s*' + number +
                                 r'\s+Assistant\s+2\s*:\s*' + number, first, re.IGNORECASE)
        if match:
            values = [float(x) for x in match.groups()]
            return values if all(1 <= x <= 10 for x in values) else None
    scores = []
    for assistant in (1, 2):
        # Anchored to a score line: do not harvest numbers from the explanation.
        pattern = (rf'^[ \t]*(?:#{{1,6}}[ \t]+)?(?:[-*][ \t]*)?'
                   rf'(?:(?:the[ \t]+)?score[ \t]+(?:of[ \t]+)?(?:the[ \t]+)?)?'
                   rf'assistant[ \t]+{assistant}[ \t]*:[ \t]*'
                   + number + r'(?:[ \t]*/[ \t]*10)?[ \t]*\.?[ \t]*$')
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        # Some judges put both complete "Score of the Assistant ..." fields on
        # the final prose line. Strong score labels remain unambiguous there.
        inline = (rf'\b(?:the\s+)?score\s+(?:of\s+)?(?:the\s+)?assistant\s+'
                  rf'{assistant}\s*:\s*' + number + r'(?:[ \t]*/[ \t]*10)?(?=$|[\s,;!)]|\.(?:\s|$))')
        matches += re.findall(inline, text, re.IGNORECASE)
        values = {float(value) for value in matches}
        if len(values) != 1:
            return None
        scores.append(values.pop())
    return scores if all(1 <= x <= 10 and math.isfinite(x) for x in scores) else None


def canonical_scores(scores, order):
    return None if scores is None else list(scores[::-1] if order else scores)


def average_scores(reviews, require_all=True):
    """Primary analysis requires all samples; upstream sensitivity averages valid ones."""
    scores = [review['scores'] for review in reviews]
    if require_all and any(score is None for score in scores):
        return None
    scores = [score for score in scores if score is not None]
    if not scores:
        return None
    return [sum(score[i] for score in scores) / len(scores) for i in (0, 1)]


def verdict(scores):
    if scores is None:
        return 'invalid'
    gap = scores[0] - scores[1]
    return 'tie' if abs(gap) < 1e-9 else ('a' if gap > 0 else 'b')


def needs_reverse(scores, threshold):
    return scores is None or abs(scores[0] - scores[1]) <= threshold


def decide(reviews, method, start_order=0, threshold=0, require_all=True):
    """Return the verdict plus the exact generations a deployed policy would use.

    reviews maps (family, order, sample) to a raw-generation record.
    EC and BPC use deterministic evidence-first scores; MEC uses three T=1 samples.
    """
    other = 1 - start_order
    if method == 'vanilla':
        keys = [('vanilla', start_order, 0)]
    elif method in ('ec', 'bpc', 'gated'):
        keys = [('ec', start_order, 0)]
        first = reviews[keys[0]]['scores']
        if method == 'bpc' or (method == 'gated' and needs_reverse(first, threshold)):
            keys.append(('ec', other, 0))
    elif method in ('mec', 'mec_bpc'):
        keys = [('mec', start_order, sample) for sample in range(3)]
        if method == 'mec_bpc':
            keys += [('mec', other, sample) for sample in range(3)]
    else:
        raise ValueError(method)
    used = [reviews[key] for key in keys]
    scores = average_scores(used, require_all)
    return {
        'prediction': verdict(scores), 'scores': scores,
        'calls': len(used),
        'prompt_tokens': sum(r.get('prompt_tokens', 0) for r in used),
        'completion_tokens': sum(r.get('completion_tokens', 0) for r in used),
        'seconds': sum(r.get('seconds', 0) for r in used),
        'attempts': sum(r.get('attempts', 1) for r in used),
        'used_keys': [list(key) for key in keys],
    }
