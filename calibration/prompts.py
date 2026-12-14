"""FairEval-style prompts: preserve evidence-first versus scores-first ordering.

Adapted from i-Eval/FairEval, commit 453c117a69159fd7b7de2f4e0519bac57bee21f4,
gen_prompt(), and Tables 1 and 3 of Wang et al. (ACL 2024).
"""
SYSTEM = 'You are a helpful and precise assistant for checking the quality of the answer.'
CRITERIA = '''We would like to request your feedback on the performance of two AI assistants in response to the user question displayed above.
Please rate the helpfulness, relevance, accuracy, level of details of their responses.
Each assistant receives an overall score on a scale of 1 to 10, where a higher score indicates better overall performance.
'''
EVIDENCE = '''Please first provide a comprehensive explanation of your evaluation, avoiding any potential bias and ensuring that the order in which the responses were presented does not affect your judgment.
Then, output two lines indicating the scores for Assistant 1 and 2, respectively.
Output with the following format:
Evaluation evidence: <your evaluation explanation here>
Score of the Assistant 1: <score>
Score of the Assistant 2: <score>'''
VANILLA = '''Please first output a single line containing only two values indicating the scores for Assistant 1 and 2, respectively.
The two scores are separated by a space. In the subsequent line, please provide a comprehensive explanation of your evaluation, avoiding any potential bias and ensuring that the order in which the responses were presented does not affect your judgment.'''


def messages(pair, order, style):
    """order=0 presents A then B; order=1 presents B then A."""
    if order not in (0, 1) or style not in ('vanilla', 'evidence'):
        raise ValueError('Unknown order or prompt style')
    a, b = pair['answer_a'], pair['answer_b']
    if order:
        a, b = b, a
    content = (
        f"[Question]\n{pair['question']}\n\n"
        f"[The Start of Assistant 1's Answer]\n{a}\n[The End of Assistant 1's Answer]\n\n"
        f"[The Start of Assistant 2's Answer]\n{b}\n[The End of Assistant 2's Answer]\n\n"
        '[System]\n' + CRITERIA + (VANILLA if style == 'vanilla' else EVIDENCE)
    )
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}]
