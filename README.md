# CS5316 Project

## Confidence-gated calibration of LLM judges

When does a second review change the winner? This project compares two answers in one order, then swaps them if the first review gives them similar scores. The aim is to keep the human agreement of balanced position calibration (BPC) while using fewer judge generations.

## Findings

We selected one threshold per Nemotron 3.5 judge on 24 FairEval pairs, held out 56 pairs for evaluation, and reused the thresholds on 40 MT-Bench pairs.

| Judge | Threshold | FairEval correct, gate / BPC | Generations, gate / BPC | Saved | MT-Bench correct, gate / BPC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bolt E4B | 1 | 31 / 31 | 85 / 112 | 24.1% | 28 / 29 |
| Lightning 30B-A3B | 2 | 30 / 30 | 92 / 112 | 17.9% | 25 / 24 |
| Super VL 120B-A12B | −1 | 32 / 34 | 56 / 112 | 50.0% | 29 / 29 |

Bolt and Lightning matched BPC accuracy on FairEval. Their verdicts also changed less often across starting orders than a random policy with the same call budget. Super skipped every valid reversal and lost two correct decisions. Model architectures differ, so this comparison cannot isolate the effect of parameter count.

![Accuracy against mean judge generations for each threshold. Stars indicate the development choices.](results/main/figures/tradeoff.png)

## Reproduce a judgment

Use Python 3.12 and Git. The processed datasets and MT-Bench source are included. Clone with `--recurse-submodules` to include FairEval, or let the preparation script fetch the pinned checkout from GitHub. Replaying the saved reviews requires no NVIDIA account.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python -m calibration demo --model bolt-8b --pair faireval-001
```

The first scores in answer order are 9 and 8. The gap of 1 triggers a second review. Averaging with 9 and 9.5 gives 9 and 8.75, so A wins. Add `--show-reviews` to inspect the text. Run the same command with `--threshold -1` to see the single-review path.

The original macOS environment is recorded in [requirements-lock.txt](requirements-lock.txt). The preparation script checks source revisions and processed data hashes against [the manifest](data/manifest.json). Keep the generated FairEval checkout in place for subsequent runs.

## Rebuild the results

Run from the repository root after setup. These commands use the saved responses and make no inference requests.

```sh
python -m pytest -q
python scripts/audit_results.py
python -m calibration analyze
python scripts/plot_results.py
```

The audit checks that all 3,600 expected responses match the configured requests. Of these, 42 lacked usable scores. Accuracy treats incomplete decisions as errors. Coverage tracks the valid fraction. Conflict counts changes of winner or tie across starting orders when both predictions are valid. For two-order averages, swapping the same cached reviews cannot change the result, so conflict is left undefined.

| File | What to inspect |
| --- | --- |
| [methods.py](calibration/methods.py) | Score parsing, answer alignment, reversal and aggregation |
| [analyze.py](calibration/analyze.py) | Threshold selection, budget-matched control and sensitivity checks |
| [summary.csv](results/main/summary.csv) | Accuracy, agreement, coverage, order conflict and cost by split |
| [selected_thresholds.json](results/main/selected_thresholds.json) | Development results for every candidate |
| [paired_comparisons.json](results/main/paired_comparisons.json) | Paired bootstrap intervals |
| [predictions.jsonl](results/main/predictions.jsonl) | Individual decisions and the reviews used |
| [raw](results/main/raw) | Original judge responses |

## How the gate works

1. Ask the judge for an explanation and two scores from 1 to 10. Map positions back to answer identities.
2. If the absolute score gap exceeds the threshold, keep the verdict. Otherwise, ask again with the answers exchanged and average aligned scores. A missing first score triggers reversal but leaves the decision invalid under the strict scoring rule.
3. On development data, select the cheapest threshold within 2.5 percentage points of BPC accuracy or better. Break ties by higher accuracy and then smaller threshold. With 24 examples this permits zero lost correct decisions.

We collected both orders of score-first, evidence-first and three sampled evidence reviews per judge and pair. This lets the analysis compare policies on identical responses. Reported call counts describe what each policy would request, excluding retries. The [live examples](results/live) exercise the actual conditional request path.

## Run against NVIDIA NIM

Only these commands require an API key. Set `NVIDIA_API_KEY` in your environment or in an untracked local `.env` file. Live requests send the question and answers to NVIDIA and consume API quota.

```sh
python -m calibration live-gate --model bolt-8b --pair faireval-001
python -m calibration run --output results/fresh
python -m calibration analyze --output results/fresh
```

The full collection requests 3,600 generations before retries. Repeat the run command to resume. The [configuration](configs/experiment.json) sets a shared rate of 20 requests per minute within a 40 RPM account limit. Hosted outputs can change over time. Use a separate output directory to preserve the archived experiment.

## Additional project files

- `results/pilot/` and `results/pilot-1024/` record the output-length pilots. Only `results/main/` contributes to the main tables.
- `results/nim_catalog.json` and the collection logs document the original run. Local paths in tracebacks are abbreviated.
- `scripts/check_nim.py` and `scripts/probe_endpoints.py` send live requests to check endpoint access.
- `scripts/build_report.py` and `scripts/fetch_report_template.py` are coursework utilities. The intermediate report builder requires a local template outside this repository. Neither script is needed to reproduce the analysis.

## Sources

The prompts and baseline procedures follow [Wang et al. (ACL 2024)](https://aclanthology.org/2024.acl-long.511/). We implemented the evaluation loop in Python to support conditional requests and cached replay. The setup script fetches [FairEval](https://github.com/i-Eval/FairEval/tree/453c117a69159fd7b7de2f4e0519bac57bee21f4) locally. The upstream repository is linked as a pinned Git submodule.

The processed transfer subset derives from [LMSYS MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We normalized answer identities, grouped first-turn votes, merged both-bad with ties and sampled one majority-labeled pair per question.
