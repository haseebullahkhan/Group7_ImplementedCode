#!/usr/bin/env python3
"""Regenerate publication figures from saved measurements, without inference."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import ROOT, load_config, read_jsonl
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    directory = ROOT / 'results/main'
    output = directory / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    summaries = json.loads((directory / 'summary.json').read_text())
    curves = json.loads((directory / 'curves.json').read_text())
    models = load_config()['models']
    colors = ['#2166ac', '#d6604d', '#33845b']
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.45), sharey=True, layout='constrained')
    for ax, dataset, title in zip(axes, ['faireval', 'mtbench'], ['FairEval held-out (n=56)', 'MT-Bench transfer (n=40)']):
        for model, color in zip(models, colors):
            rows = [r for r in curves if r['model'] == model['name'] and r['dataset'] == dataset and r['split'] == 'test']
            rows.sort(key=lambda r: r['threshold'])
            ax.plot([r['calls_per_pair'] for r in rows], [r['accuracy']*100 for r in rows], '-o',
                    ms=3, lw=1.2, color=color, label=model['name'])
            selected = next(r for r in summaries if r['model'] == model['name'] and r['dataset'] == dataset and r['split'] == 'test' and r['method'] == 'gated')
            ax.scatter(selected['calls_per_pair'], selected['accuracy']*100, marker='*', s=110,
                       color=color, edgecolor='black', linewidth=.5, zorder=5)
        ax.set(title=title, xlabel='Judge generations per pair', xlim=(.96, 2.04))
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Accuracy against human labels (%)')
    axes[1].legend(fontsize=7, loc='best')
    fig.savefig(output / 'tradeoff.png', dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
    for ax, dataset in zip(axes, ['faireval', 'mtbench']):
        methods = ['vanilla', 'ec', 'mec', 'bpc', 'mec_bpc', 'gated']
        for index, (model, color) in enumerate(zip(models, colors)):
            rows = [next(r for r in summaries if r['model'] == model['name'] and r['dataset'] == dataset and r['split'] == 'test' and r['method'] == method) for method in methods]
            ax.bar([i+(index-1)*.24 for i in range(len(methods))], [r['accuracy']*100 for r in rows], width=.23, color=color, label=model['name'])
        ax.set_xticks(range(len(methods)), ['Vanilla', 'EC', 'MEC', 'BPC', 'MEC+BPC', 'Gated'], rotation=25)
        ax.set(title=dataset, ylabel='Held-out accuracy (%)', ylim=(0, 100))
    axes[1].legend(fontsize=7)
    fig.savefig(output / 'baselines.png', dpi=200)
    plt.close(fig)

    diagnostics = read_jsonl(directory / 'margin_diagnostics.jsonl')
    fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
    for model, color in zip(models, colors):
        rows = [r for r in diagnostics if r['model'] == model['name'] and r['dataset'] == 'faireval' and r['split'] == 'test' and r['conflict'] is not None]
        gaps = [(0, 0), (.01, 1), (1.01, 2), (2.01, 9)]
        groups = [[r for r in rows if low <= r['margin'] <= high] for low, high in gaps]
        ys = [100*sum(r['conflict'] for r in group)/len(group) if group else float('nan') for group in groups]
        ax.plot(range(4), ys, '-o', color=color, label=model['name'])
        for i, group in enumerate(groups):
            if group:
                ax.annotate(f'n={len(group)}', (i, ys[i]), xytext=(0, 5), textcoords='offset points', fontsize=6, color=color)
    ax.set_xticks(range(4), ['0', '(0,1]', '(1,2]', '>2'])
    ax.set(xlabel='Initial evidence-first score margin', ylabel='Order conflicts (%)', ylim=(-5, 108))
    ax.legend(fontsize=7)
    fig.savefig(output / 'margin_conflicts.png', dpi=200)
    plt.close(fig)
    print('Saved figures to', output)


if __name__ == '__main__':
    main()
