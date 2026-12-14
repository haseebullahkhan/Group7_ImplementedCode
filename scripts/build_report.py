#!/usr/bin/env python3
"""Generate one self-contained Overleaf-ready .tex file from measured results.

Refuses to create a report from incomplete runs. Never invents result values.
"""
import json
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration.common import ROOT, digest, load_config, read_jsonl
from calibration.experiment import load_reviews
from calibration.methods import parse_scores


def percent(number):
    return f'{100*number:.1f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true', help='Also compile locally for page-count/layout verification')
    args = parser.parse_args()
    config = load_config()
    source = ROOT / 'results/main'
    report = ROOT / 'report'
    pairs = [p for dataset in config['datasets'] for p in read_jsonl(ROOT / f'data/{dataset}.jsonl')]
    for model in config['models']:
        _, missing = load_reviews(config, model, pairs, source)
        if missing:
            raise RuntimeError('Incomplete inference: report generation is not allowed.')
    summaries = json.loads((source / 'summary.json').read_text())
    manifest = json.loads((source / 'analysis_manifest.json').read_text())
    if (manifest['config_sha256'] != digest(config) or manifest['dataset_sha256'] != digest(pairs)
            or manifest['summary_sha256'] != digest(summaries)):
        raise RuntimeError('Analysis is stale or changed. Rerun the analyze command.')
    selected = json.loads((source / 'selected_thresholds.json').read_text())
    curves = json.loads((source / 'curves.json').read_text())
    comparisons = json.loads((source / 'paired_comparisons.json').read_text())
    majority = json.loads((source / 'majority_baseline.json').read_text())
    labels = {'bolt-8b': 'Bolt 8B', 'lightning-30b': 'Lightning 30B', 'super-120b': 'Super 120B'}
    methods = {'vanilla': 'Vanilla', 'ec': 'EC', 'mec': 'MEC', 'bpc': 'BPC',
               'mec_bpc': 'MEC+BPC', 'gated': 'Gated', 'random_gate': 'Random'}

    def row(model, dataset, method):
        return next(r for r in summaries if r['model'] == model and r['dataset'] == dataset and r['method'] == method and r['split'] == 'test')

    main_rows, transfer_rows, main_findings, transfer_findings, uncertainties = [], [], [], [], []
    savings, differences = [], []
    for model in config['models']:
        name = model['name']
        label = labels[name]
        main_rows.append(r'\multicolumn{6}{l}{\textit{' + label + r'}} \\')
        for method, method_label in methods.items():
            if method in ('gated', 'random_gate'):
                continue  # Intermediate table: baselines only. Full results remain saved.
            r = row(name, 'faireval', method)
            kap = '--' if r['kappa'] is None else f"{r['kappa']:.2f}"
            conflict = '--' if r['conflict_rate'] is None else percent(r['conflict_rate'])
            main_rows.append(f"{method_label} & {percent(r['accuracy'])} & {kap} & {conflict} & {r['calls_per_pair']:.2f} & {percent(r['coverage'])} " + r'\\')
        main_rows.append(r'\addlinespace[2pt]')
        gate, bpc = row(name, 'faireval', 'gated'), row(name, 'faireval', 'bpc')
        savings.append(1-gate['calls_per_pair']/2)
        differences.append(gate['accuracy']-bpc['accuracy'])
        main_findings.append(f"{label} selects $\\tau={selected[name]['threshold']:g}$, achieving {percent(gate['accuracy'])}\\% accuracy at {gate['calls_per_pair']:.2f} calls/pair (BPC: {percent(bpc['accuracy'])}\\%).")
        control = row(name, 'faireval', 'random_gate')
        main_findings.append(f"Its matched-budget random control achieves {percent(control['accuracy'])}\\%.")
        tg, tb = row(name, 'mtbench', 'gated'), row(name, 'mtbench', 'bpc')
        compare = next(c for c in comparisons if c['model'] == name and c['dataset'] == 'mtbench' and c['comparison'] == 'gated-minus-bpc')
        lo, hi = [100*x for x in compare['ci95']]
        transfer_rows.append(f"{label} & {percent(tb['accuracy'])} & {percent(tg['accuracy'])} & {tg['calls_per_pair']:.2f} & {100*compare['difference']:+.1f} [{lo:+.1f},{hi:+.1f}] " + r'\\')
        transfer_findings.append(f"{label}'s transferred gate changes accuracy by {100*(tg['accuracy']-tb['accuracy']):+.1f} percentage points relative to BPC.")
        fc = next(c for c in comparisons if c['model'] == name and c['dataset'] == 'faireval' and c['comparison'] == 'gated-minus-bpc')
        uncertainties.append(f"{label}: [{100*fc['ci95'][0]:+.1f}, {100*fc['ci95'][1]:+.1f}]")
    total = len(pairs) * 10 * len(config['models'])
    ec_gains = [row(m['name'], 'faireval', 'ec')['accuracy'] - row(m['name'], 'faireval', 'vanilla')['accuracy'] for m in config['models']]
    baseline_rows = [r for r in summaries if r['dataset']=='faireval' and r['split']=='test' and r['method'] in ('vanilla','ec','mec','bpc','mec_bpc')]
    best_baseline = max(baseline_rows, key=lambda r:r['accuracy'])
    mec_bpc_wins = sum(row(m['name'],'faireval','mec_bpc')['accuracy'] > row(m['name'],'faireval','bpc')['accuracy'] for m in config['models'])
    invalid = sum(parse_scores(r['text'], 'vanilla' if r['family'] == 'vanilla' else 'evidence') is None
                  for model in config['models'] for r in read_jsonl(source / 'raw' / f"{model['name']}.jsonl"))
    bolt_gate = row('bolt-8b', 'faireval', 'gated')
    bolt_bpc = row('bolt-8b', 'faireval', 'bpc')
    bolt_ec = row('bolt-8b', 'faireval', 'ec')
    variables = {
        'FairEvalGenerations': str(sum(p['dataset'] == 'faireval' for p in pairs) * 10 * len(config['models'])),
        'PreliminaryFinding': (f"For Bolt 8B, the development-selected threshold is $\\tau={selected['bolt-8b']['threshold']:g}$. "
            f"On 56 held-out questions, the gate and BPC both achieve {percent(bolt_gate['accuracy'])}\\% accuracy. "
            f"The gate uses {bolt_gate['calls_per_pair']:.2f} rather than 2 generations per pair, a {percent(1-bolt_gate['calls_per_pair']/2)}\\% reduction in estimated policy cost. "
            f"Conflict falls from EC's {percent(bolt_ec['conflict_rate'])}\\% to {percent(bolt_gate['conflict_rate'])}\\%. "
            f"However, gate $\\kappa={bolt_gate['kappa']:.2f}$ differs from BPC's ${bolt_bpc['kappa']:.2f}$; matching accuracy does not mean identical agreement."),
        'TotalGenerations': str(total),
        'AbstractFinding': f"On held-out FairEval, the selected gates save {100*min(savings):.1f}--{100*max(savings):.1f}\\% of BPC generations, with accuracy changes ranging from {100*min(differences):+.1f} to {100*max(differences):+.1f} percentage points.",
        'MainFinding': ('A constant predictor using the development-majority label achieves '
                        + percent(next(r['accuracy'] for r in majority if r['dataset']=='faireval'))
                        + '\\% held-out accuracy without judge calls; raw accuracy should be interpreted against this reference. '
                        + ' '.join(main_findings)),
        'BaselineFinding': (f"EC improves on Vanilla by {100*min(ec_gains):.1f}--{100*max(ec_gains):.1f} percentage points. "
                            f"The highest baseline accuracy is {percent(best_baseline['accuracy'])}\\% for {labels[best_baseline['model']]} with {methods[best_baseline['method']]}. "
                            f"MEC+BPC exceeds BPC accuracy for {mec_bpc_wins} of the three judges, so more sampled evidence is not uniformly beneficial."),
        'TransferFinding': ' '.join(transfer_findings),
        'UncertaintyFinding': 'FairEval paired 95\\% intervals for gate minus BPC (percentage points) are ' + '; '.join(uncertainties) + '.',
        'CoverageFinding': f"The full run contains {invalid} unparseable or incomplete score outputs out of {total}; method coverage is reported rather than silently dropping affected cases.",
    }
    # Embed only macros used in this submission; reserved results must not leak
    # into the self-contained source as unused generated definitions.
    template = (report / 'template.tex').read_text()
    variables = {key: value for key, value in variables.items() if '\\' + key in template}
    (report / 'main_table.tex').write_text('\n'.join(main_rows) + '\n')
    (report / 'transfer_table.tex').write_text('\n'.join(transfer_rows) + '\n')
    (report / 'generated_values.tex').write_text('\n'.join('\\newcommand{\\'+key+'}{'+value+'}' for key, value in variables.items()) + '\n')
    # Inline plot coordinates make the final .tex entirely self-contained:
    # no external figures, bibliography, table files, or shell-escape required.
    test_curves = [r for r in curves if r['split'] == 'test']
    ymin = max(0, 10*math.floor(min(r['accuracy']*100 for r in test_curves)/10)-5)
    ymax = min(100, 10*math.ceil(max(r['accuracy']*100 for r in test_curves)/10)+5)
    plot = [r'\begin{tikzpicture}',
            r'\begin{groupplot}[group style={group size=2 by 1,horizontal sep=0.7cm},',
            r'width=0.46\textwidth,height=4.5cm,xmin=0.96,xmax=2.04,',
            f'ymin={ymin},ymax={ymax},',
            r'xlabel={Judge generations per pair},tick label style={font=\scriptsize},',
            r'label style={font=\footnotesize},title style={font=\footnotesize},',
            r'legend style={font=\scriptsize,draw=none},grid=major,grid style={black!10}]']
    colors = ['blue!70!black', 'red!75!black', 'green!50!black']
    for dataset, title in [('faireval', 'FairEval held-out (n=56)'), ('mtbench', 'MT-Bench transfer (n=40)')]:
        plot.append(r'\nextgroupplot[title={' + title + '}' +
                    (r',ylabel={Accuracy (\%)}]' if dataset == 'faireval' else r',legend columns=3,legend style={at={(0.5,-0.40)},anchor=north,font=\scriptsize,draw=none}]'))
        for model, color in zip(config['models'], colors):
            points = sorted([r for r in test_curves if r['model'] == model['name'] and r['dataset'] == dataset], key=lambda r:r['threshold'])
            coordinates = ' '.join(f"({r['calls_per_pair']:.6f},{100*r['accuracy']:.6f})" for r in points)
            plot.append(r'\addplot+[color=' + color + ',mark=*,mark size=1.2pt] coordinates {' + coordinates + '};')
            if dataset == 'mtbench':
                plot.append(r'\addlegendentry{' + labels[model['name']] + '}')
            gate = row(model['name'], dataset, 'gated')
            plot.append(r'\addplot[only marks,forget plot,mark=star,mark size=3pt,color=' + color +
                        f"] coordinates {{({gate['calls_per_pair']:.6f},{100*gate['accuracy']:.6f})}};")
    plot += [r'\end{groupplot}', r'\end{tikzpicture}']
    (report / 'tradeoff_plot.tex').write_text('\n'.join(plot) + '\n')
    tex = (report / 'template.tex').read_text()
    for part in ['generated_values', 'main_table', 'transfer_table', 'tradeoff_plot']:
        tex = tex.replace('\\input{' + part + '.tex}', (report / (part + '.tex')).read_text())
    (report / 'intermediate_report.tex').write_text(tex)
    with zipfile.ZipFile(report / 'overleaf_report.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(report / 'intermediate_report.tex', 'main.tex')
        archive.write(report / 'IEEEtran.cls', 'IEEEtran.cls')
    print('Saved self-contained LaTeX:', report / 'intermediate_report.tex')
    if args.compile:
        tectonic = shutil.which('tectonic')
        if not tectonic:
            raise RuntimeError('Install Tectonic or compile intermediate_report.tex in Overleaf.')
        subprocess.run([tectonic, '--keep-logs', 'intermediate_report.tex'], cwd=report, check=True)
        print('Compiled for verification:', report / 'intermediate_report.pdf')


if __name__ == '__main__':
    main()
