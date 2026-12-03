#!/usr/bin/env python3
"""Gold-score distributions by trait for every held-out prompt and seed.

Plots show percentages; the CSV includes counts and percentages.
Usage:
  python plot_score_distributions_updated.py --root /path/to/splits
  python plot_score_distributions_updated.py --root /path/to/splits --heldout 2
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

META = {'essay_id', 'essay_set', 'essay', 'target'}
DEFAULT_K = [8, 16, 32, 64, 128]


def read_scores(path):
    df = pd.read_csv(path, sep='\t')
    traits = []
    for col in df.columns:
        if col in META or col.lower().startswith('unnamed:'):
            continue
        converted = pd.to_numeric(df[col], errors='coerce')
        if converted.notna().any():
            df[col] = converted
            traits.append(col)
    return df, traits


def save_plot(files, output, title, dataset):
    datasets = []
    for k, path in files:
        if not path.is_file():
            print(f'  Missing: {path}')
            continue
        df, traits = read_scores(path)
        datasets.append((k, df, traits))
    if not datasets:
        return []
    all_traits = list(dict.fromkeys(t for _, _, ts in datasets for t in ts))
    if not all_traits:
        return []
    ncol = min(3, len(all_traits))
    nrow = math.ceil(len(all_traits) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5*ncol, 4.2*nrow), squeeze=False)
    colors = plt.get_cmap('tab10')
    rows = []
    for idx, trait in enumerate(all_traits):
        ax = axes.flat[idx]
        observed = pd.concat([d[trait].dropna() for _, d, ts in datasets if trait in ts])
        levels = sorted(observed.unique())
        if not levels:
            continue
        x = np.arange(len(levels))
        width = 0.82 / len(datasets)
        for j, (k, df, traits) in enumerate(datasets):
            if trait not in traits:
                continue
            vals = df[trait].dropna()
            counts = vals.value_counts().reindex(levels, fill_value=0)
            total = len(vals)
            percentages = (counts / total * 100) if total else counts.astype(float)
            label = f'k={k} (n={total})' if k is not None else f'Test (n={total})'
            ax.bar(x - 0.41 + (j + 0.5)*width, percentages.values,
                   width=width, color=colors(j % 10), label=label)
            for level in levels:
                rows.append({
                    'dataset': dataset,
                    'k': 'test' if k is None else k,
                    'trait': trait,
                    'score': level,
                    'count': int(counts.loc[level]),
                    'percentage': round(float(percentages.loc[level]), 4),
                    'n_valid': total,
                })
        ax.set_title(trait.replace('_', ' ').title())
        ax.set_xticks(x, [f'{v:g}' for v in levels])
        ax.set_xlabel('Gold score')
        ax.set_ylabel('Essays (%)')
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    for ax in axes.flat[len(all_traits):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {output}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='Folder containing heldout_1, heldout_2, etc.')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--heldout', type=int, nargs='*', default=None)
    parser.add_argument('--k', type=int, nargs='+', default=DEFAULT_K)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out = (args.out or root / 'score_distribution_plots').expanduser().resolve()
    heldouts = sorted(root.glob('heldout_*')) if args.heldout is None else [root / f'heldout_{n}' for n in args.heldout]
    all_rows = []
    for heldout in heldouts:
        if not heldout.is_dir():
            continue
        print(f'Processing {heldout.name}')
        dest = out / heldout.name
        test = heldout / 'test.tsv'
        if test.is_file():
            rows = save_plot([(None, test)], dest / 'test_distribution.png',
                             f'{heldout.name} | Common test set', 'test')
            all_rows.extend(dict(r, heldout=heldout.name, seed='common') for r in rows)
        for seed in sorted(heldout.glob('seed_*')):
            if not seed.is_dir():
                continue
            for split in ('fewshot', 'dev'):
                paths = [(k, seed / f'{split}_{k}.tsv') for k in args.k]
                rows = save_plot(paths, dest / seed.name / f'{split}_distribution.png',
                                 f'{heldout.name} | {seed.name} | {split.title()} scores', split)
                all_rows.extend(dict(r, heldout=heldout.name, seed=seed.name) for r in rows)
    if all_rows:
        out.mkdir(parents=True, exist_ok=True)
        columns = ['heldout', 'seed', 'dataset', 'k', 'trait', 'score', 'count', 'percentage', 'n_valid']
        report = out / 'score_distribution_counts_percentages.csv'
        pd.DataFrame(all_rows)[columns].to_csv(report, index=False)
        print(f'Counts and percentages saved to {report}')
    else:
        print('No input TSVs found. Check --root and the folder structure.')


if __name__ == '__main__':
    main()

# python3 split_3_score_dis.py \
#   --root target_splits_v3 \
#   --heldout 2
