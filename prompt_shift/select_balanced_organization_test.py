#!/usr/bin/env python3
"""Select a reproducible, as-balanced-as-possible Organization annotation sample.

Works with target_splits_v3/heldout_2/test.tsv or an extracted unique_test_essays.tsv.
Sampling is without replacement, and every input essay_id must be unique.

Example:
  python3 select_balanced_organization_test.py \
      --input target_splits_v3/heldout_2/test.tsv \
      --output_dir target_splits_v3/heldout_2/organization_test_annotation \
      --n 60 --seed 42
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def allocate_balanced(counts, n, rng):
    """Max-min fair allocation subject to score availability, deterministic seeded ties.

    Allocate one slot to the currently least-represented available class at a time;
    ties are broken via a once-shuffled order, so no score is always favored.
    """
    keys = list(sorted(counts))
    order = rng.permutation(len(keys))
    tie_order = {keys[ix]: j for j, ix in enumerate(order)}
    quotas = {k: 0 for k in keys}
    for _ in range(n):
        candidates = [k for k in keys if quotas[k] < counts[k]]
        if not candidates:
            break
        k = min(candidates, key=lambda k: (quotas[k], tie_order[k]))
        quotas[k] += 1
    return quotas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, type=Path, help='Common target test TSV / unique test TSV or CSV')
    ap.add_argument('--output_dir', type=Path, default=None)
    ap.add_argument('--n', type=int, default=60, help='Total annotation essays (default 60)')
    ap.add_argument('--seed', type=int, default=42, help='Reproducibility seed')
    ap.add_argument('--score_col', default='organization')
    ap.add_argument('--score-min', type=int, default=None, help='Minimum valid score (default: observed minimum)')
    ap.add_argument('--score-max', type=int, default=None, help='Maximum valid score (default: observed maximum)')
    ap.add_argument('--id_col', default='essay_id')
    ap.add_argument('--essay_col', default='essay', help='Essay text column, kept verbatim')
    ap.add_argument('--prompt_id', type=int, default=2, help='Expected prompt ID (default 2)')
    args = ap.parse_args()
    if args.n < 1:
        ap.error('--n must be >= 1')
    if not args.input.is_file():
        ap.error(f'Input not found: {args.input}')
    sep = ',' if args.input.suffix.lower() == '.csv' else '\t'
    df = pd.read_csv(args.input, sep=sep, dtype={args.id_col: str}, keep_default_na=True)
    needed = [args.id_col, args.score_col, args.essay_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        ap.error(f'Missing required columns: {missing}; available: {list(df.columns)}')
    if df[args.id_col].isna().any() or df[args.id_col].duplicated().any():
        ap.error('essay_id must be present and unique; deduplicate test essays before sampling')
    if df[args.essay_col].isna().any():
        ap.error('Missing essay text found')
    if 'essay_set' in df.columns:
        actual = pd.to_numeric(df['essay_set'], errors='coerce')
        if actual.isna().any() or not (actual == args.prompt_id).all():
            ap.error(f'Input includes missing or non-P{args.prompt_id} essay_set values')
    numeric = pd.to_numeric(df[args.score_col], errors='coerce')
    if numeric.isna().any() or not (numeric == numeric.round()).all():
        ap.error('All Organization scores must be whole numbers')
    score_min = args.score_min if args.score_min is not None else int(numeric.min())
    score_max = args.score_max if args.score_max is not None else int(numeric.max())
    if score_min > score_max or not numeric.between(score_min, score_max).all():
        ap.error(f'All Organization scores must be between {score_min} and {score_max}')
    df = df.copy()
    df['_organization_score'] = numeric.astype(int)
    if args.n > len(df):
        ap.error(f'--n={args.n} exceeds {len(df)} unique essays')
    rng = np.random.default_rng(args.seed)
    levels = list(range(score_min, score_max + 1))
    counts = {level: int((df['_organization_score'] == level).sum()) for level in levels}
    quotas = allocate_balanced(counts, args.n, rng)
    selected_positions = []
    for level in levels:
        candidates = np.flatnonzero(df['_organization_score'].to_numpy() == level)
        take = quotas[level]
        if take:
            selected_positions.extend(rng.choice(candidates, size=take, replace=False).tolist())
    # Sort for easy assignment to annotation batches: rare first, then score, then ID.
    sample = df.iloc[selected_positions].copy()
    sample['annotation_priority'] = sample['_organization_score'].map(lambda x: counts[x])
    sample = sample.sort_values(['annotation_priority', '_organization_score', args.id_col], kind='stable')
    sample = sample.drop(columns=['_organization_score', 'annotation_priority']).reset_index(drop=True)
    if len(sample) != args.n or sample[args.id_col].duplicated().any():
        raise RuntimeError('Unexpected selection size or duplicate ID')
    out = args.output_dir or (args.input.parent / 'organization_test_annotation')
    out.mkdir(parents=True, exist_ok=True)
    tsv = out / 'organization_test_selected.tsv'
    csv = out / 'organization_test_selected.csv'
    manifest_csv = out / 'organization_test_annotation_manifest.csv'
    summary_csv = out / 'organization_test_score_distribution.csv'
    summary_json = out / 'organization_test_selection_summary.json'
    sample.to_csv(tsv, sep='\t', index=False)
    sample.to_csv(csv, index=False)
    manifest = pd.DataFrame({
        'annotation_order': np.arange(1, len(sample) + 1),
        args.id_col: sample[args.id_col].to_numpy(),
        'prompt_id': args.prompt_id,
        'trait': 'organization',
        'gold_score': pd.to_numeric(sample[args.score_col]).astype(int).to_numpy(),
        'annotation_status': 'NOT_ANNOTATED',
    })
    manifest.to_csv(manifest_csv, index=False)
    distribution = pd.DataFrame([
        {'organization_score': level, 'available_in_test': counts[level],
         'selected_for_annotation': quotas[level],
         'available_remaining': counts[level]-quotas[level]}
        for level in levels
    ])
    distribution.to_csv(summary_csv, index=False)
    summary = {'input_file': str(args.input.resolve()), 'prompt_id': args.prompt_id,
               'trait': 'organization', 'seed': args.seed, 'n_requested': args.n,
               'n_test_total': len(df), 'n_selected': len(sample),
               'selection_method': 'max-min-balanced quotas with shortage redistribution; uniform random sampling within Organization score',
               'counts_available': {str(k): counts[k] for k in levels},
               'counts_selected': {str(k): quotas[k] for k in levels},
               'source_essay_id_unique': True, 'all_text_and_source_columns_preserved': True}
    summary_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(distribution.to_string(index=False))
    print(f'\nSaved {len(sample)} unique essays to {tsv}')
    print(f'Also saved {csv}, {manifest_csv}, {summary_csv}, {summary_json}')


if __name__ == '__main__':
    main()

# python3 select_balanced_organization_test.py \
#   --input target_splits_v3/heldout_8/test.tsv \
#   --output_dir target_splits_v3/unique_annotation_sets/heldout_8/organization_test_annotation \
#   --prompt_id 8 \
#   --score-min 2 \
#   --score-max 12 \
#   --n 60 \
#   --seed 42