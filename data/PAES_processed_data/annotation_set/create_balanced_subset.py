#!/usr/bin/env python3
"""Create a score-stratified essay subset from canonical_essays.tsv.

Example:
 python create_balanced_subset.py --input canonical_essays.tsv --prompt-id 1 \
     --trait organization --min-score 1 --max-score 6 --sample-size 1000
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

SCORE_COLUMNS = ["overall", "content", "organization", "word_choice",
                 "sentence_fluency", "conventions", "prompt_adherence",
                 "language", "narrativity", "style", "voice"]
OUTPUT_COLUMNS = ["annotation_order", "essay_id", "gold_score", "prompt_id",
                  "trait", "annotation_status", "essay_set", *SCORE_COLUMNS,
                  "target", "essay_text"]


def python_scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return int(value)
    return value


def allocate_balanced(capacity, requested):
    """Progressive equal-share allocation, without exceeding any score capacity."""
    allocation = {level: 0 for level in capacity}
    remaining = requested
    while remaining:
        eligible = [level for level in capacity if allocation[level] < capacity[level]]
        if not eligible:
            raise ValueError("Not enough unique essays for requested sample size")
        # Allocate to the currently least-represented scores, breaking ties by score.
        minimum = min(allocation[level] for level in eligible)
        lowest = [level for level in eligible if allocation[level] == minimum]
        for level in lowest:
            if remaining == 0:
                break
            allocation[level] += 1
            remaining -= 1
    return allocation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='canonical_essays.tsv', type=Path)
    p.add_argument('--prompt-id', type=int, required=True)
    p.add_argument('--trait', required=True, choices=SCORE_COLUMNS)
    p.add_argument('--min-score', type=int, required=True)
    p.add_argument('--max-score', type=int, required=True)
    p.add_argument('--sample-size', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args()
    if args.min_score > args.max_score or args.sample_size <= 0:
        p.error('min-score must be <= max-score, and sample-size must be positive')

    df = pd.read_csv(args.input, sep='\t', dtype={'target': str}, low_memory=False)
    required = ['essay_id', 'essay_set', 'essay', 'target', *SCORE_COLUMNS]
    missing = [name for name in required if name not in df.columns]
    if missing:
        p.error(f'Missing input columns: {missing}')
    df = df.loc[df['essay_set'].eq(args.prompt_id)].copy()
    df[args.trait] = pd.to_numeric(df[args.trait], errors='coerce')
    levels = list(range(args.min_score, args.max_score + 1))
    df = df.loc[df[args.trait].isin(levels)].copy()
    if df['essay_id'].duplicated().any():
        p.error('Duplicate essay_id values in filtered population; cannot sample uniquely')
    capacity = {level: int(df[args.trait].eq(level).sum()) for level in levels}
    if any(n == 0 for n in capacity.values()):
        print('Warning: Some requested levels have no essays; those levels will have 0 samples.')
    if len(df) < args.sample_size:
        p.error(f'Only {len(df)} eligible essays, fewer than requested {args.sample_size}. '
                f'Score distribution: {capacity}')
    allocation = allocate_balanced(capacity, args.sample_size)

    selected = []
    for level in levels:
        n = allocation[level]
        if n:
            candidates = df.loc[df[args.trait].eq(level)]
            selected.append(candidates.sample(n=n, replace=False, random_state=args.seed + level))
    subset = pd.concat(selected, ignore_index=True)
    subset = subset.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    records = []
    for position, (_, row) in enumerate(subset.iterrows(), start=1):
        record = {
            'annotation_order': position,
            'essay_id': python_scalar(row['essay_id']),
            'gold_score': python_scalar(row[args.trait]),
            'prompt_id': args.prompt_id,
            'trait': args.trait,
            'annotation_status': 'NOT_ANNOTATED',
            'essay_set': python_scalar(row['essay_set']),
        }
        record.update({col: python_scalar(row[col]) for col in SCORE_COLUMNS})
        record['target'] = None if pd.isna(row['target']) else str(row['target'])
        record['essay_text'] = None if pd.isna(row['essay']) else str(row['essay'])
        records.append(record)
    assert len(records) == args.sample_size
    assert len(set(r['essay_id'] for r in records)) == args.sample_size
    assert all(r['gold_score'] == r[args.trait] and r['prompt_id'] == r['essay_set'] for r in records)
    output = args.output or Path(f'balanced_P{args.prompt_id}_{args.trait}_{args.min_score}-{args.max_score}_n{args.sample_size}.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report = {
        'input_file': str(args.input), 'output_file': str(output),
        'prompt_id': args.prompt_id, 'trait': args.trait,
        'min_score': args.min_score, 'max_score': args.max_score,
        'sample_size': args.sample_size, 'seed': args.seed,
        'available_by_score': {str(k): v for k, v in capacity.items()},
        'selected_by_score': {str(k): v for k, v in allocation.items()},
        'exact_balance_possible': max(capacity.values(), default=0) >= math.ceil(args.sample_size / len(levels)) and all(v >= args.sample_size // len(levels) for v in capacity.values()),
    }
    report_path = output.with_name(output.stem + '_summary.json')
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()

# python3 create_balanced_subset.py \
#   --input ../canonical_essays.tsv \
#   --prompt-id 1 \
#   --trait content \
#   --min-score 1 \
#   --max-score 6 \
#   --sample-size 1000 \
#   --seed 42
