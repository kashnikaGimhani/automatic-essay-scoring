#!/usr/bin/env python3
"""Create a score-balanced subset and its complete remainder from an essay JSON list.

Examples:
  python create_balanced_subset.py --input train_non_annotated.json --trait organization \
      --min-score 1 --max-score 6 --count 120 --seed 42
  python create_balanced_subset.py --input train_non_annotated.json --trait organization \
      --levels 2 4 6 8 10 12 --count 100 --seed 42

Output JSON records are copied without modifying their fields or values.
"""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, type=Path, help='Source JSON array')
    parser.add_argument('--trait', default='organization', help='Trait to balance (default organization)')
    scores = parser.add_mutually_exclusive_group(required=True)
    scores.add_argument('--levels', type=float, nargs='+', help='Explicit allowed score levels, e.g. 2 4 6 8 10 12')
    scores.add_argument('--min-score', type=float, help='Minimum allowed score (requires --max-score)')
    parser.add_argument('--max-score', type=float, help='Maximum allowed score (with --min-score)')
    parser.add_argument('--step', type=float, default=1.0, help='Score increment for min/max range (default 1)')
    parser.add_argument('--count', type=int, required=True, help='Total number of records to select')
    parser.add_argument('--seed', type=int, default=42, help='Reproducible random seed')
    parser.add_argument('--subset-output', type=Path, help='Default: <input_stem>_balanced.json')
    parser.add_argument('--remaining-output', type=Path, help='Default: <input_stem>_remaining.json')
    parser.add_argument('--strict', action='store_true', help='Fail unless score levels can have counts differing by at most 1')
    args = parser.parse_args()

    if args.count < 0:
        parser.error('--count must be nonnegative')
    if args.levels is not None:
        levels = sorted(set(args.levels))
    else:
        if args.max_score is None or args.max_score < args.min_score or args.step <= 0:
            parser.error('--min-score requires --max-score >= min and --step > 0')
        nsteps = (args.max_score - args.min_score) / args.step
        if abs(nsteps - round(nsteps)) > 1e-7:
            parser.error('score range must be divisible by --step; use --levels for irregular levels')
        levels = [round(args.min_score + i * args.step, 10) for i in range(round(nsteps) + 1)]
    if not levels or any(not math.isfinite(s) for s in levels):
        parser.error('At least one finite score level is required')
    if args.max_score is not None and args.levels is not None:
        parser.error('Do not combine --levels with --max-score')

    src = args.input.resolve()
    subset_out = (args.subset_output or src.with_name(src.stem + '_balanced.json')).resolve()
    remaining_out = (args.remaining_output or src.with_name(src.stem + '_remaining.json')).resolve()
    if len({src, subset_out, remaining_out}) != 3:
        parser.error('Input and both output paths must all be different (no overwriting the source)')

    with src.open('r', encoding='utf-8-sig') as f:
        essays = json.load(f)
    if not isinstance(essays, list) or any(not isinstance(e, dict) for e in essays):
        raise ValueError('Input must be a JSON array of essay objects')

    # Require a populated trait field; only use gold_score when the JSON explicitly
    # states that gold_score belongs to the requested trait.
    groups = defaultdict(list)
    eligible_count = 0
    requested = set(levels)
    for idx, e in enumerate(essays):
        score = number(e.get(args.trait))
        if score is None and str(e.get('trait', '')).lower() == args.trait.lower():
            score = number(e.get('gold_score'))
        if score is not None and score in requested:
            eligible_count += 1
            groups[score].append(idx)

    if args.count > eligible_count:
        raise ValueError(f'Requested {args.count} essays but only {eligible_count} have the selected trait/levels. '
                         f'Available by level: {dict((s, len(groups[s])) for s in levels)}')

    rng = random.Random(args.seed)
    for score in levels:
        rng.shuffle(groups[score])

    # Progressive water filling: assign a seat to a level with the fewest allocated
    # samples and remaining capacity. This achieves the smallest attainable gaps
    # between level counts, without oversampling duplicates.
    allocation = {s: 0 for s in levels}
    tie_order = levels[:]
    rng.shuffle(tie_order)
    priority = {s: i for i, s in enumerate(tie_order)}
    for _ in range(args.count):
        candidates = [s for s in levels if allocation[s] < len(groups[s])]
        chosen = min(candidates, key=lambda s: (allocation[s], priority[s]))
        allocation[chosen] += 1

    if args.strict and args.count and max(allocation.values()) - min(allocation.values()) > 1:
        raise ValueError(f'Strict balancing is impossible with current pool: {allocation}. No files written.')

    chosen_indices = set()
    for score in levels:
        chosen_indices.update(groups[score][:allocation[score]])

    # Output in original order, retaining every original dictionary as is.
    subset = [essay for i, essay in enumerate(essays) if i in chosen_indices]
    remaining = [essay for i, essay in enumerate(essays) if i not in chosen_indices]
    assert len(subset) == args.count
    assert len(subset) + len(remaining) == len(essays)
    for path, records in ((subset_out, subset), (remaining_out, remaining)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')

    print(f'Input:       {src} ({len(essays)} objects)')
    print(f'Trait:       {args.trait} | seed: {args.seed}')
    print(f'Levels:      {levels}')
    print('Score       Available   Selected')
    for s in levels:
        print(f'{s:<11g} {len(groups[s]):<11d} {allocation[s]}')
    print(f'Selected:    {len(subset)} -> {subset_out}')
    print(f'Remaining:   {len(remaining)} -> {remaining_out}')
    print('NOTE: Score values outside the allowed levels or missing remain in the remainder.')


if __name__ == '__main__':
    main()

# python3 create_balanced_subset.py \
#   --input "train_non_annotated.json" \
#   --trait organization \
#   --min-score 2 \
#   --max-score 12 \
#   --count 100 \
#   --seed 42