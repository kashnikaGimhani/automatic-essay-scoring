#!/usr/bin/env python3
"""Select a reproducible near-balanced subset from a JSON list of essays."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='P3.json', help='Input JSON array of essay records')
    parser.add_argument('--output', default='P3_balanced_70.json', help='Output JSON path')
    parser.add_argument('--size', type=int, default=70, help='Number of essays to select')
    parser.add_argument('--score-field', default='gold_score', help='Score field used for balancing')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    if args.size <= 0:
        parser.error('--size must be positive')
    with Path(args.input).open('r', encoding='utf-8') as f:
        records = json.load(f)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError('Input must be a JSON array of essay objects')

    groups = defaultdict(list)
    seen = set()
    for record in records:
        essay_id = record.get('essay_id')
        if essay_id is None:
            raise ValueError('A record is missing essay_id')
        if essay_id in seen:
            raise ValueError(f'Duplicate essay_id in input: {essay_id}')
        seen.add(essay_id)
        value = record.get(args.score_field)
        if isinstance(value, bool) or value is None or value not in (0, 1, 2, 3):
            raise ValueError(f'Invalid {args.score_field} for essay_id={essay_id}: {value!r}')
        groups[int(value)].append(record)

    scores = [0, 1, 2, 3]
    rng = random.Random(args.seed)
    # Allocate base quota equally; spread remainder across scarce levels first.
    base, remainder = divmod(args.size, len(scores))
    quotas = {score: base for score in scores}
    for score in sorted(scores, key=lambda score: (len(groups[score]), score))[:remainder]:
        quotas[score] += 1

    missing = {score: quotas[score] - len(groups[score]) for score in scores
               if len(groups[score]) < quotas[score]}
    if missing:
        raise ValueError(f'Not enough essays for balanced selection: {missing}. '
                         f'Available: {dict((s, len(groups[s])) for s in scores)}')

    selected = []
    for score in scores:
        selected.extend(rng.sample(groups[score], quotas[score]))
    rng.shuffle(selected)
    # Copy records, renumbering only annotation_order to be consecutive in the subset.
    selected = [dict(record, annotation_order=i) for i, record in enumerate(selected, 1)]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
        f.write('\n')

    actual = Counter(int(r[args.score_field]) for r in selected)
    print(f'Created {output} with {len(selected)} essays (seed={args.seed})')
    print('Score distribution: ' + ', '.join(f'{s}: {actual[s]}' for s in scores))


if __name__ == '__main__':
    main()

# python3 select_balanced_70.py \
#   --input P4.json \
#   --output P4_balanced_70.json \
#   --size 70 \
#   --score-field gold_score \
#   --seed 42