#!/usr/bin/env python3
"""Extract original ASAP essays selected for evidence annotation.

Example:
  python3 extract_asap_annotation_training.py \
    --priority 'annotation_priority.csv' \
    --asap 'asap_train_with_all_traits.tsv' \
    --max-k 32 --prompt-id 2 \
    --output-dir p2_training_annotation

One original ASAP row is output for each unique essay_id with a nonmissing
first_k_fewshot <= max-k. This excludes dev-only essays. Nothing is resampled.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_records(path, delimiter):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f'No header found in {path}')
        return list(reader.fieldnames), list(reader)


def write_records(path, fields, records, delimiter):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def normalize_id(value):
    # Essays have integer-like IDs; normalize '123.0' safely but keep general strings.
    val = str(value).strip()
    if not val:
        return ''
    try:
        x = float(val)
        if x.is_integer() and abs(x) < 2**53:
            return str(int(x))
    except ValueError:
        pass
    return val


def parse_optional_int(value):
    value = str(value or '').strip()
    if not value:
        return None
    num = float(value)
    if not num.is_integer():
        raise ValueError(f'Expected integer K, got {value!r}')
    return int(num)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--priority', type=Path, required=True, help='annotation_priority.csv')
    p.add_argument('--asap', type=Path, required=True, help='Original ASAP TSV containing essay text')
    p.add_argument('--max-k', type=int, default=32, help='Maximum first_k_fewshot (default 32)')
    p.add_argument('--prompt-id', type=int, default=2, help='Expected essay_set / prompt ID (default 2)')
    p.add_argument('--output-dir', type=Path, default=Path('p2_training_annotation'))
    p.add_argument('--strict-score-check', action='store_true', help='Fail if priority and source Organization scores disagree')
    args = p.parse_args()
    if args.max_k < 1:
        p.error('--max-k must be positive')

    priority_fields, priority = read_records(args.priority, ',')
    asap_fields, source = read_records(args.asap, '\t')
    for column in ('essay_id', 'first_k_fewshot'):
        if column not in priority_fields:
            raise ValueError(f'Priority CSV missing required column {column!r}')
    for column in ('essay_id', 'essay_set', 'essay', 'organization'):
        if column not in asap_fields:
            raise ValueError(f'ASAP TSV missing required column {column!r}')

    selected = []
    seen = set()
    for row in priority:
        k = parse_optional_int(row['first_k_fewshot'])
        if k is None or k > args.max_k:
            continue
        essay_id = normalize_id(row['essay_id'])
        if not essay_id:
            raise ValueError('Selected priority row has blank essay_id')
        if essay_id in seen:
            raise ValueError(f'Duplicate selected essay_id in priority CSV: {essay_id}')
        seen.add(essay_id)
        selected.append((k, essay_id, row))
    selected.sort(key=lambda x: (x[0], int(x[1]) if x[1].isdigit() else x[1]))
    if not selected:
        raise ValueError(f'No training essays selected with first_k_fewshot <= {args.max_k}')

    # Restrict to the target prompt, with a duplicate-ID check.
    by_id = {}
    for row in source:
        key = normalize_id(row['essay_id'])
        if key not in seen:
            continue
        if normalize_id(row['essay_set']) != str(args.prompt_id):
            raise ValueError(f'Essay {key} belongs to prompt {row["essay_set"]}, expected {args.prompt_id}')
        if key in by_id:
            raise ValueError(f'Duplicate source essay_id {key} in ASAP TSV')
        by_id[key] = row

    missing = [essay_id for _, essay_id, _ in selected if essay_id not in by_id]
    if missing:
        raise ValueError(f'{len(missing)} selected IDs are missing from ASAP TSV: {missing[:30]}')

    output_rows = []
    manifest_rows = []
    disagreements = []
    for k, essay_id, entry in selected:
        source_row = by_id[essay_id]
        if not source_row['essay'].strip():
            raise ValueError(f'Blank original essay text for essay_id {essay_id}')
        listed_score = str(entry.get('organization', '')).strip()
        source_score = str(source_row.get('organization', '')).strip()
        if listed_score and source_score and float(listed_score) != float(source_score):
            disagreements.append(essay_id)
        output_rows.append(source_row)
        manifest_rows.append({
            'essay_id': essay_id,
            'essay_set': source_row['essay_set'],
            'organization': source_row['organization'],
            'first_k_fewshot': k,
            'fewshot_seeds': entry.get('fewshot_seeds', ''),
            'first_k_dev': entry.get('first_k_dev', ''),
            'dev_seeds': entry.get('dev_seeds', ''),
            'appears_in_both_roles_across_seeds': entry.get('appears_in_both_roles_across_seeds', ''),
            'annotation_status': 'NOT_ANNOTATED',
        })
    if args.strict_score_check and disagreements:
        raise ValueError(f'Organization score mismatch for essays: {disagreements[:30]}')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_records(args.output_dir / 'asap_training_selected.tsv', asap_fields, output_rows, '\t')
    write_records(args.output_dir / 'asap_training_selected.csv', asap_fields, output_rows, ',')
    manifest_fields = ['essay_id', 'essay_set', 'organization', 'first_k_fewshot',
                       'fewshot_seeds', 'first_k_dev', 'dev_seeds',
                       'appears_in_both_roles_across_seeds', 'annotation_status']
    write_records(args.output_dir / 'annotation_training_manifest.csv', manifest_fields, manifest_rows, ',')
    counts = Counter(str(int(float(row['organization']))) for row in output_rows if row['organization'].strip())
    stage_counts = Counter(str(k) for k, _, _ in selected)
    summary = {
        'source_asap': str(args.asap),
        'source_priority': str(args.priority),
        'prompt_id': args.prompt_id, 'max_k': args.max_k,
        'unique_training_essays': len(output_rows),
        'new_essays_by_first_k': dict(sorted(stage_counts.items(), key=lambda kv: int(kv[0]))),
        'organization_scores': dict(sorted(counts.items(), key=lambda kv: int(kv[0]))),
        'organization_score_mismatch_ids': disagreements,
        'selection_rule': 'first_k_fewshot is nonblank and <= max_k; dev-only excluded',
    }
    (args.output_dir / 'extraction_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Files saved in: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()

# python3 extract_asap_annotation_training.py \
#   --priority target_splits_v3/unique_annotation_sets/heldout_2/annotation_priority.csv \
#   --asap ../data/asap_train_with_all_traits.tsv \
#   --max-k 32 \
#   --prompt-id 2 \
#   --output-dir P2_training_32shot_annotation
