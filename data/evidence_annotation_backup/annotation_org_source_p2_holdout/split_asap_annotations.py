#!/usr/bin/env python3
"""Split a prompt's annotated essays and unannotated selected ASAP essays.

Membership is determined ONLY by essay_id in --train and --test, not by the
annotation object's existing `split` field. Annotation objects are unchanged.
Non-annotated CSVs keep the original columns, row order and field values.

Example:
    python3 split_asap_annotations.py \
        --annotations prompt_1_annotation.json \
        --train asap_training_selected.csv \
        --test asap_test_annotation_selected.csv \
        --prompt-id 1 --output-dir P1_annotation_split

An essay is considered annotated when an object for its ID exists in the JSON,
regardless of whether that object's human-review status is complete.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def canonical_id(value):
    s = str(value).strip() if value is not None else ''
    if not s:
        raise ValueError('Missing essay_id')
    try:
        from decimal import Decimal, InvalidOperation
        v = Decimal(s)
        if not v.is_finite() or v != v.to_integral_value():
            raise ValueError(f'Non-integer essay_id: {value!r}')
        return str(int(v))
    except InvalidOperation as exc:
        raise ValueError(f'Non-numeric essay_id: {value!r}') from exc


def load_csv(path, label):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields or 'essay_id' not in fields:
            raise ValueError(f'{label} needs an essay_id column: {path}')
        rows = list(reader)
    ids = []
    for row in rows:
        ids.append(canonical_id(row['essay_id']))
    duplicates = [k for k, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f'{label} has duplicate essay_ids: {duplicates[:20]}')
    return fields, rows, ids


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--annotations', type=Path, required=True, help='Annotated essay JSON array')
    ap.add_argument('--train', type=Path, required=True, help='Selected training essays CSV')
    ap.add_argument('--test', type=Path, required=True, help='Selected test essays CSV')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--prompt-id', type=int, default=None, help='Optional expected prompt ID, e.g. 1')
    args = ap.parse_args()

    with args.annotations.open('r', encoding='utf-8-sig') as f:
        annotations = json.load(f)
    if not isinstance(annotations, list):
        raise ValueError('Annotation JSON must be a top-level array of essay objects')
    by_id = {}
    for obj in annotations:
        if not isinstance(obj, dict) or 'essay_id' not in obj:
            raise ValueError('Every annotation must be an object containing essay_id')
        key = canonical_id(obj['essay_id'])
        if key in by_id:
            raise ValueError(f'Duplicate annotation essay_id: {key}')
        by_id[key] = obj
        if args.prompt_id is not None and 'prompt_id' in obj and str(obj['prompt_id']) != str(args.prompt_id):
            raise ValueError(f'Annotation {key} has prompt_id={obj["prompt_id"]}, expected {args.prompt_id}')

    train_fields, train_rows, train_ids = load_csv(args.train, 'Training CSV')
    test_fields, test_rows, test_ids = load_csv(args.test, 'Test CSV')
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f'Train/test selected CSVs overlap in essay_id: {sorted(overlap)[:20]}')

    if args.prompt_id is not None:
        for label, rows in [('Training CSV', train_rows), ('Test CSV', test_rows)]:
            for row in rows:
                for column in ('essay_set', 'prompt_id'):
                    if row.get(column) not in (None, '') and str(int(float(row[column]))) != str(args.prompt_id):
                        raise ValueError(f'{label} essay {row["essay_id"]} has {column}={row[column]}, expected {args.prompt_id}')

    # Fail on discrepancies instead of silently combining incompatible records.
    for label, rows in [('training', train_rows), ('test', test_rows)]:
        for row in rows:
            obj = by_id.get(canonical_id(row['essay_id']))
            if obj is None:
                continue
            if 'essay' in row and 'essay_text' in obj and row['essay'] != obj['essay_text']:
                raise ValueError(f'{label} essay {row["essay_id"]}: annotation essay_text differs from CSV essay')
            if row.get('organization') not in ('', None) and obj.get('gold_score') is not None:
                from decimal import Decimal
                if Decimal(str(row['organization'])) != Decimal(str(obj['gold_score'])):
                    raise ValueError(f'{label} essay {row["essay_id"]}: annotation gold_score differs from CSV organization')

    # Keep the selection files' row ordering in all four outputs.
    train_ann = [by_id[k] for k in train_ids if k in by_id]
    test_ann = [by_id[k] for k in test_ids if k in by_id]
    train_non = [r for r, k in zip(train_rows, train_ids) if k not in by_id]
    test_non = [r for r, k in zip(test_rows, test_ids) if k not in by_id]
    extras = sorted(set(by_id) - set(train_ids) - set(test_ids), key=int)
    extra_annotations = [obj for obj in annotations if canonical_id(obj['essay_id']) in set(extras)]
    split_warnings = []
    for label, records in [('train', train_ann), ('test', test_ann)]:
        for obj in records:
            value = obj.get('split')
            if value and value not in (label, f'source_{label}', f'target_{label}'):
                split_warnings.append({'essay_id': obj['essay_id'], 'output': label, 'existing_annotation_split': value})

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'train_annotated.json', train_ann)
    write_json(out / 'test_annotated.json', test_ann)
    write_json(out / 'annotations_outside_selection.json', extra_annotations)
    write_csv(out / 'train_non_annotated.csv', train_fields, train_non)
    write_csv(out / 'test_non_annotated.csv', test_fields, test_non)
    summary = {
        'prompt_id': args.prompt_id,
        'total_annotation_objects': len(annotations),
        'train_selected': len(train_rows), 'train_annotated': len(train_ann), 'train_non_annotated': len(train_non),
        'test_selected': len(test_rows), 'test_annotated': len(test_ann), 'test_non_annotated': len(test_non),
        'annotations_not_in_either_selection_count': len(extras),
        'annotations_not_in_either_selection_ids': extras,
        'annotation_split_field_mismatch_count': len(split_warnings),
        'annotation_split_field_mismatches': split_warnings,
        'note': 'Annotation presence is based on JSON essay_id, not human verification status. Existing annotation objects remain unchanged.'
    }
    write_json(out / 'split_summary.json', summary)
    for key in ('train_selected', 'train_annotated', 'train_non_annotated', 'test_selected', 'test_annotated', 'test_non_annotated', 'annotations_not_in_either_selection_count', 'annotation_split_field_mismatch_count'):
        print(f'{key}: {summary[key]}')
    print(f'Files saved to: {out.resolve()}')


if __name__ == '__main__':
    main()

# python3 split_asap_annotations.py \
#   --annotations separated_prompts/P8/P8_annotation.json \
#   --train P8_training_32shot_annotation/asap_training_selected.csv \
#   --test P8_test_annotation_essays/asap_test_annotation_selected.csv \
#   --prompt-id 8 \
#   --output-dir P8