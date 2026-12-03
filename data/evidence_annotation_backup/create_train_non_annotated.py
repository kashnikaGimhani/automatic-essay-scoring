#!/usr/bin/env python3
"""Create train_non_annotated.json for existing P1..P8 (or prompt_1 / 1) folders.

Example:
    python create_train_non_annotated.py \
      --tsv /path/to/asap_train_with_all_traits.tsv \
      --prompts-root /path/to/prompt_folders

Uses the complement of essay IDs in train_annotated.json,
 test_annotated.json, and optional test_non_annotated.json.
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

TRAIT_COLUMNS = [
    'overall', 'content', 'organization', 'word_choice',
    'sentence_fluency', 'conventions', 'prompt_adherence',
    'language', 'narrativity', 'style', 'voice',
]
INPUT_FILES = ('train_annotated.json', 'test_annotated.json', 'test_non_annotated.json')


def prompt_number(folder_name):
    match = re.fullmatch(r'(?:P|prompt[_ -]?|)([1-8])', folder_name, re.I)
    return int(match.group(1)) if match else None


def get_records(path):
    with path.open('r', encoding='utf-8-sig') as stream:
        data = json.load(stream)
    if isinstance(data, dict):
        for key in ('essays', 'data', 'annotations'):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f'{path} must contain a JSON array of essays')
    return data


def integer_id(value, context):
    if value is None or pd.isna(value):
        raise ValueError(f'Missing essay_id: {context}')
    try:
        n = int(value)
        if str(value).strip() not in (str(n), f'{n}.0'):
            raise ValueError
        return n
    except (ValueError, TypeError):
        raise ValueError(f'Invalid essay_id {value!r}: {context}') from None


def convert_json_value(value):
    """Convert pandas/NumPy scalars and missing values to valid JSON values."""
    if value is None:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def process(tsv_path, root, trait):
    df = pd.read_csv(tsv_path, sep='\t', encoding='utf-8-sig', encoding_errors='replace')
    required = {'essay_id', 'essay_set', 'essay', trait}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'TSV missing required columns: {sorted(missing)}')
    if df['essay_id'].isna().any() or df['essay_id'].duplicated().any():
        raise ValueError('Full TSV has missing or duplicate essay IDs')

    folders = sorted(
        [(prompt_number(p.name), p) for p in root.iterdir()
         if p.is_dir() and prompt_number(p.name) is not None],
        key=lambda item: (item[0], item[1].name)
    )
    if not folders:
        raise ValueError('No existing prompt folders found (expected P1, P2, prompt_1, 1, etc.)')

    for prompt, folder in folders:
        # Both annotated files are required to avoid accidentally leaking held-out essays.
        required_files = [folder / 'train_annotated.json', folder / 'test_annotated.json']
        absent = [p.name for p in required_files if not p.is_file()]
        if absent:
            print(f'[SKIP] {folder.name}: missing required files: {", ".join(absent)}')
            continue

        selected = df.loc[df['essay_set'] == prompt]
        if selected.empty:
            print(f'[SKIP] {folder.name}: no TSV essays for prompt {prompt}')
            continue
        available_ids = set(int(x) for x in selected['essay_id'])
        excluded = set()
        per_file = {}
        for filename in INPUT_FILES:
            path = folder / filename
            if not path.is_file():
                continue
            ids = set()
            for idx, record in enumerate(get_records(path)):
                if not isinstance(record, dict) or 'essay_id' not in record:
                    raise ValueError(f'{path} record {idx} has no essay_id')
                if 'prompt_id' in record and record['prompt_id'] is not None:
                    if int(record['prompt_id']) != prompt:
                        raise ValueError(f'{path}: essay {record["essay_id"]} has wrong prompt_id')
                if 'essay_set' in record and record['essay_set'] is not None:
                    if int(record['essay_set']) != prompt:
                        raise ValueError(f'{path}: essay {record["essay_id"]} has wrong essay_set')
                ids.add(integer_id(record['essay_id'], str(path)))
            unknown = ids - available_ids
            if unknown:
                print(f'  [WARN] {folder.name}/{filename}: {len(unknown)} IDs absent from full TSV prompt {prompt}; examples {sorted(unknown)[:5]}')
            excluded.update(ids)
            per_file[filename] = len(ids)

        remaining = selected.loc[~selected['essay_id'].isin(excluded)]
        result = []
        for order, (_, row) in enumerate(remaining.iterrows(), start=1):
            gold = convert_json_value(row[trait])
            if gold is None:
                # Preserve missing scores as null rather than inventing a label.
                print(f'  [WARN] {folder.name}: essay {row["essay_id"]} has no {trait} score')
            record = {
                'annotation_order': order,
                'essay_id': int(row['essay_id']),
                'gold_score': gold,
                'prompt_id': prompt,
                'trait': trait,
                'annotation_status': 'NOT_ANNOTATED',
                'essay_set': prompt,
                'essay': convert_json_value(row['essay']),
            }
            for column in TRAIT_COLUMNS:
                record[column] = convert_json_value(row[column]) if column in df else None
            # Keep original target as a string (as in reference JSON).
            record['target'] = convert_json_value(row['target']) if 'target' in df else None
            record['essay_text'] = convert_json_value(row['essay'])
            result.append(record)

        output = folder / 'train_non_annotated.json'
        # Verify complete exclusion and exact row accounting before writing.
        assert not ({r['essay_id'] for r in result} & excluded)
        assert len(result) + len(available_ids & excluded) == len(selected)
        with output.open('w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        print(f'[OK] {folder.name}: TSV={len(selected)}, excluded={len(available_ids & excluded)}, '
              f'written={len(result)} -> {output} | exclusion sources={per_file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tsv', type=Path, required=True, help='Full ASAP++ TSV path')
    parser.add_argument('--prompts-root', type=Path, required=True, help='Parent directory containing prompt folders')
    parser.add_argument('--trait', default='organization', help='Trait column to use as gold_score (default: organization)')
    args = parser.parse_args()
    if not args.tsv.is_file():
        parser.error(f'TSV not found: {args.tsv}')
    if not args.prompts_root.is_dir():
        parser.error(f'Prompt folder root not found: {args.prompts_root}')
    process(args.tsv, args.prompts_root, args.trait)

if __name__ == '__main__':
    main()

# python3 create_train_non_annotated.py \
#       --tsv asap_train_with_all_traits.tsv \
#       --prompts-root evidence_annotation \
#       --trait organization