#!/usr/bin/env python3
"""Extract original ASAP essays for an Organization test-annotation manifest.

Example:
    python3 extract_asap_test_annotation_essays.py \
      --manifest organization_test_annotation_manifest.csv \
      --asap asap_train_with_all_traits.tsv \
      --output-dir P2_test_annotation_essays

Outputs:
  asap_test_annotation_selected.csv / .tsv : original ASAP records with annotation metadata
  asap_test_annotation_manifest.csv       : input manifest, original essay and verification
  extraction_summary.json                : counts and checks

The script NEVER samples new essays or changes original gold labels.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', type=Path, required=True, help='Balanced test annotation manifest CSV')
    p.add_argument('--asap', type=Path, required=True, help='Original ASAP TSV file')
    p.add_argument('--output-dir', type=Path, default=Path('P2_test_annotation_essays'))
    p.add_argument('--prompt-id', type=int, default=2)
    p.add_argument('--trait', default='organization')
    return p.parse_args()


def normalize_ids(frame: pd.DataFrame, label: str):
    if 'essay_id' not in frame.columns:
        raise ValueError(f'{label}: missing required essay_id column')
    ids = pd.to_numeric(frame['essay_id'], errors='coerce')
    if ids.isna().any() or not (ids == ids.astype('int64')).all():
        raise ValueError(f'{label}: essay_id contains missing/non-integer values')
    frame = frame.copy()
    frame['essay_id'] = ids.astype('int64')
    duplicate = frame.loc[frame.duplicated('essay_id'), 'essay_id'].tolist()
    if duplicate:
        raise ValueError(f'{label}: duplicate essay_id values: {duplicate[:20]}')
    return frame


def main():
    a = parse_args()
    manifest = normalize_ids(pd.read_csv(a.manifest), 'manifest')
    source = normalize_ids(pd.read_csv(a.asap, sep='\t'), 'original ASAP file')
    if 'essay' not in source.columns or 'essay_set' not in source.columns or a.trait not in source.columns:
        raise ValueError(f'Original ASAP file must have essay, essay_set, and {a.trait} columns')
    if 'annotation_order' in manifest.columns:
        if manifest['annotation_order'].isna().any() or manifest['annotation_order'].duplicated().any():
            raise ValueError('annotation_order contains missing or duplicate values')
        manifest = manifest.sort_values('annotation_order', kind='stable')

    selected = source.set_index('essay_id').reindex(manifest['essay_id'].tolist())
    missing = selected.index[selected['essay'].isna()].tolist()
    if missing:
        raise ValueError(f'{len(missing)} essay IDs not found in ASAP (or essay text missing): {missing[:30]}')
    selected = selected.reset_index()
    if selected['essay'].astype(str).str.strip().eq('').any():
        raise ValueError('Blank essay text found in extracted essays')

    original_prompt = pd.to_numeric(selected['essay_set'], errors='coerce')
    bad_prompt = selected.loc[original_prompt != a.prompt_id, 'essay_id'].tolist()
    if bad_prompt:
        raise ValueError(f'Essay IDs not belonging to prompt {a.prompt_id}: {bad_prompt[:30]}')
    if 'prompt_id' in manifest.columns:
        bad = manifest.loc[pd.to_numeric(manifest['prompt_id'], errors='coerce') != a.prompt_id, 'essay_id'].tolist()
        if bad:
            raise ValueError(f'Manifest prompt mismatch for essays {bad[:30]}')
    if 'trait' in manifest.columns:
        bad = manifest.loc[manifest['trait'].str.lower().ne(a.trait.lower()), 'essay_id'].tolist()
        if bad:
            raise ValueError(f'Manifest trait mismatch for essays {bad[:30]}')
    if 'gold_score' in manifest.columns:
        gold = pd.to_numeric(manifest['gold_score'], errors='coerce').to_numpy()
        original = pd.to_numeric(selected[a.trait], errors='coerce').to_numpy()
        mismatches = selected.loc[(pd.isna(gold) | pd.isna(original) | (gold != original)), 'essay_id'].tolist()
        if mismatches:
            raise ValueError(f'Organization score mismatches for essays {mismatches[:30]}')

    # Include manifest fields and preserve all original ASAP columns; avoid duplicate column names.
    meta_cols = [c for c in manifest.columns if c != 'essay_id' and c not in source.columns]
    combined = pd.concat([manifest[['essay_id'] + meta_cols].reset_index(drop=True),
                          selected.drop(columns=['essay_id']).reset_index(drop=True)], axis=1)
    if 'gold_score' in manifest and 'gold_score' not in combined:
        combined.insert(1, 'gold_score', manifest['gold_score'].to_numpy())
    if 'annotation_order' in combined:
        first = ['annotation_order', 'essay_id']
        if 'gold_score' in combined: first += ['gold_score']
        combined = combined[first + [c for c in combined.columns if c not in first]]

    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out/'asap_test_annotation_selected.csv', index=False)
    combined.to_csv(out/'asap_test_annotation_selected.tsv', sep='\t', index=False)

    tracking = manifest.copy()
    tracking['essay'] = selected['essay'].values
    tracking['verified_original_organization'] = selected[a.trait].values
    tracking.to_csv(out/'asap_test_annotation_manifest.csv', index=False)

    distributions = selected[a.trait].value_counts(dropna=False).sort_index()
    summary = {
        'source_manifest': str(a.manifest), 'source_asap': str(a.asap),
        'prompt_id': a.prompt_id, 'trait': a.trait,
        'n_unique_selected': int(len(combined)),
        'n_missing_essay_ids': 0, 'n_score_mismatches': 0,
        'organization_distribution': {str(int(k)) if pd.notna(k) and float(k).is_integer() else str(k):int(v)
                                      for k,v in distributions.items()},
        'output_files': ['asap_test_annotation_selected.csv', 'asap_test_annotation_selected.tsv',
                         'asap_test_annotation_manifest.csv', 'extraction_summary.json']
    }
    (out/'extraction_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Extracted {len(combined)} unique prompt-{a.prompt_id} test essays')
    print(f'{a.trait} score distribution: {summary["organization_distribution"]}')
    print(f'Output: {out.resolve()}')


if __name__ == '__main__':
    main()

# python3 extract_asap_test_annotation_essays.py \
#       --manifest target_splits_v3/unique_annotation_sets/heldout_2/organization_test_annotation/organization_test_annotation_manifest.csv \
#       --asap ../data/asap_train_with_all_traits.tsv \
#       --prompt-id 2 \
#       --output-dir P2_test_annotation_essays