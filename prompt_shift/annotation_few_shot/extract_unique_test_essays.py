#!/usr/bin/env python3
"""Extract unique held-out test essays for annotation across repeat seeds.

Compatible with create_data_splits.py (target_splits_v3): a single common
heldout_<prompt>/test.tsv is shared by all seeds. Also accepts older layouts
where tests live in seed_*/test.tsv or repeat_*/test.tsv and reports whether
they actually match. It NEVER changes original splits.

Example:
    python3 extract_unique_test_essays.py --root target_splits_v3 --heldout 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd


def args_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True, help='Parent folder containing heldout_<id>/')
    ap.add_argument('--heldout', nargs='+', default=['2'], help='Held-out prompt IDs or all')
    ap.add_argument('--seeds', nargs='+', default=['12','22','32','42','52'], help='Expected seed directory suffixes')
    ap.add_argument('--id-col', default='essay_id')
    ap.add_argument('--out', type=Path, default=None, help='Output parent (default: ROOT/unique_annotation_sets)')
    ap.add_argument('--strict', action='store_true', help='Error if any per-seed test sets differ or expected seed directory missing')
    return ap.parse_args()


def load(path: Path, id_col: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep='\t', dtype={id_col: str})
    if id_col not in df.columns:
        raise ValueError(f'{path}: missing {id_col!r}')
    if df[id_col].isna().any() or (df[id_col].str.strip() == '').any():
        raise ValueError(f'{path}: blank test essay IDs')
    if df[id_col].duplicated().any():
        raise ValueError(f'{path}: duplicate IDs, e.g. {df.loc[df[id_col].duplicated(),id_col].iloc[0]}')
    return df


def first_nonempty(row, cols):
    for c in cols:
        if c in row and pd.notna(row[c]):
            return row[c]
    return None


def process(heldout: Path, seeds: list[str], output: Path, id_col: str, strict: bool) -> None:
    common = heldout / 'test.tsv'
    discovered = {}
    missing_dirs = []
    for seed in seeds:
        sd = heldout / f'seed_{seed}'
        if not sd.is_dir():
            # Older scripts used repeat_01, repeat_02 ... ; don't confuse these with numbered seeds.
            missing_dirs.append(str(sd))
        if (sd / 'test.tsv').is_file():
            discovered[f'seed_{seed}'] = sd / 'test.tsv'
    # Also inspect arbitrary seed/repeat tests so nonstandard runs are not silently omitted.
    for pattern in ('seed_*/test.tsv', 'repeat_*/test.tsv'):
        for f in sorted(heldout.glob(pattern)):
            discovered.setdefault(f.parent.name, f)
    if common.is_file():
        discovered = {'common': common, **discovered}
    if not discovered:
        raise FileNotFoundError(f'No test.tsv found in {heldout} or seed/repeat subfolders')
    if strict and missing_dirs and not common.is_file():
        raise RuntimeError('Missing expected seed directories: ' + ', '.join(missing_dirs))
    if missing_dirs:
        print(f'NOTE: {len(missing_dirs)} expected seed directories not found (ignored when common test.tsv exists).')

    frames = {name: load(path, id_col) for name, path in discovered.items()}
    baseline_name = 'common' if 'common' in frames else next(iter(frames))
    baseline_ids = set(frames[baseline_name][id_col])
    comparisons = {}
    for name, frame in frames.items():
        ids = set(frame[id_col])
        comparisons[name] = {'file': str(discovered[name]),'count':len(ids),
                             'same_as_reference': ids == baseline_ids,
                             'only_in_this_test_count':len(ids - baseline_ids),
                             'missing_from_this_test_count':len(baseline_ids - ids)}
    mismatch = any(not v['same_as_reference'] for v in comparisons.values())
    if mismatch and strict:
        raise RuntimeError('Test sets differ between seeds; rerun without --strict for a union and discrepancy report.')

    # Union once per essay_id. If differences arise, use the original row from the first available file.
    ordered_frames = list(frames.items())
    merged = pd.concat([f.assign(_test_source=name) for name, f in ordered_frames], ignore_index=True, sort=False)
    unique = merged.drop_duplicates(subset=[id_col], keep='first').copy()
    membership = {}
    for name, frame in frames.items():
        for essay_id in frame[id_col]:
            membership.setdefault(str(essay_id), []).append(name)
    unique['test_sources'] = unique[id_col].map(lambda eid: ','.join(membership[str(eid)]))
    unique['n_test_sources'] = unique[id_col].map(lambda eid: len(membership[str(eid)]))
    unique = unique.drop(columns=['_test_source'])

    # For direct data ingestion, emit one file with original columns unchanged.
    original_cols = list(frames[baseline_name].columns)
    selected_columns = [c for c in original_cols if c in unique.columns]
    pure = unique[selected_columns]
    output.mkdir(parents=True, exist_ok=True)
    pure.to_csv(output / 'unique_test_essays.tsv', sep='\t', index=False)
    pure.to_csv(output / 'unique_test_essays.csv', index=False)
    manifest_cols = [id_col,'test_sources','n_test_sources']
    for col in ('organization', 'overall', 'target', 'essay_set'):
        if col in unique.columns and col not in manifest_cols:
            manifest_cols.append(col)
    unique[manifest_cols].to_csv(output / 'test_annotation_manifest.csv', index=False)
    summary = {
        'heldout_prompt': heldout.name,
        'reference_test': baseline_name,
        'expected_seeds':seeds,
        'unique_test_count':len(pure),
        'all_test_sets_identical':not mismatch,
        'test_sources':comparisons,
        'warning': 'Test splits differ; unique output is a UNION, not a single common evaluation set. Keep original per-run test assignments.' if mismatch else None,
    }
    (output / 'test_split_summary.json').write_text(json.dumps(summary, indent=2),encoding='utf-8')
    print(f'\n{heldout.name}: {len(pure)} unique test essays')
    print('All test sets identical:',not mismatch)
    if mismatch:
        print('WARNING: Test IDs differ across sources; output contains their union.')
    print('Saved:', output / 'unique_test_essays.tsv')
    print('Saved:', output / 'test_annotation_manifest.csv')


def main():
    a=args_parser(); root=a.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Root directory not found: {root}')
    out=(a.out or root/'unique_annotation_sets').expanduser().resolve()
    heldouts = sorted(root.glob('heldout_*')) if a.heldout == ['all'] else [root/f'heldout_{h}' for h in a.heldout]
    for h in heldouts:
        if not h.is_dir():
            raise FileNotFoundError(f'Heldout directory not found: {h}')
        process(h, a.seeds, out / h.name / 'test', a.id_col, a.strict)

if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print('ERROR:',e,file=sys.stderr)
        sys.exit(1)

# python3 extract_unique_test_essays.py \
#   --root target_splits_v3 \
#   --heldout 1