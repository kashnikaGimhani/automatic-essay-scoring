#!/usr/bin/env python3
"""Extract unique essays from the existing target_splits_v3 nested few-shot/dev TSVs.

Does not regenerate or alter the original splits.

Examples:
  python extract_unique_fewshot_essays.py --root target_splits_v3 --heldout 2
  python extract_unique_fewshot_essays.py --root target_splits_v3 --heldout 2 --k 8 16 32 64
  python extract_unique_fewshot_essays.py --root target_splits_v3 --heldout all --k 8 16 32 64 128

Outputs for each heldout_N:
  seed_12/fewshot_new_8.tsv ... fewshot_new_64.tsv  # newly added at this K
  seed_12/dev_new_8.tsv ... dev_new_64.tsv
  seed_12/fewshot_unique_64.tsv ...             # cumulative within seed
  seed_12/dev_unique_64.tsv ...
  union_fewshot_k8.tsv ... union_fewshot_k64.tsv # deduplicated across seeds at each K
  union_dev_k8.tsv ... union_dev_k64.tsv
  union_fewshot_all.tsv, union_dev_all.tsv     # deduplicated at largest requested K
  union_all_roles.tsv                          # deduplicated train + dev, NOT a train set
  essay_membership.csv                         # membership in each seed/K/role
  annotation_priority.csv                      # one row per essay, ordered by first K / role
  counts_summary.csv
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd


def args_parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, help='Directory containing heldout_1/, heldout_2/, etc.')
    p.add_argument('--heldout', nargs='+', default=['all'], help='Prompt IDs such as 1 2, or all')
    p.add_argument('--k', nargs='+', type=int, default=[8, 16, 32, 64, 128])
    p.add_argument('--seeds', nargs='+', type=int, default=None, help='Default: discover seed_* directories')
    p.add_argument('--id-col', default='essay_id')
    p.add_argument('--out', type=Path, default=None, help='Default: <root>/unique_annotation_sets')
    return p.parse_args()


def normal_id(val):
    val = str(val).strip()
    if not val or val.lower() in {'nan','none'}:
        raise ValueError('Missing essay ID')
    return val


def read_tsv(path, id_col):
    if not path.is_file():
        raise FileNotFoundError(f'Missing file: {path}')
    df = pd.read_csv(path, sep='\t', dtype={id_col: 'string'})
    if id_col not in df.columns:
        raise ValueError(f'{id_col} absent in {path}')
    df[id_col] = df[id_col].map(normal_id)
    if df[id_col].duplicated().any():
        raise ValueError(f'Duplicate essay IDs inside {path}: {df.loc[df[id_col].duplicated(),id_col].tolist()[:5]}')
    return df


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep='\t', index=False)


def main():
    a = args_parse()
    root = a.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f'Root not found: {root}')
    output = (a.out or root / 'unique_annotation_sets').expanduser().resolve()
    ks = sorted(set(a.k))
    if not ks or ks[0] <= 0:
        raise SystemExit('K must be positive')
    if a.heldout == ['all']:
        heldouts = sorted((x for x in root.glob('heldout_*') if x.is_dir()), key=lambda x: x.name)
    else:
        heldouts = [root / f'heldout_{p}' for p in a.heldout]

    for prompt_dir in heldouts:
        if not prompt_dir.is_dir():
            raise FileNotFoundError(prompt_dir)
        dest = output / prompt_dir.name
        seeds = ([prompt_dir / f'seed_{s}' for s in a.seeds] if a.seeds is not None
                 else sorted((x for x in prompt_dir.glob('seed_*') if x.is_dir()), key=lambda x: int(x.name.split('_')[-1])))
        if not seeds:
            raise ValueError(f'No seed directories in {prompt_dir}')

        # Canonical row content comes from the original TSV, never fabricated.
        canonical = {}
        memberships = []
        summaries = []
        unions = {role: {k: [] for k in ks} for role in ('fewshot','dev')}
        seed_largest = {role: {} for role in ('fewshot', 'dev')}
        all_columns = None
        for seed_dir in seeds:
            if not seed_dir.is_dir():
                raise FileNotFoundError(seed_dir)
            seed = seed_dir.name
            final_ids = {}
            for role in ('fewshot', 'dev'):
                prev = set()
                for k in ks:
                    df = read_tsv(seed_dir / f'{role}_{k}.tsv', a.id_col)
                    if all_columns is None:
                        all_columns = list(df.columns)
                    if set(df.columns) != set(all_columns):
                        raise ValueError(f'Column mismatch in {seed_dir}/{role}_{k}.tsv')
                    current = set(df[a.id_col])
                    if not prev.issubset(current):
                        raise ValueError(f'NON-NESTED: {seed}/{role}_{k} loses {sorted(prev-current)[:5]}')
                    if len(df) != k:
                        raise ValueError(f'Expected {k} essays in {seed}/{role}_{k}, found {len(df)}')
                    added = df.loc[~df[a.id_col].isin(prev)].copy()
                    save(added, dest / seed / f'{role}_new_{k}.tsv')
                    save(df, dest / seed / f'{role}_unique_{k}.tsv')
                    summaries.append({'seed':seed,'role':role,'k':k,'total_at_k':len(df),'new_at_k':len(added)})
                    for _,row in df.iterrows():
                        essay_id = row[a.id_col]
                        if essay_id in canonical:
                            # Verify no score/text mismatches for the same ID.
                            existing = canonical[essay_id]
                            for field in ('essay','organization','essay_set'):
                                if field in df.columns and str(existing.get(field,'')) != str(row[field]):
                                    raise ValueError(f'Conflicting {field} for essay_id={essay_id}')
                        else:
                            canonical[essay_id] = row.to_dict()
                        memberships.append({'essay_id':essay_id,'seed':seed,'role':role,'k':k,
                                            'first_k_in_seed_role': k if essay_id not in prev else None,
                                            'new_at_this_k':essay_id not in prev})
                    unions[role][k].extend(df[a.id_col].tolist())
                    prev = current
                final_ids[role] = prev
                seed_largest[role][seed] = prev
            common = final_ids['fewshot'] & final_ids['dev']
            if common:
                raise ValueError(f'Fewshot/dev overlap WITHIN {seed}: {sorted(common)[:10]}')

        def ids_to_df(ids):
            return pd.DataFrame([canonical[i] for i in ids], columns=all_columns) if ids else pd.DataFrame(columns=all_columns)
        union_final = {}
        for role in ('fewshot','dev'):
            for k in ks:
                ordered = list(dict.fromkeys(unions[role][k]))
                save(ids_to_df(ordered), dest / f'union_{role}_k{k}.tsv')
                summaries.append({'seed':'ALL_SEEDS','role':role,'k':k,'total_at_k':len(ordered),'new_at_k':''})
                if k == ks[-1]:
                    union_final[role] = ordered
                    save(ids_to_df(ordered), dest / f'union_{role}_all.tsv')

        both_ids = list(dict.fromkeys(union_final['fewshot']+union_final['dev']))
        save(ids_to_df(both_ids), dest / 'union_all_roles.tsv')
        md = pd.DataFrame(memberships)
        md.to_csv(dest / 'essay_membership.csv', index=False)
        roles_by_id = {}
        for _,r in md.iterrows():
            roles_by_id.setdefault(r['essay_id'], {'train':set(),'dev':set(),'ks_train':set(),'ks_dev':set()})
            d = roles_by_id[r['essay_id']]
            if r['role'] == 'fewshot':
                d['train'].add(r['seed'])
                if r['new_at_this_k']: d['ks_train'].add(int(r['k']))
            else:
                d['dev'].add(r['seed'])
                if r['new_at_this_k']: d['ks_dev'].add(int(r['k']))
        priority=[]
        for i in both_ids:
            d=roles_by_id[i]
            first_train=min(d['ks_train']) if d['ks_train'] else None
            first_dev=min(d['ks_dev']) if d['ks_dev'] else None
            first=min(x for x in (first_train,first_dev) if x is not None)
            row={'essay_id':i,'first_k_any_role':first,'first_k_fewshot':first_train,'first_k_dev':first_dev,
                 'fewshot_seeds':','.join(sorted(d['train'])),'dev_seeds':','.join(sorted(d['dev'])),
                 'appears_in_both_roles_across_seeds':bool(d['train'] and d['dev'])}
            for extra in ('organization','overall','target','essay_set'):
                if extra in canonical[i]: row[extra]=canonical[i][extra]
            priority.append(row)
        pr=pd.DataFrame(priority).sort_values(['first_k_any_role','essay_id'],kind='stable')
        pr.to_csv(dest/'annotation_priority.csv',index=False)
        pd.DataFrame(summaries).to_csv(dest/'counts_summary.csv',index=False)
        cross=sum(bool(d['train'] and d['dev']) for d in roles_by_id.values())
        print(f'{prompt_dir.name}: {len(seeds)} seeds, K={ks}; '
              f'unique fewshot={len(union_final["fewshot"])}, dev={len(union_final["dev"])}, '
              f'combined={len(both_ids)}, train/dev cross-seed roles={cross}; output={dest}')
        print('  Note: union_all_roles.tsv is an ANNOTATION list only; NEVER use it directly for training.')


if __name__ == '__main__':
    main()

# python3 extract_unique_fewshot_essays.py \
#   --root target_splits_v3 \
#   --heldout 8 \
#   --k 8 16 32 64
