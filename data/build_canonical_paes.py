#!/usr/bin/env python3
"""Build shared PAES-text / ASAP-score data and annotation inputs. Requires pandas."""
import argparse, csv, hashlib, io, json, math
from pathlib import Path
import pandas as pd

TRAITS = ['overall','content','organization','word_choice','sentence_fluency','conventions','prompt_adherence','language','narrativity','style','voice']
COLS = ['essay_id','essay_set','essay',*TRAITS,'target']

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def integer(x):
    n = float(x)
    if not math.isfinite(n) or not n.is_integer(): raise ValueError(f'Invalid ID: {x!r}')
    return int(n)

def score(x):
    if pd.isna(x) or str(x).strip().lower() in ('','nan','none','null','na'): return None
    n = float(x)
    if not math.isfinite(n): raise ValueError(f'Invalid score: {x!r}')
    return int(n) if n.is_integer() else n

def digest(text): return hashlib.sha256(text.encode('utf-8')).hexdigest()

def read_asap(path):
    # The supplied ASAP export has one physical line per essay. Quarantine only
    # the two known malformed rows, before standard pandas quotation handling.
    with path.open(encoding='utf-8-sig', newline='') as f:
        header = next(f); kept = [header]; expected = []; bad = []
        for line in f:
            if not line.strip(): continue
            eid = integer(line.split('\t',1)[0])
            if line.count('\t') != len(COLS)-1:
                if eid not in (10534,10535): raise ValueError(f'Unexpected malformed ASAP row {eid}; inspect source')
                bad.append(eid); continue
            expected.append(eid); kept.append(line)
    df = pd.read_csv(io.StringIO(''.join(kept)), sep='\t', dtype=str, keep_default_na=False)
    if list(df.columns) != COLS: raise ValueError('Unexpected ASAP columns')
    if [integer(x) for x in df.essay_id] != expected: raise ValueError('ASAP parser changed record boundaries')
    if len(set(expected)) != len(expected): raise ValueError('Duplicate ASAP IDs')
    return {integer(r['essay_id']):r for r in df.to_dict('records')}, bad

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paes-dir',type=Path,required=True)
    p.add_argument('--asap',type=Path,required=True)
    p.add_argument('--ids',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('.'))
    p.add_argument('--trait',choices=TRAITS,default='organization')
    p.add_argument('--allow-known-damaged',action='store_true',help='Retain PAES essays 10534/10535 with all ASAP scores missing; no score imputation')
    a=p.parse_args(); root=a.output_dir; processed=root/'processed'
    asap,bad=read_asap(a.asap)
    paes={}; splits={}; differences=[]; missing=[]; overall_differences=[]; rows=[]
    origins={}; paes_overall={}; conflicts=[]; fallback_sources={}; fold_coverage={}
    fold_counts={}
    # Read own-prompt test files first; source copies provide membership and fallback text.
    for phase in ('test','source'):
      for heldout in range(1,9):
        fold=str(heldout)
        if phase=='test': splits[fold]={}
        seen=set().union(*map(set,splits[fold].values()))
        for split in (('test',) if phase=='test' else ('train','dev')):
            path=a.paes_dir/fold/f'{split}.tsv'
            df=pd.read_csv(path,sep='\t',dtype=str,keep_default_na=False,encoding='utf-8-sig')
            if not {'essay_id','essay_set','essay','domain1_score'} <= set(df.columns): raise ValueError(f'Missing PAES columns: {path}')
            splits[fold][split]=[]
            for r in df.to_dict('records'):
                eid,pid=integer(r['essay_id']),integer(r['essay_set']); text=r['essay']
                if eid in seen: raise ValueError(f'Duplicate PAES ID within fold {fold}: {eid} ({path})')
                if (pid==heldout)!=(split=='test'): raise ValueError(f'Unexpected prompt {pid} in fold {fold} {split}: {eid}')
                if not isinstance(text,str) or not text.strip(): raise ValueError(f'Empty PAES text: {eid}')
                seen.add(eid); splits[fold][split].append(eid)
                if eid in paes:
                    prior=paes[eid]
                    if prior['essay_set']!=pid: raise ValueError(f'Conflicting PAES prompt for {eid}: {origins[eid]} vs {path}')
                    fields=[]
                    if prior['essay']!=text: fields.append('essay')
                    if paes_overall[eid]!=score(r['domain1_score']): fields.append('domain1_score')
                    if fields:
                        conflicts.append({'essay_id':eid,'canonical_file':origins[eid],'other_file':str(path),'fields':fields,'canonical_text_hash':digest(prior['essay']),'other_text_hash':digest(text),'canonical_overall':paes_overall[eid],'other_overall':score(r['domain1_score'])})
                    continue
                if phase!='test':
                    fallback_sources[str(eid)]={'prompt_id':pid,'canonical_file':str(path),'reason':'absent from own-prompt test file'}
                src=asap.get(eid)
                if src is None:
                    missing.append(eid)
                    if eid not in bad or not a.allow_known_damaged: raise ValueError(f'No trustworthy ASAP score row for {eid}. Known damaged IDs: {bad}; use --allow-known-damaged only to keep those with null scores.')
                else:
                    if integer(src['essay_set'])!=pid: raise ValueError(f'Prompt mismatch: {eid}')
                    if src['essay']!=text: differences.append(eid)
                    if score(src['overall'])!=score(r['domain1_score']): overall_differences.append(eid)
                row={'essay_id':eid,'essay_set':pid,'essay':text,**{k:score(src[k]) if src else None for k in TRAITS},'target':src['target'] if src else None}
                paes[eid]=row; rows.append(row)
                origins[eid]=str(path); paes_overall[eid]=score(r['domain1_score'])
        fold_counts[fold]={k:len(v) for k,v in splits[fold].items()}
        print(f'PAES held-out {fold}: {fold_counts[fold]}')
    for fold, parts in splits.items():
        fold_ids=set().union(*map(set,parts.values()))
        absent=sorted(set(paes)-fold_ids)
        fold_coverage[fold]={'present_count':len(fold_ids),'missing_count':len(absent),'missing_ids':absent}
        if absent: print(f'WARNING: fold {fold} omits {len(absent)} canonical IDs; original membership preserved')
    dump(processed/'paes_fallback_sources.json',fallback_sources)
    dump(processed/'paes_fold_coverage.json',fold_coverage)
    print(f'Canonical source fallbacks: {len(fallback_sources)}')
    dump(processed/'paes_copy_conflicts.json',conflicts)
    print(f'PAES copy conflicts: {len(conflicts)}; see paes_copy_conflicts.json')
    if any('domain1_score' in c['fields'] and c['essay_id'] not in bad for c in conflicts):
        raise ValueError('PAES overall score conflicts for non-quarantined essays; inspect paes_copy_conflicts.json')
    rows.sort(key=lambda r:r['essay_id'])
    ids=json.loads(a.ids.read_text(encoding='utf-8')); jobs={}; overlaps={}; counts={}
    for name, group in ids.items():
        pid=integer(name.upper().removeprefix('P')); name=f'P{pid}'
        if name in counts: raise ValueError(f'Duplicate prompt group {name}')
        counts[name]={}; selected={}
        for role in ('train','test'):
            chosen=list(dict.fromkeys(integer(x) for x in group[role])); selected[role]=chosen; records=[]
            for order,eid in enumerate(chosen,1):
                if eid not in paes: raise ValueError(f'Selected ID absent from PAES: {eid}')
                row=paes[eid]
                if row['essay_set']!=pid: raise ValueError(f'Selected ID {eid} has wrong prompt')
                if row[a.trait] is None: raise ValueError(f'Selected essay {eid} lacks trustworthy {a.trait} score')
                records.append({'annotation_order':order,'essay_id':eid,'gold_score':row[a.trait], 'prompt_id':pid,'trait':a.trait,'annotation_status':'NOT_ANNOTATED',**row,'essay_text':row['essay']})
            jobs[root/'non_annotated'/name/f'{role}_non_annotated.json']=records; counts[name][role]=len(records)
        if 'all' in group and set(map(integer,group['all'])) != set(selected['train']+selected['test']): raise ValueError(f'Inconsistent all list: {name}')
        overlaps[name]=sorted(set(selected['train']) & set(selected['test']))
    if overall_differences: raise ValueError(f'PAES/ASAP overall score disagreements: {overall_differences}; inspect before using')
    # Use standard TSV quoting. Validate with EXACT current model read_csv options.
    processed.mkdir(parents=True,exist_ok=True)
    out=processed/'canonical_essays.tsv'; tmp=out.with_suffix('.tmp')
    pd.DataFrame(rows,columns=COLS).to_csv(tmp,sep='\t',index=False,quoting=csv.QUOTE_ALL,encoding='utf-8',lineterminator='\n')
    back=pd.read_csv(tmp,sep='\t',low_memory=False)
    if len(back)!=len(rows) or list(back.columns)!=COLS: raise ValueError('Canonical TSV round-trip shape mismatch')
    for loaded,original in zip(back.to_dict('records'),rows):
        if integer(loaded['essay_id'])!=original['essay_id'] or integer(loaded['essay_set'])!=original['essay_set'] or loaded['essay']!=original['essay']: raise ValueError(f'Canonical TSV text/ID round-trip failed: {original["essay_id"]}')
        if any(score(loaded[k])!=original[k] for k in TRAITS): raise ValueError(f'Canonical score round-trip failed: {original["essay_id"]}')
        if (None if pd.isna(loaded['target']) else loaded['target']) != original['target']: raise ValueError(f'Canonical target round-trip failed: {original["essay_id"]}')
    tmp.replace(out)
    for path,records in jobs.items():
        dump(path,records)
        for r in json.loads(path.read_text(encoding='utf-8')):
            assert r['essay']==r['essay_text']==paes[r['essay_id']]['essay']
    dump(processed/'paes_split_ids.json',splits)
    dump(processed/'essay_text_hashes.json',{str(eid):digest(r['essay']) for eid,r in paes.items()})
    report={'canonical_essays':len(rows),'canonical_text_source':'own-prompt test.tsv preferred; otherwise first source copy in ascending fold order, train before dev within fold','fallback_source_count':len(fallback_sources),'fold_coverage':fold_coverage,'paes_copy_conflict_count':len(conflicts),'paes_split_counts':fold_counts,'text_difference_count':len(differences),'text_difference_ids':differences,'quarantined_asap_ids':bad,'paes_ids_without_asap_scores':missing,'asap_ids_not_in_paes':sorted(set(asap)-set(paes)),'annotation_counts':counts,'annotation_role_overlap':overlaps,'tsv_roundtrip_verified':True,'trait':a.trait}
    dump(processed/'validation_report.json',report)
    print(f'Created {len(rows)} canonical essays; {len(differences)} ASAP text differences; annotation counts: {counts}')
    print(f'Quarantined ASAP IDs: {bad}; retained without scores: {missing}. Report: {processed / "validation_report.json"}')

if __name__=='__main__': main()

# python3 build_canonical_paes_v4.py \
#     --paes-dir PAES-data \
#     --asap asap_train_with_all_traits.tsv \
#     --ids essay_ids_by_prompt.json \
#     --output-dir . \
#     --trait organization \
#     --allow-known-damaged
