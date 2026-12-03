#!/usr/bin/env python3
"""Standalone V39 PAES repair and audit; no model, GPU or utils.py required."""
import argparse, json, logging, math, re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

def norm_id(value):
    try: return str(int(float(value)))
    except (ValueError,TypeError): return str(value).strip()


def jdump(obj,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    def sanitize(x):
        if isinstance(x,dict):return {str(k):sanitize(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [sanitize(v) for v in x]
        if isinstance(x,np.generic):return sanitize(x.item())
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    with open(path,'w',encoding='utf-8') as f:json.dump(sanitize(obj),f,indent=2,ensure_ascii=False)


def score_float(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None


def eq_field(a,b):
    if (a is None or (isinstance(a,float) and math.isnan(a))) and (b is None or (isinstance(b,float) and math.isnan(b))):return True
    af,bf=score_float(a),score_float(b)
    if af is not None and bf is not None:return abs(af-bf)<1e-5
    return str(a)==str(b)


# CTS arrange_data.py: raw PAES scores are not ASAP++ trait labels for P1-P6.
REPAIR_IDS = {'10534', '10535'}
CTS_RAW_TRAITS = {
    '7': ('content','organization','style','conventions'),
    '8': ('content','organization','voice','word_choice','sentence_fluency','conventions'),
}
CTS_ATTRIBUTE_TRAITS = ('overall','content','prompt_adherence','language','narrativity')


def read_literal_tsv(path, sep='\t', repair_ids=(), encodings=('utf-8-sig',)):
    """CTS reads physical lines and splits on tabs; essay quotes are literal."""
    path=Path(path)
    for encoding in encodings:
        try:
            with path.open(encoding=encoding, newline='') as f:
                header=f.readline().rstrip('\r\n').split(sep)
                if len(set(header))!=len(header):raise ValueError(f'Duplicate columns: {path}')
                rows=[]; damaged={}
                for number,line in enumerate(f,2):
                    if not line.strip():continue
                    fields=line.rstrip('\r\n').split(sep)
                    if len(fields)!=len(header):
                        eid=norm_id(fields[0])
                        if eid not in repair_ids or len(fields)!=28 or fields[1]!='4' or eid in damaged:
                            raise ValueError(f'Unexpected malformed row {number} in {path}: {len(fields)} fields')
                        damaged[eid]=fields
                        continue
                    rows.append(fields)
            return pd.DataFrame(rows,columns=header),damaged
        except UnicodeDecodeError:
            if encoding==encodings[-1]:raise


def paes_gold(row):
    pid=norm_id(row['essay_set'])
    result={'overall':score_float(row['domain1_score'])}
    if pid in CTS_RAW_TRAITS:
        third=any(str(row.get(f'rater3_trait{i}','')).strip() for i in range(1,7))
        for i,trait in enumerate(CTS_RAW_TRAITS[pid],1):
            a=score_float(row.get(f'rater1_trait{i}'));b=score_float(row.get(f'rater2_trait{i}'))
            c=score_float(row.get(f'rater3_trait{i}'))
            result[trait]=(2*c if c is not None else None) if pid=='8' and third else (a+b if a is not None and b is not None else None)
    return result


def load_paes_records(args):
    folder=Path(args.paes_split_dir)/norm_id(args.heldout_prompt)
    parts={};seen=set()
    for split in ('train','dev','test'):
        path=folder/f'{split}.tsv'
        part,_=read_literal_tsv(path,encodings=('utf-8-sig','latin-1'))
        for col in ('essay_id','essay_set','essay','domain1_score'):
            if col not in part:raise ValueError(f'Missing PAES column {col}: {path}')
        for eid,pid in part[['essay_id','essay_set']].itertuples(index=False,name=None):
            if not re.fullmatch(r'[0-9]+(?:\.0+)?',eid.strip()):raise ValueError(f'Invalid PAES ID {eid!r}')
            eid=norm_id(eid);pid=norm_id(pid)
            if eid in seen:raise ValueError(f'Duplicate/overlapping PAES ID {eid}')
            seen.add(eid)
            if (split=='test')!=(pid==norm_id(args.heldout_prompt)):raise ValueError(f'Cross-prompt violation: {eid}, {pid}, {split}')
        parts[split]=part
    return parts


def load_and_audit_original(args, parts, output_dir):
    df,damaged=read_literal_tsv(args.data_path,args.sep,REPAIR_IDS)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    df[args.id_col]=df[args.id_col].map(norm_id)
    if df[args.id_col].duplicated().any():raise ValueError('Duplicate original IDs')
    if set(damaged)&set(df[args.id_col]):raise ValueError('Damaged ID also occurs in valid original rows')
    directory=Path(output_dir)/'data_validation';directory.mkdir(parents=True,exist_ok=True)
    lookup={norm_id(r['essay_id']):(split,r) for split,part in parts.items() for r in part.to_dict('records')}
    repairs=[];new=[]
    for eid,fields in damaged.items():
        if eid not in lookup:raise ValueError(f'Cannot recover {eid}: absent from PAES')
        split,r=lookup[eid]
        if norm_id(r['essay_set'])!='4':raise ValueError(f'Unexpected PAES repair prompt for {eid}')
        gold=paes_gold(r)
        if gold['overall'] is None or not r['essay'].strip():raise ValueError(f'Missing PAES repair fields for {eid}')
        row={c:np.nan for c in df.columns}
        row.update({args.id_col:eid,args.prompt_col:'4',args.text_col:r['essay']})
        for key,value in gold.items():
            if key in row:row[key]=value
        new.append(row)
        repairs.append({'essay_id':eid,'split':split,'essay_set':'4','overall':gold['overall'],
                        'text_matches_malformed_raw':fields[2]==r['essay'],
                        'unavailable_traits':'content,prompt_adherence,language,narrativity',
                        'source':'PAES domain1_score and essay'})
    if new:df=pd.concat([df,pd.DataFrame(new,columns=df.columns)],ignore_index=True)
    # Preserve literal essay strings, but retain numeric missing-value behaviour.
    for col in df.columns:
        if col not in (args.id_col,args.prompt_col,args.text_col,'target'):
            df[col]=pd.to_numeric(df[col],errors='coerce')
    df[args.text_col]=df[args.text_col].replace('',np.nan)
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    original=df.set_index(args.id_col,drop=False)
    mismatches=[];counts=Counter();fatal=[]
    def issue(eid,split,pid,field,a,b):
        counts[field]+=1
        mismatches.append({'essay_id':eid,'split':split,'essay_set':pid,'field':field,'original':a,'paes':b})
    for eid,(split,r) in lookup.items():
        pid=norm_id(r['essay_set'])
        if eid not in original.index:
            issue(eid,split,pid,'missing_original','','present');fatal.append(eid);continue
        old=original.loc[eid]
        if old[args.prompt_col]!=pid:
            issue(eid,split,pid,'essay_set',old[args.prompt_col],pid);fatal.append(eid)
        if old[args.text_col]!=r['essay']:
            issue(eid,split,pid,'essay',old[args.text_col],r['essay'])
        for field,value in paes_gold(r).items():
            if field not in old or value is None:continue
            if not eq_field(old[field],value):issue(eid,split,pid,field,old[field],value)
    for eid in original.index:
        if eid not in lookup:issue(eid,'',original.loc[eid,args.prompt_col],'missing_paes','present','')
    pd.DataFrame(mismatches,columns=['essay_id','split','essay_set','field','original','paes']).to_csv(directory/'paes_record_mismatches.csv',index=False)
    pd.DataFrame(repairs,columns=['essay_id','split','essay_set','overall','text_matches_malformed_raw','unavailable_traits','source']).to_csv(directory/'paes_repaired_records.csv',index=False)
    jdump({'original_rows_after_repair':len(df),'paes_rows':len(lookup),'repaired_ids':sorted(damaged),
           'mismatch_counts_by_field':dict(counts),'fatal_id_or_prompt_errors':len(fatal),
           'comparison_scope':'Exact essay text, prompt, overall, CTS raw P7/P8 traits; P1-P6 traits unavailable in PAES.',
           'policy':'Keep original values for valid records; only known malformed records replaced.'},directory/'paes_record_audit.json')
    if fatal:raise ValueError(f'PAES ID/prompt mismatches: {len(fatal)}; see {directory}/paes_record_mismatches.csv')
    logging.info('PAES record audit: repaired %s; mismatches %s',sorted(damaged),dict(counts))
    return df


def load_paes_splits(args, original_df, eligible_df, output_dir, parts):
    """PAES supplies membership only; original data supplies text and scores."""
    held=norm_id(args.heldout_prompt)
    folder=Path(args.paes_split_dir)/held
    original_ids=original_df[args.id_col].map(norm_id)
    if original_ids.duplicated().any():
        raise ValueError('Duplicate essay IDs in original data')
    original=original_df.set_index(original_ids,drop=False)
    eligible=eligible_df.set_index(eligible_df[args.id_col].map(norm_id),drop=False)
    frames={}; seen={}; audit=[]; summary={}
    for split in ('train','dev','test'):
        path=folder/f'{split}.tsv'
        if not path.is_file():raise FileNotFoundError(f'Missing PAES split: {path}')
        part=parts[split]
        kept=[]
        for eid_raw,pid_raw in part[['essay_id','essay_set']].itertuples(index=False,name=None):
            if not re.fullmatch(r'[0-9]+(?:\.0+)?',eid_raw.strip()):
                raise ValueError(f'Invalid PAES essay ID {eid_raw!r} in {path}')
            eid=norm_id(eid_raw);pid=norm_id(pid_raw)
            if eid in seen:raise ValueError(f'Duplicate/overlapping PAES essay {eid}: {seen[eid]} and {split}')
            seen[eid]=split
            if eid not in original.index:raise ValueError(f'PAES essay {eid} absent from original data: {path}')
            if pid!=norm_id(original.loc[eid,args.prompt_col]):
                raise ValueError(f'Prompt mismatch for PAES essay {eid}: {path}')
            if (split=='test') != (pid==held):
                raise ValueError(f'Cross-prompt split violation: essay {eid}, prompt {pid}, split {split}, heldout {held}')
            status='included' if eid in eligible.index else 'excluded_missing_trait_or_text'
            audit.append({'split':split,'essay_id':eid,'essay_set':pid,'status':status})
            if status=='included':kept.append(eid)
        frames[split]=eligible.loc[kept].reset_index(drop=True).copy()
        summary[split]={'paes_rows':len(part),'included':len(kept),'excluded_missing_trait_or_text':len(part)-len(kept),
                        'included_by_prompt':frames[split][args.prompt_col].value_counts().to_dict()}
    omitted=[eid for eid in eligible.index if eid not in seen]
    summary['eligible_original_ids_not_in_paes']=len(omitted)
    directory=Path(output_dir)/'fixed_paes_splits';directory.mkdir(parents=True,exist_ok=True)
    manifest=pd.DataFrame(audit,columns=['split','essay_id','essay_set','status'])
    manifest_path=directory/'essay_id_manifest.csv'
    if manifest_path.exists():
        old=pd.read_csv(manifest_path,dtype=str,keep_default_na=False)
        if not old.equals(manifest.astype(str)):
            raise ValueError(f'PAES membership changed for existing output directory: {manifest_path}; use a new output directory')
    manifest.to_csv(manifest_path,index=False)
    pd.DataFrame({'essay_id':omitted}).to_csv(directory/'eligible_ids_not_in_paes.csv',index=False)
    jdump({'heldout_prompt':held,'trait':args.trait,'paes_folder':str(folder),'counts':summary},directory/'split_summary.json')
    if any(frame.empty for frame in frames.values()):
        raise ValueError(f'Empty eligible PAES split; see {directory}/split_summary.json')
    logging.info('Fixed PAES split summary: %s',summary)
    return frames['train'],frames['dev'],frames['test']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    p.add_argument('--data_path',type=Path,default=root/'asap_train_with_all_traits.tsv')
    p.add_argument('--paes_split_dir',type=Path,default=root/'PAES-data')
    p.add_argument('--heldout_prompt',default='2')
    p.add_argument('--trait',default='organization')
    p.add_argument('--output_dir',type=Path,default=root/'paes_local_audit')
    args=p.parse_args()
    args.sep='\t'; args.id_col='essay_id'; args.prompt_col='essay_set'; args.text_col='essay'
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s')
    if args.output_dir.resolve()==args.data_path.resolve():
        raise ValueError('Output directory must not be the input file')
    parts=load_paes_records(args)
    df=load_and_audit_original(args,parts,args.output_dir)
    eligible=df[df[args.trait].notna() & df.essay.notna()].reset_index(drop=True)
    splits=load_paes_splits(args,df,eligible,args.output_dir,parts)
    # Standard quoted TSV output: compatible with pandas default read_csv.
    output=args.output_dir/'asap_train_with_all_traits_corrected.tsv'
    if output.resolve()==args.data_path.resolve():raise ValueError('Refusing to overwrite source')
    df.to_csv(output,sep='\t',index=False)
    check=pd.read_csv(output,sep='\t',dtype={'essay_id':str,'essay_set':str,'essay':str},keep_default_na=False)
    if len(check)!=len(df) or check.essay_id.tolist()!=df.essay_id.tolist() or check.essay.tolist()!=df.essay.fillna('').tolist():
        raise ValueError('Corrected TSV round-trip validation failed')
    print('Corrected dataset:',output)
    print('Rows:',len(df),'| unique IDs:',df.essay_id.nunique())
    print(df[df.essay_id.isin(['10534','10535','10536'])][['essay_id','essay_set','overall','organization']].to_string(index=False))
    print('Eligible train/dev/test:',*[len(x) for x in splits])
    print((args.output_dir/'data_validation'/'paes_record_audit.json').read_text())
    print('Reports:',args.output_dir.resolve())

if __name__=='__main__':main()
