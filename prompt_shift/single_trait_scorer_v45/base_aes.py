#!/usr/bin/env python3
"""V45 sentence-SUM regression baseline with TRATES grade scaling and fixed PAES splits (no evidence heads).

A controlled architecture ablation of the supplied V27 SumStat script:
  [PROMPT] prompt [TRAIT] Organization [ESSAY] [SPAN] sentence ...
  DeBERTa-v3-base -> [SPAN] states -> positional sentence Transformer
  -> unweighted sentence SUM -> LayerNorm -> MLP 768->256->64->1 sigmoid.
Only the original TSV trait scores supervise training (normalized MSE).

Keep this file as single_trait_scorer_v45/base_aes.py beside ../utils.py.
Generated checkpoints are NOT compatible with V27 weights.
"""
import argparse
import copy
import json
import io
from collections import Counter
import logging
import math
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import (TRAIT_COLUMNS, set_seed, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   get_range_for_trait,
                   normalize_score, denormalize_score, round_to_step)

ARCH = 'v45_sentence_transformer_unweighted_sum_layernorm_mse_trates_fixed_paes'  # Architecture unchanged
SPECIALS = ['[PROMPT]', '[TRAIT]', '[ESSAY]', '[SPAN]']
# EXACT description as the uploaded V27 script (do not silently change input).
DEFAULT_TRAIT_DESCRIPTION = ('Organization: coherent and logical arrangement of ideas or events; '
    'effective sequencing, paragraphing, transitions, and progression; clear introduction, '
    'development, and conclusion; weaknesses include repetition, fragmented ideas, '
    'abrupt shifts, and disjointed structure.')


# ASAP prompt grade-level metadata (distinct from observed scores).
# TRATES Appendix I: Grade 7 -> [0,4], Grade 8 -> [0,5], Grade 10 -> [0,6].
ASAP_PROMPT_GRADES = {'1': 8, '2': 10, '3': 10, '4': 10,
                      '5': 8, '6': 10, '7': 7, '8': 10}
TRATES_GRADE_MAX = {7: 4.0, 8: 5.0, 10: 6.0}
TRATES_COMMON_MAX = 6.0


def normalized_training_target(score, lo, hi, pid, mode):
    """Normalize original label; TRATES uses prompt grade-dependent upper bounds.

    Scaling onto [0,1] is an additional implementation choice to preserve the
    existing sigmoid head and MSE loss, mathematically equivalent to scaling
    TRATES's [0,grade_max] scores by the fixed positive constant 1/6.
    """
    fractional = float(normalize_score(score, lo, hi))
    if mode == 'original':
        return fractional
    grade = ASAP_PROMPT_GRADES[pid]
    return fractional * TRATES_GRADE_MAX[grade] / TRATES_COMMON_MAX


def score_from_normalized_prediction(prediction, lo, hi, pid, mode):
    """Invert the training scaling before evaluation on ORIGINAL rubric scores."""
    if mode == 'original':
        fractional = float(prediction)
    else:
        grade = ASAP_PROMPT_GRADES[pid]
        fractional = float(prediction) * TRATES_COMMON_MAX / TRATES_GRADE_MAX[grade]
    return float(denormalize_score(fractional, lo, hi))



def norm_id(value):
    try: return str(int(float(value)))
    except (ValueError, TypeError): return str(value).strip()


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    def clean(v):
        if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [clean(x) for x in v]
        if isinstance(v, np.generic): return clean(v.item())
        if isinstance(v, float) and not math.isfinite(v): return None
        return v
    with open(path,'w',encoding='utf-8') as f: json.dump(clean(obj), f, indent=2, ensure_ascii=False)


def score_float(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError): return None


def split_sentences(essay):
    """V27's existing no-annotation fallback, applied to EVERY essay.

    A common sentence-boundary file would be required to remove all segmentation
    differences versus evidence-annotated V27. No annotation file is accessed here.
    """
    matches = list(re.finditer(r'\S.*?(?:[.!?]+(?=\s|$)|(?=\n\s*\n)|$)', essay, flags=re.S))
    spans = [essay[m.start():m.end()] for m in matches if essay[m.start():m.end()].strip()]
    return spans or [essay]


class AESDataset(Dataset):
    def __init__(self, df, tokenizer, args, meta, prompt_texts, ranges, fallback, diagnostics):
        self.df = df.reset_index(drop=True).copy()
        self.items = []
        token_ids = {s: tokenizer.convert_tokens_to_ids(s) for s in SPECIALS}
        for _, row in self.df.iterrows():
            eid = norm_id(row[args.id_col])
            pid = norm_id(row[args.prompt_col])
            essay = str(row[args.text_col])
            sentences = split_sentences(essay)
            desc = meta.get(pid, {}).get('description') or prompt_texts.get(pid, '')
            trait_text = args.trait_description or DEFAULT_TRAIT_DESCRIPTION
            prefix = ([tokenizer.cls_token_id, token_ids['[PROMPT]']]
                      + tokenizer.encode(str(desc), add_special_tokens=False)
                      + [tokenizer.sep_token_id, token_ids['[TRAIT]']]
                      + tokenizer.encode(trait_text, add_special_tokens=False)
                      + [tokenizer.sep_token_id, token_ids['[ESSAY]']])
            usable = args.max_length - len(prefix) - 1
            if usable < 16: raise ValueError(f'Prompt {pid} prefix is too long ({len(prefix)} tokens)')
            windows, positions, globals_ = [], [], []
            current, local_pos, global_ids = list(prefix), [], []
            truncated = []
            for j, sentence in enumerate(sentences):
                ids = tokenizer.encode(sentence, add_special_tokens=False)
                if len(ids) + 1 > usable:
                    truncated.append(j)
                    ids = ids[:usable - 1]
                chunk = [token_ids['[SPAN]']] + ids
                if len(current) + len(chunk) + 1 > args.max_length and local_pos:
                    windows.append(current + [tokenizer.sep_token_id])
                    positions.append(local_pos)
                    globals_.append(global_ids)
                    current, local_pos, global_ids = list(prefix), [], []
                local_pos.append(len(current))
                global_ids.append(j)
                current.extend(chunk)
            if local_pos:
                windows.append(current + [tokenizer.sep_token_id])
                positions.append(local_pos)
                globals_.append(global_ids)
            if args.max_windows > 0 and len(windows) > args.max_windows:
                diagnostics.append({'essay_id':eid, 'type':'window_cap',
                                    'detail':f'{len(windows)} -> {args.max_windows}'})
                windows = windows[:args.max_windows]
                positions = positions[:args.max_windows]
                globals_ = globals_[:args.max_windows]
            if truncated:
                diagnostics.append({'essay_id':eid, 'type':'long_sentence_truncation', 'detail':str(truncated)})
            seen = {j for indices in globals_ for j in indices}
            if not seen: raise ValueError(f'No encoded sentences for essay {eid}')
            if len(seen) != len(sentences):
                diagnostics.append({'essay_id':eid, 'type':'sentence_coverage',
                                    'detail':f'{len(seen)}/{len(sentences)} retained'})
            rng = get_range_for_trait(ranges, pid, args.trait, fallback)
            lo, hi = float(rng['min']), float(rng['max'])
            gold = score_float(row[args.trait])
            if gold is None or not hi > lo or gold < lo - 1e-4 or gold > hi + 1e-4:
                raise ValueError(f'Invalid {args.trait} score/range for {eid}: {gold}, [{lo},{hi}]')
            if len(sentences) > args.max_sentence_positions:
                raise ValueError(f'Essay {eid} has {len(sentences)} sentences, exceeds --max_sentence_positions')
            self.items.append({'essay_id':eid,'pid':pid,'windows':windows,'positions':positions,
                               'global':globals_,'num_sentences':len(sentences),'gold':gold,
                               'label':normalized_training_target(gold,lo,hi,pid,args.score_scaling),'range':[lo,hi]})

    def __len__(self): return len(self.items)
    def __getitem__(self,idx): return {**self.items[idx],'idx':idx}


def collate(batch,pad_id):
    b=len(batch)
    nw=max(len(x['windows']) for x in batch)
    length=max(len(w) for x in batch for w in x['windows'])
    n=max(x['num_sentences'] for x in batch)
    ids=torch.full((b,nw,length),pad_id,dtype=torch.long)
    att=torch.zeros((b,nw,length),dtype=torch.long)
    pos=torch.full((b,nw,n),-1,dtype=torch.long)
    valid=torch.zeros((b,n),dtype=torch.bool)
    labels=torch.zeros((b,1),dtype=torch.float32)
    for i,x in enumerate(batch):
        labels[i,0]=x['label']
        for w,seq in enumerate(x['windows']):
            ids[i,w,:len(seq)]=torch.tensor(seq)
            att[i,w,:len(seq)]=1
            for token_position,global_sentence in zip(x['positions'][w],x['global'][w]):
                pos[i,w,global_sentence]=token_position
                valid[i,global_sentence]=True
    return {'input_ids':ids,'attention_mask':att,'sentence_positions':pos,
            'sentence_mask':valid,'labels':labels,'idx':[x['idx'] for x in batch]}


class OAESR(nn.Module):
    """V45 score-only model. Name kept for easy integration with prior runners."""
    def __init__(self,args,vocab_size):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(args.essay_model_name)
        self.encoder.resize_token_embeddings(vocab_size)
        if args.gradient_checkpointing: self.encoder.gradient_checkpointing_enable()
        h=self.encoder.config.hidden_size
        if h % args.sentence_heads: raise ValueError('Encoder hidden size must divide sentence_heads')
        self.sentence_position=nn.Embedding(args.max_sentence_positions,h)
        layer=nn.TransformerEncoderLayer(d_model=h,nhead=args.sentence_heads,
            dim_feedforward=args.sentence_ffn,dropout=args.dropout,
            batch_first=True,activation='gelu',norm_first=False)
        self.sentence_attention=nn.TransformerEncoder(layer,num_layers=args.sentence_layers,
                                                       enable_nested_tensor=False)
        self.evidence_norm=nn.LayerNorm(h)  # name retained; this is CONTENT LayerNorm
        self.regression_head=nn.Sequential(nn.Linear(h,256),nn.GELU(),nn.Dropout(args.dropout),
                                           nn.Linear(256,64),nn.GELU(),nn.Dropout(args.dropout),
                                           nn.Linear(64,1))

    def forward(self,input_ids,attention_mask,sentence_positions,sentence_mask):
        b,nw,_=input_ids.shape
        h=self.encoder.config.hidden_size
        device=input_ids.device
        s=torch.zeros((b,sentence_mask.shape[1],h),device=device,dtype=torch.float32)
        for w in range(nw):
            active=attention_mask[:,w,:].any(dim=-1)
            if not bool(active.any()): continue
            idx=active.nonzero(as_tuple=True)[0]
            states=self.encoder(input_ids=input_ids[idx,w,:],attention_mask=attention_mask[idx,w,:]).last_hidden_state
            offsets=sentence_positions[idx,w,:]
            exists=offsets>=0
            if not bool(exists.any()):continue
            row,col=exists.nonzero(as_tuple=True)
            values=states[row,offsets[row,col]].float()
            s=s.index_put((idx[row],col),values,accumulate=False)
        n=s.shape[1]
        if n>self.sentence_position.num_embeddings:raise ValueError(f'{n} sentences exceeds limit')
        contextual=s+self.sentence_position(torch.arange(n,device=device)).unsqueeze(0)
        contextual=self.sentence_attention(contextual,src_key_padding_mask=~sentence_mask)
        # Mask explicitly: padding query positions may have nonzero output.
        summed=(contextual.float()*sentence_mask.unsqueeze(-1).float()).sum(dim=1)
        v=self.evidence_norm(summed)
        pred=torch.sigmoid(self.regression_head(v).float())
        return {'preds':pred,'pooled_content':summed,'regression_input':v}


def losses(out,batch,args):
    mse=F.mse_loss(out['preds'],batch['labels'])
    return mse,{'total':float(mse.detach()),'score':float(mse.detach())}


def on_device(batch,device):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}


def evaluate(model,loader,dataset,args,device,save_predictions=None):
    model.eval()
    records=[];loss_values=[]
    with torch.no_grad():
        for cpu in loader:
            batch=on_device(cpu,device)
            out=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
            _,parts=losses(out,batch,args)
            loss_values.append(parts['score'])
            for i,k in enumerate(cpu['idx']):
                x=dataset.items[k]
                lo,hi=x['range']
                score=score_from_normalized_prediction(float(out['preds'][i,0]),lo,hi,x['pid'],args.score_scaling)
                rounded=float(np.clip(round_to_step(score,args.round_step),lo,hi))
                records.append({'essay_id':x['essay_id'],'essay_set':x['pid'],'gold_score':x['gold'],
                                'raw_prediction':score,'prediction':rounded,
                                'normalized_prediction':float(out['preds'][i,0]),
                                 'score_scaling':args.score_scaling,
                                 'grade_level':ASAP_PROMPT_GRADES.get(x['pid']),
                                'sentence_count':x['num_sentences']})
    gold=[r['gold_score'] for r in records]
    pred=[r['prediction'] for r in records]
    qwk=float('nan')
    if len(set(gold))>1:
        qwk=float(cohen_kappa_score(gold,pred,weights='quadratic'))
    metrics={'n':len(records),'qwk':qwk,
             'rmse':float(math.sqrt(mean_squared_error(gold,pred))) if records else float('nan'),
             'losses':{'total':float(np.mean(loss_values)),'score':float(np.mean(loss_values))}}
    if save_predictions:pd.DataFrame(records).to_csv(save_predictions,index=False)
    return metrics


def load_prompt_meta(path):
    with open(path,encoding='utf-8') as f:obj=json.load(f)
    obj=obj.get('prompts',obj)
    return {norm_id(k):v for k,v in obj.items()}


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



def read_original_pandas(path, sep='\t'):
    """Remove only the known malformed physical records before legacy Pandas parsing.

    Never reconstruct valid fields from split strings: keep their original quoting,
    whitespace and line endings so Pandas interprets them just as in V33.
    """
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        header=f.readline()
        columns=header.rstrip('\r\n').split(sep)
        if len(set(columns))!=len(columns):raise ValueError(f'Duplicate columns: {path}')
        kept=[header];damaged={};expected_ids=[]
        for number,line in enumerate(f,2):
            if not line.strip():
                kept.append(line);continue
            fields=line.rstrip('\r\n').split(sep)
            eid=norm_id(fields[0])
            if len(fields)!=len(columns):
                if eid not in REPAIR_IDS or len(fields)!=28 or fields[1]!='4' or eid in damaged:
                    raise ValueError(f'Unexpected malformed row {number} in {path}: {len(fields)} fields')
                damaged[eid]=fields
                continue
            kept.append(line)
            expected_ids.append(eid)
    # Exactly the V33 read_csv options, on unchanged valid physical records.
    df=pd.read_csv(io.StringIO(''.join(kept)),sep=sep,low_memory=False)
    if 'essay_id' not in df or df['essay_id'].map(norm_id).tolist()!=expected_ids:
        raise ValueError('Pandas record boundaries differ from valid physical rows; inspect original TSV')
    return df,damaged


def load_and_audit_original(args, parts, output_dir):
    df,damaged=read_original_pandas(args.data_path,args.sep)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    original_ids=df[args.id_col].map(norm_id)
    if original_ids.duplicated().any():raise ValueError('Duplicate original IDs')
    if set(damaged)&set(original_ids):raise ValueError('Damaged ID also occurs in valid original rows')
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
        row.update({args.id_col:int(eid) if pd.api.types.is_numeric_dtype(df[args.id_col]) else eid,
                    args.prompt_col:4 if pd.api.types.is_numeric_dtype(df[args.prompt_col]) else '4',
                    args.text_col:r['essay']})
        for key,value in gold.items():
            if key in row:row[key]=value
        new.append(row)
        repairs.append({'essay_id':eid,'split':split,'essay_set':'4','overall':gold['overall'],
                        'text_matches_malformed_raw':fields[2]==r['essay'],
                        'unavailable_traits':'content,prompt_adherence,language,narrativity',
                        'source':'PAES domain1_score and essay'})
    if new:df=pd.concat([df,pd.DataFrame(new,columns=df.columns)],ignore_index=True)
    # Match V33: leave Pandas-inferred fields alone; normalize only prompt and
    # selected trait in main. Use normalized IDs for the audit index only.
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    original=df.set_index(df[args.id_col].map(norm_id),drop=False)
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
           'original_parser':'V33 pandas read_csv after isolating known malformed physical rows',
           'policy':'Preserve legacy Pandas values for valid records; only known malformed records replaced.'},directory/'paes_record_audit.json')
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


def parse_args():
    p=argparse.ArgumentParser(description='V45 sentence-SUM baseline: MSE only, NO evidence annotation data')
    for field in ('data_path','output_dir','prompt_meta_json','heldout_prompt'):
        p.add_argument('--'+field,required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--id_col',default='essay_id')
    p.add_argument('--text_col',default='essay')
    p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed_subdir_template',default='seed_{seed}')
    p.add_argument('--essay_model_name',default='microsoft/deberta-v3-base')
    p.add_argument('--trait_description',default='')
    p.add_argument('--max_length',type=int,default=512)
    p.add_argument('--max_windows',type=int,default=0)
    p.add_argument('--max_sentence_positions',type=int,default=512)
    p.add_argument('--sentence_heads',type=int,default=8)
    p.add_argument('--sentence_layers',type=int,default=1)
    p.add_argument('--sentence_ffn',type=int,default=1536)
    p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--eval_batch_size',type=int,default=1)
    p.add_argument('--grad_accum_steps',type=int,default=4)
    p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--num_epochs',type=int,default=10)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--paes_split_dir',required=True,help='PAES-data root containing numbered heldout-prompt folders')
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--alignment_lr',type=float,default=1e-4)
    p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--score_scaling',choices=['original','trates_grade'],default='trates_grade',
                   help='TRATES grade-conditioned label scaling or original prompt min-max')
    p.add_argument('--save_split_files',action='store_true')
    p.add_argument('--run_zero_shot_eval',action='store_true')
    p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--gradient_checkpointing',action='store_true')
    return p.parse_args()


def run_seed(args,df,meta,prompt_texts,ranges,fallback,fixed_splits):
    set_seed(args.seed)
    held=norm_id(args.heldout_prompt)
    train,dev,target=(frame.copy(deep=True) for frame in fixed_splits)
    source=df[df[args.prompt_col]!=held]
    tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    tok.add_special_tokens({'additional_special_tokens':SPECIALS})
    if any(tok.convert_tokens_to_ids(t)==tok.unk_token_id for t in SPECIALS):
        raise ValueError('Custom special tokens missing from tokenizer')
    diagnostics=[]
    ds_train=AESDataset(train,tok,args,meta,prompt_texts,ranges,fallback,diagnostics)
    ds_dev=AESDataset(dev,tok,args,meta,prompt_texts,ranges,fallback,diagnostics)
    ds_test=AESDataset(target,tok,args,meta,prompt_texts,ranges,fallback,diagnostics)
    outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(diagnostics,columns=['essay_id','type','detail']).to_csv(outdir/'encoding_warnings.csv',index=False)
    if args.save_split_files:
        sp=outdir/'splits';sp.mkdir(exist_ok=True)
        train.to_csv(sp/'source_train.tsv',sep='\t',index=False)
        dev.to_csv(sp/'source_dev.tsv',sep='\t',index=False)
        target.to_csv(sp/f'heldout_prompt_{held}.tsv',sep='\t',index=False)
    jdump({'heldout_prompt':held,'seed':args.seed,'source_train_essays':len(train),
           'source_dev_essays':len(dev),'target_test_essays':len(target),
           'split_method':'fixed_paes','annotations_used':False,'source_prompts':sorted(source[args.prompt_col].unique().tolist()),
            'score_scaling':args.score_scaling,'prompt_grades':ASAP_PROMPT_GRADES,
            'trates_grade_maxima':TRATES_GRADE_MAX,
           'annotation_file_access':False},outdir/'dataset_summary.json')
    generator=torch.Generator().manual_seed(args.seed)
    def loader(ds,shuffle=False):
        return DataLoader(ds,batch_size=args.batch_size if shuffle else args.eval_batch_size,
            shuffle=shuffle,generator=generator if shuffle else None,
            num_workers=args.num_workers,collate_fn=partial(collate,pad_id=tok.pad_token_id),
            pin_memory=torch.cuda.is_available())
    ld_train,ld_dev,ld_test=loader(ds_train,True),loader(ds_dev),loader(ds_test)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=OAESR(args,len(tok)).to(device)
    extra=(list(model.sentence_position.parameters())+list(model.sentence_attention.parameters())
           +list(model.evidence_norm.parameters())+list(model.regression_head.parameters()))
    optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':args.lr},
                                 {'params':extra,'lr':args.alignment_lr}],weight_decay=args.weight_decay)
    updates=max(1,math.ceil(len(ld_train)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,round(updates*args.warmup_ratio),updates)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-float('inf');best_epoch=0;stale=0;history=[]
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);train_losses=[]
        for step,cpu in enumerate(tqdm(ld_train,desc=f'V45 heldout {held} seed {args.seed} epoch {epoch}'),1):
            batch=on_device(cpu,device)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                out=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
                loss,_=losses(out,batch,args)
            # Correct accumulation even in last partial accumulation group.
            start=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            divisor=min(args.grad_accum_steps,len(ld_train)-start)
            scaler.scale(loss/divisor).backward()
            train_losses.append(float(loss.detach()))
            if step%args.grad_accum_steps==0 or step==len(ld_train):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optimizer);scaler.update()
                optimizer.zero_grad(set_to_none=True);scheduler.step()
        dev_metrics=evaluate(model,ld_dev,ds_dev,args,device)
        history.append({'epoch':epoch,'train_losses':{'total':float(np.mean(train_losses)),
                       'score':float(np.mean(train_losses))},'dev':dev_metrics})
        jdump(history,outdir/'training_history.json')
        logging.info('V45 seed=%d epoch=%d | dev QWK=%.4f RMSE=%.4f',
                     args.seed,epoch,dev_metrics['qwk'],dev_metrics['rmse'])
        quality=(dev_metrics['qwk'] if math.isfinite(dev_metrics['qwk'])
                 else -dev_metrics['losses']['score'])
        if quality>best or best_epoch==0:
            best=quality;best_epoch=epoch;stale=0
            ck=outdir/'best_checkpoint';ck.mkdir(exist_ok=True)
            torch.save({'model_state_dict':model.state_dict(),'arch':ARCH,'args':vars(args),
                        'seed':args.seed,'epoch':epoch,'representation':'layernorm_sum_h_no_evidence',
                        'loss_type':'mse_only','score_scaling':args.score_scaling},ck/'best_model.pt')
            tok.save_pretrained(str(ck))
            jdump(dev_metrics,ck/'best_dev_metrics.json')
            jdump(vars(args),ck/'training_config.json')
        else:stale+=1
        if stale>=args.patience:break
    if args.run_zero_shot_eval:
        saved=torch.load(outdir/'best_checkpoint'/'best_model.pt',map_location='cpu')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        metrics=evaluate(model,ld_test,ds_test,args,device,
                         save_predictions=outdir/f'zero_shot_heldout_{held}_predictions.csv')
        jdump(metrics,outdir/f'zero_shot_heldout_{held}_metrics.json')
    summary={'status':'complete','seed':args.seed,'heldout_prompt':held,'best_epoch':best_epoch,
             'best_source_dev_selection_metric':best,'source_train':len(source),
             'split_method':'fixed_paes',
             'train_essays':len(train),'dev_essays':len(dev),'test_essays':len(target),
             'annotations_used':False,'loss_type':'mse_only','arch':ARCH,
              'score_scaling':args.score_scaling}
    jdump(summary,outdir/'run_summary.json')
    if device.type=='cuda':torch.cuda.empty_cache()
    return summary


def main():
    args=parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if (args.max_length<32 or args.grad_accum_steps<1 or args.batch_size<1 or
        args.eval_batch_size<1 or args.num_epochs<1 or args.patience<1):
        raise ValueError('Invalid maximum sequence length, batch, accumulation, epochs or patience')
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
    parts=load_paes_records(args)
    df=load_and_audit_original(args,parts,root)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    original_df=df.copy()
    df=df[df[args.trait].notna() & df[args.text_col].notna()].reset_index(drop=True)
    if df.empty:raise ValueError('No essays with valid Organization scores')
    if args.score_scaling == 'trates_grade':
        unknown=set(df[args.prompt_col].unique())-set(ASAP_PROMPT_GRADES)
        if unknown:raise ValueError(f'No ASAP grade metadata for prompt(s): {sorted(unknown)}')
    if df[args.id_col].map(norm_id).duplicated().any():raise ValueError('Duplicate original essay IDs')
    meta=load_prompt_meta(args.prompt_meta_json)
    prompt_texts={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(df,[args.trait])
    fixed_splits=load_paes_splits(args,original_df,df,root,parts)
    summaries=[]
    for seed in [int(v) for v in args.seeds.split(',') if v.strip()]:
        cfg=copy.copy(args)
        cfg.seed=seed
        cfg.output_dir=str(root/args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt))
        if args.skip_existing and (Path(cfg.output_dir)/'run_summary.json').exists():
            logging.info('Skip completed seed %d',seed)
            continue
        summaries.append(run_seed(cfg,df,meta,prompt_texts,ranges,fallback,fixed_splits))
    if summaries:pd.DataFrame(summaries).to_csv(root/'base_multi_seed_summary.csv',index=False)
    logging.info('V45 no-evidence baseline training complete')


if __name__=='__main__':main()
