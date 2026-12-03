#!/usr/bin/env python3
"""V37 sentence-SUM regression baseline with direct TRATES grade scaling (no evidence heads).

A controlled architecture ablation of the supplied V27 SumStat script:
  [PROMPT] prompt [TRAIT] Organization [ESSAY] [SPAN] sentence ...
  DeBERTa-v3-base -> [SPAN] states -> positional sentence Transformer
  -> unweighted sentence SUM -> LayerNorm -> MLP 768->256->64->1 linear.
Only the original TSV trait scores supervise training (MSE on direct grade-scaled scores).

Keep this file as single_trait_scorer_v37/base_aes.py beside ../utils.py.
Train from scratch; V36 sigmoid checkpoints are not semantically compatible.
"""
import argparse
import copy
import json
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
                   build_score_ranges_from_hardcoded,
                   split_source_by_prompt, get_range_for_trait,
                   normalize_score, denormalize_score, round_to_step)

ARCH = 'v37_sentence_transformer_sum_linear_trates_direct'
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
def training_target_max(pid, mode):
    if mode == 'original':
        return 1.0
    return TRATES_GRADE_MAX[ASAP_PROMPT_GRADES[pid]]


def normalized_training_target(score, lo, hi, pid, mode):
    """Direct grade-scaled target; no division by six."""
    return float(normalize_score(score, lo, hi)) * training_target_max(pid, mode)


def score_from_normalized_prediction(prediction, lo, hi, pid, mode):
    """Inverse scaling with clipping to the original rubric range."""
    return float(denormalize_score(float(prediction) / training_target_max(pid, mode), lo, hi))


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
    """V37 score-only model. Name kept for easy integration with prior runners."""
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
        pred=self.regression_head(v).float()  # unrestricted linear output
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
                scaled_pred=float(out['preds'][i,0])
                target_max=training_target_max(x['pid'],args.score_scaling)
                if not math.isfinite(scaled_pred):
                    raise ValueError(f"Nonfinite prediction for essay {x['essay_id']}")
                fraction=scaled_pred/target_max
                score=score_from_normalized_prediction(scaled_pred,lo,hi,x['pid'],args.score_scaling)
                rounded=float(np.clip(round_to_step(score,args.round_step),lo,hi))
                records.append({'essay_id':x['essay_id'],'essay_set':x['pid'],'gold_score':x['gold'],
                                'raw_prediction':score,'prediction':rounded,
                                'normalized_prediction':float(np.clip(fraction,0,1)),
                                 'scaled_prediction':scaled_pred,
                                 'scaled_gold':x['label'],
                                 'scaled_target_max':target_max,
                                 'unclipped_normalized_prediction':fraction,
                                 'unclipped_original_prediction':lo+fraction*(hi-lo),
                                 'below_scaled_range':scaled_pred<0,
                                 'above_scaled_range':scaled_pred>target_max,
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
    below=sum(r['below_scaled_range'] for r in records)
    above=sum(r['above_scaled_range'] for r in records)
    metrics['output_activation']='linear'
    metrics['score_scaling']=args.score_scaling
    metrics['range_diagnostics']={'below_count':below,'above_count':above,
        'out_of_range_fraction':(below+above)/len(records) if records else None}
    if save_predictions:pd.DataFrame(records).to_csv(save_predictions,index=False)
    return metrics


def load_prompt_meta(path):
    with open(path,encoding='utf-8') as f:obj=json.load(f)
    obj=obj.get('prompts',obj)
    return {norm_id(k):v for k,v in obj.items()}


def parse_args():
    p=argparse.ArgumentParser(description='V37 sentence-SUM baseline: MSE only, NO evidence annotation data')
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
    p.add_argument('--dev_ratio',type=float,default=.1)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--alignment_lr',type=float,default=1e-4)
    p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--score_scaling',choices=['original','trates_direct'],default='trates_direct',
                   help='Direct TRATES grade scaling (E4) or original min-max with linear output (E3)')
    p.add_argument('--save_split_files',action='store_true')
    p.add_argument('--run_zero_shot_eval',action='store_true')
    p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--gradient_checkpointing',action='store_true')
    return p.parse_args()


def run_seed(args,df,meta,prompt_texts,ranges,fallback):
    set_seed(args.seed)
    held=norm_id(args.heldout_prompt)
    target=df[df[args.prompt_col]==held].copy().reset_index(drop=True)
    source=df[df[args.prompt_col]!=held].copy().reset_index(drop=True)
    if source.empty or target.empty:raise ValueError('No source or target essays with valid trait scores')
    train,dev=split_source_by_prompt(source,args.prompt_col,args.dev_ratio,args.seed)
    train=train.reset_index(drop=True);dev=dev.reset_index(drop=True)
    if train.empty or dev.empty:raise ValueError('Source train/dev split is empty')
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
           'annotations_used':False,'source_prompts':sorted(source[args.prompt_col].unique().tolist()),
            'output_activation':'linear','score_scaling':args.score_scaling,'prompt_grades':ASAP_PROMPT_GRADES,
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
        for step,cpu in enumerate(tqdm(ld_train,desc=f'V37 heldout {held} seed {args.seed} epoch {epoch}'),1):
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
        logging.info('V37 seed=%d epoch=%d | dev QWK=%.4f RMSE=%.4f',
                     args.seed,epoch,dev_metrics['qwk'],dev_metrics['rmse'])
        quality=(dev_metrics['qwk'] if math.isfinite(dev_metrics['qwk'])
                 else -dev_metrics['losses']['score'])
        if quality>best or best_epoch==0:
            best=quality;best_epoch=epoch;stale=0
            ck=outdir/'best_checkpoint';ck.mkdir(exist_ok=True)
            torch.save({'model_state_dict':model.state_dict(),'arch':ARCH,'args':vars(args),
                        'seed':args.seed,'epoch':epoch,'representation':'layernorm_sum_h_no_evidence',
                        'loss_type':'mse_only','output_activation':'linear','score_scaling':args.score_scaling},ck/'best_model.pt')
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
             'train_essays':len(train),'dev_essays':len(dev),'test_essays':len(target),
             'annotations_used':False,'loss_type':'mse_only','arch':ARCH,
              'score_scaling':args.score_scaling,'output_activation':'linear'}
    jdump(summary,outdir/'run_summary.json')
    if device.type=='cuda':torch.cuda.empty_cache()
    return summary


def main():
    args=parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if (args.max_length<32 or args.grad_accum_steps<1 or args.batch_size<1 or
        args.eval_batch_size<1 or args.num_epochs<1 or args.patience<1):
        raise ValueError('Invalid maximum sequence length, batch, accumulation, epochs or patience')
    df=pd.read_csv(args.data_path,sep=args.sep,low_memory=False)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    df=df[df[args.trait].notna() & df[args.text_col].notna()].reset_index(drop=True)
    if df.empty:raise ValueError('No essays with valid Organization scores')
    if args.score_scaling == 'trates_direct':
        unknown=set(df[args.prompt_col].unique())-set(ASAP_PROMPT_GRADES)
        if unknown:raise ValueError(f'No ASAP grade metadata for prompt(s): {sorted(unknown)}')
    if df[args.id_col].map(norm_id).duplicated().any():raise ValueError('Duplicate original essay IDs')
    meta=load_prompt_meta(args.prompt_meta_json)
    prompt_texts={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded()
    # All ranges must come from published rubric metadata, not held-out labels.
    missing=[pid for pid in df[args.prompt_col].unique() if args.trait not in ranges.get(pid,{})]
    if missing: raise ValueError(f'Missing explicit rubric range for {args.trait}: {missing}')
    fallback={}
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for seed in [int(v) for v in args.seeds.split(',') if v.strip()]:
        cfg=copy.copy(args)
        cfg.seed=seed
        cfg.output_dir=str(root/args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt))
        if args.skip_existing and (Path(cfg.output_dir)/'run_summary.json').exists():
            logging.info('Skip completed seed %d',seed)
            continue
        summaries.append(run_seed(cfg,df,meta,prompt_texts,ranges,fallback))
    if summaries:pd.DataFrame(summaries).to_csv(root/'base_multi_seed_summary.csv',index=False)
    logging.info('V37 no-evidence baseline training complete')


if __name__=='__main__':main()
