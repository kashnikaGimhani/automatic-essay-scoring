#!/usr/bin/env python3
"""E1 residual extension: single-trait essay scoring with rubric-conditioned cross-attention.
Preserves the E1 mean-pooled essay path, regression head and score loss.
Uses the same prompt-aware essay input, score normalization, source splits and seeds
as the supplied project scripts. Requires the existing project utils.py.
"""
import os, sys, math, copy, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from tqdm.auto import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (MODEL_NAME, TRAIT_COLUMNS, set_seed, ensure_dir, save_json, normalize_prompt_id,
    build_prompt_text_map, build_score_ranges_from_hardcoded, build_global_trait_fallback,
    split_source_by_prompt, get_range_for_trait, normalize_score, denormalize_score, round_to_step, load_json)

ARCH = 'e1_deberta_rubric_supervised_lora_v3'
DEFAULT_ENCODER = 'microsoft/deberta-v3-base'

def parse_int_list(s): return [int(x) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='E1 single-trait essay-only base training')
    p.add_argument('--data_path',required=True); p.add_argument('--output_dir',required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompt',required=True); p.add_argument('--prompt_meta_json',required=True); p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set'); p.add_argument('--text_col',default='essay'); p.add_argument('--id_col',default='essay_id')
    p.add_argument('--dev_ratio',type=float,default=.1); p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--essay_model_name',default=DEFAULT_ENCODER); p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--rubric_model_name',default=DEFAULT_ENCODER)
    p.add_argument('--rubric_max_length',type=int,default=256)
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--cross_attn_heads',type=int,default=8)
    p.add_argument('--rubric_lr',type=float,default=1e-5)
    p.add_argument('--fusion_lr',type=float,default=1e-4)
    p.add_argument('--freeze_rubric_encoder',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--rubric_lora_r',type=int,default=8)
    p.add_argument('--rubric_lora_alpha',type=int,default=16)
    p.add_argument('--rubric_lora_dropout',type=float,default=.1)
    p.add_argument('--rubric_lora_targets',default='query_proj,value_proj,key_proj')
    p.add_argument('--gate_init',type=float,default=-1.0)
    p.add_argument('--match_weight',type=float,default=.2)
    p.add_argument('--rubric_score_weight',type=float,default=.2)
    p.add_argument('--contrast_weight',type=float,default=.1)
    p.add_argument('--contrast_margin',type=float,default=.2)
    p.add_argument('--rubric_temperature',type=float,default=1.0)
    p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
    p.add_argument('--batch_size',type=int,default=4); p.add_argument('--eval_batch_size',type=int,default=8)
    p.add_argument('--num_epochs',type=int,default=10); p.add_argument('--patience',type=int,default=3)
    p.add_argument('--num_workers',type=int,default=2); p.add_argument('--grad_accum_steps',type=int,default=1)
    p.add_argument('--warmup_ratio',type=float,default=.1); p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--max_grad_norm',type=float,default=1.); p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--head_lr',type=float,default=1e-4)
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse'); p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--round_step',type=float,default=1.); p.add_argument('--save_split_files',action='store_true')
    p.add_argument('--run_zero_shot_eval',action='store_true'); return p.parse_args()

class EssayDataset(Dataset):
    def __init__(self,df,tokenizer,trait,prompt_col,text_col,prompt_text_map,score_ranges,global_trait_fallback,max_length=480,include_prompt_id=True,prompt_meta=None):
        self.df=df.reset_index(drop=True).copy(); self.trait=trait
        self.prompt_ids=[normalize_prompt_id(x) for x in self.df[prompt_col]]
        self.score_ranges=score_ranges; self.global_trait_fallback=global_trait_fallback
        prompts=[]
        for pid in self.prompt_ids:
            desc=(prompt_meta or {}).get(pid,{}).get('description') or prompt_text_map.get(pid,f'Prompt {pid}')
            prompts.append((f'Prompt ID: {pid}. ' if include_prompt_id else '')+f'Prompt description: {desc}')
        texts=self.df[text_col].fillna('').astype(str).tolist()
        tok=tokenizer(prompts,texts,truncation=True,padding='max_length',max_length=max_length,return_tensors='pt')
        self.input_ids=tok['input_ids']; self.attention_mask=tok['attention_mask']
        self.labels=np.zeros(len(self.df),dtype=np.float32); self.label_mask=np.zeros(len(self.df),dtype=np.float32)
        if trait not in self.df.columns: raise ValueError(f'Trait {trait} not in input columns')
        for i,(pid,raw) in enumerate(zip(self.prompt_ids,pd.to_numeric(self.df[trait],errors='coerce'))):
            if pd.isna(raw): continue
            r=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
            self.labels[i]=normalize_score(float(raw),float(r['min']),float(r['max']));self.label_mask[i]=1
    def __len__(self): return len(self.df)
    def __getitem__(self,i): return {'input_ids':self.input_ids[i],'attention_mask':self.attention_mask[i],
        'labels':torch.tensor(self.labels[i]),'label_mask':torch.tensor(self.label_mask[i]),'idx':torch.tensor(i)}

def rubric_levels(prompt_meta, prompt_id, trait, field):
    """Only use actual score-level descriptions present in supplied metadata."""
    meta = prompt_meta.get(prompt_id, {})
    bank = meta.get(field, {})
    candidate = bank.get(trait, {}) if isinstance(bank, dict) else {}
    if not candidate:
        candidate = (meta.get('cross_attention_score_texts') or {}).get(trait, {})
    if not candidate:
        candidate = (meta.get('trait_score_level_directions') or {}).get(trait, {})
    if not isinstance(candidate, dict):
        return []
    items = []
    for k, v in candidate.items():
        try:
            number = float(k)
        except (ValueError, TypeError):
            continue
        if str(v).strip():
            items.append((number, str(v).strip()))
    return sorted(items, key=lambda item: item[0])


class RubricEssayDataset(EssayDataset):
    def __init__(self, *args, rubric_tokenizer=None, rubric_max_length=256,
                 score_rubric_text_field='cross_attention_score_texts', **kwargs):
        super().__init__(*args, **kwargs)
        if rubric_tokenizer is None:
            raise ValueError('rubric_tokenizer is required')
        meta = kwargs.get('prompt_meta') or {}
        levels = {pid: rubric_levels(meta, pid, self.trait, score_rubric_text_field)
                  for pid in set(self.prompt_ids)}
        for pid, items in levels.items():
            # E2 convention: missing selected-trait labels are masked, and the
            # prompt may lack rubrics. A labeled prompt still requires a rubric.
            has_labels = any(self.label_mask[i] > .5 for i, p in enumerate(self.prompt_ids) if p == pid)
            if has_labels and len(items) < 2:
                raise ValueError(f'Insufficient rubric descriptions for labeled prompt={pid}, trait={self.trait}: {len(items)} levels (at least 2 required)')
        self.max_candidates = max(1, *(len(x) for x in levels.values()))
        self.rubric_cache = {}
        self.levels_by_prompt = {}
        for pid, items in levels.items():
            self.levels_by_prompt[pid] = [float(item[0]) for item in items]
            r = get_range_for_trait(self.score_ranges,pid,self.trait,self.global_trait_fallback)
            mn,mx = float(r['min']),float(r['max'])
            count = len(items)
            values = torch.zeros(self.max_candidates,dtype=torch.float32)
            if count and mx>mn:
                values[:count] = torch.tensor([(float(x[0])-mn)/(mx-mn) for x in items],dtype=torch.float32)
            texts = [item[1] for item in items]
            count = len(texts)
            padded = texts + [''] * (self.max_candidates - count)
            encoded = rubric_tokenizer(padded, truncation=True, padding='max_length',
                                      max_length=rubric_max_length, return_tensors='pt')
            valid = torch.zeros(self.max_candidates, dtype=torch.float32)
            valid[:count] = 1
            self.rubric_cache[pid] = {'rubric_ids': encoded['input_ids'],
                                      'rubric_mask': encoded['attention_mask'],
                                      'candidate_mask': valid,'candidate_values':values}

    def __getitem__(self, i):
        value = super().__getitem__(i)
        value.update(self.rubric_cache[self.prompt_ids[i]])
        level_ids = self.levels_by_prompt[self.prompt_ids[i]]
        if self.label_mask[i] > .5 and level_ids:
            score_range = get_range_for_trait(self.score_ranges,self.prompt_ids[i],self.trait,self.global_trait_fallback)
            raw = denormalize_score(self.labels[i],float(score_range['min']),float(score_range['max']))
            matching = [j for j,v in enumerate(level_ids) if abs(float(v)-float(raw))<1e-3]
            if not matching: raise ValueError(f'Gold score {raw} lacks rubric level for {self.prompt_ids[i]}/{self.trait}: {level_ids}')
            value['target_index']=torch.tensor(matching[0],dtype=torch.long)
        else:
            value['target_index']=torch.tensor(-100,dtype=torch.long)
        return value


class EssayOnlyScorer(nn.Module):
    """DeBERTa essay regression plus LoRA-trained rubric matching, score-aware evidence and gated fusion."""
    def __init__(self,essay_model_name=DEFAULT_ENCODER,dropout=.1,
                 rubric_model_name=DEFAULT_ENCODER,cross_attn_heads=8,
                 freeze_rubric_encoder=False,rubric_lora_r=8,rubric_lora_alpha=16,
                 rubric_lora_dropout=.1,rubric_lora_targets='query_proj,value_proj,key_proj',
                 gate_init=-1.,rubric_temperature=1.):
        super().__init__()
        self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        h=self.essay_encoder.config.hidden_size
        self.regression_head=nn.Sequential(nn.LayerNorm(h),nn.Dropout(dropout),nn.Linear(h,h//2),nn.GELU(),nn.Dropout(dropout),nn.Linear(h//2,1),nn.Sigmoid())
        rubric=AutoModel.from_pretrained(rubric_model_name)
        rh=rubric.config.hidden_size
        self.freeze_rubric_encoder=freeze_rubric_encoder
        if freeze_rubric_encoder:
            for p in rubric.parameters():p.requires_grad_(False)
            self.rubric_encoder=rubric
        else:
            targets=[x.strip() for x in rubric_lora_targets.split(',') if x.strip()]
            config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,r=rubric_lora_r,lora_alpha=rubric_lora_alpha,
                lora_dropout=rubric_lora_dropout,target_modules=targets,bias='none')
            self.rubric_encoder=get_peft_model(rubric,config)
        self.rubric_lora_r=rubric_lora_r
        self.rubric_lora_alpha=rubric_lora_alpha
        self.rubric_lora_dropout=rubric_lora_dropout
        self.rubric_lora_targets=rubric_lora_targets
        self.rubric_temperature=rubric_temperature
        if rubric_temperature<=0:raise ValueError('rubric_temperature must be positive')
        if h%cross_attn_heads:raise ValueError('Hidden size must divide heads')
        self.rubric_projection=nn.Linear(rh,h) if rh!=h else nn.Identity()
        self.cross_attention=nn.MultiheadAttention(h,cross_attn_heads,batch_first=True,dropout=dropout)
        self.matching_head=nn.Sequential(nn.LayerNorm(4*h),nn.Dropout(dropout),nn.Linear(4*h,h//2),nn.GELU(),nn.Dropout(dropout),nn.Linear(h//2,1))
        self.evidence_projection=nn.Linear(h,h)
        self.rubric_norm=nn.LayerNorm(h)
        self.fusion_norm=nn.LayerNorm(h)
        self.residual_gate=nn.Parameter(torch.tensor(float(gate_init)))

    def train(self,mode=True):
        super().train(mode)
        if self.freeze_rubric_encoder:self.rubric_encoder.eval()
        return self

    def forward(self,input_ids,attention_mask,rubric_ids,rubric_mask,candidate_mask,candidate_values=None):
        essays=self.essay_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        pooled=(essays*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True).clamp(min=1)
        base_preds=self.regression_head(pooled).squeeze(-1)
        B,L,R=rubric_ids.shape
        has=candidate_mask.bool().any(-1)
        logits=pooled.new_full((B,L),-1e4,dtype=torch.float32)
        weights=pooled.new_zeros((B,L),dtype=torch.float32)
        evidence_all=pooled.new_zeros(pooled.shape)
        rubric_scores=base_preds.clone()
        if has.any():
            idx=has.nonzero(as_tuple=True)[0]
            ids=rubric_ids[idx].reshape(-1,R)
            mask=rubric_mask[idx].reshape(-1,R)
            unique,inverse=torch.unique(torch.cat((ids,mask),-1),dim=0,return_inverse=True)
            ui,um=unique[:,:R],unique[:,R:]
            if self.freeze_rubric_encoder:
                with torch.no_grad():enc=self.rubric_encoder(input_ids=ui,attention_mask=um).last_hidden_state
            else:
                enc=self.rubric_encoder(input_ids=ui,attention_mask=um).last_hidden_state
            rv=(enc*um.unsqueeze(-1)).sum(1)/um.sum(1,keepdim=True).clamp(min=1)
            rv=self.rubric_projection(rv[inverse].reshape(len(idx),L,-1))
            evidence,_=self.cross_attention(rv,essays[idx],essays[idx],key_padding_mask=~attention_mask[idx].bool(),need_weights=False)
            relation=torch.cat((rv,evidence,rv*evidence,torch.abs(rv-evidence)),-1)
            match=self.matching_head(relation).squeeze(-1).float().masked_fill(candidate_mask[idx]<.5,-1e4)
            probs=torch.softmax(match/self.rubric_temperature,dim=-1)
            ev=(probs.unsqueeze(-1).to(evidence.dtype)*evidence).sum(1)
            evidence_all=evidence_all.index_copy(0,idx,ev)
            logits=logits.index_copy(0,idx,match)
            weights=weights.index_copy(0,idx,probs)
            if candidate_values is not None:
                predicted=(probs*candidate_values[idx].float()).sum(-1)
                rubric_scores=rubric_scores.index_copy(0,idx,predicted.to(rubric_scores.dtype))
        gate=torch.sigmoid(self.residual_gate)
        correction=self.rubric_norm(self.evidence_projection(evidence_all))
        fused=self.fusion_norm(pooled+gate*correction*has.unsqueeze(-1))
        preds=self.regression_head(fused).squeeze(-1)
        # Without a rubric, use precisely the essay-only branch.
        preds=torch.where(has,preds,base_preds)
        return {'preds':preds,'base_preds':base_preds,'rubric_preds':rubric_scores,
            'level_logits':logits,'pool_weights':weights,'residual_gate':gate,
            'has_rubric':has,'rubric_evidence_norm':evidence_all.norm(dim=-1),
            'essay_feature_norm':pooled.norm(dim=-1)}

def forward_batch(model, batch, device):
    return model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                 batch['rubric_ids'].to(device), batch['rubric_mask'].to(device),
                 batch['candidate_mask'].to(device),batch['candidate_values'].to(device))


def regression_loss(pred,y,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not valid.any(): return pred.sum()*0
    return F.huber_loss(pred[valid],y[valid],delta=huber_delta) if loss_type=='huber' else F.mse_loss(pred[valid],y[valid])

def combined_loss(out,batch,loss_type='mse',huber_delta=1.,match_weight=.2,
                  rubric_score_weight=.2,contrast_weight=.1,contrast_margin=.2):
    y=batch['labels'].to(out['preds'].device)
    valid=batch['label_mask'].to(y.device)>.5
    targets=batch['target_index'].to(y.device)
    matching=valid & out['has_rubric'] & (targets>=0)
    final=regression_loss(out['preds'],y,valid.float(),loss_type,huber_delta)
    zero=out['preds'].sum()*0.
    if matching.any():
        ce=F.cross_entropy(out['level_logits'][matching].float(),targets[matching])
        aux=F.mse_loss(out['rubric_preds'][matching].float(),y[matching].float())
        scores=out['level_logits'][matching].float()
        gold=scores.gather(1,targets[matching,None]).squeeze(1)
        mask=batch['candidate_mask'].to(y.device)[matching].bool()
        wrong=mask.clone();wrong.scatter_(1,targets[matching,None],False)
        negative=scores.masked_fill(~wrong,-1e4).max(-1).values
        contrast=F.relu(contrast_margin+negative-gold).mean()
    else:
        ce=zero;aux=zero;contrast=zero
    total=final+match_weight*ce+rubric_score_weight*aux+contrast_weight*contrast
    return total,{'final':final.detach(),'match':ce.detach(),'rubric_score':aux.detach(),'contrast':contrast.detach()}

def evaluate_model(model,loader,ds,trait,score_ranges,global_trait_fallback,device,round_step=1.,loss_type='mse',huber_delta=1.):
    model.eval(); pred=[]; idx=[]; losses=[]
    with torch.no_grad():
        for b in loader:
            out=forward_batch(model,b,device)['preds']
            loss=regression_loss(out,b['labels'].to(device),b['label_mask'].to(device),loss_type,huber_delta)
            losses.append(float(loss));pred.extend(out.cpu().tolist());idx.extend(b['idx'].tolist())
    gold=[]; estimated=[]; exact=0; within=0; predictions=[]
    for i,p in zip(idx,pred):
        pid=ds.prompt_ids[i]; valid=bool(ds.label_mask[i]); r=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
        mn,mx=float(r['min']),float(r['max']); raw=float(denormalize_score(p,mn,mx))
        pp=float(np.clip(round_to_step(raw,round_step),mn,mx)); predictions.append((i,raw,pp))
        if valid:
            yy=float(np.clip(round_to_step(denormalize_score(ds.labels[i],mn,mx),round_step),mn,mx))
            gold.append(yy);estimated.append(pp)
    qwk=float('nan');rmse=float('nan');acc=float('nan');within_one=float('nan')
    if gold:
        rmse=float(np.sqrt(mean_squared_error(gold,estimated)));acc=float(np.mean(np.array(gold)==np.array(estimated)))
        within_one=float(np.mean(np.abs(np.array(gold)-np.array(estimated))<=round_step+1e-8))
        if len(set(gold))>1:
            try:qwk=float(cohen_kappa_score(gold,estimated,weights='quadratic'))
            except ValueError:pass
    tm={'n':len(gold),'qwk':qwk,'rmse':rmse,'accuracy':acc,'within_one_accuracy':within_one}
    return {'loss':float(np.mean(losses)) if losses else float('nan'),'mean_qwk':qwk,'mean_rmse':rmse,
        'trait_metrics':{trait:tm},'predictions':predictions}

def predict_to_dataframe(model,loader,ds,original_df,trait,score_ranges,fallback,device,round_step=1.):
    ev=evaluate_model(model,loader,ds,trait,score_ranges,fallback,device,round_step)
    result=original_df.reset_index(drop=True).copy()
    result[f'raw_pred_{trait}']=np.nan;result[f'pred_{trait}']=np.nan
    for i,raw,pp in ev['predictions']:
        result.loc[i,f'raw_pred_{trait}']=raw;result.loc[i,f'pred_{trait}']=pp
    # Record interpretable rubric-level attention pooling probabilities.
    weights_by_index = {}
    diagnostic_by_index = {}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            result_batch = forward_batch(model, batch, device)
            for i, w, mask in zip(batch['idx'].tolist(),result_batch['pool_weights'].cpu(),batch['candidate_mask']):
                weights_by_index[i] = json.dumps(w[:int(mask.sum().item())].tolist())
            for j,i in enumerate(batch['idx'].tolist()):
                diagnostic_by_index[i] = {
                    'rubric_only_score_normalized':float(result_batch['rubric_preds'][j].cpu()),
                    'essay_only_score_normalized':float(result_batch['base_preds'][j].cpu()),
                    'rubric_evidence_norm':float(result_batch['rubric_evidence_norm'][j].cpu()),
                    'essay_feature_norm':float(result_batch['essay_feature_norm'][j].cpu())}
    result[f'rubric_attention_weights_{trait}'] = [weights_by_index.get(i,'') for i in range(len(result))]
    result[f'has_rubric_{trait}'] = [bool(ds.rubric_cache[pid]['candidate_mask'].any()) for pid in ds.prompt_ids]
    result[f'rubric_level_values_{trait}'] = [json.dumps(ds.levels_by_prompt[pid]) for pid in ds.prompt_ids]
    for diagnostic in ['rubric_only_score_normalized','essay_only_score_normalized','rubric_evidence_norm','essay_feature_norm']:
        result[diagnostic] = [diagnostic_by_index[i][diagnostic] for i in range(len(result))]
    result['residual_gate'] = float(torch.sigmoid(model.residual_gate).detach().cpu())
    return result

def count_parameters(model):
    return {'total':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)}

def public_metrics(ev):return {k:v for k,v in ev.items() if k!='predictions'}

def run_one_seed(args):
    set_seed(args.seed);ensure_dir(args.output_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=pd.read_csv(args.data_path,sep=args.sep);df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
    source=df[df[args.prompt_col]!=args.heldout_prompt].reset_index(drop=True)
    target=df[df[args.prompt_col]==args.heldout_prompt].reset_index(drop=True)
    if target.empty:raise ValueError('Heldout prompt absent from data')
    train,dev=split_source_by_prompt(source,args.prompt_col,args.dev_ratio,args.seed)
    if args.save_split_files:
        ensure_dir(os.path.join(args.output_dir,'splits'))
        train.to_csv(os.path.join(args.output_dir,'splits','source_train.tsv'),sep='\t',index=False)
        dev.to_csv(os.path.join(args.output_dir,'splits','source_dev.tsv'),sep='\t',index=False)
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[args.trait]);prompts=build_prompt_text_map()
    meta=load_json(args.prompt_meta_json) if args.prompt_meta_json else {}
    meta=meta.get('prompts',meta);meta={normalize_prompt_id(k):v for k,v in meta.items()}
    tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    rtok=AutoTokenizer.from_pretrained(args.rubric_model_name,use_fast=True)
    kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompts,
        score_ranges=ranges,global_trait_fallback=fallback,max_length=args.max_length,
        include_prompt_id=not args.exclude_prompt_id_in_essay_encoder,prompt_meta=meta,
        rubric_tokenizer=rtok,rubric_max_length=args.rubric_max_length,score_rubric_text_field=args.score_rubric_text_field)
    tr=RubricEssayDataset(train,**kw);dv=RubricEssayDataset(dev,**kw);te=RubricEssayDataset(target,**kw)
    if not tr.label_mask.any():raise ValueError(f'No source training labels for {args.trait}')
    if not dv.label_mask.any():raise ValueError(f'No source dev labels for {args.trait}')
    gen=torch.Generator().manual_seed(args.seed)
    dl=lambda ds,bs,shuffle=False:DataLoader(ds,batch_size=bs,shuffle=shuffle,generator=gen if shuffle else None,
        num_workers=args.num_workers,pin_memory=(device.type=='cuda'))
    train_dl=dl(tr,args.batch_size,True);dev_dl=dl(dv,args.eval_batch_size);test_dl=dl(te,args.eval_batch_size)
    model=EssayOnlyScorer(args.essay_model_name,args.dropout,args.rubric_model_name,args.cross_attn_heads,
        args.freeze_rubric_encoder,args.rubric_lora_r,args.rubric_lora_alpha,args.rubric_lora_dropout,
        args.rubric_lora_targets,args.gate_init,args.rubric_temperature).to(device)
    optimizer=torch.optim.AdamW([
       {'params':list(model.essay_encoder.parameters()),'lr':args.lr},
       {'params':list(model.regression_head.parameters()),'lr':args.head_lr},
       {'params':[p for n,p in model.named_parameters() if p.requires_grad and
                  not n.startswith(('essay_encoder.','regression_head.','rubric_encoder.'))],
        'lr':args.fusion_lr},
       *([{'params':[p for p in model.rubric_encoder.parameters() if p.requires_grad],'lr':args.rubric_lr}]
         if not args.freeze_rubric_encoder else [])],weight_decay=args.weight_decay)
    total_steps=max(1,math.ceil(len(train_dl)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total_steps*args.warmup_ratio),total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); best=-float('inf');bad=0;history=[]
    ckdir=os.path.join(args.output_dir,'best_checkpoint');ensure_dir(ckdir)
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);tl=[]
        for step,b in enumerate(tqdm(train_dl,desc=f'{args.trait} seed={args.seed} epoch={epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=forward_batch(model,b,device)
                loss,_=combined_loss(out,b,args.loss_type,args.huber_delta,args.match_weight,
                    args.rubric_score_weight,args.contrast_weight,args.contrast_margin)
            scaler.scale(loss/args.grad_accum_steps).backward()
            if step%args.grad_accum_steps==0 or step==len(train_dl):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
            tl.append(float(loss.detach()))
        metrics=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
        history.append({'epoch':epoch,'train_loss':float(np.mean(tl)),'dev':metrics})
        save_json({'history':history},os.path.join(args.output_dir,'training_history.json'))
        print(f'epoch={epoch} dev_qwk={metrics["mean_qwk"]:.4f} dev_rmse={metrics["mean_rmse"]:.4f}',flush=True)
        q=metrics['mean_qwk']; improved=(not math.isnan(q) and q>best) or (not os.path.exists(os.path.join(ckdir,'best_model.pt')))
        if improved:
            best=q if not math.isnan(q) else best;bad=0
            torch.save({'model_state_dict':model.state_dict(),'model_architecture':ARCH,'trait':args.trait,
                'trait_cols':[args.trait],'essay_model_name':args.essay_model_name,'dropout':args.dropout,
                'rubric_model_name':args.rubric_model_name,'rubric_max_length':args.rubric_max_length,
                'score_rubric_text_field':args.score_rubric_text_field,'cross_attn_heads':args.cross_attn_heads,
                'freeze_rubric_encoder':args.freeze_rubric_encoder,
                'rubric_lora_r':args.rubric_lora_r,'rubric_lora_alpha':args.rubric_lora_alpha,
                'rubric_lora_dropout':args.rubric_lora_dropout,'rubric_lora_targets':args.rubric_lora_targets,
                'gate_init':args.gate_init,'rubric_temperature':args.rubric_temperature,
                'match_weight':args.match_weight,'rubric_score_weight':args.rubric_score_weight,
                'contrast_weight':args.contrast_weight,'contrast_margin':args.contrast_margin,
                'max_length':args.max_length,'heldout_prompt':args.heldout_prompt,'seed':args.seed,
                'include_prompt_id_in_essay_encoder':not args.exclude_prompt_id_in_essay_encoder,'prompt_meta_used':bool(args.prompt_meta_json)},os.path.join(ckdir,'best_model.pt'))
            tok.save_pretrained(ckdir)
            rtok.save_pretrained(os.path.join(ckdir,'rubric_tokenizer'))
            save_json({'seed':args.seed,'heldout_prompt':args.heldout_prompt,'trait':args.trait,'model_architecture':ARCH,'rubric_model_name':args.rubric_model_name},os.path.join(ckdir,'training_config.json'))
        else:bad+=1
        if bad>=args.patience:break
    ckpt=torch.load(os.path.join(ckdir,'best_model.pt'),map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']);model.to(device)
    final=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
    save_json(final,os.path.join(args.output_dir,'final_source_dev_metrics.json'))
    if args.run_zero_shot_eval:
        zero=public_metrics(evaluate_model(model,test_dl,te,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
        save_json(zero,os.path.join(args.output_dir,f'zero_shot_heldout_{args.heldout_prompt}_metrics.json'))
        predict_to_dataframe(model,test_dl,te,target,args.trait,ranges,fallback,device,args.round_step).to_csv(
            os.path.join(args.output_dir,f'zero_shot_heldout_{args.heldout_prompt}_predictions.csv'),index=False)
    print(f'Finished base seed={args.seed} trait={args.trait}',flush=True)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return {'seed':args.seed,'trait':args.trait,'best_dev_qwk':best,'output_dir':args.output_dir}

def main():
    args=parse_args();args.heldout_prompt=normalize_prompt_id(args.heldout_prompt);rows=[]
    for seed in parse_int_list(args.seeds):
        x=copy.copy(args);x.seed=seed;x.output_dir=os.path.join(args.output_dir,f'seed_{seed}')
        if args.skip_existing and os.path.exists(os.path.join(x.output_dir,'best_checkpoint','best_model.pt')):continue
        rows.append(run_one_seed(x))
    ensure_dir(args.output_dir);pd.DataFrame(rows).to_csv(os.path.join(args.output_dir,'base_multi_seed_summary.csv'),index=False)
if __name__=='__main__':main()
