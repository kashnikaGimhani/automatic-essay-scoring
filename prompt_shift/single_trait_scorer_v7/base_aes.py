#!/usr/bin/env python3
"""Model C2: single-trait rubric-level relationship matching with rubric-gated evidence adapter.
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
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from tqdm.auto import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (MODEL_NAME, TRAIT_COLUMNS, set_seed, ensure_dir, save_json, normalize_prompt_id,
    build_prompt_text_map, build_score_ranges_from_hardcoded, build_global_trait_fallback,
    split_source_by_prompt, get_range_for_trait, normalize_score, denormalize_score, round_to_step, load_json)

ARCH = 'model_c2_dual_deberta_rubric_lora_v1'

def parse_int_list(s): return [int(x) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='Model C2 rubric-conditioned criterion evidence adapter')
    p.add_argument('--data_path',required=True); p.add_argument('--output_dir',required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompt',required=True); p.add_argument('--prompt_meta_json',required=True); p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set'); p.add_argument('--text_col',default='essay'); p.add_argument('--id_col',default='essay_id')
    p.add_argument('--dev_ratio',type=float,default=.1); p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--essay_model_name',default='microsoft/deberta-v3-base'); p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--rubric_model_name',default='microsoft/deberta-v3-base')
    p.add_argument('--rubric_max_length',type=int,default=256)
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--cross_attn_heads',type=int,default=8)
    p.add_argument('--rubric_lr',type=float,default=1e-5)
    p.add_argument('--fusion_lr',type=float,default=1e-4)
    p.add_argument('--match_weight',type=float,default=1.0)
    p.add_argument('--base_weight',type=float,default=0.25)
    p.add_argument('--final_weight',type=float,default=1.0)
    p.add_argument('--prior_sigma',type=float,default=0.18)
    p.add_argument('--adapter_bottleneck',type=int,default=64)
    p.add_argument('--adapter_dropout',type=float,default=0.1)
    p.add_argument('--adapter_scale_init',type=float,default=0.1)
    p.add_argument('--adapter_lr',type=float,default=1e-4)
    p.add_argument('--freeze_rubric_encoder',action=argparse.BooleanOptionalAction,default=False,
                   help='If set, disables rubric LoRA and freezes rubric encoder entirely.')
    p.add_argument('--rubric_lora_r',type=int,default=8)
    p.add_argument('--rubric_lora_alpha',type=int,default=16)
    p.add_argument('--rubric_lora_dropout',type=float,default=0.1)
    p.add_argument('--rubric_lora_target_modules',default='query_proj,value_proj',
                   help='DeBERTa-v3 attention projection names. PEFT wraps rubric encoder during base training.')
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
        self.levels_by_prompt = {pid: [float(z[0]) for z in items] for pid, items in levels.items()}
        self.target_index = np.full(len(self.df), -100, dtype=np.int64)
        self.rubric_cache = {}
        for pid, items in levels.items():
            labels = [float(z[0]) for z in items]
            r = get_range_for_trait(self.score_ranges, pid, self.trait, self.global_trait_fallback)
            mn, mx = float(r['min']), float(r['max'])
            # Enforce complete coverage for observed gold scores, rather than
            # silently treating an incorrect descriptor as a positive match.
            for i, p in enumerate(self.prompt_ids):
                if p != pid or self.label_mask[i] < .5: continue
                raw = float(denormalize_score(self.labels[i], mn, mx))
                match = [j for j, z in enumerate(labels) if abs(z-raw) < 1e-3]
                if not match:
                    raise ValueError(f'No exact rubric descriptor for prompt={pid}, trait={self.trait}, gold={raw:.3f}. Available={labels}')
                self.target_index[i] = match[0]
            texts = [item[1] for item in items]
            count = len(texts)
            padded = texts + [''] * (self.max_candidates - count)
            encoded = rubric_tokenizer(padded, truncation=True, padding='max_length',
                                      max_length=rubric_max_length, return_tensors='pt')
            valid = torch.zeros(self.max_candidates, dtype=torch.float32)
            valid[:count] = 1
            norm_levels = torch.zeros(self.max_candidates, dtype=torch.float32)
            if count: norm_levels[:count] = torch.tensor([(v-mn)/(mx-mn) for v in labels],dtype=torch.float32)
            self.rubric_cache[pid] = {'rubric_ids': encoded['input_ids'],
                                      'rubric_mask': encoded['attention_mask'],
                                      'candidate_mask': valid,
                                      'candidate_values': norm_levels}

    def __getitem__(self, i):
        value = super().__getitem__(i)
        value.update(self.rubric_cache[self.prompt_ids[i]])
        value['target_index'] = torch.tensor(int(self.target_index[i]), dtype=torch.long)
        return value


class CriterionEvidenceAdapter(nn.Module):
    """Model C2: shared bottleneck; a separate rubric-dependent gate per score level.

    The rubric descriptor controls bottleneck features *before* cross-attention.
    The essay-only regression features are never modified by this adapter.
    The last adapter projection is initialized at zero (identity at initialization).
    """
    def __init__(self, dim, bottleneck=64, dropout=0.1, scale_init=0.1):
        super().__init__()
        if bottleneck < 1:
            raise ValueError('adapter bottleneck must be positive')
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        self.rubric_gate = nn.Linear(dim, bottleneck)
        # Starting near a common gate keeps the initial representation stable,
        # while still allowing differentiated level-conditioned transformations.
        nn.init.zeros_(self.rubric_gate.weight)
        nn.init.constant_(self.rubric_gate.bias, 2.0)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens, rubric_pooled):
        # tokens [B,T,D], rubric_pooled [B,L,D]
        # gates [B,L,K] affect features before the adapter output projection.
        hidden = self.dropout(F.gelu(self.down(tokens)))
        gates = torch.sigmoid(self.rubric_gate(rubric_pooled))
        modulated = hidden[:, None, :, :] * gates[:, :, None, :]
        delta = self.up(modulated)
        return tokens[:, None, :, :] + self.scale * delta, gates


class EssayOnlyScorer(nn.Module):
    """Model C2: Model B plus score-level rubric-gated criterion evidence adapter."""
    def __init__(self, essay_model_name=MODEL_NAME, dropout=.1,
                 rubric_model_name='microsoft/deberta-v3-base', cross_attn_heads=8,
                 freeze_rubric_encoder=True, prior_sigma=.18,
                 adapter_bottleneck=64, adapter_dropout=.1, adapter_scale_init=.1,
                 rubric_lora_r=8, rubric_lora_alpha=16, rubric_lora_dropout=.1,
                 rubric_lora_target_modules='query_proj,value_proj'):
        super().__init__()
        self.essay_encoder = AutoModel.from_pretrained(essay_model_name)
        h = self.essay_encoder.config.hidden_size
        self.criterion_adapter = CriterionEvidenceAdapter(h, adapter_bottleneck, adapter_dropout, adapter_scale_init)
        self.regression_head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(dropout),
            nn.Linear(h,h//2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h//2,1), nn.Sigmoid())
        self.rubric_encoder = AutoModel.from_pretrained(rubric_model_name)
        self.rubric_lora_config = dict(r=rubric_lora_r, lora_alpha=rubric_lora_alpha,
             lora_dropout=rubric_lora_dropout, target_modules=rubric_lora_target_modules)
        self.rubric_lora_enabled = not freeze_rubric_encoder
        self.rubric_lora_adapt_trainable = self.rubric_lora_enabled
        if self.rubric_lora_enabled:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=rubric_lora_r, lora_alpha=rubric_lora_alpha,
                    lora_dropout=rubric_lora_dropout,
                    target_modules=[x.strip() for x in rubric_lora_target_modules.split(',') if x.strip()],
                    bias='none')
            self.rubric_encoder = get_peft_model(self.rubric_encoder, cfg)
            if not any(p.requires_grad for p in self.rubric_encoder.parameters()):
                raise ValueError('No trainable LoRA parameters found in rubric encoder')
        rh = self.rubric_encoder.config.hidden_size
        if h % cross_attn_heads: raise ValueError('Hidden size must divide attention heads')
        self.rubric_projection = nn.Linear(rh,h) if rh != h else nn.Identity()
        self.cross_attention = nn.MultiheadAttention(h,cross_attn_heads,batch_first=True,dropout=dropout)
        self.attention_pool = nn.Linear(h,1)  # attention pooling over rubric tokens
        self.relationship_head = nn.Sequential(nn.LayerNorm(4*h),nn.Linear(4*h,h//2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(h//2,1))  # SHARED across all levels
        self.fusion_gate = nn.Parameter(torch.tensor(-2.0))
        self.prior_sigma=float(prior_sigma)
        if self.prior_sigma<=0: raise ValueError('prior_sigma must be positive')
        self.freeze_rubric_encoder=freeze_rubric_encoder
        if freeze_rubric_encoder:
            for p in self.rubric_encoder.parameters():p.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        if self.freeze_rubric_encoder or not self.rubric_lora_adapt_trainable:
            self.rubric_encoder.eval()
        return self

    def forward(self,input_ids,attention_mask,rubric_ids,rubric_mask,candidate_mask,candidate_values):
        essay_tokens=self.essay_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        pooled=(essay_tokens*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True).clamp(min=1)
        base=self.regression_head(pooled).squeeze(-1)
        B,L,R=rubric_ids.shape
        has=candidate_mask.bool().any(1)
        logits=base.new_full((B,L),-1e4)
        final=base.clone()
        probs=base.new_zeros((B,L))
        adapter_gate_means=base.new_zeros((B,L))
        if has.any():
            ix=has.nonzero(as_tuple=True)[0]
            ids=rubric_ids[ix].reshape(-1,R)
            mask=rubric_mask[ix].reshape(-1,R)
            valid=candidate_mask[ix].bool()
            unique,inverse=torch.unique(torch.cat([ids,mask],dim=1),dim=0,return_inverse=True)
            ui,um=unique[:,:R],unique[:,R:]
            # Avoid evaluating empty rubric sequences; padded levels are masked later.
            if self.freeze_rubric_encoder:
                with torch.no_grad(): enc=self.rubric_encoder(input_ids=ui,attention_mask=um).last_hidden_state
            else: enc=self.rubric_encoder(input_ids=ui,attention_mask=um).last_hidden_state
            rubric=self.rubric_projection(enc[inverse].reshape(len(ix),L,R,-1))
            rmask=mask.reshape(len(ix),L,R,1)
            rubric_pool=(rubric*rmask).sum(2)/rmask.sum(2).clamp(min=1)
            # Each level descriptor independently gates the evidence adapter.
            # The rubric encoder is frozen by default; the new gate is trainable.
            adapted_tokens, level_gates=self.criterion_adapter(essay_tokens[ix],rubric_pool)
            adapter_gate_means=adapter_gate_means.index_copy(0,ix,level_gates.mean(-1).to(adapter_gate_means.dtype))
            q=rubric.reshape(len(ix)*L,R,-1)
            k=adapted_tokens.reshape(len(ix)*L,essay_tokens.shape[1],-1)
            kmask=(~attention_mask[ix].bool())[:,None].expand(-1,L,-1).reshape(len(ix)*L,-1)
            evidence,_=self.cross_attention(q,k,k,key_padding_mask=kmask,need_weights=False)
            qmask=mask.reshape(len(ix)*L,R).bool()
            weights=self.attention_pool(torch.tanh(evidence)).squeeze(-1).float().masked_fill(~qmask,-1e4).softmax(-1)
            evidence_pool=(weights.unsqueeze(-1)*evidence).sum(1).reshape(len(ix),L,-1)
            relation=torch.cat([evidence_pool,rubric_pool,evidence_pool*rubric_pool,
                                torch.abs(evidence_pool-rubric_pool)],dim=-1)
            match_logits=self.relationship_head(relation).squeeze(-1).float().masked_fill(~valid,-1e4)
            levels=candidate_values[ix].float()
            prior=-0.5*((levels-base[ix,None].float())/self.prior_sigma).square()
            prior=prior.masked_fill(~valid,-1e4)
            # Center scores to prevent a shared rubric-logit bias from affecting fusion.
            centered=match_logits.masked_fill(~valid,0)
            centered=centered-(centered.sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp(min=1))
            gate=torch.sigmoid(self.fusion_gate)
            posterior=(prior+gate*centered).masked_fill(~valid,-1e4).softmax(-1)
            predicted=(posterior*levels).sum(-1)
            logits=logits.index_copy(0,ix,match_logits.to(logits.dtype))
            final=final.index_copy(0,ix,predicted.to(final.dtype))
            probs=probs.index_copy(0,ix,posterior.to(probs.dtype))
        return {'preds':final,'base_preds':base,'rubric_logits':logits,
                'posterior':probs,'fusion_gate':torch.sigmoid(self.fusion_gate),'has_rubric':has,
                'adapter_gate_means':adapter_gate_means}


def forward_batch(model,batch,device):
    return model(batch['input_ids'].to(device),batch['attention_mask'].to(device),
                 batch['rubric_ids'].to(device),batch['rubric_mask'].to(device),
                 batch['candidate_mask'].to(device),batch['candidate_values'].to(device))


def combined_loss(out,batch,match_weight=1.0,base_weight=.25,final_weight=1.0,
                  loss_type='mse',huber_delta=1.):
    y=batch['labels'].to(out['preds'].device); mask=batch['label_mask'].to(y.device)
    targets=batch['target_index'].to(y.device)
    valid=(mask>.5)&(targets>=0)&out['has_rubric']
    base_loss=regression_loss(out['base_preds'],y,mask,loss_type,huber_delta)
    final_loss=regression_loss(out['preds'],y,mask,loss_type,huber_delta)
    match=F.cross_entropy(out['rubric_logits'][valid].float(),targets[valid]) if valid.any() else out['preds'].sum()*0
    total=final_weight*final_loss+base_weight*base_loss+match_weight*match
    return total,{'match':match.detach(),'base':base_loss.detach(),'final':final_loss.detach()}

def regression_loss(pred,y,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not valid.any(): return pred.sum()*0
    return F.huber_loss(pred[valid],y[valid],delta=huber_delta) if loss_type=='huber' else F.mse_loss(pred[valid],y[valid])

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
    rows={}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            o=forward_batch(model,batch,device)
            for j,i in enumerate(batch['idx'].tolist()):
                pid=ds.prompt_ids[i]; n=int(batch['candidate_mask'][j].sum().item())
                r=get_range_for_trait(score_ranges,pid,trait,fallback)
                mn,mx=float(r['min']),float(r['max'])
                rows[i]={
                    'rubric_level_values':json.dumps(ds.levels_by_prompt[pid]),
                    'rubric_matching_logits':json.dumps(o['rubric_logits'][j,:n].cpu().tolist()),
                    'rubric_posterior':json.dumps(o['posterior'][j,:n].cpu().tolist()),
                    'raw_base_prediction':float(denormalize_score(o['base_preds'][j].item(),mn,mx)),
                    'has_rubric':bool(o['has_rubric'][j].item()),
                    'adapter_gate_by_level':json.dumps(o['adapter_gate_means'][j,:n].cpu().tolist()),
                }
    for name in ['rubric_level_values','rubric_matching_logits','rubric_posterior','raw_base_prediction','has_rubric','adapter_gate_by_level']:
        result[f'{name}_{trait}']=[rows[i][name] for i in range(len(result))]
    result['fusion_gate']=float(torch.sigmoid(model.fusion_gate).detach().cpu())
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
    model=EssayOnlyScorer(args.essay_model_name,args.dropout,args.rubric_model_name,args.cross_attn_heads,args.freeze_rubric_encoder,args.prior_sigma,
        args.adapter_bottleneck,args.adapter_dropout,args.adapter_scale_init,
        args.rubric_lora_r,args.rubric_lora_alpha,args.rubric_lora_dropout,
        args.rubric_lora_target_modules).to(device)
    optimizer=torch.optim.AdamW([
       {'params':list(model.essay_encoder.parameters()),'lr':args.lr},
       {'params':list(model.regression_head.parameters()),'lr':args.head_lr},
       {'params':list(model.criterion_adapter.parameters()),'lr':args.adapter_lr},
       {'params':[p for n,p in model.named_parameters() if p.requires_grad and
                  not n.startswith(('essay_encoder.','regression_head.','rubric_encoder.','criterion_adapter.'))],
        'lr':args.fusion_lr},
       *([{'params':list(model.rubric_encoder.parameters()),'lr':args.rubric_lr}]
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
                loss,_=combined_loss(out,b,args.match_weight,args.base_weight,args.final_weight,args.loss_type,args.huber_delta)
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
                'freeze_rubric_encoder':args.freeze_rubric_encoder,'prior_sigma':args.prior_sigma,
                'adapter_bottleneck':args.adapter_bottleneck,'adapter_dropout':args.adapter_dropout,
                'adapter_scale_init':args.adapter_scale_init,
                'rubric_lora_config':model.rubric_lora_config,
                'max_length':args.max_length,'heldout_prompt':args.heldout_prompt,'seed':args.seed,
                'include_prompt_id_in_essay_encoder':not args.exclude_prompt_id_in_essay_encoder,'prompt_meta_used':bool(args.prompt_meta_json)},os.path.join(ckdir,'best_model.pt'))
            tok.save_pretrained(ckdir)
            rtok.save_pretrained(os.path.join(ckdir,'rubric_tokenizer'))
            save_json({'seed':args.seed,'heldout_prompt':args.heldout_prompt,'trait':args.trait,'model_architecture':ARCH,'rubric_model_name':args.rubric_model_name,
                'rubric_lora_config':model.rubric_lora_config},os.path.join(ckdir,'training_config.json'))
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
