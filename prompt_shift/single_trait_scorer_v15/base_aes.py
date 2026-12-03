#!/usr/bin/env python3
"""V15 single-trait AES: DeBERTa pair encoding + score-position conditioning + cross-level multi-head attention + residual representation refinement + residual nonlinear matching.

For each labelled essay and EACH candidate score-level rubric, encode
    tokenizer(essay + task context, rubric description)
with a single shared DeBERTa encoder. All candidate logits are normalized
jointly using softmax. Prediction is the expected normalized score.
Training uses soft-target CE + normalized-score MSE + distance-aware pairwise ranking.
Gold resolved scores supervise losses only; no gold score is supplied as an encoder
input or at inference time.

External dependency: the SAME ../utils.py module used by the supplied scripts.
"""
import argparse, copy, json, math, os, shutil, sys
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

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils import (TRAIT_COLUMNS, set_seed, ensure_dir, save_json, load_json,
    normalize_prompt_id, build_prompt_text_map, build_score_ranges_from_hardcoded,
    build_global_trait_fallback, split_source_by_prompt, format_metrics_for_print,
    get_range_for_trait, normalize_score, denormalize_score, round_to_step)

ARCH = 'joint_cross_level_attention_rubric_matching_v15_softce_distance_rank'

def parse_int_list(s):
    return [int(v.strip()) for v in str(s).split(',') if v.strip()]

def load_prompt_meta(path):
    obj=load_json(path); obj=obj.get('prompts',obj)
    return {normalize_prompt_id(k):v for k,v in obj.items()}

def get_score_level_rubric_items(meta, pid, trait, field='cross_attention_score_texts', include_source_excerpt=False, source_excerpt_chars=1200):
    info=meta.get(pid,{})
    content=info.get(field,{}); content=content.get(trait,{}) if isinstance(content,dict) else {}
    if not content:
        for fallback in ['cross_attention_score_texts','trait_score_level_directions']:
            d=info.get(fallback,{})
            content=d.get(trait,{}) if isinstance(d,dict) else {}
            if content: break
    out=[]
    if not isinstance(content,dict): return out
    for key,description in content.items():
        try: value=float(key)
        except (ValueError,TypeError): continue
        description=str(description).strip()
        if not description: continue
        # Score identifiers are optional, to enable description-only intervention experiments.
        if include_source_excerpt:
            src=info.get('source_material',{})
            if isinstance(src,dict) and src.get('available'):
                description += ' Source: '+str(src.get('text',''))[:source_excerpt_chars]
        out.append((value,description))
    return sorted(out,key=lambda x:x[0])

def make_soft_score_targets(gold_normalized, candidate_positions):
    """Linearly interpolate probability mass across neighboring rubric positions.

    Only normalized score position is assumed to correspond between rubric and
    final resolved-score scales. These are constructed targets, not rater labels.
    """
    positions = np.asarray(candidate_positions, dtype=np.float64)
    if positions.ndim != 1 or len(positions) == 0 or not np.all(np.isfinite(positions)):
        raise ValueError('Invalid candidate rubric positions')
    if len(positions) > 1 and np.any(np.diff(positions) <= 0):
        raise ValueError('Rubric positions must be strictly increasing')
    y = float(gold_normalized)
    if not np.isfinite(y):
        raise ValueError('Non-finite normalized gold score')
    # Clamp only interpolated SOFT TARGET, not the observed regression label.
    y = float(np.clip(y, positions[0], positions[-1]))
    target = np.zeros(len(positions), dtype=np.float32)
    if len(positions) == 1 or y <= positions[0]:
        target[0] = 1.0
    elif y >= positions[-1]:
        target[-1] = 1.0
    else:
        right = int(np.searchsorted(positions, y, side='left'))
        if np.isclose(positions[right], y, atol=1e-8):
            target[right] = 1.0
        else:
            left = right - 1
            t = (y - positions[left]) / (positions[right] - positions[left])
            target[left], target[right] = 1.0 - t, t
    return target


class RubricLevelAESDataset(Dataset):
    def __init__(self,df,essay_tokenizer,trait_cols,prompt_col,text_col,prompt_text_map,
                 score_ranges,global_trait_fallback,max_length,prompt_meta,
                 score_rubric_text_field='cross_attention_score_texts',
                 include_source_excerpt=False,source_excerpt_chars=1200,
                 include_prompt_id_in_essay_encoder=True, rubric_tokenizer=None,
                 rubric_max_length=128, mil_max_sentences=48,
                 essay_token_budget=370, rubric_token_budget=128,
                 include_score_number=False, **unused):
        self.df=df.reset_index(drop=True).copy()
        self.trait_cols=list(trait_cols)
        if len(self.trait_cols)!=1: raise ValueError('This implementation is single-trait: use --trait.')
        self.trait=self.trait_cols[0]
        self.prompt_ids=[normalize_prompt_id(v) for v in self.df[prompt_col]]
        self.max_length=int(max_length)
        self.essay_token_budget=int(essay_token_budget)
        self.rubric_token_budget=int(rubric_token_budget)
        self.rubric_items={}
        for pid in set(self.prompt_ids):
            self.rubric_items[pid]={self.trait:get_score_level_rubric_items(
                prompt_meta,pid,self.trait,score_rubric_text_field,include_source_excerpt,source_excerpt_chars)}
        self.max_candidates=max([len(v[self.trait]) for v in self.rubric_items.values()] or [0])
        if self.max_candidates==0: raise ValueError('No score-level rubric texts found; check metadata and field.')
        # Use the SAME shared tokenizer for essay and rubric. Tokenize as an actual pair.
        if self.essay_token_budget+self.rubric_token_budget+5>self.max_length:
            raise ValueError('Token budgets + 5 must not exceed max_length.')
        # Explicit truncation preserves both essay and rubric segments.
        self.pairs={}
        self.labels_norm=[];self.label_mask=[];self.soft_score_targets=[]
        for i,row in self.df.iterrows():
            pid=self.prompt_ids[i]; items=self.rubric_items[pid][self.trait]
            if not items: raise ValueError(f'No {self.trait} rubric for prompt {pid}')
            description=prompt_meta.get(pid,{}).get('description') or prompt_text_map.get(pid,'')
            pctx=f'Prompt description: {description}. '
            if include_prompt_id_in_essay_encoder: pctx=f'Prompt ID: {pid}. '+pctx
            essay=f'{pctx} Essay: {str(row.get(text_col, ""))}'
            essay_ids=essay_tokenizer.encode(essay,add_special_tokens=False,truncation=True,max_length=self.essay_token_budget)
            ids=[]; masks=[]
            for level,text in items:
                rubric=f'Trait: {self.trait.replace("_"," ")}. '
                if include_score_number: rubric+=f'Score level: {level:g}. '
                rubric+='Criteria: '+text
                rids=essay_tokenizer.encode(rubric,add_special_tokens=False,truncation=True,max_length=self.rubric_token_budget)
                enc=essay_tokenizer.prepare_for_model(essay_ids,rids,add_special_tokens=True,
                    truncation=False,padding='max_length',max_length=self.max_length,
                    return_attention_mask=True)
                if len(enc['input_ids'])!=self.max_length:
                    raise ValueError('Unexpected tokenizer padding length')
                ids.append(enc['input_ids']);masks.append(enc['attention_mask'])
            while len(ids)<self.max_candidates:
                ids.append([essay_tokenizer.pad_token_id]*self.max_length)
                masks.append([0]*self.max_length)
            self.pairs[i]=(torch.tensor(ids,dtype=torch.long),torch.tensor(masks,dtype=torch.long))
            raw=pd.to_numeric(pd.Series([row.get(self.trait,np.nan)]),errors='coerce').iloc[0]
            if pd.isna(raw):
                self.labels_norm.append(0.)
                self.label_mask.append(0.)
                self.soft_score_targets.append(np.zeros(len(items),dtype=np.float32))
            else:
                scores=np.array([s for s,_ in items],dtype=float)
                rng=get_range_for_trait(score_ranges,pid,self.trait,global_trait_fallback)
                lo,hi=float(rng['min']),float(rng['max'])
                raw=float(raw)
                if not hi > lo:
                    raise ValueError(f'Invalid resolved score range for prompt {pid}: {lo}, {hi}')
                if raw < lo-1e-4 or raw > hi+1e-4:
                    raise ValueError(f'Gold score {raw} for prompt {pid} outside expected resolved range [{lo},{hi}]. Check score-range metadata.')
                gold_norm=float(normalize_score(raw,lo,hi))
                rubric_norm=(scores-scores.min())/(scores.max()-scores.min()) if scores.max()>scores.min() else np.zeros_like(scores)
                self.labels_norm.append(gold_norm)
                self.label_mask.append(1.)
                self.soft_score_targets.append(make_soft_score_targets(gold_norm,rubric_norm))
        self.label_mask=np.asarray(self.label_mask,dtype=np.float32).reshape(-1,1)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        ids,mask=self.pairs[i]
        pid=self.prompt_ids[i];items=self.rubric_items[pid][self.trait]
        scores=np.array([v for v,_ in items],dtype=float)
        norm=(scores-scores.min())/(scores.max()-scores.min()) if len(scores)>1 and scores.max()>scores.min() else np.zeros(len(scores))
        values=torch.zeros((1,self.max_candidates),dtype=torch.float32)
        values[0,:len(scores)]=torch.tensor(norm,dtype=torch.float32)
        candidate_mask=torch.zeros((1,self.max_candidates),dtype=torch.float32)
        candidate_mask[0,:len(scores)]=1.
        soft_targets=torch.zeros((1,self.max_candidates),dtype=torch.float32)
        soft_targets[0,:len(scores)]=torch.as_tensor(self.soft_score_targets[i],dtype=torch.float32)
        return {'input_ids':ids,'attention_mask':mask,'candidate_mask':candidate_mask,
                'candidate_values_norm':values,'soft_score_targets':soft_targets,
                'labels':torch.tensor([self.labels_norm[i]],dtype=torch.float32),
                'label_mask':torch.tensor([float(self.label_mask[i,0])],dtype=torch.float32),
                'idx':torch.tensor(i,dtype=torch.long)}

class CrossLevelRefinement(nn.Module):
    """Listwise contextualization of candidate rubric representations for ONE essay.

    Input CLS: [B,C,H], normalized positions: [B,C], valid mask: [B,C].
    Keeps original CLS available unmodified for the base V13 logit branch.
    All cross-level computations are differentiable; padded levels are masked.
    """
    def __init__(self, hidden_size, num_heads=4, ffn_hidden=256, dropout=0.1,
                 position_scale=0.1, residual_scale=0.1):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError('Hidden size must be divisible by cross-level attention heads')
        self.position_encoder = nn.Sequential(
            nn.Linear(1, 64), nn.GELU(), nn.Linear(64, hidden_size))
        self.position_scale = nn.Parameter(torch.tensor(float(position_scale)))
        self.input_norm = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attention_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_hidden, hidden_size))
        self.ffn_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, h, positions, valid, return_attention=False):
        # The position values are score-index metadata, not gold labels.
        pos = self.position_encoder(positions.unsqueeze(-1).to(h.dtype))
        conditioned = h + self.position_scale * pos
        qkv = self.input_norm(conditioned)
        attention_out, weights = self.cross_attention(
            qkv, qkv, qkv, key_padding_mask=~valid,
            need_weights=return_attention, average_attn_weights=False)
        # Residual is on ORIGINAL CLS, retaining DeBERTa's score-related features.
        z = h + self.attention_scale * attention_out
        z = z + self.ffn_scale * self.ffn(self.ffn_norm(z))
        z = z.masked_fill(~valid.unsqueeze(-1), 0.0)
        return z, weights


class SharedRubricLevelScorer(nn.Module):
    """V15 scorer with V13-compatible outputs and extra inspection tensors.

    Gold labels are NEVER passed to forward. All candidates for the same essay
    interact via attention before their residual logit corrections are scored.
    """
    def __init__(self, essay_model_name='microsoft/deberta-v3-base', dropout=.1,
                 trait_cols=None, gradient_checkpointing=False,
                 cross_level_heads=4, cross_level_ffn_hidden=256,
                 position_scale=0.1, residual_scale=0.1,
                 matching_hidden=256, **unused):
        super().__init__()
        self.trait_cols=list(trait_cols or ['organization'])
        self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        if gradient_checkpointing:
            print('WARNING: gradient checkpointing requested but disabled to match V13 stability.',flush=True)
        if hasattr(self.essay_encoder,'gradient_checkpointing_disable'):
            self.essay_encoder.gradient_checkpointing_disable()
        enabled=[name for name,m in self.essay_encoder.named_modules()
                 if getattr(m,'gradient_checkpointing',False)]
        if enabled:
            raise RuntimeError('Gradient checkpointing remains enabled: '+str(enabled[:8]))
        if hasattr(self.essay_encoder.config,'use_cache'):
            self.essay_encoder.config.use_cache=False
        hidden=self.essay_encoder.config.hidden_size
        self.matching_head=nn.Sequential(nn.Dropout(dropout),nn.Linear(hidden,1))
        self.cross_level=CrossLevelRefinement(
            hidden_size=hidden, num_heads=cross_level_heads,
            ffn_hidden=cross_level_ffn_hidden, dropout=dropout,
            position_scale=position_scale, residual_scale=residual_scale)
        self.matching_correction=nn.Sequential(
            nn.Linear(hidden,matching_hidden),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(matching_hidden,1))
        # The correction starts at exactly zero: initial logits equal V13's
        # independent linear logits (given the same encoder/head weights).
        nn.init.zeros_(self.matching_correction[-1].weight)
        nn.init.zeros_(self.matching_correction[-1].bias)
        print('V15: cross-level 4-head attention, position conditioning, residual MLP correction',flush=True)

    def forward(self,input_ids,attention_mask,score_rubric_input_ids=None,
                score_rubric_attention_mask=None,candidate_mask=None,
                candidate_values_norm=None,return_alignment=False,**unused):
        b,c,length=input_ids.shape
        if candidate_mask is None or candidate_values_norm is None:
            raise ValueError('candidate_mask and candidate_values_norm are required')
        valid=candidate_mask[:,0,:].bool()
        if not valid.any(dim=1).all():
            raise ValueError('Each essay must have at least one valid rubric candidate')
        flat_valid=valid.reshape(-1)
        ids=input_ids.reshape(b*c,length)[flat_valid]
        masks=attention_mask.reshape(b*c,length)[flat_valid]
        hvalid=self.essay_encoder(input_ids=ids,attention_mask=masks).last_hidden_state[:,0,:]
        hidden=hvalid.shape[-1]
        # Differentiable reconstruction; do not detach the CLS representations.
        h=torch.zeros((b*c,hidden),dtype=hvalid.dtype,device=hvalid.device)
        h=h.index_copy(0,flat_valid.nonzero(as_tuple=True)[0],hvalid).reshape(b,c,hidden)
        base_logits=self.matching_head(h).squeeze(-1)
        refined,attention_weights=self.cross_level(
            h,candidate_values_norm[:,0,:],valid,
            return_attention=return_alignment)
        correction=self.matching_correction(refined).squeeze(-1)
        logits=(base_logits+correction).float().masked_fill(~valid,-1e4)
        logits=logits.unsqueeze(1)
        probabilities=torch.softmax(logits,dim=-1)
        preds=(probabilities*candidate_values_norm).sum(dim=-1)
        result={'preds':preds,'level_logits':logits,'level_weights':probabilities}
        if return_alignment:
            result.update({'joint_representations':h,'refined_representations':refined,
                           'base_logits':base_logits,'logit_corrections':correction,
                           'cross_level_attention':attention_weights})
        return result

def masked_regression_loss_local(preds,targets,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not bool(valid.any()):return preds.sum()*0
    if loss_type=='huber':return F.huber_loss(preds[valid],targets[valid],delta=huber_delta)
    return F.mse_loss(preds[valid],targets[valid])

def masked_soft_target_ce_loss(logits, soft_targets, label_mask, candidate_mask):
    """Soft cross entropy over valid rubric candidates; constructed fractional targets."""
    scores=logits.float().squeeze(1)
    q=soft_targets.float().squeeze(1)
    valid_candidates=candidate_mask.squeeze(1).bool()
    labeled=label_mask.reshape(-1)>.5
    if not bool(labeled.any()):
        return scores.sum()*0.0
    scores=scores[labeled].masked_fill(~valid_candidates[labeled],-1e4)
    q=q[labeled].masked_fill(~valid_candidates[labeled],0.0)
    sums=q.sum(dim=1)
    if not bool(torch.all(sums>0)):
        raise ValueError('Soft CE labeled essay missing nonzero target')
    q=q/sums[:,None]
    return -(q*F.log_softmax(scores,dim=-1)).sum(dim=-1).mean()


def masked_distance_ranking_loss(logits, labels, label_mask, candidate_mask,
                                 candidate_values_norm, margin=0.5, distance_tolerance=1e-6):
    """For each essay, closer levels should outrank more distant levels.

    If d_i < d_j, enforce logit_i-logit_j >= margin*(d_j-d_i), where
    d_c=abs(candidate_normalized_position_c - normalized_resolved_gold).
    Equal-distance candidates are not compared. Valid ordered pairs are
    averaged per essay; padded candidates/unknown labels are ignored.
    """
    scores=logits.float().squeeze(1)                           # [B,C]
    positions=candidate_values_norm.float().squeeze(1)          # [B,C]
    valid=candidate_mask.squeeze(1).bool()                      # [B,C]
    labeled=label_mask.reshape(-1)>.5
    if not bool(labeled.any()):
        return scores.sum()*0.0
    scores=scores[labeled]
    positions=positions[labeled]
    valid=valid[labeled]
    targets=labels.float().reshape(-1)[labeled]
    d=(positions-targets[:,None]).abs()
    # i is closer than j only if d_i < d_j. No arbitrary tie-breaking.
    distance_gap=d[:,None,:]-d[:,:,None]                        # [B,i,j] = d_j-d_i
    comparisons=(distance_gap>float(distance_tolerance)) & valid[:,:,None] & valid[:,None,:]
    # Ranking penalty m * (distance_j-distance_i) - (s_i-s_j)
    logit_advantage=scores[:,:,None]-scores[:,None,:]
    violations=F.relu(float(margin)*distance_gap-logit_advantage)
    count=comparisons.sum(dim=(1,2))
    eligible=count>0
    if not bool(eligible.any()):
        return scores.sum()*0.0
    per_essay=(violations*comparisons.float()).sum(dim=(1,2))/count.clamp_min(1)
    return per_essay[eligible].mean()


def forward_batch(model,batch,device):
    return model(batch['input_ids'].to(device),batch['attention_mask'].to(device),
        candidate_mask=batch['candidate_mask'].to(device),candidate_values_norm=batch['candidate_values_norm'].to(device))

def compute_losses(out,batch,device,loss_type,huber_delta,regression_weight,ce_weight,
                   ranking_weight=0.25,ranking_margin=0.5):
    reg=masked_regression_loss_local(out['preds'],batch['labels'].to(device),batch['label_mask'].to(device),loss_type,huber_delta)
    ce=masked_soft_target_ce_loss(out['level_logits'],batch['soft_score_targets'].to(device),
        batch['label_mask'].to(device),batch['candidate_mask'].to(device))
    ranking=masked_distance_ranking_loss(out['level_logits'],batch['labels'].to(device),
        batch['label_mask'].to(device),batch['candidate_mask'].to(device),
        batch['candidate_values_norm'].to(device),margin=ranking_margin)
    return regression_weight*reg+ce_weight*ce+ranking_weight*ranking,reg,ce,ranking

def evaluate_model(model,dataloader,dataset,trait_cols,score_ranges,global_trait_fallback,device,
                   round_step,loss_type,huber_delta,regression_weight,ce_weight,
                   ranking_weight=0.25,ranking_margin=0.5):
    model.eval();losses=[];regloss=[];celoss=[];rankloss=[];gold=[];pred=[]
    with torch.no_grad():
        for batch in dataloader:
            out=forward_batch(model,batch,device)
            loss,reg,ce,ranking=compute_losses(out,batch,device,loss_type,huber_delta,
                regression_weight,ce_weight,ranking_weight,ranking_margin)
            losses.append(loss.item());regloss.append(reg.item());celoss.append(ce.item());rankloss.append(ranking.item())
            for i,idx in enumerate(batch['idx'].tolist()):
                if batch['label_mask'][i,0]<.5:continue
                pid=dataset.prompt_ids[idx];trait=trait_cols[0]
                rng=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
                lo,hi=float(rng['min']),float(rng['max'])
                g=denormalize_score(float(batch['labels'][i,0]),lo,hi)
                p=denormalize_score(float(out['preds'][i,0]),lo,hi)
                gold.append(float(np.clip(round_to_step(g,round_step),lo,hi)))
                pred.append(float(np.clip(round_to_step(p,round_step),lo,hi)))
    qwk=float('nan')
    if len(set(gold))>1:
        qwk=float(cohen_kappa_score(gold,pred,weights='quadratic'))
    rmse=float(math.sqrt(mean_squared_error(gold,pred))) if gold else float('nan')
    return {'loss':float(np.mean(losses)) if losses else float('nan'),
        'reg_loss':float(np.mean(regloss)) if regloss else float('nan'),
        'ce_loss':float(np.mean(celoss)) if celoss else float('nan'),
        'ranking_loss':float(np.mean(rankloss)) if rankloss else float('nan'),
        'mean_qwk':qwk,'mean_rmse':rmse,
        'trait_metrics':{trait_cols[0]:{'n':len(gold),'qwk':qwk,'rmse':rmse}}}

def predict_to_dataframe(model,dataloader,dataset,original_df,trait_cols,score_ranges,global_trait_fallback,
                         device,round_step,id_col,prompt_col,text_col):
    model.eval();rows=[];trait=trait_cols[0];src=original_df.reset_index(drop=True)
    with torch.no_grad():
        for batch in dataloader:
            out=forward_batch(model,batch,device)
            for i,idx in enumerate(batch['idx'].tolist()):
                pid=dataset.prompt_ids[idx];rng=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
                lo,hi=float(rng['min']),float(rng['max'])
                value=float(denormalize_score(float(out['preds'][i,0]),lo,hi))
                gold=pd.to_numeric(pd.Series([src.iloc[idx].get(trait,np.nan)]),errors='coerce').iloc[0]
                n=int(batch['candidate_mask'][i,0].sum().item())
                row={'row_idx':idx,prompt_col:pid,f'target_{trait}':float(gold) if pd.notna(gold) else np.nan,
                    f'raw_pred_{trait}':value,f'pred_{trait}':float(np.clip(round_to_step(value,round_step),lo,hi)),
                    f'level_weights_{trait}':json.dumps(out['level_weights'][i,0,:n].cpu().tolist()),
                    f'candidate_scores_{trait}':json.dumps([v for v,_ in dataset.rubric_items[pid][trait]])}
                if id_col in src.columns:row[id_col]=src.iloc[idx][id_col]
                if text_col in src.columns:row[text_col]=src.iloc[idx][text_col]
                rows.append(row)
    return pd.DataFrame(rows)

def count_parameters(model):
    total=sum(x.numel() for x in model.parameters());train=sum(x.numel() for x in model.parameters() if x.requires_grad)
    return {'total':total,'trainable':train,'frozen':total-train}

def make_dataset(df,tokenizer,trait_cols,args,prompt_text_map,score_ranges,fallback,meta):
    return RubricLevelAESDataset(df,essay_tokenizer=tokenizer,trait_cols=trait_cols,
        prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompt_text_map,
        score_ranges=score_ranges,global_trait_fallback=fallback,max_length=args.max_length,
        essay_token_budget=args.essay_token_budget,rubric_token_budget=args.rubric_token_budget,
        prompt_meta=meta,score_rubric_text_field=args.score_rubric_text_field,
        include_source_excerpt=args.include_source_excerpt,source_excerpt_chars=args.source_excerpt_chars,
        include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
        include_score_number=args.include_score_number)

def parse_args():
    p=argparse.ArgumentParser(description='V15 cross-level rubric AES with soft targets and distance ranking')
    for name in ['data_path','output_dir','prompt_meta_json','heldout_prompt']:p.add_argument('--'+name,required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--seeds',default='12,22,32,42,52');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seed_subdir_template',default='seed_{seed}');p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--dev_ratio',type=float,default=.1)
    p.add_argument('--essay_model_name',default='microsoft/deberta-v3-base')
    p.add_argument('--max_length',type=int,default=512)
    p.add_argument('--essay_token_budget',type=int,default=370)
    p.add_argument('--rubric_token_budget',type=int,default=128)
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--include_score_number',action='store_true',help='Add score number to rubric text; off to reduce label shortcuts')
    p.add_argument('--include_source_excerpt',action='store_true');p.add_argument('--source_excerpt_chars',type=int,default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
    p.add_argument('--batch_size',type=int,default=2);p.add_argument('--eval_batch_size',type=int,default=4)
    p.add_argument('--num_epochs',type=int,default=10);p.add_argument('--patience',type=int,default=3)
    p.add_argument('--num_workers',type=int,default=2);p.add_argument('--grad_accum_steps',type=int,default=2)
    p.add_argument('--max_grad_norm',type=float,default=1.);p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--weight_decay',type=float,default=.01);p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--alignment_lr',type=float,default=1e-4)
    p.add_argument('--cross_level_heads',type=int,default=4)
    p.add_argument('--cross_level_ffn_hidden',type=int,default=256)
    p.add_argument('--matching_hidden',type=int,default=256)
    p.add_argument('--position_scale',type=float,default=0.1)
    p.add_argument('--residual_scale',type=float,default=0.1)
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse');p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=1.);p.add_argument('--ce_weight',type=float,default=1.)
    p.add_argument('--ranking_weight',type=float,default=0.25,help='Distance-aware pairwise rank weight; 0 disables ranking')
    p.add_argument('--ranking_margin',type=float,default=0.5,help='Required logit advantage per unit normalized distance difference')
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--gradient_checkpointing',action='store_true')
    p.add_argument('--save_split_files',action='store_true');p.add_argument('--run_zero_shot_eval',action='store_true')
    return p.parse_args()

def train_one_seed(args):
    ensure_dir(args.output_dir);set_seed(args.seed)
    if args.ranking_weight < 0 or args.ranking_margin < 0:
        raise ValueError('ranking_weight and ranking_margin must be nonnegative')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=pd.read_csv(args.data_path,sep=args.sep)
    df[args.prompt_col]=df[args.prompt_col].apply(normalize_prompt_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    meta=load_prompt_meta(args.prompt_meta_json);heldout=normalize_prompt_id(args.heldout_prompt)
    source=df[(df[args.prompt_col]!=heldout)&df[args.trait].notna()].copy()
    source=source[source[args.prompt_col].apply(lambda pid:len(get_score_level_rubric_items(meta,pid,args.trait,args.score_rubric_text_field))>0)].reset_index(drop=True)
    if source.empty:raise ValueError('No source labels/rubrics found')
    train_df,dev_df=split_source_by_prompt(source,args.prompt_col,args.dev_ratio,args.seed)
    test_df=df[df[args.prompt_col]==heldout].reset_index(drop=True)
    print(f'Base seed={args.seed} source train={len(train_df)} dev={len(dev_df)} target={len(test_df)}',flush=True)
    if args.save_split_files:
        path=os.path.join(args.output_dir,'splits');ensure_dir(path)
        train_df.to_csv(os.path.join(path,'source_train.tsv'),sep='\t',index=False)
        dev_df.to_csv(os.path.join(path,'source_dev.tsv'),sep='\t',index=False)
        test_df.to_csv(os.path.join(path,f'heldout_prompt_{heldout}.tsv'),sep='\t',index=False)
    prompts=build_prompt_text_map();ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(df,[args.trait]);tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    if tok.pad_token_id is None:raise ValueError('A tokenizer pad token is required')
    dss=[make_dataset(f,tok,[args.trait],args,prompts,ranges,fallback,meta) for f in [train_df,dev_df,test_df]]
    g=torch.Generator().manual_seed(args.seed)
    loaders=[DataLoader(ds,batch_size=(args.batch_size if j==0 else args.eval_batch_size),shuffle=(j==0),
        generator=g if j==0 else None,num_workers=args.num_workers,pin_memory=(device.type=='cuda')) for j,ds in enumerate(dss)]
    model=SharedRubricLevelScorer(
        args.essay_model_name,args.dropout,[args.trait],args.gradient_checkpointing,
        cross_level_heads=args.cross_level_heads,
        cross_level_ffn_hidden=args.cross_level_ffn_hidden,
        matching_hidden=args.matching_hidden,
        position_scale=args.position_scale,
        residual_scale=args.residual_scale).to(device)
    optim=torch.optim.AdamW([{'params':model.essay_encoder.parameters(),'lr':args.lr},
        {'params':model.matching_head.parameters(),'lr':args.alignment_lr},
        {'params':model.cross_level.parameters(),'lr':args.alignment_lr},
        {'params':model.matching_correction.parameters(),'lr':args.alignment_lr}],weight_decay=args.weight_decay)
    steps=max(1,math.ceil(len(loaders[0])/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optim,int(steps*args.warmup_ratio),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-1e9;best_epoch=-1;stale=0;history=[]
    for epoch in range(1,args.num_epochs+1):
        model.train();optim.zero_grad(set_to_none=True);trainloss=[];trainrank=[]
        for step,batch in enumerate(tqdm(loaders[0],desc=f'Base seed {args.seed} epoch {epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=forward_batch(model,batch,device)
                loss,reg,ce,ranking=compute_losses(out,batch,device,args.loss_type,args.huber_delta,
                    args.regression_weight,args.ce_weight,args.ranking_weight,args.ranking_margin)
            scaler.scale(loss/args.grad_accum_steps).backward()
            trainloss.append(loss.detach().item());trainrank.append(ranking.detach().item())
            if step%args.grad_accum_steps==0 or step==len(loaders[0]):
                scaler.unscale_(optim);torch.nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True);scheduler.step()
        dev=evaluate_model(model,loaders[1],dss[1],[args.trait],ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight,
            args.ranking_weight,args.ranking_margin)
        history.append({'epoch':epoch,'train_loss':float(np.mean(trainloss)),
            'train_ranking_loss':float(np.mean(trainrank)),
            'dev_mean_qwk':dev['mean_qwk'],'dev_loss':dev['loss'],
            'dev_ranking_loss':dev['ranking_loss']})
        save_json({'history':history},os.path.join(args.output_dir,'training_history.json'))
        print(format_metrics_for_print('Source dev',dev),flush=True)
        improved=np.isfinite(dev['mean_qwk']) and dev['mean_qwk']>best
        if improved or (best_epoch<0 and epoch==1):
            best=dev['mean_qwk'];best_epoch=epoch;stale=0
            outdir=os.path.join(args.output_dir,'best_checkpoint');ensure_dir(outdir)
            torch.save({'model_architecture':ARCH,'model_state_dict':model.state_dict(),
                'essay_model_name':args.essay_model_name,'trait_cols':[args.trait],
                'dropout':args.dropout,'gradient_checkpointing':args.gradient_checkpointing,
                'heldout_prompt':heldout,'seed':args.seed,'max_length':args.max_length,
                'essay_token_budget':args.essay_token_budget,'rubric_token_budget':args.rubric_token_budget,
                'score_rubric_text_field':args.score_rubric_text_field,'include_score_number':args.include_score_number,
                'cross_level_heads':args.cross_level_heads,
                'cross_level_ffn_hidden':args.cross_level_ffn_hidden,
                'matching_hidden':args.matching_hidden,
                'position_scale':args.position_scale,'residual_scale':args.residual_scale,
                'regression_weight':args.regression_weight,'ce_weight':args.ce_weight,
                'ranking_weight':args.ranking_weight,'ranking_margin':args.ranking_margin,
                 'supervision':'soft_target_ce_plus_normalized_distance_pairwise_rank',
                 'score_mapping':'rubric_and_resolved_normalized_position_correspondence'},
                os.path.join(outdir,'best_model.pt'))
            tok.save_pretrained(outdir)
            save_json({'model_architecture':ARCH,'seed':args.seed,'heldout_prompt':heldout,
                'trait_cols':[args.trait],'max_length':args.max_length,
                'essay_token_budget':args.essay_token_budget,'rubric_token_budget':args.rubric_token_budget,
                'include_score_number':args.include_score_number,
                'cross_level_heads':args.cross_level_heads,
                'cross_level_ffn_hidden':args.cross_level_ffn_hidden,
                'matching_hidden':args.matching_hidden,
                'position_scale':args.position_scale,
                'residual_scale':args.residual_scale,
                'regression_weight':args.regression_weight,'ce_weight':args.ce_weight,
                'ranking_weight':args.ranking_weight,'ranking_margin':args.ranking_margin,
                 'supervision':'soft_target_ce_plus_normalized_distance_pairwise_rank',
                 'score_mapping':'rubric_and_resolved_normalized_position_correspondence'},
                os.path.join(outdir,'training_config.json'))
            shutil.copyfile(args.prompt_meta_json,os.path.join(outdir,'prompt_meta_used.json'))
            save_json(dev,os.path.join(outdir,'best_dev_metrics.json'))
        else:stale+=1
        if stale>=args.patience:break
    if args.run_zero_shot_eval:
        ckpt=torch.load(os.path.join(args.output_dir,'best_checkpoint','best_model.pt'),map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict']);model.to(device)
        met=evaluate_model(model,loaders[2],dss[2],[args.trait],ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight,
            args.ranking_weight,args.ranking_margin)
        save_json(met,os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_metrics.json'))
        predict_to_dataframe(model,loaders[2],dss[2],test_df,[args.trait],ranges,fallback,device,args.round_step,args.id_col,args.prompt_col,args.text_col).to_csv(os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_predictions.csv'),index=False)
    summary={'status':'completed','seed':args.seed,'heldout_prompt':heldout,'best_epoch':best_epoch,
             'best_source_dev_mean_qwk':best,'ranking_weight':args.ranking_weight,
             'ranking_margin':args.ranking_margin}
    save_json(summary,os.path.join(args.output_dir,'run_summary.json'))
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return summary

def main():
    args=parse_args();seeds=parse_int_list(args.seeds) or [args.seed];rows=[]
    for seed in seeds:
        new=copy.copy(args);new.seed=seed
        new.output_dir=(args.output_dir.format(seed=seed,heldout_prompt=args.heldout_prompt)
            if '{seed}' in args.output_dir or '{heldout_prompt}' in args.output_dir
            else os.path.join(args.output_dir,args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt)))
        if args.skip_existing and os.path.exists(os.path.join(new.output_dir,'best_checkpoint','best_model.pt')):
            rows.append({'seed':seed,'status':'skipped_existing'});continue
        rows.append(train_one_seed(new))
    if '{seed}' not in args.output_dir:
        ensure_dir(args.output_dir)
        pd.DataFrame(rows).to_csv(os.path.join(args.output_dir,'base_multi_seed_summary.csv'),index=False)
    print('Base training complete.',flush=True)
if __name__=='__main__':main()
