#!/usr/bin/env python3
"""V22 variant: learned-pool raw evidence + matching-weighted relative evidence.

For each labelled essay and EACH candidate score-level rubric, encode
    tokenizer(essay + task context, rubric description)
with a single shared DeBERTa encoder. Joint token states are separated into essay and rubric states and passed into
explicit rubric-query/essay-key-value cross attention. The relative evidence d_k is fed to a matching MLP.
Raw evidence z_k is pooled with the ORIGINAL learned pooling weights a_k. Relative evidence d_k is pooled
with matching MLP softmax probabilities p_k. Concatenate [sum(a_k*z_k), sum(p_k*d_k)] and regress
using a 2*hidden-width regression input. No CLS, post-evidence normalization, or score residual anchor.
Soft CE and gold-distance pairwise hinge supervise matching. Regression MSE gradients also reach matching.
Gold resolved scores supervise regression and matching labels; no gold score is supplied as an encoder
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

ARCH = 'joint_sequential_raw_learned_plus_relative_matching_pooled_regression_v22_variant'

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

class RubricLevelAESDataset(Dataset):
    def __init__(self,df,essay_tokenizer,trait_cols,prompt_col,text_col,prompt_text_map,
                 score_ranges,global_trait_fallback,max_length,prompt_meta,
                 score_rubric_text_field='cross_attention_score_texts',
                 include_source_excerpt=False,source_excerpt_chars=1200,
                 include_prompt_id_in_essay_encoder=False, rubric_tokenizer=None,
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
        self.labels_norm=[];self.label_mask=[];self.soft_targets=[]
        for i,row in self.df.iterrows():
            pid=self.prompt_ids[i]; items=self.rubric_items[pid][self.trait]
            if not items: raise ValueError(f'No {self.trait} rubric for prompt {pid}')
            description=prompt_meta.get(pid,{}).get('description') or prompt_text_map.get(pid,'')
            pctx=f'Prompt description: {description}. '
            # V22: no literal prompt identifier in encoder input (prompt description remains).
            essay=f'{pctx} Essay: {str(row.get(text_col, ""))}'
            essay_ids=essay_tokenizer.encode(essay,add_special_tokens=False,truncation=True,max_length=self.essay_token_budget)
            ids=[]; masks=[]; essay_masks=[]; rubric_masks=[]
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
                # The tokenizer decides the special-token layout. Assign segment IDs by
                # identifying real non-special tokens, avoiding unreliable token_type_ids.
                specials=essay_tokenizer.get_special_tokens_mask(essay_ids,rids,already_has_special_tokens=False)
                non_special=[j for j,value in enumerate(specials) if value==0]
                if len(non_special)!=len(essay_ids)+len(rids):
                    raise ValueError('Unexpected tokenizer pair special-token layout')
                em=[0]*self.max_length; rm=[0]*self.max_length
                for j in non_special[:len(essay_ids)]: em[j]=1
                for j in non_special[len(essay_ids):]: rm[j]=1
                ids.append(enc['input_ids']);masks.append(enc['attention_mask'])
                essay_masks.append(em);rubric_masks.append(rm)
            while len(ids)<self.max_candidates:
                ids.append([essay_tokenizer.pad_token_id]*self.max_length)
                masks.append([0]*self.max_length)
                essay_masks.append([0]*self.max_length);rubric_masks.append([0]*self.max_length)
            self.pairs[i]=(torch.tensor(ids,dtype=torch.long),torch.tensor(masks,dtype=torch.long),
                           torch.tensor(essay_masks,dtype=torch.bool),torch.tensor(rubric_masks,dtype=torch.bool))
            raw=pd.to_numeric(pd.Series([row.get(self.trait,np.nan)]),errors='coerce').iloc[0]
            if pd.isna(raw):
                self.labels_norm.append(0.)
                self.label_mask.append(0.)
                self.soft_targets.append(np.zeros(self.max_candidates,dtype=np.float32))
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
                # Linear interpolation between nearest rubric levels on normalized
                # resolved-score scale (e.g. P7 gold 3 => 0.5 at levels 1 and 2).
                target=np.zeros(self.max_candidates,dtype=np.float32)
                if len(rubric_norm)==1: target[0]=1.
                elif gold_norm <= rubric_norm[0]: target[0]=1.
                elif gold_norm >= rubric_norm[-1]: target[len(rubric_norm)-1]=1.
                else:
                    hi_idx=int(np.searchsorted(rubric_norm,gold_norm,side='left'))
                    lo_idx=max(0,hi_idx-1)
                    if abs(float(rubric_norm[hi_idx]-rubric_norm[lo_idx]))<1e-10:
                        target[hi_idx]=1.
                    else:
                        frac=float((gold_norm-rubric_norm[lo_idx])/(rubric_norm[hi_idx]-rubric_norm[lo_idx]))
                        target[lo_idx]=1-frac;target[hi_idx]=frac
                self.soft_targets.append(target)
        self.label_mask=np.asarray(self.label_mask,dtype=np.float32).reshape(-1,1)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        ids,mask,essay_mask,rubric_mask=self.pairs[i]
        pid=self.prompt_ids[i];items=self.rubric_items[pid][self.trait]
        scores=np.array([v for v,_ in items],dtype=float)
        norm=(scores-scores.min())/(scores.max()-scores.min()) if len(scores)>1 and scores.max()>scores.min() else np.zeros(len(scores))
        values=torch.zeros((1,self.max_candidates),dtype=torch.float32)
        values[0,:len(scores)]=torch.tensor(norm,dtype=torch.float32)
        candidate_mask=torch.zeros((1,self.max_candidates),dtype=torch.float32)
        candidate_mask[0,:len(scores)]=1.
        return {'input_ids':ids,'attention_mask':mask,'essay_segment_mask':essay_mask,
                'rubric_segment_mask':rubric_mask,'candidate_mask':candidate_mask,
                'soft_targets':torch.tensor(self.soft_targets[i],dtype=torch.float32).unsqueeze(0),
                'candidate_values_norm':values,
                'labels':torch.tensor([self.labels_norm[i]],dtype=torch.float32),
                'label_mask':torch.tensor([float(self.label_mask[i,0])],dtype=torch.float32),
                'idx':torch.tensor(i,dtype=torch.long)}

class SequentialEvidenceRegressionScorer(nn.Module):
    """V22 variant: raw + relative evidence streams for regression.

    For each essay/rubric level, a shared DeBERTa jointly encodes both segments.
    The contextualized rubric tokens query contextualized essay tokens using MHA.
    Raw evidence uses the existing learned pooling head; relative evidence uses
    the matching MLP softmax as its pooling weights. Their concatenation is
    fed to regression. No CLS, projection, LayerNorm, or residual score anchor.
    """
    def __init__(self, essay_model_name='microsoft/deberta-v3-base', dropout=.1,
                 trait_cols=None, gradient_checkpointing=False, cross_attn_heads=8,
                 matching_hidden=256, pooling_hidden=256, regression_hidden=256,
                 **unused):
        super().__init__()
        self.trait_cols=list(trait_cols or ['organization'])
        self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        if gradient_checkpointing:
            print('WARNING: gradient checkpointing disabled as in the V20 baseline',flush=True)
        if hasattr(self.essay_encoder,'gradient_checkpointing_disable'):
            self.essay_encoder.gradient_checkpointing_disable()
        if hasattr(self.essay_encoder.config,'use_cache'):
            self.essay_encoder.config.use_cache=False
        hidden=self.essay_encoder.config.hidden_size
        if hidden%cross_attn_heads:
            raise ValueError('hidden_size must divide cross_attn_heads')
        self.evidence_cross_attention=nn.MultiheadAttention(
            hidden,cross_attn_heads,dropout=dropout,batch_first=True)
        self.matching_head=nn.Sequential(nn.Dropout(dropout),nn.Linear(hidden,matching_hidden),
                                         nn.GELU(),nn.Linear(matching_hidden,1))
        self.pooling_head=nn.Sequential(nn.Linear(hidden,pooling_hidden),nn.Tanh(),
                                        nn.Linear(pooling_hidden,1))
        self.regression_head=nn.Sequential(nn.Linear(2*hidden,regression_hidden),nn.GELU(),
                                           nn.Dropout(dropout),nn.Linear(regression_hidden,1))
        nn.init.zeros_(self.regression_head[-1].bias)

    @staticmethod
    def compact_tokens(hidden,mask):
        counts=mask.sum(-1)
        if not bool((counts>0).all()):
            raise ValueError('Valid essay/rubric pair must have nonempty segments')
        width=int(counts.max().item())
        indices=torch.argsort(mask.int(),dim=1,descending=True,stable=True)[:,:width]
        gathered=torch.gather(hidden,1,indices.unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
        valid=torch.arange(width,device=mask.device).unsqueeze(0)<counts.unsqueeze(1)
        return gathered,valid

    def forward(self,input_ids,attention_mask,score_rubric_input_ids=None,
                score_rubric_attention_mask=None,candidate_mask=None,
                candidate_values_norm=None,return_alignment=False,
                essay_segment_mask=None,rubric_segment_mask=None,**unused):
        if candidate_mask is None or essay_segment_mask is None or rubric_segment_mask is None:
            raise ValueError('candidate_mask and essay/rubric segment masks required')
        b,c,length=input_ids.shape
        valid=candidate_mask[:,0,:].bool()
        if not bool(valid.any(dim=1).all()):
            raise ValueError('At least one valid rubric level required per essay')
        flat_valid=valid.reshape(-1)
        flat_indices=flat_valid.nonzero(as_tuple=True)[0]
        ids=input_ids.reshape(b*c,length)[flat_valid]
        att=attention_mask.reshape(b*c,length)[flat_valid]
        emask=essay_segment_mask.reshape(b*c,length)[flat_valid].bool()
        rmask=rubric_segment_mask.reshape(b*c,length)[flat_valid].bool()
        hidden=self.essay_encoder(input_ids=ids,attention_mask=att).last_hidden_state
        essay,essay_valid=self.compact_tokens(hidden,emask)
        rubric,rubric_valid=self.compact_tokens(hidden,rmask)
        # Diagnostic-only representations IMMEDIATELY after the joint DeBERTa
        # encoder and BEFORE explicit rubric-to-essay cross-attention.
        # Mean pooling is masked so padding does not affect cosine similarity.
        # The model's prediction pathway does NOT use these pooled vectors.
        if return_alignment:
            essay_pooled=(essay*essay_valid.unsqueeze(-1)).sum(1)/essay_valid.sum(1,keepdim=True).clamp_min(1)
            rubric_pooled=(rubric*rubric_valid.unsqueeze(-1)).sum(1)/rubric_valid.sum(1,keepdim=True).clamp_min(1)
        # Padded rubric query slots are excluded from evidence pooling.
        # No gold score enters the encoder or prediction components.
        cross,attn=self.evidence_cross_attention(query=rubric,key=essay,value=essay,
            key_padding_mask=~essay_valid,need_weights=return_alignment,
            average_attn_weights=False)
        raw_evidence=(cross*rubric_valid.unsqueeze(-1)).sum(1)/rubric_valid.sum(1,keepdim=True).clamp_min(1)
        h=raw_evidence.shape[-1]
        evidence=raw_evidence.new_zeros((b*c,h)).index_copy(0,flat_indices,raw_evidence).reshape(b,c,h)
        # V22: subtract the VALID-level mean for each essay. The resulting
        # d_k isolates within-essay, rubric-level differences. Never include
        # padded levels when computing the mean, and never detach gradients.
        evidence_f32=evidence.float()
        valid_weights=valid.unsqueeze(-1).to(evidence_f32.dtype)
        mean_evidence=(evidence_f32*valid_weights).sum(dim=1,keepdim=True)/valid_weights.sum(dim=1,keepdim=True).clamp_min(1.)
        relative_evidence=(evidence_f32-mean_evidence)*valid_weights
        matching_logits=self.matching_head(relative_evidence).squeeze(-1).float().masked_fill(~valid,-1e9)
        matching_probs=torch.softmax(matching_logits,dim=-1)
        pooling_logits=self.pooling_head(evidence).squeeze(-1).float().masked_fill(~valid,-1e9)
        pooling_weights=torch.softmax(pooling_logits,dim=-1)
        # Two distinct streams, each weighted by the intended head:
        # (A) raw evidence: ORIGINAL learned pooling MLP (unchanged).
        # (B) relative evidence: MATCHING MLP probabilities, with gradients
        #     from regression allowed to update the matching head.
        pooled_raw=(pooling_weights.unsqueeze(-1)*evidence.float()).sum(dim=1)
        pooled_relative=(matching_probs.unsqueeze(-1)*relative_evidence).sum(dim=1)
        pooled=torch.cat([pooled_raw,pooled_relative],dim=-1)
        preds=torch.sigmoid(self.regression_head(pooled).float())
        result={'preds':preds,'level_logits':matching_logits.unsqueeze(1),
                'matching_probs':matching_probs.unsqueeze(1),
                'level_weights':pooling_weights.unsqueeze(1)}
        if return_alignment:
            essay_pre_cross=essay_pooled.new_zeros((b*c,h)).index_copy(0,flat_indices,essay_pooled).reshape(b,c,h)
            rubric_pre_cross=rubric_pooled.new_zeros((b*c,h)).index_copy(0,flat_indices,rubric_pooled).reshape(b,c,h)
            result.update({'pre_cross_essay_representations':essay_pre_cross,
                           'pre_cross_rubric_representations':rubric_pre_cross,
                           'cross_evidence_representations':raw_evidence,
                           'evidence_level_representations':evidence,
                           'level_relative_evidence_representations':relative_evidence,
                           'cross_token_attention':attn,
                           'pooling_logits':pooling_logits.unsqueeze(1),
                           'attention_pooled_representation':pooled_raw,
                           'raw_pooled_representation':pooled_raw,
                           'relative_pooled_representation':pooled_relative,
                           'regression_representation':pooled})
        return result

def masked_regression_loss_local(preds,targets,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not bool(valid.any()):return preds.sum()*0
    if loss_type=='huber':return F.huber_loss(preds[valid],targets[valid],delta=huber_delta)
    return F.mse_loss(preds[valid],targets[valid])

def masked_soft_matching_loss(logits,soft_targets,label_mask,candidate_mask):
    valid=(label_mask[:,0]>0.5)
    if not bool(valid.any()):return logits.sum()*0.0
    logit=logits[:,0,:].float().masked_fill(candidate_mask[:,0,:]<0.5,-1e9)
    targets=soft_targets[:,0,:].float()
    return -(targets[valid]*F.log_softmax(logit[valid],dim=-1)).sum(-1).mean()

def masked_pairwise_ordinal_ranking_loss(logits, soft_targets, gold_norm,
                                          label_mask, candidate_mask,
                                          candidate_values_norm, margin=0.5):
    """Distance-aware, soft-label-compatible ranking among rubric logits.

    Pair i->j exists only if i has positive soft target probability and j is
    strictly FARTHER from the resolved gold score than i. The required logit
    gap is margin * (distance_j - distance_i) in normalized score units.
    Handles interpolated P7/P8 gold scores without imposing contradictory
    ranking between the two bracketing positive candidate levels. No padding.
    """
    valid_essay=label_mask[:,0].float()>.5
    valid_level=candidate_mask[:,0].bool()
    if not bool(valid_essay.any()):return logits.sum()*0.0
    scores=candidate_values_norm[:,0,:].float()
    gold=gold_norm[:,0].float()
    targets=soft_targets[:,0,:].float()
    d=(scores-gold.unsqueeze(1)).abs()
    distance_advantage=d.unsqueeze(1)-d.unsqueeze(2) # [batch, anchor i, competitor j]: d_j - d_i
    anchors=targets.unsqueeze(2)
    valid_pairs=(valid_essay.unsqueeze(1).unsqueeze(2)
                 & valid_level.unsqueeze(2) & valid_level.unsqueeze(1)
                 & (anchors>1e-7) & (distance_advantage>1e-6))
    if not bool(valid_pairs.any()):return logits.sum()*0.0
    raw=logits[:,0,:].float()
    logit_advantage=raw.unsqueeze(2)-raw.unsqueeze(1) # m_i-m_j
    hinge=F.relu(float(margin)*distance_advantage-logit_advantage)
    weights=anchors*valid_pairs.to(dtype=hinge.dtype)
    return (hinge*weights).sum()/weights.sum().clamp_min(1.)

def forward_batch(model,batch,device):
    return model(batch['input_ids'].to(device),batch['attention_mask'].to(device),
        candidate_mask=batch['candidate_mask'].to(device),candidate_values_norm=batch['candidate_values_norm'].to(device),
        essay_segment_mask=batch['essay_segment_mask'].to(device),
        rubric_segment_mask=batch['rubric_segment_mask'].to(device))

def compute_losses(out,batch,device,loss_type,huber_delta,regression_weight,
                   ce_weight,ordinal_weight=0.1,ordinal_margin=0.5):
    reg=masked_regression_loss_local(out['preds'],batch['labels'].to(device),
        batch['label_mask'].to(device),loss_type,huber_delta)
    ce=masked_soft_matching_loss(out['level_logits'],batch['soft_targets'].to(device),
        batch['label_mask'].to(device),batch['candidate_mask'].to(device))
    ordinal=masked_pairwise_ordinal_ranking_loss(
        out['level_logits'],batch['soft_targets'].to(device),batch['labels'].to(device),
        batch['label_mask'].to(device),batch['candidate_mask'].to(device),
        batch['candidate_values_norm'].to(device),margin=ordinal_margin)
    total=regression_weight*reg+ce_weight*ce+ordinal_weight*ordinal
    return total,reg,ce,ordinal

def evaluate_model(model,dataloader,dataset,trait_cols,score_ranges,global_trait_fallback,device,
                   round_step,loss_type,huber_delta,regression_weight,ce_weight,
                   ordinal_weight=0.1,ordinal_margin=0.5):
    model.eval();losses=[];regloss=[];celoss=[];rankloss=[];gold=[];pred=[]
    with torch.no_grad():
        for batch in dataloader:
            out=forward_batch(model,batch,device)
            loss,reg,ce,rank=compute_losses(out,batch,device,loss_type,huber_delta,
                regression_weight,ce_weight,ordinal_weight,ordinal_margin)
            losses.append(loss.item());regloss.append(reg.item());celoss.append(ce.item());rankloss.append(rank.item())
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
        'ordinal_loss':float(np.mean(rankloss)) if rankloss else float('nan'),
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
                    f'pooling_weights_{trait}':json.dumps(out['level_weights'][i,0,:n].cpu().tolist()),
                    f'matching_weights_{trait}':json.dumps(out['matching_probs'][i,0,:n].cpu().tolist()),
                    f'matching_logits_{trait}':json.dumps(out['level_logits'][i,0,:n].cpu().tolist()),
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
        include_prompt_id_in_essay_encoder=False,  # V22 always omits literal prompt IDs
        include_score_number=args.include_score_number)

def parse_args():
    p=argparse.ArgumentParser(description='V22 variant: learned raw pooling + matching-weighted relative pooling + ordinal ranking AES')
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
    p.add_argument('--cross_attn_heads',type=int,default=8)
    p.add_argument('--matching_hidden',type=int,default=256)
    p.add_argument('--ce_weight',type=float,default=0.5)
    p.add_argument('--ordinal_weight',type=float,default=0.1,help='Weight of pairwise ordinal ranking loss')
    p.add_argument('--ordinal_margin',type=float,default=0.5,help='Margin multiplier on normalized ordinal score gaps')
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse');p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=1.)
    p.add_argument('--pooling_hidden',type=int,default=256)
    p.add_argument('--regression_hidden',type=int,default=256)
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--gradient_checkpointing',action='store_true')
    p.add_argument('--save_split_files',action='store_true');p.add_argument('--run_zero_shot_eval',action='store_true')
    return p.parse_args()

def train_one_seed(args):
    ensure_dir(args.output_dir);set_seed(args.seed)
    if args.ce_weight < 0 or args.ordinal_weight < 0 or args.ordinal_margin < 0:
        raise ValueError('Matching CE/ordinal weights and ordinal margin must be nonnegative')
    # Unlike V21, explicit prompt ID strings are removed in ALL V22 runs.
    args.exclude_prompt_id_in_essay_encoder=True
    if args.regression_weight <= 0:
        raise ValueError('regression_weight must be positive')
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
    if test_df.empty: raise ValueError(f'No held-out test essays for prompt {heldout}')
    if not get_score_level_rubric_items(meta,heldout,args.trait,args.score_rubric_text_field):
        raise ValueError(f'No held-out rubric for prompt {heldout}')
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
    model=SequentialEvidenceRegressionScorer(
        args.essay_model_name,args.dropout,[args.trait],args.gradient_checkpointing,
        cross_attn_heads=args.cross_attn_heads,
        matching_hidden=args.matching_hidden,
        pooling_hidden=args.pooling_hidden,
        regression_hidden=args.regression_hidden,
        ).to(device)
    optim=torch.optim.AdamW([{'params':model.essay_encoder.parameters(),'lr':args.lr},
        {'params':model.pooling_head.parameters(),'lr':args.alignment_lr},
        {'params':model.regression_head.parameters(),'lr':args.alignment_lr},
        {'params':model.evidence_cross_attention.parameters(),'lr':args.alignment_lr},
        {'params':model.matching_head.parameters(),'lr':args.alignment_lr},
],weight_decay=args.weight_decay)
    steps=max(1,math.ceil(len(loaders[0])/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optim,int(steps*args.warmup_ratio),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-1e9;best_epoch=-1;stale=0;history=[]
    for epoch in range(1,args.num_epochs+1):
        model.train();optim.zero_grad(set_to_none=True);trainloss=[]
        for step,batch in enumerate(tqdm(loaders[0],desc=f'Base seed {args.seed} epoch {epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=forward_batch(model,batch,device)
                loss,reg,ce,rank=compute_losses(out,batch,device,args.loss_type,args.huber_delta,
                    args.regression_weight,args.ce_weight,args.ordinal_weight,args.ordinal_margin)
            scaler.scale(loss/args.grad_accum_steps).backward()
            trainloss.append(loss.detach().item())
            if step%args.grad_accum_steps==0 or step==len(loaders[0]):
                scaler.unscale_(optim);torch.nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True);scheduler.step()
        dev=evaluate_model(model,loaders[1],dss[1],[args.trait],ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight,
            args.ordinal_weight,args.ordinal_margin)
        history.append({'epoch':epoch,'train_loss':float(np.mean(trainloss)),
            'dev_mean_qwk':dev['mean_qwk'],'dev_loss':dev['loss'],
            'dev_reg_loss':dev['reg_loss'],'dev_ce_loss':dev['ce_loss'],
            'dev_ordinal_loss':dev['ordinal_loss']})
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
                'exclude_prompt_id_in_essay_encoder':args.exclude_prompt_id_in_essay_encoder,
                'include_source_excerpt':args.include_source_excerpt,
                'source_excerpt_chars':args.source_excerpt_chars,
                'cross_attn_heads':args.cross_attn_heads,
                'matching_hidden':args.matching_hidden,
                'ce_weight':args.ce_weight,
                'ordinal_weight':args.ordinal_weight,'ordinal_margin':args.ordinal_margin,
                'pooling_hidden':args.pooling_hidden,'regression_hidden':args.regression_hidden,
                 'regression_input_streams':'raw_learned_plus_relative_matching',
                
                'regression_weight':args.regression_weight,
                 'supervision':'raw_learned_plus_relative_matching_weighted_regression_and_matching_softCE_ordinal_hinge',
                 'score_mapping':'denormalize_using_utils_trait_range',
                 'representation':'concat_learned_raw_pool_and_matching_weighted_relative_pool'},
                os.path.join(outdir,'best_model.pt'))
            tok.save_pretrained(outdir)
            save_json({'model_architecture':ARCH,'seed':args.seed,'heldout_prompt':heldout,
                'trait_cols':[args.trait],'max_length':args.max_length,
                'essay_token_budget':args.essay_token_budget,'rubric_token_budget':args.rubric_token_budget,
                'include_score_number':args.include_score_number,
                'exclude_prompt_id_in_essay_encoder':args.exclude_prompt_id_in_essay_encoder,
                'include_source_excerpt':args.include_source_excerpt,
                'source_excerpt_chars':args.source_excerpt_chars,
                'cross_attn_heads':args.cross_attn_heads,
                'matching_hidden':args.matching_hidden,
                'ce_weight':args.ce_weight,
                'ordinal_weight':args.ordinal_weight,'ordinal_margin':args.ordinal_margin,
                'pooling_hidden':args.pooling_hidden,'regression_hidden':args.regression_hidden,
                 'regression_input_streams':'raw_learned_plus_relative_matching',
                
                'regression_weight':args.regression_weight,
                 'supervision':'raw_learned_plus_relative_matching_weighted_regression_and_matching_softCE_ordinal_hinge',
                 'score_mapping':'denormalize_using_utils_trait_range',
                 'representation':'concat_learned_raw_pool_and_matching_weighted_relative_pool'},
                os.path.join(outdir,'training_config.json'))
            shutil.copyfile(args.prompt_meta_json,os.path.join(outdir,'prompt_meta_used.json'))
            save_json(dev,os.path.join(outdir,'best_dev_metrics.json'))
        else:stale+=1
        if stale>=args.patience:break
    if args.run_zero_shot_eval:
        ckpt=torch.load(os.path.join(args.output_dir,'best_checkpoint','best_model.pt'),map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict']);model.to(device)
        met=evaluate_model(model,loaders[2],dss[2],[args.trait],ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight,
            args.ordinal_weight,args.ordinal_margin)
        save_json(met,os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_metrics.json'))
        predict_to_dataframe(model,loaders[2],dss[2],test_df,[args.trait],ranges,fallback,device,args.round_step,args.id_col,args.prompt_col,args.text_col).to_csv(os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_predictions.csv'),index=False)
    summary={'status':'completed','seed':args.seed,'heldout_prompt':heldout,'best_epoch':best_epoch,
             'best_source_dev_mean_qwk':best}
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
