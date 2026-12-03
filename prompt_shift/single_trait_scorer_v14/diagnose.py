#!/usr/bin/env python3
"""V14 TEST-ONLY representation and prediction diagnostics. No gradients/updates.
Place beside the exact base_aes.py and lora_adaptor.py used to train V14.
"""
import os, sys, json, math, argparse, warnings
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from base_aes import (RubricLevelAESDataset, load_prompt_meta, SharedRubricLevelScorer)
from lora_adaptor import (load_base_model, apply_lora_to_essay_encoder,
                           build_crossed_30_run_schedule, discover_split_runs)
from utils import (normalize_prompt_id, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   get_range_for_trait, denormalize_score, round_to_step)
from sklearn.metrics import cohen_kappa_score


def opts():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path',default='../data/asap_train_with_all_traits.tsv')
    p.add_argument('--prompt_meta_json',default='../data/asap_prompt_meta_v4.json')
    p.add_argument('--split_root',default='target_splits_v3')
    p.add_argument('--base_root',default='outputs_single_trait_v14')
    p.add_argument('--adapted_root',default='outputs_single_trait_v14_lora/run_30_crossed')
    p.add_argument('--output_dir',default='outputs_single_trait_v14/diagnostics_test_only')
    p.add_argument('--heldout_prompt',default='2')
    p.add_argument('--trait',default='organization')
    p.add_argument('--shots',default='0,8,64')
    p.add_argument('--base_seeds',default='12,22,32,42,52')
    p.add_argument('--split_seeds',default='12,22,32,42,52')
    p.add_argument('--run_ids',default='all',help='e.g. 1,2,3 or all (30 schedule)')
    p.add_argument('--adaptation_seed',type=int,default=1001)
    p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
    p.add_argument('--batch_size',type=int,default=4)
    p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay')
    p.add_argument('--id_col',default='essay_id')
    p.add_argument('--max_essays',type=int,default=0,help='0=all; positive for smoke test')
    p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--rubric_max_length',type=int,default=256)
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--annotations_path',default='',help='Optional heldout TEST annotations, for evaluation only')
    p.add_argument('--round_step',type=float,default=1.0)
    p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--skip_full_forward_ablations',action='store_true',help='Faster: skip re-running encoders for upstream ablations')
    p.add_argument('--device',default='auto')
    return p.parse_args()


def numbers(s): return [int(x) for x in str(s).split(',') if x.strip()]
def arr(t): return t.detach().float().cpu().numpy()
def cos(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den>1e-12 else np.nan

def entropy(w):
    w=np.asarray(w,dtype=np.float64); w=w[w>0]
    return float(-(w*np.log(w)).sum())

def stats(y,p,rounded=True):
    y=np.asarray(y,float); p=np.asarray(p,float); ok=np.isfinite(y)&np.isfinite(p)
    y=y[ok]; p=p[ok]
    if not len(y): return dict(n=0,qwk=np.nan,rmse=np.nan,mae=np.nan,bias=np.nan,within_1=np.nan)
    qwk=np.nan
    if len(y)>1 and len(np.unique(y))>1:
        try: qwk=float(cohen_kappa_score(y,p,weights='quadratic')) if rounded else np.nan
        except (ValueError,ZeroDivisionError): pass
    return dict(n=len(y),qwk=qwk,rmse=float(np.sqrt(np.mean((p-y)**2))),
                mae=float(np.mean(np.abs(p-y))),bias=float(np.mean(p-y)),
                within_1=float(np.mean(np.abs(p-y)<=1)))


def candidate_score_norm(mask):
    n=int(mask.sum().item()); return n

@contextmanager
def capture_features(model):
    record={}
    def hook_reg(m,inputs): record['features']=inputs[0].detach()
    def hook_level(m,inputs,output): record['shared_logits']=output.detach()
    def hook_essay(m,inputs,output):
        # Return output of encoder, avoid keeping full token matrices across batches.
        hidden=output.last_hidden_state if hasattr(output,'last_hidden_state') else output[0]
        record['essay_hidden']=hidden.detach()
    h1=model.regression_mlp.register_forward_pre_hook(hook_reg)
    h2=model.level_attention.register_forward_hook(hook_level)
    h3=model.essay_encoder.register_forward_hook(hook_essay)
    try: yield record
    finally: h1.remove();h2.remove();h3.remove()


def score_head(model, pair, weights, trait):
    feat=(pair*weights[...,None]).sum(dim=1)
    shared=model.regression_mlp(feat).reshape(-1)
    correction=model.trait_regression_heads[trait](feat).reshape(-1) if trait in model.trait_regression_heads else torch.zeros_like(shared)
    final=torch.sigmoid(torch.logit(shared.clamp(1e-6,1-1e-6))+correction)
    return final,shared,correction,feat


def make_pair(r,e): return torch.cat([r,e,r*e,(r-e).abs()],dim=-1)


def recompute_weights(model,pair,mask,trait,include_residual=True):
    b,c,d=pair.shape
    shared=model.level_attention(pair.reshape(b*c,d)).reshape(b,c)
    if include_residual and trait in model.trait_level_scorers:
        shared=shared+model.trait_level_scorers[trait](pair)
    return torch.softmax(shared.float().masked_fill(~mask,-1e9),dim=-1),shared


def interventions(model, out, record, batch, trait):
    # No weight updates. All conditions reuse current test-time representations.
    rv=out['rubric_vec'][:,0].float(); ev=out['evidence_vec'][:,0].float()
    pair=make_pair(rv,ev)
    mask=batch['candidate_mask'][:,0].bool()
    weights=out['level_weights'][:,0].float()
    b,c=weights.shape
    alt={}
    def add(name, p, w=weights): alt[name]=score_head(model,p,w,trait)[0]
    add('baseline_recomputed',pair)
    alt['no_regression_residual']=score_head(model,pair,weights,trait)[1]
    equal=mask.float()/mask.sum(dim=-1,keepdim=True).clamp_min(1)
    add('uniform_level_weights',pair,equal)
    hard=F.one_hot(weights.argmax(dim=-1),num_classes=c).float()
    add('hard_argmax_level_weights',pair,hard)
    gold=batch['score_class_labels'][:,0]
    if (gold>=0).any():
        good=F.one_hot(gold.clamp(0,c-1).long(),num_classes=c).float()
        alt['oracle_gold_level_weights']=score_head(model,pair,good,trait)[0]
    no_resid,_=recompute_weights(model,pair,mask,trait,include_residual=False)
    add('no_level_residual',pair,no_resid)
    # Controlled representation interventions. Rubric/evidence changes but no gradient.
    rvmean=(rv*mask[...,None]).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)[...,None]
    add('replace_rubric_with_level_mean',make_pair(rvmean.expand_as(rv),ev))
    evmean=(ev*mask[...,None]).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)[...,None]
    add('replace_evidence_with_level_mean',make_pair(rv,evmean.expand_as(ev)))
    rv_reverse=rv.clone(); ev_reverse=ev.clone()
    for i in range(b):
        n=int(mask[i].sum().item()); rv_reverse[i,:n]=rv[i,:n].flip(0); ev_reverse[i,:n]=ev[i,:n].flip(0)
    add('rubric_level_reverse_fixed_attention',make_pair(rv_reverse,ev))
    add('evidence_level_reverse_fixed_attention',make_pair(rv,ev_reverse))
    # Recompute weights on affected feature representations; downstream must respond coherently.
    for name,pr in [('rubric_level_mean_full_head',make_pair(rvmean.expand_as(rv),ev)),
                    ('evidence_level_mean_full_head',make_pair(rv,evmean.expand_as(ev))),
                    ('rubric_reverse_full_head',make_pair(rv_reverse,ev))]:
        ww,_=recompute_weights(model,pr,mask,trait)
        add(name,pr,ww)
    return alt


@contextmanager
def replace_module_forward(module, replacement):
    original=module.forward
    module.forward=replacement
    try: yield
    finally: module.forward=original


def full_forward_ablations(model,batch,trait):
    """True upstream ablations: all following stages recomputed, no weight updates."""
    def forward():
        return model(batch['input_ids'],batch['attention_mask'],
                     batch['score_rubric_input_ids'],batch['score_rubric_attention_mask'],
                     batch['candidate_mask'],batch['candidate_values_norm'],
                     sentence_ids=batch['sentence_ids'],trait_definition_ids=batch['trait_definition_ids'],
                     trait_definition_mask=batch['trait_definition_mask'])['preds'][:,0].detach()
    out={}
    if trait in model.trait_evidence_adapters:
        with replace_module_forward(model.trait_evidence_adapters[trait],lambda x:x):
            out['no_trait_sentence_adapter']=forward()
    if trait in model.trait_query_updates:
        mods=[model.trait_query_updates[trait],model.trait_key_updates[trait],model.trait_value_updates[trait]]
        orig=[m.forward for m in mods]
        try:
            for m in mods:m.forward=lambda x:torch.zeros_like(x)
            out['no_trait_qkv_updates']=forward()
        finally:
            for m,fn in zip(mods,orig):m.forward=fn
    original_guidance=model.mil_guidance_strength
    try:
        model.mil_guidance_strength=1.0 if original_guidance==0 else 0.0
        out['toggle_mil_guidance']=forward()
    finally:model.mil_guidance_strength=original_guidance
    return out


def get_base_path(a,base_seed):
    return Path(a.base_root)/f'base_prompt{a.heldout_prompt}'/f'seed_{base_seed}'/'best_checkpoint'

def get_adapt_path(a,run,k):
    return Path(a.adapted_root)/f'heldout_{a.heldout_prompt}'/run['run_name']/f'k_{k}'/'best_rubric_level_trainable.pt'


def load_model(a,run,k,device):
    base_dir=get_base_path(a,run['base_seed'])
    model,traits,ckpt=load_base_model(str(base_dir),device)
    if traits!=[a.trait]: raise ValueError(f'Trait mismatch {traits} vs {a.trait}')
    if k:
        path=get_adapt_path(a,run,k)
        state=torch.load(path,map_location='cpu')
        lc=state.get('lora_config',{})
        cfg=SimpleNamespace(lora_r=int(lc.get('r',8)),lora_alpha=int(lc.get('alpha',16)),
              lora_dropout=float(lc.get('dropout',0.1)),
              lora_target_modules=','.join(lc.get('target_modules',['query_proj','key_proj','value_proj'])),
              lora_bias=lc.get('bias','none'),use_rslora=bool(lc.get('use_rslora',False)),
              use_dora=bool(lc.get('use_dora',False)))
        model=apply_lora_to_essay_encoder(model,cfg).to(device)
        delta=state['trainable_state_dict']
        actual=model.state_dict(); bad=[key for key,v in delta.items() if key not in actual or actual[key].shape!=v.shape]
        if bad: raise RuntimeError(f'Adapted state contains missing/mismatched keys: {bad[:12]}')
        if not any('lora_' in name and name.startswith('essay_encoder') for name in delta):
            raise RuntimeError('No essay LoRA weights in adapted checkpoint; refusing misleading evaluation')
        model.load_state_dict(delta,strict=False)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model,ckpt,base_dir


def make_dataset(a,base_dir,ckpt,test_df,full_df,prompt_meta):
    atok=AutoTokenizer.from_pretrained(str(base_dir),use_fast=True)
    rdir=base_dir/'rubric_tokenizer'
    rtok=AutoTokenizer.from_pretrained(str(rdir) if rdir.exists() else ckpt['rubric_model_name'],use_fast=True)
    ranges=build_score_ranges_from_hardcoded(); fallback=build_global_trait_fallback(full_df,[a.trait])
    cfgpath=base_dir/'training_config.json'
    config=json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    return RubricLevelAESDataset(test_df,atok,rtok,[a.trait],a.prompt_col,a.text_col,
        build_prompt_text_map(),ranges,fallback,int(config.get('max_length',a.max_length)),
        int(config.get('rubric_max_length',a.rubric_max_length)),prompt_meta,
        config.get('score_rubric_text_field',a.score_rubric_text_field),
        bool(config.get('include_source_excerpt',False)),int(config.get('source_excerpt_chars',1200)),
        bool(config.get('include_prompt_id_in_essay_encoder',True)),
        int(ckpt.get('mil_max_sentences',48)),a.annotations_path),ranges,fallback


def run_diagnostics(a,run,k,test_df,full_df,meta,device,root):
    model,ckpt,base_dir=load_model(a,run,k,device)
    ds,ranges,fallback=make_dataset(a,base_dir,ckpt,test_df,full_df,meta)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers)
    pred_rows=[]; level_rows=[]; repr_rows=[]; evidence_rows=[]; variant_rows=[]; vectors={}
    score_min,score_max=map(float,(get_range_for_trait(ranges,str(a.heldout_prompt),a.trait,fallback)[x] for x in ('min','max')))
    with torch.inference_mode(),capture_features(model) as record:
        for batch in loader:
            record.clear()
            devbatch={key:(v.to(device) if torch.is_tensor(v) else v) for key,v in batch.items()}
            kw=dict(sentence_ids=devbatch['sentence_ids'],trait_definition_ids=devbatch['trait_definition_ids'],
                    trait_definition_mask=devbatch['trait_definition_mask'],return_alignment=True)
            out=model(devbatch['input_ids'],devbatch['attention_mask'],devbatch['score_rubric_input_ids'],
                      devbatch['score_rubric_attention_mask'],devbatch['candidate_mask'],
                      devbatch['candidate_values_norm'],**kw)
            saved_record={name:value.detach().clone() for name,value in record.items()}
            alt=interventions(model,out,saved_record,devbatch,a.trait)
            # Store upstream ablations separately; these rerun the *entire* forward path.
            upstream={} if a.skip_full_forward_ablations else full_forward_ablations(model,devbatch,a.trait)
            original=out['preds'][:,0].float()
            if not torch.allclose(original,alt['baseline_recomputed'],atol=2e-5,rtol=2e-5):
                raise RuntimeError('Manual prediction reconstruction disagrees with model forward')
            rub=arr(out['rubric_vec'][:,0]); ev=arr(out['evidence_vec'][:,0]);
            pair=np.concatenate([rub,ev,rub*ev,np.abs(rub-ev)],axis=-1)
            w=arr(out['level_weights'][:,0]); logits=arr(out['level_logits'][:,0])
            mil=arr(out['mil_sentence_weights'][:,0]); att=arr(out['evidence_attention'][:,0])
            sent=arr(out['mil_sentence_vec']); adapted=arr(out['mil_trait_sentence_vec'][:,0]);
            present=out['mil_sentence_present'].cpu().numpy().astype(bool)
            agg=arr(saved_record['features'][:,0]);
            shared_logits=arr(saved_record['shared_logits']).reshape(len(original),1,-1)[:,0]
            for bi,idx in enumerate(batch['idx'].tolist()):
                idx=int(idx); row=test_df.iloc[idx]; mask=batch['candidate_mask'][bi,0].numpy()>0.5
                n=int(mask.sum()); levels=[float(x) for x,_ in ds.rubric_items[ds.prompt_ids[idx]][a.trait]]
                if n<1: continue
                yi=float(row[a.trait]) if pd.notna(row[a.trait]) else np.nan
                goldlevel=int(batch['score_class_labels'][bi,0]); score=float(original[bi].item())
                raw=float(score_min+score*(score_max-score_min)); rounded=float(np.clip(round_to_step(raw,a.round_step),score_min,score_max))
                w_i=w[bi,:n]; logits_i=logits[bi,:n]; gold_idx=goldlevel if 0<=goldlevel<n else None
                expected=float(np.dot(w_i, np.asarray(levels)))
                argm=int(np.argmax(w_i)); ord_norm=(expected-min(levels))/(max(levels)-min(levels)) if max(levels)>min(levels) else 0
                expected_raw=float(score_min+ord_norm*(score_max-score_min))
                expected_round=float(np.clip(round_to_step(expected_raw,a.round_step),score_min,score_max))
                arg_raw=float(score_min+(levels[argm]-min(levels))/max(1e-8,(max(levels)-min(levels)))*(score_max-score_min))
                arg_round=float(np.clip(round_to_step(arg_raw,a.round_step),score_min,score_max))
                key={'run_id':run['run_id'],'base_seed':run['base_seed'],'split_seed':run['split_seed'],
                     'adaptation_seed':run['adaptation_seed'],'shot':k,'essay_id':str(row.get(a.id_col,idx)),
                     'row_idx':idx,'gold':yi}
                pred_rows.append({**key,'raw_pred':raw,'pred':rounded,'expected_level_raw':expected_raw,
                    'expected_level_pred':expected_round,'argmax_level_raw':arg_raw,'argmax_level_pred':arg_round,
                    'gold_level_idx':goldlevel,'level_argmax_idx':argm,'level_argmax_correct':float(argm==gold_idx) if gold_idx is not None else np.nan,
                    'gold_weight':float(w_i[gold_idx]) if gold_idx is not None else np.nan,
                    'max_weight':float(w_i.max()),'level_entropy':entropy(w_i),
                    'level_entropy_norm':entropy(w_i)/np.log(n) if n>1 else 0.,
                    'level_margin':float(np.sort(w_i)[-1]-np.sort(w_i)[-2]) if n>1 else np.nan,
                    'regression_vs_expected_abs':abs(raw-expected_raw),
                    'regression_vs_argmax_abs':abs(raw-arg_raw),
                    'num_levels':n,'num_sentences':int(present[bi].sum()),'mil_guidance_strength':float(model.mil_guidance_strength)})
                for name,v in alt.items():
                    val=float(v[bi].item()); rr=score_min+val*(score_max-score_min)
                    variant_rows.append({**key,'condition':name,'raw_pred':rr,
                        'pred':float(np.clip(round_to_step(rr,a.round_step),score_min,score_max))})
                for name,v in upstream.items():
                    rr=score_min+float(v[bi].item())*(score_max-score_min)
                    variant_rows.append({**key,'condition':name,'raw_pred':rr,
                         'pred':float(np.clip(round_to_step(rr,a.round_step),score_min,score_max))})
                variant_rows.append({**key,'condition':'baseline','raw_pred':raw,'pred':rounded})
                variant_rows.append({**key,'condition':'level_expected','raw_pred':expected_raw,'pred':expected_round})
                variant_rows.append({**key,'condition':'level_argmax','raw_pred':arg_raw,'pred':arg_round})
                # Level-specific cosine diagnostics for same essay: adjacent/nonadjacent comparisons.
                for l in range(n):
                    v_att=att[bi,l,:len(present[bi])][present[bi]]
                    norm_att=v_att/max(1e-8,float(v_att.sum()))
                    top=int(np.argmax(norm_att)) if len(norm_att) else -1
                    top_sent=int(np.flatnonzero(present[bi])[top]) if top>=0 else -1
                    level_rows.append({**key,'candidate_index':l,'candidate_value':levels[l],
                        'level_weight':float(w_i[l]),'level_logit':float(logits_i[l]),
                        'shared_level_logit':float(shared_logits[bi,l]),
                        'trait_level_residual':float(logits_i[l]-shared_logits[bi,l]),
                        'gold_level':bool(l==gold_idx),'att_entropy_norm':entropy(norm_att)/np.log(len(norm_att)) if len(norm_att)>1 else 0,
                        'att_top_weight':float(norm_att.max()) if len(norm_att) else np.nan,
                        'top_attended_sentence':top_sent,'att_to_mil_cosine':cos(norm_att,mil[bi][present[bi]]),
                        'rubric_norm':float(np.linalg.norm(rub[bi,l])),
                        'evidence_norm':float(np.linalg.norm(ev[bi,l])),
                        'pair_norm':float(np.linalg.norm(pair[bi,l]))})
                for l in range(n):
                    for m in range(l+1,n):
                        repr_rows.append({**key,'level_1':levels[l],'level_2':levels[m],
                          'level_gap':abs(levels[l]-levels[m]),'adjacent':m==l+1,
                          'rubric_cosine':cos(rub[bi,l],rub[bi,m]),
                          'evidence_cosine':cos(ev[bi,l],ev[bi,m]),
                          'pair_cosine':cos(pair[bi,l],pair[bi,m]),
                          'cross_attention_cosine':cos(att[bi,l][present[bi]],att[bi,m][present[bi]]),
                          'cross_attention_top_same':float(np.argmax(att[bi,l][present[bi]])==np.argmax(att[bi,m][present[bi]]))})
                mi=mil[bi][present[bi]]
                mw=mi/max(float(mi.sum()),1e-12)
                a_mean=(adapted[bi][present[bi]]-sent[bi][present[bi]])
                annotated=bool(batch['evidence_valid'][bi].item()>0.5)
                targets=arr(batch['evidence_targets'][bi])[:len(present[bi])][present[bi]] if annotated else None
                gold_att=att[bi,gold_idx][present[bi]] if annotated and gold_idx is not None else None
                evidence_rows.append({**key,
                    'gold_attention_mass_on_annotated':float(gold_att[targets>0].sum()) if gold_att is not None and np.any(targets>0) else np.nan,
                    'mil_mass_on_annotated':float(mw[targets>0].sum()) if targets is not None and np.any(targets>0) else np.nan,
                    'annotated_sentence_fraction':float(np.mean(targets>0)) if targets is not None else np.nan,
                    'mil_entropy_norm':entropy(mw)/np.log(len(mw)) if len(mw)>1 else 0.,
                    'mil_top_weight':float(mw.max()),'mil_vs_uniform_l1':float(np.abs(mw-1/len(mw)).sum()),
                    'adapter_delta_over_original':float(np.linalg.norm(a_mean)/(np.linalg.norm(sent[bi][present[bi]])+1e-8)),
                    'mean_att_to_mil_cosine':float(np.nanmean([cos(mw,att[bi,l][present[bi]]) for l in range(n)])),
                    'evidence_annotation_present':int(batch['evidence_valid'][bi].item()>0.5)})
                # Compact score-conditioned 3072-d embeddings for centroid diagnostics.
                if np.isfinite(yi): vectors[(idx,'agg')]=agg[bi].copy()
                if np.isfinite(yi): vectors[(idx,'essay')]=arr(saved_record['essay_hidden'][bi,0])
                if np.isfinite(yi): vectors[(idx,'evidence')]=np.average(ev[bi,:n],axis=0,weights=w_i)
    root.mkdir(parents=True,exist_ok=True)
    dfpred=pd.DataFrame(pred_rows); dflevel=pd.DataFrame(level_rows)
    pd.DataFrame(variant_rows).to_csv(root/'condition_predictions.csv',index=False)
    dfpred.to_csv(root/'essay_diagnostics.csv',index=False)
    dflevel.to_csv(root/'score_level_diagnostics.csv',index=False)
    pd.DataFrame(repr_rows).to_csv(root/'within_essay_level_pairs.csv',index=False)
    pd.DataFrame(evidence_rows).to_csv(root/'sentence_evidence_diagnostics.csv',index=False)
    # Score-conditioned centroid analysis (observational; uses labels, not trained probes).
    centroid_rows=[]; score_class=[]
    for stage in ['essay','evidence','agg']:
        groups={}
        for r in pred_rows:
            if np.isfinite(r['gold']) and (r['row_idx'],stage) in vectors:
                groups.setdefault(float(r['gold']),[]).append(vectors[(r['row_idx'],stage)])
        centroids={s:np.mean(x,axis=0) for s,x in groups.items() if len(x)}
        for x in sorted(centroids):
            for y in sorted(centroids):
                if x>=y:continue
                centroid_rows.append({'shot':k,'run_id':run['run_id'],'stage':stage,'score_1':x,'score_2':y,
                    'score_gap':y-x,'centroid_cosine':cos(centroids[x],centroids[y]),
                    'centroid_l2':float(np.linalg.norm(centroids[x]-centroids[y])),
                    'n_1':len(groups[x]),'n_2':len(groups[y])})
        for s,vecs in groups.items():
            sims=[cos(v,centroids[s]) for v in vecs]
            score_class.append({'shot':k,'run_id':run['run_id'],'stage':stage,'gold':s,
                  'n':len(vecs),'within_centroid_cosine_mean':float(np.nanmean(sims)),
                  'within_centroid_l2_mean':float(np.mean([np.linalg.norm(v-centroids[s]) for v in vecs]))})
    pd.DataFrame(centroid_rows).to_csv(root/'score_centroid_pairs.csv',index=False)
    pd.DataFrame(score_class).to_csv(root/'score_group_representations.csv',index=False)
    conds=[]
    for condition,g in pd.DataFrame(variant_rows).groupby('condition'):
        z=stats(g['gold'],g['pred']); zraw=stats(g['gold'],g['raw_pred'],rounded=False)
        conds.append({'run_id':run['run_id'],'base_seed':run['base_seed'],'split_seed':run['split_seed'],
          'adaptation_seed':run['adaptation_seed'],'shot':k,'condition':condition,**z,
          'raw_rmse':zraw['rmse'],'raw_mae':zraw['mae'],'raw_bias':zraw['bias']})
    pd.DataFrame(conds).to_csv(root/'condition_metrics.csv',index=False)
    summary={'run_id':run['run_id'],'shot':k,'base_seed':run['base_seed'],
      'split_seed':run['split_seed'],'adaptation_seed':run['adaptation_seed'],
      'n':len(dfpred),'level_accuracy':float(dfpred['level_argmax_correct'].mean()),
      'gold_weight_mean':float(dfpred['gold_weight'].mean()),
      'level_entropy_norm':float(dfpred['level_entropy_norm'].mean()),
      'regression_expected_gap':float(dfpred['regression_vs_expected_abs'].mean()),
      'base_qwk':next((z['qwk'] for z in conds if z['condition']=='baseline'),np.nan)}
    (root/'run_diagnostic_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=True))
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return summary


def main():
    a=opts(); a.heldout_prompt=normalize_prompt_id(a.heldout_prompt)
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device))
    torch.set_grad_enabled(False)
    full=pd.read_csv(a.data_path,sep=a.sep)
    full[a.prompt_col]=full[a.prompt_col].map(normalize_prompt_id)
    meta=load_prompt_meta(a.prompt_meta_json)
    split_dir=Path(a.split_root)/f'heldout_{a.heldout_prompt}'
    test_path=split_dir/'test.tsv'
    if not test_path.exists(): raise FileNotFoundError(f'Fixed heldout test missing: {test_path}')
    test=pd.read_csv(test_path,sep='\t')
    test[a.prompt_col]=test[a.prompt_col].map(normalize_prompt_id)
    if a.max_essays>0:test=test.iloc[:a.max_essays].copy()
    test=test.reset_index(drop=True)
    runs=build_crossed_30_run_schedule(discover_split_runs(str(split_dir),a.split_seeds),
           numbers(a.base_seeds),a.adaptation_seed,a.repeat_adaptation_seed)
    include=set(numbers(a.run_ids)) if a.run_ids!='all' else None
    shots=numbers(a.shots)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(runs).to_csv(out/'run_schedule.csv',index=False)
    results=[]
    for run in runs:
        if include is not None and run['run_id'] not in include:continue
        for k in shots:
            # Zero-shot model only depends on the base seed, not on split/adaptation seeds.
            if k==0 and (run['split_seed']!=run['base_seed'] or run['is_repeat']): continue
            path=get_base_path(a,run['base_seed'])/'best_model.pt' if k==0 else get_adapt_path(a,run,k)
            if not path.exists():
                warnings.warn(f'SKIP missing {k}-shot checkpoint: {path}')
                continue
            local=out/f"run_{run['run_id']:02d}"/f'k_{k}'
            summary_file=local/'run_diagnostic_summary.json'
            if a.skip_existing and summary_file.exists():
                summary=json.loads(summary_file.read_text())
            else:
                print(f'\nTEST ONLY run={run["run_id"]} k={k}: {path}',flush=True)
                summary=run_diagnostics(a,run,k,test,full,meta,device,local)
            results.append(summary)
    if not results: raise RuntimeError('No checkpoints evaluated; inspect paths and layout')
    pd.DataFrame(results).to_csv(out/'run_summaries.csv',index=False)
    filenames=['condition_metrics.csv','within_essay_level_pairs.csv','score_centroid_pairs.csv',
         'score_group_representations.csv','sentence_evidence_diagnostics.csv','score_level_diagnostics.csv',
         'essay_diagnostics.csv']
    for filename in filenames:
        pieces=[]
        for run in runs:
            if include is not None and run['run_id'] not in include: continue
            for k in shots:
                if k==0 and (run['split_seed']!=run['base_seed'] or run['is_repeat']): continue
                file=out/f"run_{run['run_id']:02d}"/f'k_{k}'/filename
                if file.exists():
                    try: pieces.append(pd.read_csv(file))
                    except pd.errors.EmptyDataError:pass
        if pieces:pd.concat(pieces,ignore_index=True).to_csv(out/('all_'+filename),index=False)
    path=out/'all_condition_metrics.csv'
    if path.exists():
        d=pd.read_csv(path)
        agg=d.groupby(['shot','condition'],as_index=False).agg(n_runs=('run_id','count'),
          qwk_mean=('qwk','mean'),qwk_sd=('qwk','std'),rmse_mean=('rmse','mean'),
          raw_rmse_mean=('raw_rmse','mean'),mae_mean=('mae','mean'),bias_mean=('bias','mean'))
        agg.to_csv(out/'condition_aggregate_by_shot.csv',index=False)
    print(f'\nDone. Read {out}/condition_aggregate_by_shot.csv and run_summaries.csv',flush=True)

if __name__=='__main__':main()
