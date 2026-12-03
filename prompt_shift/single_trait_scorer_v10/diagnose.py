#!/usr/bin/env python3
"""V10 frozen-checkpoint diagnosis for held-out test, K=0/8/64.
No optimizer, backward, fit, calibration or adaptation is performed.
Place beside the ORIGINAL base_aes.py and lora_adaptor.py inside single_trait_scorer_v10.
"""
import argparse, contextlib, json, math, sys, traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from base_aes import (RubricLevelAESDataset, SharedRubricLevelScorer, load_prompt_meta)
from lora_adaptor import load_base_model, apply_lora_to_essay_encoder
from utils import (build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, get_range_for_trait, normalize_prompt_id)


def args_parser():
    p = argparse.ArgumentParser(description='Frozen V10 representation & prediction diagnosis')
    p.add_argument('--base_root', default='outputs_single_trait_v10')
    p.add_argument('--adapt_root', default='outputs_single_trait_lora_v10/run_30_crossed')
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--data_path', default='../data/asap_train_with_all_traits.tsv')
    p.add_argument('--prompt_meta_json', default='../data/asap_prompt_meta_v4.json')
    p.add_argument('--out_dir', default='outputs_single_trait_v10/diagnostics')
    p.add_argument('--heldout_prompt', default='2')
    p.add_argument('--trait', default='organization')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--fewshot_sizes', default='0,8,64')
    p.add_argument('--run_ids', default='all', help='e.g. all or 1,2,3; adapted runs use existing run directories')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--max_essays', type=int, default=0, help='0 = every test essay')
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--ablations', default='all', choices=['all','none','light'], help='all=6 frozen counterfactual passes; light=3')
    p.add_argument('--skip_existing', action='store_true')
    p.add_argument('--fail_on_missing', action='store_true')
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--device', default='auto')
    return p.parse_args()


def numbers(s):
    return [int(x) for x in str(s).split(',') if x.strip()]


def cosine(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den > 1e-12 else np.nan


def diversity(vecs):
    if len(vecs) < 2: return np.nan
    return float(np.mean([cosine(vecs[i], vecs[j]) for i in range(len(vecs)) for j in range(i+1,len(vecs))]))


def entropy(p):
    p=np.asarray(p, dtype=float)
    p=p[p>0]
    return float(-(p*np.log(p)).sum()) if len(p) else np.nan


def metrics(df):
    if df.empty: return {'n':0,'qwk':np.nan,'rmse_rounded':np.nan,'rmse_raw':np.nan,'mae_raw':np.nan,'bias_raw':np.nan,'within_1':np.nan,'exact_accuracy':np.nan}
    from sklearn.metrics import cohen_kappa_score
    y=df.gold.to_numpy(float); pr=df.pred.to_numpy(float); raw=df.raw_pred.to_numpy(float)
    try: qwk=float(cohen_kappa_score(y,pr,weights='quadratic')) if len(np.unique(y))>1 else np.nan
    except ValueError: qwk=np.nan
    return dict(n=int(len(y)),qwk=qwk,rmse_rounded=float(np.sqrt(np.mean((pr-y)**2))),
                rmse_raw=float(np.sqrt(np.mean((raw-y)**2))),mae_raw=float(np.mean(np.abs(raw-y))),
                bias_raw=float(np.mean(raw-y)),within_1=float(np.mean(np.abs(pr-y)<=1)),
                exact_accuracy=float(np.mean(pr==y)),pred_sd=float(np.std(raw)),gold_sd=float(np.std(y)))


def model_from_checkpoint(base_dir, adapted_file, device, adaptation_cfg=None):
    model, traits, ckpt=load_base_model(str(base_dir), device)
    if adapted_file is not None:
        obj=torch.load(str(adapted_file),map_location='cpu')
        config=obj.get('lora_config') or {}
        if not config and adaptation_cfg:
            config={k:adaptation_cfg.get('lora_'+k) for k in ['r','alpha','dropout']}
        lo=SimpleNamespace(lora_r=int(config.get('r',8)),lora_alpha=int(config.get('alpha',16)),
            lora_dropout=float(config.get('dropout',0.1)),
            lora_target_modules=','.join(config.get('target_modules',['query_proj','key_proj','value_proj'])) if isinstance(config.get('target_modules'),list) else config.get('target_modules','query_proj,key_proj,value_proj'),
            lora_bias=config.get('bias','none'),use_rslora=bool(config.get('use_rslora',False)),
            use_dora=bool(config.get('use_dora',False)))
        model=apply_lora_to_essay_encoder(model,lo)
        state=obj['trainable_state_dict']
        mismatch=model.load_state_dict(state,strict=False)
        if mismatch.unexpected_keys:
            raise RuntimeError(f'Unexpected adapted keys: {mismatch.unexpected_keys[:10]}')
        loaded=set(state)
        lora_keys=[k for k in model.state_dict() if k.startswith('essay_encoder.') and 'lora_' in k]
        if not lora_keys or not all(k in loaded for k in lora_keys):
            raise RuntimeError('Missing adapted essay LoRA weights: refusing to diagnose partially loaded checkpoint')
        needed_other=[k for k in loaded if k not in model.state_dict()]
        if needed_other: raise RuntimeError(f'Invalid adapted keys: {needed_other[:10]}')
    model.to(device).eval()
    for par in model.parameters(): par.requires_grad_(False)
    return model, traits, ckpt


@contextlib.contextmanager
def override(obj, attr, replacement):
    original=getattr(obj,attr)
    setattr(obj,attr,replacement)
    try: yield
    finally: setattr(obj,attr,original)


@contextlib.contextmanager
def diagnosis_variant(model, variant):
    if variant=='baseline': yield; return
    if variant=='no_mil_guidance':
        old=model.mil_guidance_strength; model.mil_guidance_strength=0.0
        try: yield
        finally: model.mil_guidance_strength=old
    elif variant=='uniform_mil':
        old=model.trait_mil_evidence
        def fn(*a,**kw):
            sent,present,weights,adapted=old(*a,**kw)
            w=present.float(); w=w/w.sum(-1,keepdim=True).clamp_min(1)
            return sent,present,w[:,None,:].expand_as(weights),adapted
        with override(model,'trait_mil_evidence',fn): yield
    elif variant=='no_trait_adapter':
        saved=[]
        try:
            for m in model.trait_evidence_adapters.values():
                saved.append((m,m.forward)); m.forward=lambda x:x
            yield
        finally:
            for m,f in saved: m.forward=f
    elif variant=='no_trait_qkv':
        saved=[]
        try:
            for bank in [model.trait_query_updates,model.trait_key_updates,model.trait_value_updates]:
                for m in bank.values():
                    saved.append((m,m.forward)); m.forward=lambda x:torch.zeros_like(x)
            yield
        finally:
            for m,f in saved: m.forward=f
    elif variant=='uniform_level':
        saved=[]
        try:
            m=model.level_attention
            saved.append((m,m.forward))
            m.forward=lambda x:torch.zeros(x.shape[:-1]+(1,),device=x.device,dtype=x.dtype)
            for m in model.trait_level_scorers.values():
                saved.append((m,m.forward))
                m.forward=lambda x:torch.zeros(x.shape[:-1],device=x.device,dtype=x.dtype)
            yield
        finally:
            for m,f in saved: m.forward=f
    elif variant=='no_trait_regression':
        saved=[]
        try:
            for m in model.trait_regression_heads.values():
                saved.append((m,m.forward)); m.forward=lambda x:torch.zeros(x.shape[:-1],device=x.device,dtype=x.dtype)
            yield
        finally:
            for m,f in saved: m.forward=f
    elif variant=='no_evidence':
        old=model.hierarchical_score_attention
        def fn(*a,**kw): return torch.zeros_like(old(*a,**kw))
        with override(model,'hierarchical_score_attention',fn): yield
    elif variant=='same_rubric_all_levels':
        old=model.encode_score_rubrics
        def fn(ids,mask):
            out=old(ids,mask)
            if out.shape[2]>1: out=out[:,:,:1,:].expand_as(out)
            return out
        with override(model,'encode_score_rubrics',fn): yield
    else: raise ValueError(variant)


class Capture:
    def __init__(self,model,attention=False):
        self.model=model; self.store={}; self.attention=attention; self.handle=None; self.old_att=None
    def __enter__(self):
        def hook(module,inp): self.store['features']=inp[0].detach().float().cpu()
        self.handle=self.model.regression_mlp.register_forward_pre_hook(hook)
        if self.attention:
            self.old_att=self.model.cross_attention.forward
            def f(*a,**kw):
                kw=dict(kw,need_weights=True,average_attn_weights=False)
                output,aw=self.old_att(*a,**kw)
                self.store['cross_attn']=aw.detach().float().cpu()
                return output,aw
            self.model.cross_attention.forward=f
        return self
    def __exit__(self,*_):
        self.handle.remove()
        if self.old_att is not None: self.model.cross_attention.forward=self.old_att


def test_one(model, loader, ds, dataframe, args, context, variant, ranges, fallback):
    rows=[]; levels=[]; within=[]; stage_vectors=[]
    use_details=(variant=='baseline')
    with diagnosis_variant(model,variant), Capture(model,attention=use_details) as capture, torch.inference_mode():
        for batch in loader:
            capture.store.clear()
            x=lambda name:batch[name].to(next(model.parameters()).device)
            out=model(x('input_ids'),x('attention_mask'),x('score_rubric_input_ids'),
                      x('score_rubric_attention_mask'),x('candidate_mask'),x('candidate_values_norm'),
                      sentence_ids=x('sentence_ids'),trait_definition_ids=x('trait_definition_ids'),
                      trait_definition_mask=x('trait_definition_mask'),return_alignment=use_details)
            preds=out['preds'][:,0].float().cpu().numpy()
            level_w=out['level_weights'][:,0].float().cpu().numpy()
            features=capture.store['features'][:,0].numpy() if use_details else None
            if use_details:
                rvec=out['rubric_vec'][:,0].float().cpu().numpy()
                evec=out['evidence_vec'][:,0].float().cpu().numpy()
                svec=out['mil_sentence_vec'].float().cpu().numpy()
                avec=out['mil_trait_sentence_vec'][:,0].float().cpu().numpy()
                present=out['mil_sentence_present'].cpu().numpy().astype(bool)
                mil=out['mil_sentence_weights'][:,0].float().cpu().numpy()
                raw_attention=capture.store['cross_attn'].numpy() # [B*1,heads,C,N]
            for bi,idx in enumerate(batch['idx'].tolist()):
                entry=dataframe.iloc[int(idx)]; prompt=normalize_prompt_id(entry[args.prompt_col] if hasattr(args,'prompt_col') else entry['essay_set'])
                rng=get_range_for_trait(ranges,prompt,args.trait,fallback)
                low,high=float(rng['min']),float(rng['max'])
                y=float(entry[args.trait]); raw=float(low+preds[bi]*(high-low))
                pred=float(np.clip(np.round(raw/args.round_step)*args.round_step,low,high))
                valid=batch['candidate_mask'][bi,0].numpy()>0.5
                nlev=int(valid.sum()); lw=level_w[bi,valid]
                rv_scores=ds.prompt_rubric_cache[prompt]['candidate_values_raw'][0].numpy()[valid]
                gold_rank=int(np.argmin(np.abs((rv_scores-rv_scores.min())/max(np.ptp(rv_scores),1e-9)-(y-low)/max(high-low,1e-9)))) if nlev else -1
                common={**context,'variant':variant,'essay_id':entry.get('essay_id',idx),'row_idx':int(idx),
                        'gold':y,'pred':pred,'raw_pred':raw,'error':raw-y,'abs_error':abs(raw-y),'n_levels':nlev}
                if not use_details:
                    rows.append(common);continue
                wm=mil[bi,present[bi]]
                attention=raw_attention[bi].mean(axis=0)[valid] # [C,N]
                attention=attention[:,present[bi]]
                attmean=attention.mean(axis=0)
                mean_ev= evec[bi,valid]
                mean_rv= rvec[bi,valid]
                pairs=np.concatenate((mean_rv,mean_ev,mean_rv*mean_ev,np.abs(mean_rv-mean_ev)),axis=1)
                pair_cos=diversity(pairs)
                rcos=diversity(mean_rv); ecos=diversity(mean_ev)
                attcos=diversity(attention)
                top=np.argmax(attention,axis=1)
                ew=np.sum(mean_ev*lw[:,None],axis=0)
                mw=np.sum(avec[bi,present[bi]]*wm[:,None],axis=0)
                base_features=features[bi]
                head_norm=float(model.regression_mlp(torch.from_numpy(base_features).to(next(model.parameters()).device)[None]).item())
                row={**common,'mil_entropy':entropy(wm),'mil_entropy_norm':entropy(wm)/max(np.log(len(wm)),1e-9) if len(wm)>1 else 0.0,
                     'mil_max_weight':float(max(wm)),'mil_effective_sentences':float(1/max(np.sum(wm**2),1e-12)),
                     'mil_top_sentence':int(np.argmax(mil[bi])),
                     'level_entropy':entropy(lw),'level_entropy_norm':entropy(lw)/max(np.log(nlev),1e-9) if nlev>1 else 0.0,
                     'level_max_weight':float(max(lw)),'level_top_index':int(np.argmax(lw)),
                     'gold_level_index':gold_rank,'gold_level_weight':float(lw[gold_rank]) if gold_rank>=0 else np.nan,
                     'top_level_is_gold':int(np.argmax(lw)==gold_rank),
                     'rubric_level_cosine':rcos,'evidence_level_cosine':ecos,'pair_level_cosine':pair_cos,
                     'cross_attention_level_cosine':attcos,'cross_attention_top_sentence_count':int(len(set(top))),
                     'rubric_evidence_cosine_gold':cosine(mean_rv[gold_rank],mean_ev[gold_rank]) if gold_rank>=0 else np.nan,
                     'rubric_evidence_cosine_max_index':int(np.argmax([cosine(a,b) for a,b in zip(mean_rv,mean_ev)])),
                     'shared_raw_pred':float(low+head_norm*(high-low)),
                     'residual_prediction_delta':float((preds[bi]-head_norm)*(high-low)),
                     'candidate_expected_score_diagnostic':float(np.sum(lw*rv_scores)),
                     'mil_and_cross_attention_cosine':cosine(wm,attmean)}
                rows.append(row)
                for j in range(nlev):
                    levels.append({**context,'essay_id':common['essay_id'],'row_idx':int(idx),'gold':y,
                        'score_level':float(rv_scores[j]),'level_index':j,'gold_level_index':gold_rank,
                        'level_weight':float(lw[j]),'rubric_evidence_cosine':cosine(mean_rv[j],mean_ev[j]),
                        'cross_attention_entropy':entropy(attention[j]),'cross_attention_top_sentence':int(np.argmax(attention[j])),
                        'cross_attention_mil_cosine':cosine(attention[j],wm)})
                for i in range(nlev):
                    for j in range(i+1,nlev):
                        within.append({**context,'essay_id':common['essay_id'],'row_idx':int(idx),
                            'score_i':float(rv_scores[i]),'score_j':float(rv_scores[j]),'level_distance':j-i,
                            'adjacent':int(j==i+1),'rubric_cosine':cosine(mean_rv[i],mean_rv[j]),
                            'evidence_cosine':cosine(mean_ev[i],mean_ev[j]),'pair_cosine':cosine(pairs[i],pairs[j]),
                            'cross_attention_cosine':cosine(attention[i],attention[j])})
                stage_vectors.append({'gold':y,'essay_id':common['essay_id'],'row_idx':int(idx),
                    'mil_evidence':mw,'weighted_level_evidence':ew,'aggregated_pair':base_features,
                    'sentence_mean':svec[bi,present[bi]].mean(axis=0)})
    return pd.DataFrame(rows),pd.DataFrame(levels),pd.DataFrame(within),stage_vectors


def centroid_stats(vectors,context):
    res=[]; group_rows=[]
    if not vectors:return res,group_rows
    labels=sorted(set(x['gold'] for x in vectors))
    for stage in ['sentence_mean','mil_evidence','weighted_level_evidence','aggregated_pair']:
        c={}
        for score in labels:
            vs=np.asarray([x[stage] for x in vectors if x['gold']==score],dtype=float)
            c[score]=vs.mean(axis=0)
            group_rows.append({**context,'stage':stage,'gold':score,'n':len(vs),
                               'within_group_cosine_to_centroid':float(np.mean([cosine(v,c[score]) for v in vs]))})
        for i in range(len(labels)):
            for j in range(i+1,len(labels)):
                a,b=labels[i],labels[j]
                res.append({**context,'stage':stage,'gold_i':a,'gold_j':b,'score_distance':abs(b-a),
                            'adjacent':int(abs(b-a)==1),'centroid_cosine':cosine(c[a],c[b]),
                            'centroid_l2':float(np.linalg.norm(c[a]-c[b])),
                            'n_i':sum(v['gold']==a for v in vectors),'n_j':sum(v['gold']==b for v in vectors)})
    return res,group_rows


def append_csv(path,frame):
    if frame is None or frame.empty:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,mode='a',header=not path.exists(),index=False)


def add_summary(rows, context, variant, df, level, pairs):
    d={**context,'variant':variant,**metrics(df)}
    if variant=='baseline' and len(df):
        for k in ['mil_entropy_norm','mil_effective_sentences','level_entropy_norm','gold_level_weight',
                  'top_level_is_gold','rubric_level_cosine','evidence_level_cosine','pair_level_cosine',
                  'cross_attention_level_cosine','cross_attention_top_sentence_count',
                  'mil_and_cross_attention_cosine','residual_prediction_delta']:
            d['mean_'+k]=float(df[k].mean())
        if not pairs.empty:
            for name,col in [('adjacent','adjacent'),('nonadjacent','adjacent')]:
                g=pairs[pairs[col]==(1 if name=='adjacent' else 0)]
                for feature in ['rubric_cosine','evidence_cosine','pair_cosine','cross_attention_cosine']:
                    d[f'{name}_{feature}']=float(g[feature].mean()) if len(g) else np.nan
    rows.append(d)


def main():
    args=args_parser();args.prompt_col='essay_set'
    out_dir=Path(args.out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    stages=set(numbers(args.fewshot_sizes))
    if not stages.issubset({0,8,64}):raise ValueError('Only stages 0, 8, 64 are supported')
    base_seeds=numbers(args.base_seeds)
    run_filter=None if args.run_ids=='all' else set(numbers(args.run_ids))
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    prompt=normalize_prompt_id(args.heldout_prompt)
    test_path=Path(args.split_root)/f'heldout_{prompt}'/'test.tsv'
    if not test_path.is_file():raise FileNotFoundError(f'Fixed heldout test missing: {test_path}')
    df=pd.read_csv(test_path,sep='\t');df['essay_set']=df['essay_set'].apply(normalize_prompt_id)
    df=df[df.essay_set==prompt].reset_index(drop=True)
    if args.max_essays>0: df=df.iloc[:args.max_essays].copy()
    full=pd.read_csv(args.data_path,sep='\t')
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[args.trait])
    meta=load_prompt_meta(args.prompt_meta_json);prompt_text_map=build_prompt_text_map()
    variants=['baseline']
    if args.ablations=='light': variants+=['uniform_mil','uniform_level','no_trait_regression']
    elif args.ablations=='all': variants+=['uniform_mil','no_mil_guidance','no_trait_adapter',
               'no_trait_qkv','uniform_level','no_trait_regression','no_evidence','same_rubric_all_levels']
    schedule=[]
    for seed in base_seeds:
        base=Path(args.base_root)/f'base_prompt{prompt}'/f'seed_{seed}'/'best_checkpoint'
        if 0 in stages:
            schedule.append(dict(k=0,base_seed=seed,run_id=f'base_{seed}',split_seed=np.nan,
                  adaptation_seed=np.nan,base_dir=base,adapted_file=None,run_dir=None))
    if stages.intersection({8,64}):
        root=Path(args.adapt_root)/f'heldout_{prompt}'
        for rdir in sorted(root.glob('run_*_B*_S*_A*')):
            cfg_file=rdir/'k_8'/'run_config.json'
            if not cfg_file.exists():cfg_file=rdir/'k_64'/'run_config.json'
            if not cfg_file.exists():continue
            cfg=json.loads(cfg_file.read_text())
            if run_filter is not None and int(cfg['run_id']) not in run_filter:continue
            bseed=int(cfg['base_seed'])
            if bseed not in base_seeds:continue
            for k in [8,64]:
                if k not in stages:continue
                adapted=rdir/f'k_{k}'/'best_rubric_level_trainable.pt'
                schedule.append(dict(k=k,base_seed=bseed,run_id=int(cfg['run_id']),
                    split_seed=int(cfg['split_seed']),adaptation_seed=int(cfg['adaptation_seed']),
                    base_dir=Path(args.base_root)/f'base_prompt{prompt}'/f'seed_{bseed}'/'best_checkpoint',
                    adapted_file=adapted,run_dir=rdir/f'k_{k}'))
    if not schedule:raise RuntimeError('No scheduled checkpoints found; check --adapt_root, --base_root, and --run_ids')
    pd.DataFrame([{k:str(v) for k,v in s.items()} for s in schedule]).to_csv(out_dir/'run_schedule.csv',index=False)
    summary=[];missing=[]
    print(f'Device={device} | test essays={len(df)} | stages={sorted(stages)} | checkpoints={len(schedule)}',flush=True)
    for num,s in enumerate(schedule,1):
        tag=f"k{s['k']}_run{s['run_id']}";done=out_dir/'completed'/f'{tag}.json'
        if args.skip_existing and done.exists():print(f'SKIP completed {tag}',flush=True);continue
        if not (s['base_dir']/'best_model.pt').exists() or (s['adapted_file'] is not None and not s['adapted_file'].exists()):
            msg=f'MISSING {tag}: base={s["base_dir"]}, adapted={s["adapted_file"]}'
            print(msg,flush=True);missing.append({'tag':tag,'reason':msg})
            if args.fail_on_missing:raise FileNotFoundError(msg)
            continue
        print(f'[{num}/{len(schedule)}] Testing {tag}',flush=True)
        try:
            model,traits,ckpt=model_from_checkpoint(s['base_dir'],s['adapted_file'],device)
            if traits!=[args.trait]:raise ValueError(f'Loaded traits {traits} != requested {[args.trait]}')
            base_dir=s['base_dir']
            etok=AutoTokenizer.from_pretrained(str(base_dir),use_fast=True)
            rtok_dir=base_dir/'rubric_tokenizer'
            rtok=AutoTokenizer.from_pretrained(str(rtok_dir if rtok_dir.exists() else ckpt['rubric_model_name']),use_fast=True)
            cfg_file=base_dir/'training_config.json'
            cfg=json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
            ds=RubricLevelAESDataset(df,etok,rtok,traits,'essay_set','essay',prompt_text_map,
                ranges,fallback,int(ckpt.get('max_length',480)),int(ckpt.get('rubric_max_length',256)),
                meta,ckpt.get('score_rubric_text_field','cross_attention_score_texts'),
                args.include_source_excerpt,int(cfg.get('source_excerpt_chars',1200)),
                include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
                mil_max_sentences=int(ckpt.get('mil_max_sentences',48)))
            loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)
            context={'heldout_prompt':prompt,'trait':args.trait,'fewshot_k':s['k'],
                     'run_id':s['run_id'],'base_seed':s['base_seed'],'split_seed':s['split_seed'],
                     'adaptation_seed':s['adaptation_seed']}
            local_summary=[]
            for variant in variants:
                rows,levels,pairs,vectors=test_one(model,loader,ds,df,args,context,variant,ranges,fallback)
                if rows.empty:raise RuntimeError(f'{tag}: no test essays scored')
                rows['test_condition']=variant
                append_csv(out_dir/'essay_diagnostics.csv',rows)
                if variant=='baseline':
                    append_csv(out_dir/'level_diagnostics.csv',levels)
                    append_csv(out_dir/'representation_level_pairs.csv',pairs)
                    c,g=centroid_stats(vectors,context)
                    append_csv(out_dir/'score_group_representations.csv',pd.DataFrame(g))
                    append_csv(out_dir/'score_centroid_pairs.csv',pd.DataFrame(c))
                add_summary(local_summary,context,variant,rows,levels,pairs)
            append_csv(out_dir/'condition_metrics_by_run.csv',pd.DataFrame(local_summary))
            summary.extend(local_summary)
            done.parent.mkdir(parents=True,exist_ok=True)
            done.write_text(json.dumps({'tag':tag,'conditions':variants,'test_n':len(df)},indent=2))
            del model,ds,loader
            if torch.cuda.is_available():torch.cuda.empty_cache()
        except Exception as e:
            missing.append({'tag':tag,'reason':f'{type(e).__name__}: {e}'})
            print(f'ERROR {tag}: {e}',flush=True);traceback.print_exc()
            if args.fail_on_missing:raise
    if missing:pd.DataFrame(missing).to_csv(out_dir/'missing_or_failed.csv',index=False)
    # Aggregate across checkpoints, not essays: avoid pseudo-replication.
    metricsfile=out_dir/'condition_metrics_by_run.csv'
    if metricsfile.exists():
        sums=pd.read_csv(metricsfile)
        numeric=['qwk','rmse_raw','rmse_rounded','mae_raw','bias_raw','exact_accuracy','within_1',
                 'mean_evidence_level_cosine','mean_pair_level_cosine','mean_cross_attention_level_cosine',
                 'mean_mil_entropy_norm','mean_level_entropy_norm','mean_top_level_is_gold']
        numeric=[x for x in numeric if x in sums]
        agg=sums.groupby(['fewshot_k','variant'],dropna=False)[numeric].agg(['mean','std','count'])
        agg.columns=['_'.join(x) for x in agg.columns];agg.reset_index().to_csv(out_dir/'condition_metrics_by_k.csv',index=False)
    print(f'DONE. Results: {out_dir} | missed/failed={len(missing)}',flush=True)

if __name__=='__main__':main()
