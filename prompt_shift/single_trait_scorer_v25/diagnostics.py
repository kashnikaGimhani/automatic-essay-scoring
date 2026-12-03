#!/usr/bin/env python3
"""V25 two-stream test-only diagnostics.

No test label is supplied to any prediction or intervention; gold test labels
are read only AFTER inference for evaluation, margins and centroid groupings.
For 0-shot prototype references use source TRAIN split; for few-shot use target
TRAIN support. No test->prototype leakage. Reference scores are mapped by
normalized score position, so cross-prompt prototype results are descriptive.
"""
import json
import math
import os
from itertools import combinations
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from utils import get_range_for_trait, denormalize_score, round_to_step


def cosine(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    den=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.dot(x,y)/den) if den>1e-12 else float("nan")


def avg(xs):
    xs=np.asarray(list(xs),dtype=float)
    return float(np.nanmean(xs)) if len(xs) and np.isfinite(xs).any() else float('nan')


def tab(rows,path,columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path,index=False)


def entropy(p):
    p=np.asarray(p,dtype=float)
    if len(p)<2:return 0.
    return float(-(p*np.log(np.clip(p,1e-12,1))).sum()/math.log(len(p)))


def metrics_by_mode(rows,mode,ranges,fallback,trait,step):
    gold=[];pred=[];raw=[];per=[]
    for r in rows:
        sr=get_range_for_trait(ranges,r['pid'],trait,fallback)
        lo,hi=float(sr['min']),float(sr['max'])
        y=float(np.clip(round_to_step(denormalize_score(r['gold'],lo,hi),step),lo,hi))
        p=float(np.clip(denormalize_score(r['prediction'][mode],lo,hi),lo,hi))
        q=float(np.clip(round_to_step(p,step),lo,hi))
        gold.append(y);pred.append(q);raw.append(p)
        per.append({'essay_idx':r['idx'],'gold_score':y,'predicted_score':q,
                    'raw_predicted_score':p,'error':q-y,'absolute_error':abs(q-y),
                    'within_one':int(abs(q-y)<=step+1e-6)})
    gold=np.asarray(gold);pred=np.asarray(pred);raw=np.asarray(raw)
    return {'n':len(gold),
       'qwk':float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(set(gold))>1 else float('nan'),
       'rmse':float(np.sqrt(np.mean((pred-gold)**2))),
       'raw_rmse':float(np.sqrt(np.mean((raw-gold)**2))),
       'mae':float(np.mean(abs(pred-gold))),
       'bias':float(np.mean(pred-gold)),
       'exact':float(np.mean(abs(pred-gold)<1e-6)),
       'within_one':float(np.mean(abs(pred-gold)<=step+1e-6))},per


@torch.no_grad()
def collect(model,loader,ds,device,limit=0,interventions=True):
    model.eval()
    rows=[]
    for original in loader:
        if limit and len(rows)>=limit:break
        batch={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in original.items()}
        output=model(batch['input_ids'],batch['attention_mask'],
            candidate_mask=batch['candidate_mask'],
            candidate_values_norm=batch['candidate_values_norm'],
            essay_segment_mask=batch['essay_segment_mask'],
            rubric_segment_mask=batch['rubric_segment_mask'],return_alignment=True)
        bsize=batch['input_ids'].shape[0]
        raw=output['evidence_level_representations'].float()
        rel=output['level_relative_evidence_representations'].float()
        pooled_raw=output['raw_pooled_representation'].float()
        pooled_rel=output['relative_pooled_representation'].float()
        p=output['matching_probs'][:,0,:].float()
        a=output['level_weights'][:,0,:].float()
        valid=batch['candidate_mask'][:,0,:].bool()
        values=batch['candidate_values_norm'][:,0,:].float()
        pred_modes={'trained':output['preds'][:,0].float()}
        if interventions:
            # Frozen-head diagnostic, NOT a retrained model, deliberately out-of-distribution.
            zeros=torch.zeros_like(pooled_raw)
            pooled_uniform_relative=(rel*(
                valid.float()/valid.float().sum(-1,keepdim=True).clamp_min(1)
            ).unsqueeze(-1)).sum(1)
            pooled_reversed=(rel*torch.flip(
                p.masked_fill(~valid,0),dims=[-1]
            ).unsqueeze(-1)).sum(1) if bool(valid.all()) else None
            pred_modes.update({
                'raw_only':torch.sigmoid(model.regression_head(torch.cat([pooled_raw,zeros],-1)))[:,0],
                'relative_only':torch.sigmoid(model.regression_head(torch.cat([zeros,pooled_rel],-1)))[:,0],
                'uniform_relative':torch.sigmoid(model.regression_head(
                    torch.cat([pooled_raw,pooled_uniform_relative],-1)))[:,0],
                'matching_expected':(p*values).sum(-1),
                'uniform_raw':torch.sigmoid(model.regression_head(torch.cat([
                    (raw*(valid.float()/valid.float().sum(-1,keepdim=True).clamp_min(1)).unsqueeze(-1)).sum(1),
                    pooled_rel],-1)))[:,0],
            })
            if pooled_reversed is not None:
                pred_modes['reversed_relative']=torch.sigmoid(model.regression_head(
                    torch.cat([pooled_raw,pooled_reversed],-1)))[:,0]
        # Input metadata for attention entropy, aligned to flattened valid (essay,level) pairs.
        cross_attention=output.get('cross_token_attention')
        attentions={}
        if cross_attention is not None:
            flat_valid=valid.reshape(-1).nonzero(as_tuple=True)[0].tolist()
            essay_lens=batch['essay_segment_mask'].sum(-1).reshape(-1).tolist()
            rubric_lens=batch['rubric_segment_mask'].sum(-1).reshape(-1).tolist()
            att=cross_attention.detach().float().cpu()
            nlev=valid.shape[-1]
            for t,flat_index in enumerate(flat_valid):
                en=int(essay_lens[flat_index]);rn=int(rubric_lens[flat_index])
                if not en or not rn:continue
                prob=att[t,:,:rn,:en].clamp_min(1e-12)
                en_norm=float((-(prob*prob.log()).sum(-1)/math.log(en)).mean()) if en>1 else 0.
                maxprob=float(prob.max(-1).values.mean())
                attentions.setdefault(flat_index//nlev,[]).append((en_norm,maxprob))
        def np_array(x):return x.detach().float().cpu().numpy()
        tensors={key:np_array(output[key]) for key in (
            'pre_cross_essay_representations','pre_cross_rubric_representations',
            'evidence_level_representations','level_relative_evidence_representations',
            'raw_pooled_representation','relative_pooled_representation','regression_representation',
            'matching_probs','level_weights','level_logits')}
        cm=valid.cpu().numpy();pos=values.cpu().numpy()
        targets=batch['soft_targets'][:,0,:].cpu().numpy()
        gold=batch['labels'][:,0].cpu().numpy()
        labels=batch['label_mask'][:,0].cpu().numpy()
        modes={k:np_array(v) for k,v in pred_modes.items()}
        for j in range(bsize):
            if limit and len(rows)>=limit:break
            if labels[j]<.5:continue
            ix=int(original['idx'][j].item());c=int(cm[j].sum())
            if c<1:continue
            r={'idx':ix,'pid':ds.prompt_ids[ix],
               'gold':float(gold[j]),'candidate_scores':pos[j,:c].copy(),
               'soft_targets':targets[j,:c].copy(),
               'essay_pre':tensors['pre_cross_essay_representations'][j,:c],
               'rubric_pre':tensors['pre_cross_rubric_representations'][j,:c],
               'raw':tensors['evidence_level_representations'][j,:c],
               'relative':tensors['level_relative_evidence_representations'][j,:c],
               'pooled_raw':tensors['raw_pooled_representation'][j],
               'pooled_relative':tensors['relative_pooled_representation'][j],
               'pooled_combined':tensors['regression_representation'][j],
               'prob':tensors['matching_probs'][j,0,:c],
               'weights':tensors['level_weights'][j,0,:c],
               'logits':tensors['level_logits'][j,0,:c],
               'prediction':{key:float(v[j]) for key,v in modes.items()},
               'attention_entropy':avg(v[0] for v in attentions.get(j,[])),
               'attention_top_token':avg(v[1] for v in attentions.get(j,[]))}
            r['gold_raw']=(r['raw']*r['soft_targets'][:,None]).sum(0)
            r['gold_relative']=(r['relative']*r['soft_targets'][:,None]).sum(0)
            rows.append(r)
    return rows


def centroid_stats(records,feature,meta,grouped,pairs):
    byscore=defaultdict(list)
    for r in records:byscore[round(r['gold'],6)].append(r[feature])
    centers={k:np.mean(v,axis=0) for k,v in byscore.items()}
    for k,v in centers.items():
        grouped.append({**meta,'feature':feature,'gold_norm':k,'n':len(byscore[k]),
                        'within_centroid_cosine':avg(cosine(x,v) for x in byscore[k])})
    for a,b in combinations(sorted(centers),2):
        pairs.append({**meta,'feature':feature,'score_a':a,'score_b':b,
                      'gold_distance':round(abs(a-b),6),
                      'cosine':cosine(centers[a],centers[b]),
                      'euclidean':float(np.linalg.norm(centers[a]-centers[b]))})


def prototype_analysis(test,reference,feature,meta,rows,summary):
    """Only reference TRAIN gold labels build prototypes. D1 uses test gold
    to select representation and is ORACLE-only; D2 pooled is deployable as a
    representation but the nearest-centroid classifier is evaluated separately.
    Score mapping cross-prompt uses nearest normalized score bin.
    """
    levels=np.asarray(test[0]['candidate_scores'])
    bank=defaultdict(list)
    for r in reference:
        target=int(np.argmin(abs(levels-r['gold'])))
        bank[target].append(r[feature])
    centers={j:np.mean(v,axis=0) for j,v in bank.items()}
    results=[]
    for r in test:
        target=int(np.argmin(abs(levels-r['gold'])))
        similarities={j:cosine(r[feature],vec) for j,vec in centers.items()}
        if not similarities:continue
        best=max(similarities,key=similarities.get)
        coverage=int(target in centers)
        wrong=[x for j,x in similarities.items() if j!=target]
        good=similarities.get(target,float('nan'))
        results.append({'gold_level':target,'predicted_level':best,'coverage':coverage,
                        'correct_covered':int(target==best) if coverage else np.nan,
                        'within_one':int(abs(best-target)<=1),
                        'gold_similarity':good,
                        'gold_wrong_margin':good-max(wrong) if wrong and coverage else np.nan})
    for r,d in zip(test,results):
        rows.append({**meta,'feature':feature,'essay_idx':r['idx'],**d})
    summary.append({**meta,'feature':feature,'reference_count':len(reference),
                    'covered_fraction':avg(x['coverage'] for x in results),
                    'exact_on_covered':avg(x['correct_covered'] for x in results),
                    'within_one':avg(x['within_one'] for x in results),
                    'gold_wrong_margin':avg(x['gold_wrong_margin'] for x in results)})


def run_diagnostics(model,loader,ds,args,device,directory,shot,run,
                    score_ranges=None,global_trait_fallback=None,
                    reference_loader=None,reference_ds=None,reference_kind='none'):
    os.makedirs(directory,exist_ok=True)
    meta={**run,'heldout_prompt':str(ds.prompt_ids[0]),'fewshot_k':int(shot)}
    test=collect(model,loader,ds,device,limit=int(getattr(args,'diagnostic_max_essays',0)),interventions=True)
    if not test:raise ValueError('No labelled test essays for diagnostic experiment')
    refs=collect(model,reference_loader,reference_ds,device,interventions=False) if reference_loader is not None else []
    if not refs:raise ValueError('Prototype references missing; enable --save_split_files at base training')
    run_summary={**meta,'n_test':len(test),'n_reference':len(refs),'reference_kind':reference_kind}
    geometry=[];pairwise=[];level=[];centroids=[];centroid_pairs=[]
    interventions=[];calibration=[];cal_by_score=[];proto_rows=[];proto_summary=[]
    for r in test:
        n=len(r['candidate_scores']);y=r['gold'];p=r['prob'];a=r['weights'];logit=r['logits']
        positions=r['candidate_scores'];dist=abs(positions-y)
        positive=np.flatnonzero(r['soft_targets']>1e-7)
        wrong=np.flatnonzero(r['soft_targets']<=1e-7)
        ranked=[]
        for i,j in combinations(range(n),2):
            if abs(dist[i]-dist[j])>1e-6:
                ranked.append(int((logit[i]-logit[j])*(dist[j]-dist[i])>0))
        margin=[(logit[i]-logit[j]-.5*(dist[j]-dist[i])) for i in positive
                for j in range(n) if dist[j]>dist[i]+1e-6]
        rnorm=float(np.linalg.norm(r['pooled_raw']))
        dnorm=float(np.linalg.norm(r['pooled_relative']))
        record={**meta,'essay_idx':r['idx'],'gold_norm':y,
            'gold_supported_top1':int(np.argmax(p) in positive),
            'matching_target_mass':float(r['soft_targets']@p),
            'matching_gold_vs_wrong_margin':float(max(logit[positive])-max(logit[wrong])) if len(wrong) else np.nan,
            'ordinal_pair_accuracy':avg(ranked),'ordinal_margin_satisfaction':avg(x>=0 for x in margin),
            'matching_entropy':entropy(p),'learned_pool_entropy':entropy(a),
            'matching_vs_learned_pool_cosine':cosine(p,a),
            'matching_vs_learned_pool_l1':float(abs(p-a).sum()),
            'matching_weight_on_gold':float(r['soft_targets']@p),
            'learned_weight_on_gold':float(r['soft_targets']@a),
            'pooled_raw_norm':rnorm,'pooled_relative_norm':dnorm,
            'relative_to_raw_norm_ratio':dnorm/max(1e-8,rnorm),
            'stream_cosine':cosine(r['pooled_raw'],r['pooled_relative']),
            'attention_entropy':r['attention_entropy'],
            'attention_top_token':r['attention_top_token'],
            'relative_deviation_from_uniform':float(np.linalg.norm(p-1/n)),
            }
        for feature in ('essay_pre','rubric_pre','raw','relative'):
            similarities=[]
            for i,j in combinations(range(n),2):
                sim=cosine(r[feature][i],r[feature][j])
                pairwise.append({**meta,'essay_idx':r['idx'],'feature':feature,
                                 'level_a':i,'level_b':j,'level_gap':j-i,
                                 'normalized_score_gap':float(abs(positions[j]-positions[i])),
                                 'cosine':sim})
                similarities.append(sim)
            record[feature+'_cosine_mean']=avg(similarities)
        geometry.append(record)
        for j in range(n):
            level.append({**meta,'essay_idx':r['idx'],'gold_norm':y,
                'candidate_index':j,'candidate_norm':positions[j],
                'gold_distance':dist[j],
                'matching_logit':logit[j],'matching_prob':p[j],
                'learned_weight':a[j],'soft_target':r['soft_targets'][j],
                'raw_norm':float(np.linalg.norm(r['raw'][j])),
                'relative_norm':float(np.linalg.norm(r['relative'][j]))})
    tab(geometry,os.path.join(directory,'stream_geometry.csv'))
    tab(pairwise,os.path.join(directory,'within_essay_level_pairs.csv'))
    tab(level,os.path.join(directory,'candidate_level_features.csv'))
    for feature in ('gold_raw','gold_relative','pooled_raw','pooled_relative','pooled_combined'):
        centroid_stats(test,feature,meta,centroids,centroid_pairs)
    for feature in ('raw','relative'):
        for k in range(len(test[0]['candidate_scores'])):
            group=[{**r,'fixed_level':r[feature][k]} for r in test]
            centroid_stats(group,'fixed_level',{**meta,'fixed_level_index':k,'stream':feature},centroids,centroid_pairs)
    tab(centroids,os.path.join(directory,'gold_score_centroids.csv'))
    tab(centroid_pairs,os.path.join(directory,'gold_centroid_pairs.csv'))
    modes=list(test[0]['prediction'])
    for mode in modes:
        met,per=metrics_by_mode(test,mode,score_ranges,global_trait_fallback,args.trait,args.round_step)
        interventions.append({**meta,'mode':mode,**met})
        calibration.extend([{**meta,'mode':mode,**r} for r in per])
    tab(interventions,os.path.join(directory,'prediction_interventions.csv'))
    tab(calibration,os.path.join(directory,'calibration_per_essay.csv'))
    cal=pd.DataFrame(calibration)
    for (mode,score),group in cal.groupby(['mode','gold_score']):
        cal_by_score.append({**meta,'mode':mode,'gold_score':score,'n':len(group),
             'mean_raw_prediction':float(group.raw_predicted_score.mean()),
             'mean_error':float(group.error.mean()),
             'mae':float(group.absolute_error.mean()),
             'within_one':float(group.within_one.mean())})
    tab(cal_by_score,os.path.join(directory,'calibration_by_gold.csv'))
    for feature in ('gold_raw','gold_relative','pooled_raw','pooled_relative','pooled_combined'):
        prototype_analysis(test,refs,feature,{**meta,'reference_kind':reference_kind},proto_rows,proto_summary)
    tab(proto_rows,os.path.join(directory,'prototype_alignment_per_essay.csv'))
    tab(proto_summary,os.path.join(directory,'prototype_alignment_summary.csv'))
    for key in ('gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin',
                'ordinal_pair_accuracy','ordinal_margin_satisfaction',
                'matching_entropy','learned_pool_entropy','matching_vs_learned_pool_cosine',
                'matching_vs_learned_pool_l1','matching_weight_on_gold','learned_weight_on_gold',
                'pooled_raw_norm','pooled_relative_norm','relative_to_raw_norm_ratio','stream_cosine',
                'attention_entropy','attention_top_token','essay_pre_cosine_mean',
                'rubric_pre_cosine_mean','raw_cosine_mean','relative_cosine_mean'):
        run_summary[key+'_mean']=avg(row[key] for row in geometry)
    for met in interventions:
        run_summary[met['mode']+'_qwk']=met['qwk']
        run_summary[met['mode']+'_rmse']=met['rmse']
    # Difference between intact and each ablation is in both per-essay and run-level CSVs.
    for mode in modes:
        if mode=='trained':continue
        diffs=[r['prediction'][mode]-r['prediction']['trained'] for r in test]
        run_summary[mode+'_mean_abs_normalized_shift']=avg(abs(d) for d in diffs)
    for item in proto_summary:
        run_summary['prototype_'+item['feature']+'_covered_accuracy']=item['exact_on_covered']
    with open(os.path.join(directory,'diagnostic_summary.json'),'w') as f:
        json.dump(run_summary,f,indent=2,allow_nan=True)
    return run_summary
