#!/usr/bin/env python3
"""V21-M/V24 representation and prediction diagnostics and on-disk aggregation.

Test labels are used ONLY after inference to evaluate representations/predictions.
No oracle vectors, gold-conditioned predictions, or test feedback enter scoring.
"""
from __future__ import annotations
import json, math
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from utils import get_range_for_trait, denormalize_score, round_to_step


def save_json(obj, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:json.dump(obj,f,indent=2,allow_nan=True,default=lambda x:float(x) if isinstance(x,np.generic) else str(x))

def cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/d) if d>1e-12 else np.nan

def safe_qwk(g,p):
    if len(g)<2 or len(set(g))<2:return np.nan
    return float(cohen_kappa_score(g,p,weights='quadratic'))

def rmse(g,p):return float(np.sqrt(np.mean((np.asarray(g)-np.asarray(p))**2))) if len(g) else np.nan

def mean(xs):
    a=np.asarray(xs,dtype=float);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan

def run_diagnostics(model,loader,ds,args,device,outdir,run_meta,ranges,fallback):
    """Run complete fixed-test diagnostics. Outputs per-essay, per-level, geometry,
    gold-score centroid, confusion, gold-score bias and run-level summary files.
    """
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    model.eval();essay_rows=[];level_rows=[];pairs=[];vectors=[]
    nmax=int(getattr(args,'diagnostic_max_essays',0))
    trait=args.trait;round_step=float(args.round_step)
    processed=0
    with torch.no_grad():
        for raw in loader:
            if nmax and processed>=nmax:break
            b={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in raw.items()}
            out=model(b['input_ids'],b['attention_mask'],candidate_mask=b['candidate_mask'],
                candidate_values_norm=b['candidate_values_norm'],essay_segment_mask=b['essay_segment_mask'],
                rubric_segment_mask=b['rubric_segment_mask'],return_alignment=True)
            ev=out['evidence_level_representations'].float().cpu().numpy()
            es=out['pre_cross_essay_representations'].float().cpu().numpy()
            ru=out['pre_cross_rubric_representations'].float().cpu().numpy()
            pool=out['regression_representation'].float().cpu().numpy()
            probs=out['matching_probs'][:,0,:].float().cpu().numpy()
            weights=out['level_weights'][:,0,:].float().cpu().numpy()
            logits=out['level_logits'][:,0,:].float().cpu().numpy()
            pred=out['preds'][:,0].float().cpu().numpy()
            target=b['soft_targets'][:,0,:].float().cpu().numpy()
            gold=b['labels'][:,0].float().cpu().numpy()
            mask=b['candidate_mask'][:,0,:].cpu().numpy().astype(bool)
            # Equal weighting is an intervention with the SAME trained regressor.
            uniform=(ev*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
            uniform_pred=torch.sigmoid(model.regression_head(torch.tensor(uniform,device=device,dtype=next(model.regression_head.parameters()).dtype)).float()).cpu().numpy()[:,0]
            for i in range(len(pred)):
                if nmax and processed>=nmax:break
                if float(raw['label_mask'][i,0])<=.5:continue
                idx=int(raw['idx'][i]);pid=ds.prompt_ids[idx]
                k=int(mask[i].sum());p=probs[i,:k];w=weights[i,:k];t=target[i,:k]
                levels=np.array([float(s) for s,_ in ds.rubric_items[pid][trait]],dtype=float)
                cand_norm=np.asarray(b['candidate_values_norm'][i,0,:k].cpu(),dtype=float)
                rang=get_range_for_trait(ranges,pid,trait,fallback)
                lo,hi=float(rang['min']),float(rang['max'])
                actual=float(denormalize_score(float(gold[i]),lo,hi))
                pred_raw=float(denormalize_score(float(pred[i]),lo,hi))
                matching_norm=float(np.dot(p,cand_norm))
                match_raw=float(denormalize_score(matching_norm,lo,hi))
                unif_raw=float(denormalize_score(float(uniform_pred[i]),lo,hi))
                rounder=lambda x:float(np.clip(round_to_step(x,round_step),lo,hi))
                pos=np.flatnonzero(t>1e-8);neg=np.flatnonzero(t<=1e-8)
                match_top=int(np.argmax(p));correct_mass=float(p[pos].sum()) if len(pos) else np.nan
                margin=(float(np.max(logits[i,pos])-np.max(logits[i,neg])) if len(pos) and len(neg) else np.nan)
                entropy=float(-(p*np.log(np.maximum(p,1e-12))).sum()/np.log(k)) if k>1 else 0.
                row={**run_meta,'essay_idx':idx,'essay_id':str(ds.df.iloc[idx].get(args.id_col,idx)),
                    'gold_raw':actual,'gold_rounded':rounder(actual),'gold_norm':float(gold[i]),
                    'regression_raw':pred_raw,'regression_rounded':rounder(pred_raw),
                    'matching_expected_raw':match_raw,'matching_expected_rounded':rounder(match_raw),
                    'uniform_intervention_raw':unif_raw,'uniform_intervention_rounded':rounder(unif_raw),
                    'regression_error':pred_raw-actual,'matching_expected_error':match_raw-actual,
                    'matching_entropy_norm':entropy,'matching_top_index':match_top,
                    'matching_top_gold_supported':int(match_top in pos),
                    'matching_gold_mass':correct_mass,'matching_gold_wrong_margin':margin,
                    'matching_soft_ce':float(-(t*np.log(np.maximum(p,1e-12))).sum()),
                    'matching_brier':float(np.square(p-t).sum()),
                    'matching_pooling_max_abs_diff':float(np.max(np.abs(p-w))),
                    'pooling_entropy_norm':entropy}
                essay_rows.append(row)
                for j in range(k):
                    level_rows.append({**run_meta,'essay_idx':idx,'candidate_index':j,
                        'rubric_level':levels[j],'candidate_score_norm':cand_norm[j],
                        'matching_probability':float(p[j]),'pooling_weight':float(w[j]),
                        'matching_logit':float(logits[i,j]),'gold_soft_target':float(t[j]),
                        'evidence_norm':float(np.linalg.norm(ev[i,j]))})
                features={'essay_pre_cross':es[i,:k],'rubric_pre_cross':ru[i,:k],
                          'cross_evidence':ev[i,:k]}
                for feature,mat in features.items():
                    for a,c in combinations(range(k),2):
                        pairs.append({**run_meta,'essay_idx':idx,'feature':feature,
                            'candidate_a':a,'candidate_b':c,'level_gap':int(c-a),
                            'cosine':cosine(mat[a],mat[c]),
                            'euclidean':float(np.linalg.norm(mat[a]-mat[c])),
                            'adjacent':int(c-a==1)})
                # Store arrays ONLY inside this diagnostic call, never in output or model.
                vectors.append((round(actual,6),pool[i].copy(),ev[i,:k].copy(),p.copy()))
                processed+=1
    essay=pd.DataFrame(essay_rows);levels=pd.DataFrame(level_rows);pair=pd.DataFrame(pairs)
    for name,frame in [('essay_predictions',essay),('score_level_probabilities',levels),('within_essay_level_pairs',pair)]:
        frame.to_csv(outdir/(name+'.csv'),index=False)
    if essay.empty:raise ValueError('No labelled diagnostic test essays; cannot compute metrics')
    gold=essay.gold_rounded.tolist()
    scores={}
    for nm in ('regression','matching_expected','uniform_intervention'):
        scores[f'{nm}_qwk']=safe_qwk(gold,essay[f'{nm}_rounded'].tolist())
        scores[f'{nm}_rmse_rounded']=rmse(gold,essay[f'{nm}_rounded'].tolist())
        scores[f'{nm}_rmse_raw']=rmse(essay.gold_raw,essay[f'{nm}_raw'])
        scores[f'{nm}_bias_raw']=mean(essay[f'{nm}_raw']-essay.gold_raw)
    summary={**run_meta,'n_essays':len(essay),**scores,
        'matching_top1_supported_accuracy':mean(essay.matching_top_gold_supported),
        'matching_gold_mass':mean(essay.matching_gold_mass),
        'matching_gold_wrong_margin':mean(essay.matching_gold_wrong_margin),
        'matching_entropy_norm':mean(essay.matching_entropy_norm),
        'matching_soft_ce':mean(essay.matching_soft_ce),
        'matching_brier':mean(essay.matching_brier),
        'matching_pooling_max_abs_diff':float(essay.matching_pooling_max_abs_diff.max()),
        'prediction_error_correlation':float(essay[['regression_error','matching_expected_error']].corr().iloc[0,1]) if len(essay)>1 else np.nan}
    for name,g in pair.groupby('feature'):
        summary[name+'_mean_cosine']=mean(g.cosine)
        summary[name+'_adjacent_cosine']=mean(g[g.adjacent==1].cosine)
        summary[name+'_nonadjacent_cosine']=mean(g[g.adjacent==0].cosine)
    score_bias=essay.groupby('gold_rounded',as_index=False).agg(n=('gold_rounded','size'),
        mean_regression_prediction=('regression_raw','mean'),
        mean_matching_prediction=('matching_expected_raw','mean'),
        mean_regression_error=('regression_error','mean'),
        mean_matching_error=('matching_expected_error','mean'))
    score_bias.insert(0,'heldout_prompt',run_meta['heldout_prompt']);score_bias.to_csv(outdir/'score_bias_by_gold.csv',index=False)
    confusion=essay.groupby(['gold_rounded','regression_rounded']).size().reset_index(name='count')
    confusion.insert(0,'heldout_prompt',run_meta['heldout_prompt']);confusion.to_csv(outdir/'regression_confusion_long.csv',index=False)
    confusion2=essay.groupby(['gold_rounded','matching_expected_rounded']).size().reset_index(name='count')
    confusion2.insert(0,'heldout_prompt',run_meta['heldout_prompt']);confusion2.to_csv(outdir/'matching_confusion_long.csv',index=False)
    # Centroids of the gold-INDEPENDENT representation used for regression.
    groups=defaultdict(list)
    for gold_value,pooled,ev,prob in vectors:groups[gold_value].append(pooled)
    centers={y:np.mean(v,axis=0) for y,v in groups.items()}
    cent=[]
    for a,c in combinations(sorted(centers),2):
        cent.append({**run_meta,'gold_score_a':a,'gold_score_b':c,
            'gold_score_gap':abs(c-a),'centroid_cosine':cosine(centers[a],centers[c]),
            'centroid_euclidean':float(np.linalg.norm(centers[a]-centers[c])),
            'count_a':len(groups[a]),'count_b':len(groups[c])})
    centroid=pd.DataFrame(cent)
    centroid.to_csv(outdir/'regression_gold_centroid_pairs.csv',index=False)
    summary['regression_gold_centroid_cosine_mean']=mean(centroid.centroid_cosine) if len(centroid) else np.nan
    summary['regression_gold_centroid_euclidean_mean']=mean(centroid.centroid_euclidean) if len(centroid) else np.nan
    # On test labels after inference: nearest centroid is diagnostic ONLY, with LOO
    # centroids to prevent each essay from trivially entering its own reference.
    cent_correct=[];cent_one=[];cent_margin=[]
    for g,pooled,_,_ in vectors:
        own=groups[g]
        if len(own)<2:continue
        owncent=(np.sum(own,axis=0)-pooled)/(len(own)-1)
        ref={y:(owncent if y==g else centers[y]) for y in centers}
        sims={y:cosine(pooled,v) for y,v in ref.items()}
        near=max(sims,key=sims.get)
        cent_correct.append(int(near==g));cent_one.append(int(abs(near-g)<=round_step+1e-6))
        cent_margin.append(sims[g]-max([v for y,v in sims.items() if y!=g],default=sims[g]))
    summary['regression_test_gold_centroid_loo_exact_accuracy']=mean(cent_correct)
    summary['regression_test_gold_centroid_loo_within_one']=mean(cent_one)
    summary['regression_test_gold_centroid_loo_margin']=mean(cent_margin)
    summary['regression_test_gold_centroid_loo_coverage']=len(cent_correct)/len(vectors)
    # The preceding centroid diagnostic uses test labels! It MUST NEVER be used
    # as a deployable classifier or counted as a model prediction metric.
    for name,frame in [('score_level_gap_geometry',pair.groupby(['feature','level_gap'],as_index=False).agg(
            n=('cosine','count'),mean_cosine=('cosine','mean'),mean_euclidean=('euclidean','mean'))),
            ('gold_centroid_gap_geometry',centroid.groupby('gold_score_gap',as_index=False).agg(
            n=('centroid_cosine','count'),mean_cosine=('centroid_cosine','mean'),mean_euclidean=('centroid_euclidean','mean')) if len(centroid) else centroid)]:
        frame.to_csv(outdir/(name+'.csv'),index=False)
    save_json(summary,outdir/'diagnostic_summary.json')
    return summary


def aggregate_diagnostics(output_root):
    """Rebuild every diagnostic aggregation from completed on-disk test results.
    Independent 0-shot base seeds are counted once, not 30 times.
    Produces long-form and mean/std/count grouped CSVs for every diagnostic output.
    """
    root=Path(output_root);out=root/'diagnostic_aggregates';out.mkdir(parents=True,exist_ok=True)
    all_summaries=list(root.glob('heldout_*/diagnostics/zero_base_seed_*/diagnostic_summary.json'))
    all_summaries+=list(root.glob('heldout_*/run_*/k_*/diagnostics/diagnostic_summary.json'))
    summary_rows=[]
    for path in all_summaries:
        with path.open() as f:summary_rows.append(json.load(f))
    if summary_rows:
        frame=pd.DataFrame(summary_rows).drop_duplicates(subset=['heldout_prompt','fewshot_k','run_name'],keep='last')
        frame.to_csv(out/'diagnostic_run_summaries.csv',index=False)
        fields=[c for c in frame.select_dtypes(include='number') if c not in (
            'run_id','base_seed','split_seed','adaptation_seed','fewshot_k','is_repeat')]
        if fields:
            g=frame.groupby(['heldout_prompt','fewshot_k'])[fields].agg(['mean','std','count']).reset_index()
            g.columns=['_'.join(str(v) for v in c if v) for c in g.columns]
            g.to_csv(out/'diagnostic_summary_mean_std_count.csv',index=False)
            wide=frame.melt(id_vars=['heldout_prompt','fewshot_k','run_name'],value_vars=fields,
                             var_name='metric',value_name='value')
            wide.groupby(['heldout_prompt','fewshot_k','metric'],as_index=False).agg(
                mean=('value','mean'),std=('value','std'),count=('value','count')).to_csv(
                out/'diagnostic_summary_long.csv',index=False)
    # Save a searchable aggregate of all per-score, gap, and confusion results.
    filenames=['score_bias_by_gold.csv','score_level_gap_geometry.csv',
               'gold_centroid_gap_geometry.csv','regression_gold_centroid_pairs.csv',
               'regression_confusion_long.csv','matching_confusion_long.csv']
    for filename in filenames:
        all_frames=[]
        for path in all_summaries:
            file=path.parent/filename
            if not file.exists():continue
            try:df=pd.read_csv(file)
            except pd.errors.EmptyDataError:continue
            if len(df)==0:continue
            meta=next(s for s in summary_rows if s['run_name']==json.loads(path.read_text())['run_name'] and s['heldout_prompt']==json.loads(path.read_text())['heldout_prompt'] and s['fewshot_k']==json.loads(path.read_text())['fewshot_k'])
            for col in ('heldout_prompt','fewshot_k','run_name'):
                if col not in df:df[col]=meta[col]
            all_frames.append(df)
        if not all_frames:continue
        data=pd.concat(all_frames,ignore_index=True)
        data.to_csv(out/('all_'+filename),index=False)
        keys=['heldout_prompt','fewshot_k']+[c for c in {
            'score_bias_by_gold.csv':['gold_rounded'],
            'score_level_gap_geometry.csv':['feature','level_gap'],
            'gold_centroid_gap_geometry.csv':['gold_score_gap'],
            'regression_gold_centroid_pairs.csv':['gold_score_gap'],
            'regression_confusion_long.csv':['gold_rounded','regression_rounded'],
            'matching_confusion_long.csv':['gold_rounded','matching_expected_rounded']}[filename] if c in data]
        measures=[c for c in data.select_dtypes(include='number') if c not in keys and c not in ('run_id','base_seed','split_seed','adaptation_seed')]
        if measures:
            aggregate=data.groupby(keys)[measures].agg(['mean','std','count']).reset_index()
            aggregate.columns=['_'.join(str(v) for v in c if v) for c in aggregate.columns]
            aggregate.to_csv(out/('aggregated_'+filename),index=False)
    print(f'Diagnostic aggregates: {out} ({len(summary_rows)} runs)',flush=True)
    return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output_root',required=True)
    aggregate_diagnostics(p.parse_args().output_root)
