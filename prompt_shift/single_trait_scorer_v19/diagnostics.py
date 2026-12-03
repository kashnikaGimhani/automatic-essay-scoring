#!/usr/bin/env python3
"""V19 test-only post-hoc diagnostics, no optimizer and no updates.

Reports per essay, rubric level pair, gold-score centroid geometry, matching
reliability, attention geometry, and frozen forward counterfactuals.
All metrics aggregate distinct 0-shot base checkpoints (n=5) vs adapted K8/K64
runs (n=30 each). Per-run means precede across-run mean/std.
"""
import os, json, math, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from base_aes import resolved_range
from utils import get_range_for_trait, denormalize_score, round_to_step

def cos(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1.e-12 else float('nan')

def entropy(p):
    p=np.asarray(p,dtype=np.float64);p=p[p>1.e-12]
    return float(-(p*np.log(p)).sum())

def cosine_pairs(x):
    return [cos(x[i],x[j]) for i in range(len(x)) for j in range(i+1,len(x))]

def stats(x):
    a=np.array(x,dtype=float);a=a[np.isfinite(a)]
    return float(a.mean()) if a.size else float('nan')

def eval_scores(gold,pred):
    g=np.asarray(gold,dtype=float);p=np.asarray(pred,dtype=float)
    if len(g)<2 or len(np.unique(g))<2:return float('nan'),float('nan')
    return float(cohen_kappa_score(g,p,weights='quadratic')),float(np.sqrt(np.mean((g-p)**2)))

def vector_mean(x):
    return np.mean(np.asarray(x),axis=0)

def gold_support(gold_norm,cvalues):
    """Closest bracketing rubric levels: P7/P8 intermediate scores are not relabelled."""
    c=np.asarray(cvalues,dtype=np.float64)
    if len(c)==1:return np.array([0])
    if gold_norm<=c[0]:return np.array([0])
    if gold_norm>=c[-1]:return np.array([len(c)-1])
    # exact gold rubric level => one index; intermediate => two neighbours
    near=np.where(np.isclose(c,gold_norm,atol=1e-6))[0]
    if len(near):return near
    upper=int(np.searchsorted(c,gold_norm,side='right'))
    return np.array([upper-1,upper])

def intervention_predictions(m,evidence,weights,sentence_mean,valid):
    """Frozen-head tests; distribution shifts mean causal necessity, not independent module quality."""
    count=evidence.shape[0]
    p=weights[:count]
    res={'standard':float(m.regression_mlp((evidence*p[:,None]).sum(0)).squeeze())}
    uniform=torch.full_like(p,1./count)
    res['uniform_level_weights']=float(m.regression_mlp((evidence*uniform[:,None]).sum(0)).squeeze())
    hard=torch.zeros_like(p);hard[p.argmax()]=1.
    res['hard_argmax_level']=float(m.regression_mlp((evidence*hard[:,None]).sum(0)).squeeze())
    reverse=p.flip(0)
    res['reversed_level_weights']=float(m.regression_mlp((evidence*reverse[:,None]).sum(0)).squeeze())
    # Regression receives one copy of plain essay average instead of attended evidence.
    res['sentence_mean_as_evidence']=float(m.regression_mlp(sentence_mean).squeeze())
    # Severe out-of-distribution ablation; only signals necessity of essay information.
    res['zero_aggregated_evidence']=float(m.regression_mlp(torch.zeros_like(sentence_mean)).squeeze())
    return res

@torch.no_grad()
def run_diagnostics(model,loader,ds,df,args,ranges,fallback,device,path,shot,run,skip_interventions=False):
    os.makedirs(path,exist_ok=True)
    model.eval();model.rubric_encoder.eval()
    essay_rows=[];level_rows=[];records=[];intervention_rows=[];attention_rows=[]
    seen=0
    # Collect genuine cross-attention matrices on the same forward pass.
    original=model.cross_attention.forward
    saved={}
    def capture(*a,**kw):
        kwargs=dict(kw);kwargs['need_weights']=True;kwargs['average_attn_weights']=True
        evidence,att=original(*a,**kwargs)
        saved['att']=att.detach().float().cpu().numpy()
        return evidence,att
    model.cross_attention.forward=capture
    try:
        for raw in loader:
            saved.clear()
            tensor=lambda key:raw[key].to(device)
            out=model(tensor('input_ids'),tensor('attention_mask'),tensor('score_rubric_input_ids'),
                      tensor('score_rubric_attention_mask'),tensor('candidate_mask'),
                      tensor('candidate_values_norm'),sentence_ids=tensor('sentence_ids'),return_alignment=True)
            original_attention=saved['att'].copy()
            # Controlled rubric-query intervention: replace every level description
            # with the first valid rubric level, keeping essay and scoring path fixed.
            equal_rubric_pred=None
            if not skip_interventions:
                replaced=raw['score_rubric_input_ids'].clone()
                replaced_mask=raw['score_rubric_attention_mask'].clone()
                first_idx=raw['candidate_mask'][:,0,:].argmax(dim=-1)
                for bt in range(len(first_idx)):
                    first=int(first_idx[bt])
                    replaced[bt,0,:,:]=replaced[bt,0,first,:].clone()
                    replaced_mask[bt,0,:,:]=replaced_mask[bt,0,first,:].clone()
                same=model(tensor('input_ids'),tensor('attention_mask'),replaced.to(device),
                           replaced_mask.to(device),tensor('candidate_mask'),
                           tensor('candidate_values_norm'),sentence_ids=tensor('sentence_ids'))
                equal_rubric_pred=same['preds'].detach().float().cpu().numpy()
            rv=out['rubric_vec'].detach().float().cpu().numpy()
            ev=out['evidence_vec'].detach().float().cpu().numpy()
            sv=out['sentence_vec'].detach().float().cpu().numpy()
            present=out['sentence_present'].detach().cpu().numpy().astype(bool)
            probs=out['level_weights'].detach().float().cpu().numpy()
            logits=out['level_logits'].detach().float().cpu().numpy()
            pred=out['preds'].detach().float().cpu().numpy()
            masks=raw['candidate_mask'].numpy().astype(bool)
            if 'att' not in saved:raise RuntimeError('Cross-attention weights were not captured')
            attention=original_attention.reshape(len(raw['idx']),len(ds.trait_cols),rv.shape[2],-1)
            for bi,row_idx in enumerate(raw['idx'].tolist()):
                if args.diagnostic_max_essays and seen>=args.diagnostic_max_essays:break
                if raw['label_mask'][bi,0].item()<=.5:continue
                idx=int(row_idx);pid=ds.prompt_ids[idx]
                keep=np.flatnonzero(masks[bi,0]);n=len(keep)
                if n<2:continue
                rubric=rv[bi,0,keep];evidence=ev[bi,0,keep]
                level_probs=probs[bi,0,keep];level_logits=logits[bi,0,keep]
                vecs=sv[bi,present[bi]]
                essay_mean=vector_mean(vecs) if len(vecs) else np.zeros(sv.shape[-1],dtype=float)
                weighted=(level_probs[:,None]*evidence).sum(0)
                w_rubric=(level_probs[:,None]*rubric).sum(0)
                gold_norm=float(raw['labels'][bi,0]);candidate_norm=raw['candidate_values_norm'][bi,0,keep].numpy()
                support=gold_support(gold_norm,candidate_norm)
                non_support=np.array([i for i in range(n) if i not in set(support)],dtype=int)
                nearest=int(np.argmin(np.abs(candidate_norm-gold_norm)))
                top=int(np.argmax(level_probs));margin=float(level_logits[support].max()-level_logits[non_support].max()) if len(non_support) else float('nan')
                rng=get_range_for_trait(ranges,pid,args.trait,fallback);lo,hi=resolved_range(pid,args.trait,rng)
                raw_gold=float(df.iloc[idx][args.trait]);gold=float(np.clip(round_to_step(raw_gold,args.round_step),lo,hi))
                raw_prediction=float(lo+float(pred[bi,0])*(hi-lo));rounded=float(np.clip(round_to_step(raw_prediction,args.round_step),lo,hi))
                ent=entropy(level_probs)/math.log(n)
                info={'heldout_prompt':str(pid),'fewshot_k':shot,'run_id':run['run_id'],
                      'base_seed':run['base_seed'],'split_seed':run['split_seed'],
                      'adaptation_seed':run['adaptation_seed'],'essay_id':str(df.iloc[idx].get(args.id_col,idx)),
                      'row_idx':idx,'gold_score':gold,'raw_pred':raw_prediction,'pred_score':rounded,
                      'n_rubric_levels':n,'nearest_gold_level_index':nearest,'top_weight_level_index':top,
                      'nearest_gold_level_top1':int(top==nearest),
                      'gold_bracket_top1':int(top in support),
                      'gold_bracket_total_weight':float(level_probs[support].sum()),
                      'gold_competitor_logit_margin':margin,
                      'normalized_weight_entropy':ent,'max_weight':float(level_probs.max()),
                      'level_logit_sd':float(level_logits.std()),
                      'level_logit_range':float(np.ptp(level_logits)),
                      'rubric_level_cosine_mean':stats(cosine_pairs(rubric)),
                      'evidence_level_cosine_mean':stats(cosine_pairs(evidence)),
                      'rubric_level_L2_mean':stats([float(np.linalg.norm(rubric[i]-rubric[j])) for i in range(n) for j in range(i+1,n)]),
                      'evidence_level_L2_mean':stats([float(np.linalg.norm(evidence[i]-evidence[j])) for i in range(n) for j in range(i+1,n)]),
                      'prediction_abs_error':abs(raw_prediction-gold)}
                att=attention[bi,0,keep][:,present[bi]].astype(float)
                att=att/np.maximum(att.sum(axis=1,keepdims=True),1.e-12)
                info['attention_level_cosine_mean']=stats(cosine_pairs(att))
                essay_rows.append(info)
                vals=ds.prompt_rubric_cache[pid]['candidate_values_raw'][0].numpy()[keep]
                for i in range(n):
                    for j in range(i+1,n):
                        level_rows.append({**{k:info[k] for k in ('heldout_prompt','fewshot_k','run_id','base_seed','split_seed','adaptation_seed','essay_id','row_idx','gold_score')},
                            'level_a_raw':float(vals[i]),'level_b_raw':float(vals[j]),'level_distance':abs(i-j),
                            'rubric_cosine':cos(rubric[i],rubric[j]),
                            'evidence_cosine':cos(evidence[i],evidence[j]),
                            'attention_cosine':cos(att[i],att[j]),
                            'evidence_l2':float(np.linalg.norm(evidence[i]-evidence[j])),
                            'rubric_l2':float(np.linalg.norm(rubric[i]-rubric[j])),
                            'logit_abs_diff':abs(float(level_logits[i]-level_logits[j]))})
                records.append({'info':info,'vectors':{'sentence_mean':essay_mean,'weighted_evidence':weighted,
                                 'weighted_rubric':w_rubric,'nearest_gold_level_evidence':evidence[nearest]},
                                'gold_score':gold})
                if not skip_interventions:
                    evidence_tensor=out['evidence_vec'][bi,0,keep].detach().float()
                    prob_tensor=out['level_weights'][bi,0,keep].detach().float()
                    essay_tensor=torch.tensor(essay_mean,device=device,dtype=torch.float32)
                    conditions=intervention_predictions(model,evidence_tensor,prob_tensor,essay_tensor,keep)
                    conditions['all_rubric_queries_same']=float(equal_rubric_pred[bi,0])
                    for name,v in conditions.items():
                        score=float(lo+v*(hi-lo));pr=float(np.clip(round_to_step(score,args.round_step),lo,hi))
                        intervention_rows.append({**{k:info[k] for k in ('heldout_prompt','fewshot_k','run_id','base_seed','split_seed','adaptation_seed','essay_id','row_idx','gold_score')},
                            'condition':name,'raw_pred':score,'pred_score':pr,'abs_error':abs(score-gold)})
                seen+=1
            if args.diagnostic_max_essays and seen>=args.diagnostic_max_essays:break
    finally:
        model.cross_attention.forward=original
    pd.DataFrame(essay_rows).to_csv(os.path.join(path,'essay_representation_diagnostics.csv'),index=False)
    pd.DataFrame(level_rows).to_csv(os.path.join(path,'within_essay_level_pairs.csv'),index=False)
    pd.DataFrame(intervention_rows).to_csv(os.path.join(path,'component_interventions_per_essay.csv'),index=False)
    # Gold group centroids. Centroids alone do not measure individual essay cluster tightness.
    centroids=[];within=[]
    by_gold={}
    for item in records:by_gold.setdefault(item['gold_score'],[]).append(item)
    types=list(records[0]['vectors']) if records else []
    for typ in types:
        group_centroid={}
        for gold,group in sorted(by_gold.items()):
            arr=np.stack([r['vectors'][typ] for r in group]);center=arr.mean(0)
            group_centroid[gold]=center
            sim=[cos(v,center) for v in arr]
            within.append({'heldout_prompt':str(ds.prompt_ids[0]),'fewshot_k':shot,'run_id':run['run_id'],
                           'representation':typ,'gold_score':gold,'n':len(group),
                           'mean_cosine_to_group_centroid':stats(sim),
                           'mean_l2_to_centroid':stats(np.linalg.norm(arr-center,axis=1))})
        for a,b in itertools.combinations(sorted(group_centroid),2):
            centroids.append({'heldout_prompt':str(ds.prompt_ids[0]),'fewshot_k':shot,'run_id':run['run_id'],
                              'representation':typ,'gold_a':a,'gold_b':b,
                              'score_distance':abs(a-b),'centroid_cosine':cos(group_centroid[a],group_centroid[b]),
                              'centroid_l2':float(np.linalg.norm(group_centroid[a]-group_centroid[b])),
                              'n_a':len(by_gold[a]),'n_b':len(by_gold[b])})
    pd.DataFrame(within).to_csv(os.path.join(path,'within_gold_score_group.csv'),index=False)
    pd.DataFrame(centroids).to_csv(os.path.join(path,'gold_score_centroid_pairs.csv'),index=False)
    # Compare individual essay pairs: stratified within vs between group, seeded sampling.
    pair_rows=[];rg=np.random.default_rng(19419)
    for typ in types:
        groups={g:np.stack([r['vectors'][typ] for r in items]) for g,items in by_gold.items()}
        for g,arr in groups.items():
            if len(arr)<2:continue
            sample=min(1500,len(arr)*(len(arr)-1)//2)
            for z in range(sample):
                i=int(rg.integers(len(arr)));j=int(rg.integers(len(arr)-1));j+=int(j>=i)
                pair_rows.append({'fewshot_k':shot,'run_id':run['run_id'],'representation':typ,'same_gold':True,
                    'score_distance':0.,'cosine':cos(arr[i],arr[j])})
        keys=sorted(groups)
        for g,h in itertools.combinations(keys,2):
            for z in range(150):
                i=int(rg.integers(len(groups[g])));j=int(rg.integers(len(groups[h])))
                pair_rows.append({'fewshot_k':shot,'run_id':run['run_id'],'representation':typ,'same_gold':False,
                    'score_distance':abs(h-g),'cosine':cos(groups[g][i],groups[h][j])})
    pd.DataFrame(pair_rows).to_csv(os.path.join(path,'individual_essay_pair_samples.csv'),index=False)
    # Aggregate test QWK + RMSE by intervention; no training, exactly same test examples.
    intermetrics=[]
    if intervention_rows:
        for condition,frame in pd.DataFrame(intervention_rows).groupby('condition'):
            q,r=eval_scores(frame.gold_score,frame.pred_score)
            intermetrics.append({'heldout_prompt':str(ds.prompt_ids[0]),'fewshot_k':shot,'run_id':run['run_id'],
                'base_seed':run['base_seed'],'condition':condition,'qwk':q,'rmse_rounded':r,
                'mae_raw':float(frame.abs_error.mean()),'n':len(frame)})
    pd.DataFrame(intermetrics).to_csv(os.path.join(path,'component_interventions_by_run.csv'),index=False)
    summary={'heldout_prompt':str(ds.prompt_ids[0]) if len(ds.prompt_ids) else '',
             'fewshot_k':shot,'run_id':run['run_id'],'base_seed':run['base_seed'],
             'split_seed':run['split_seed'],'adaptation_seed':run['adaptation_seed'],'n':len(essay_rows)}
    numeric=['nearest_gold_level_top1','gold_bracket_top1','gold_bracket_total_weight',
             'gold_competitor_logit_margin','normalized_weight_entropy','max_weight',
             'level_logit_sd','level_logit_range','rubric_level_cosine_mean',
             'evidence_level_cosine_mean','rubric_level_L2_mean','evidence_level_L2_mean',
             'attention_level_cosine_mean','prediction_abs_error']
    for key in numeric:summary['mean_'+key]=stats([r[key] for r in essay_rows])
    json.dump(summary,open(os.path.join(path,'run_diagnostic_summary.json'),'w'),indent=2)
    return summary

def aggregate_diagnostics(root):
    root=Path(root);out=root/'diagnostic_aggregated';out.mkdir(parents=True,exist_ok=True)
    names=['essay_representation_diagnostics.csv','within_essay_level_pairs.csv',
           'within_gold_score_group.csv','gold_score_centroid_pairs.csv',
           'component_interventions_by_run.csv','individual_essay_pair_samples.csv']
    frames={}
    for filename in names:
        paths=list((root).glob('heldout_*/diagnostics/zero_base_seed_*/'+filename))
        paths+=list(root.glob('heldout_*/run_*/k_*/diagnostics/'+filename))
        parts=[]
        for path in paths:
            try:
                p=pd.read_csv(path)
                if not p.empty:parts.append(p)
            except (pd.errors.EmptyDataError,FileNotFoundError):pass
        df=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
        frames[filename]=df
        df.to_csv(out/('all_'+filename),index=False)
    def grouped(source,group,metrics,outname):
        if source.empty or any(c not in source for c in group+metrics):return
        runcols=['fewshot_k','run_id']
        run=source.groupby(runcols+group,dropna=False)[metrics].mean().reset_index()
        run.to_csv(out/('by_run_'+outname),index=False)
        agg=run.groupby(['fewshot_k']+group,dropna=False)[metrics].agg(['mean','std','count'])
        agg.columns=[f'{metric}_{kind}' for metric,kind in agg.columns]
        agg.reset_index().to_csv(out/('across_runs_'+outname),index=False)
    e=frames['essay_representation_diagnostics.csv']
    if not e.empty:
        metrics=[c for c in e.columns if c.startswith(('gold_','nearest_gold_level_','normalized_weight_entropy',
              'max_weight','level_logit_','rubric_level_','evidence_level_','attention_level_','prediction_abs_error'))
              and pd.api.types.is_numeric_dtype(e[c])]
        grouped(e,[],metrics,'essay_metrics.csv')
    p=frames['within_essay_level_pairs.csv']
    grouped(p,['level_distance'],['rubric_cosine','evidence_cosine','attention_cosine','evidence_l2','rubric_l2','logit_abs_diff'],
            'rubric_distance_geometry.csv')
    g=frames['gold_score_centroid_pairs.csv']
    grouped(g,['representation','score_distance'],['centroid_cosine','centroid_l2'],'gold_centroid_geometry.csv')
    w=frames['within_gold_score_group.csv']
    grouped(w,['representation','gold_score'],['mean_cosine_to_group_centroid','mean_l2_to_centroid'],
            'within_gold_group_geometry.csv')
    i=frames['component_interventions_by_run.csv']
    if not i.empty:
        grouped(i,['condition'],['qwk','rmse_rounded','mae_raw'],'component_interventions.csv')
        standard=i[i.condition=='standard'][['fewshot_k','run_id','qwk']].rename(columns={'qwk':'base_qwk'})
        diff=i.merge(standard,on=['fewshot_k','run_id'],how='left')
        diff['delta_qwk_from_standard']=diff.qwk-diff.base_qwk
        diff.to_csv(out/'component_intervention_qwk_deltas_by_run.csv',index=False)
        grouped(diff,['condition'],['delta_qwk_from_standard'],'component_intervention_qwk_deltas.csv')
    pairs=frames['individual_essay_pair_samples.csv']
    grouped(pairs,['representation','same_gold','score_distance'],['cosine'],'individual_essay_pair_similarity.csv')
    summary=[]
    for path in list(root.glob('heldout_*/diagnostics/zero_base_seed_*/run_diagnostic_summary.json'))+list(root.glob('heldout_*/run_*/k_*/diagnostics/run_diagnostic_summary.json')):
        summary.append(json.load(open(path)))
    if summary:
        summaries=pd.DataFrame(summary)
        summaries.to_csv(out/'diagnostic_run_summaries.csv',index=False)
        cols=[c for c in summaries if c.startswith('mean_')]
        summaries.groupby('fewshot_k')[cols].agg(['mean','std','count']).to_csv(out/'diagnostic_summary_by_shot.csv')
    return out

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--output_root',required=True)
    print(aggregate_diagnostics(a.parse_args().output_root))
