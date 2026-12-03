#!/usr/bin/env python3
"""Inference-only V15 diagnostics, called inside lora_adaptor.py at k=0/8/64.

Uses the model already resident on the GPU. Never updates weights, never uses labels
as model inputs. Source score labels are used ONLY to evaluate predictions.

Outputs: per-essay and per-level diagnostics, representation/attention and score
centroid similarity, paired test-time interventions, plots, and compact summaries.
"""
import copy
import json
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score

from base_aes import make_soft_score_targets
from utils import get_range_for_trait


def _val(x):
    return x.detach().float().cpu().numpy()


def _asfloat(x):
    return float(x.detach().float().cpu()) if isinstance(x,torch.Tensor) else float(x)


def cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>1e-12 else np.nan


def softmax(x,temp=1.):
    v=np.asarray(x,dtype=np.float64)/float(temp)
    v=np.exp(v-v.max())
    return v/v.sum()


def expected_score(prob,positions,lo,hi):
    return float(lo+(hi-lo)*np.dot(prob,positions))


def rounded(x,lo,hi,step):
    # Match the base model's existing Python round_to_step convention.
    return float(np.clip(round(float(x)/float(step))*float(step),lo,hi))


def scored_metrics(frame):
    if frame.empty:
        return {'n':0,'qwk':None,'rmse':None,'mae':None,'bias':None,'within_1':None,'exact':None}
    x=frame.dropna(subset=['gold','pred_round'])
    if x.empty:return {'n':0,'qwk':None,'rmse':None,'mae':None,'bias':None,'within_1':None,'exact':None}
    g=x.gold.to_numpy(float);p=x.pred_round.to_numpy(float)
    qwk=float(cohen_kappa_score(g,p,weights='quadratic')) if len(np.unique(g))>1 else np.nan
    d=p-g
    return {'n':len(g),'qwk':qwk,'rmse':float(np.sqrt(np.mean(d*d))),
            'mae':float(np.mean(np.abs(d))),'bias':float(d.mean()),
            'within_1':float(np.mean(np.abs(d)<=1)),'exact':float(np.mean(d==0))}


def choose_indices(frame,trait,limit,seed=1901):
    """Fixed, stratified index selection; identical for 0/8/64 and all runs."""
    if limit<=0 or len(frame)<=limit:return list(range(len(frame)))
    rng=np.random.RandomState(seed)
    groups=[]
    for _,g in frame.groupby(trait,dropna=False,sort=True):
        a=g.index.to_numpy(dtype=int).copy();rng.shuffle(a);groups.append(list(a))
    chosen=[];active=True
    while len(chosen)<limit and active:
        active=False
        for group in groups:
            if group and len(chosen)<limit:
                chosen.append(group.pop(0));active=True
    return sorted(chosen)


@contextmanager
def temporary_scale(parameter, value):
    original=parameter.detach().clone()
    try:
        with torch.no_grad():parameter.fill_(value)
        yield
    finally:
        with torch.no_grad():parameter.copy_(original)


def logits_from_joint(model,h,positions,valid,condition='full'):
    """Recompute only V15 refinement/head using SAME encoded joint CLS.

    Positions supplied for final aggregation never change; only conditioning
    input changes for the position interventions.
    """
    base=model.matching_head(h).squeeze(-1)
    if condition=='base_linear_only':return base
    if condition=='correction_only':
        z,_=model.cross_level(h,positions,valid)
        return model.matching_correction(z).squeeze(-1)
    pos=positions
    if condition=='shuffle_positions':pos=positions.flip(-1)
    if condition=='constant_positions':pos=torch.full_like(positions,0.5)
    if condition=='no_position':
        with temporary_scale(model.cross_level.position_scale,0.):
            z,_=model.cross_level(h,pos,valid)
    elif condition=='no_attention':
        with temporary_scale(model.cross_level.attention_scale,0.):
            z,_=model.cross_level(h,pos,valid)
    elif condition=='no_ffn':
        with temporary_scale(model.cross_level.ffn_scale,0.):
            z,_=model.cross_level(h,pos,valid)
    elif condition=='no_refinement':
        return base+model.matching_correction(h).squeeze(-1)
    else:
        z,_=model.cross_level(h,pos,valid)
    return base+model.matching_correction(z).squeeze(-1)


def _rank_info(logits,positions,y,margin):
    d=np.abs(positions-y)
    close=(d[:,None]+1e-6 < d[None,:])
    gap=d[None,:]-d[:,None]
    adv=logits[:,None]-logits[None,:]
    violations=np.maximum(0,margin*gap-adv)
    return {'rank_violation_rate':float((violations[close]>1e-6).mean()) if close.any() else np.nan,
            'rank_violation_mean':float(violations[close].mean()) if close.any() else np.nan,
            'rank_pair_count':int(close.sum())}


def _safe_json(v):
    if isinstance(v,(float,np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v,(int,np.integer)):return int(v)
    if isinstance(v,dict):return {str(k):_safe_json(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [_safe_json(x) for x in v]
    return v


def save_json_obj(path,obj):
    Path(path).write_text(json.dumps(_safe_json(obj),indent=2,ensure_ascii=False),encoding='utf-8')


def _plot_all(directory, essays, levels, pairs, group_pairs, attn, conditions):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        (directory/'plots_unavailable.txt').write_text('matplotlib not installed; CSV and NPZ outputs are complete.\n')
        return
    if len(essays):
        fig,ax=plt.subplots(figsize=(6,5));ax.scatter(essays.gold,essays.pred_continuous,s=12,alpha=.45)
        a=min(essays.gold.min(),essays.pred_continuous.min());b=max(essays.gold.max(),essays.pred_continuous.max())
        ax.plot([a,b],[a,b],linestyle='--');ax.set(xlabel='Gold resolved score',ylabel='Continuous prediction',title='Gold vs continuous predictions')
        fig.tight_layout();fig.savefig(directory/'prediction_scatter.png',dpi=150);plt.close(fig)
        vals=sorted(set(essays.gold).union(set(essays.pred_round)))
        fig,ax=plt.subplots(figsize=(7,4));ax.hist([essays.gold,essays.pred_round],bins=np.arange(min(vals)-0.5,max(vals)+1.6,1),label=['Gold','Predicted'],alpha=.65)
        ax.legend();ax.set(xlabel='Resolved score',ylabel='Count',title='Gold/predicted distributions')
        fig.tight_layout();fig.savefig(directory/'score_distributions.png',dpi=150);plt.close(fig)
        confusion=pd.crosstab(essays.gold,essays.pred_round)
        fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(confusion.to_numpy(),aspect='auto');fig.colorbar(im,ax=ax)
        ax.set_xticks(range(len(confusion.columns)),[str(x) for x in confusion.columns]);ax.set_yticks(range(len(confusion.index)),[str(x) for x in confusion.index]);ax.set(xlabel='Predicted',ylabel='Gold',title='Confusion matrix')
        fig.tight_layout();fig.savefig(directory/'confusion_matrix.png',dpi=150);plt.close(fig)
    if len(group_pairs):
        for rep in group_pairs.rep_kind.unique():
            v=group_pairs[group_pairs.rep_kind==rep]; scores=sorted(set(v.gold_a).union(set(v.gold_b)))
            matrix=np.full((len(scores),len(scores)),np.nan)
            index={x:i for i,x in enumerate(scores)}
            for rec in v.itertuples():matrix[index[rec.gold_a],index[rec.gold_b]]=rec.cosine
            fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(matrix,vmin=-1,vmax=1);fig.colorbar(im,ax=ax)
            ax.set_xticks(range(len(scores)),scores);ax.set_yticks(range(len(scores)),scores)
            ax.set(xlabel='Gold score',ylabel='Gold score',title=f'Centroid cosine: {rep}')
            fig.tight_layout();fig.savefig(directory/f'centroid_{rep}.png',dpi=150);plt.close(fig)
    if len(pairs):
        fig,ax=plt.subplots(figsize=(6,4))
        for rep,sub in pairs.groupby('rep_kind'):
            dat=sub.groupby('rubric_distance').cosine.mean()
            ax.plot(dat.index,dat.to_numpy(),marker='o',label=rep)
        ax.legend();ax.set(xlabel='Rubric level distance (original scale)',ylabel='Mean cosine',title='Same-essay cross-level similarities')
        fig.tight_layout();fig.savefig(directory/'within_essay_cosine.png',dpi=150);plt.close(fig)
    if len(attn):
        for head,sub in attn.groupby('head'):
            n=int(max(sub.query_idx.max(),sub.key_idx.max()))+1
            mat=np.full((n,n),np.nan)
            for rec in sub.itertuples():mat[rec.query_idx,rec.key_idx]=rec.weight
            fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(mat,vmin=0,vmax=1);fig.colorbar(im,ax=ax)
            ax.set(xlabel='Key rubric index',ylabel='Query rubric index',title=f'Cross-level attention head {head}')
            fig.tight_layout();fig.savefig(directory/f'attention_head_{head}.png',dpi=150);plt.close(fig)
    if len(conditions):
        c=conditions.dropna(subset=['qwk']).sort_values('qwk')
        fig,ax=plt.subplots(figsize=(9,max(4,len(c)*.3)));ax.barh(c.condition,c.qwk)
        ax.set(xlabel='QWK (matched subset)',title='Test-time interventions')
        fig.tight_layout();fig.savefig(directory/'intervention_qwk.png',dpi=150);plt.close(fig)


def _rubric_intervention_metadata(original,pid,trait,mode):
    md=copy.deepcopy(original)
    levels=md[pid]['cross_attention_score_texts'][trait]
    keys=sorted(levels,key=lambda x:float(x))
    texts=[levels[k] for k in keys]
    if mode=='reverse_rubric':new=list(reversed(texts))
    elif mode=='identical_rubric':new=[texts[len(texts)//2]]*len(texts)
    elif mode=='unrelated_rubric':
        new=['A neutral instruction about an unrelated subject, with no writing-quality descriptors.']*len(texts)
    elif mode=='wrong_trait':
        others=md[pid]['cross_attention_score_texts']
        viable=[v for name,v in others.items() if name!=trait and len(v)==len(keys)]
        if not viable:return None
        other=viable[0]
        new=[other[k] if k in other else list(other.values())[min(i,len(other)-1)] for i,k in enumerate(keys)]
    else:raise ValueError(mode)
    for k,t in zip(keys,new):levels[k]=t
    return md


def _compute_rubric_interventions(model,indices,frame,metadata,pid,trait,tokenizer,base_ck,adapt_args,ranges,fallback,device,limit,out_dir):
    """Re-encode changed rubric text on a small fixed set, no weight updates."""
    from base_aes import RubricLevelAESDataset
    from utils import build_prompt_text_map
    # The main diagnostic subset is sorted for consistent output; re-stratify
    # the expensive rubric subset so low/high gold scores remain represented.
    local=frame.iloc[indices].reset_index(drop=True)
    picks=[indices[i] for i in choose_indices(local,trait,limit,seed=1901)]
    if not picks:return []
    subframe=frame.iloc[picks].reset_index(drop=True)
    results=[]
    for condition in ['normal_rubric','reverse_rubric','identical_rubric','unrelated_rubric','wrong_trait']:
        md=metadata if condition=='normal_rubric' else _rubric_intervention_metadata(metadata,pid,trait,condition)
        if md is None:continue
        ds=RubricLevelAESDataset(subframe,essay_tokenizer=tokenizer,trait_cols=[trait],
            prompt_col=adapt_args.prompt_col,text_col=adapt_args.text_col,prompt_text_map=build_prompt_text_map(),
            score_ranges=ranges,global_trait_fallback=fallback,max_length=int(base_ck['max_length']),
            prompt_meta=md,essay_token_budget=int(base_ck['essay_token_budget']),
            rubric_token_budget=int(base_ck['rubric_token_budget']),
            score_rubric_text_field=base_ck['score_rubric_text_field'],include_score_number=bool(base_ck.get('include_score_number',False)))
        for i in range(len(ds)):
            b=ds[i]
            with torch.inference_mode():
                out=model(b['input_ids'].unsqueeze(0).to(device),b['attention_mask'].unsqueeze(0).to(device),
                          candidate_mask=b['candidate_mask'].unsqueeze(0).to(device),
                          candidate_values_norm=b['candidate_values_norm'].unsqueeze(0).to(device))
            rng=get_range_for_trait(ranges,pid,trait,fallback);lo=float(rng['min']);hi=float(rng['max'])
            raw=lo+(hi-lo)*_asfloat(out['preds'][0,0]);gold=float(subframe.iloc[i][trait])
            results.append({'condition':condition,'essay_idx':int(picks[i]),'gold':gold,
                            'pred_continuous':raw,'pred_round':rounded(raw,lo,hi,adapt_args.round_step)})
    pd.DataFrame(results).to_csv(out_dir/'rubric_interventions_per_essay.csv',index=False)
    return [dict(condition=c,scope='rubric_subset',**scored_metrics(g)) for c,g in pd.DataFrame(results).groupby('condition')]


def run_diagnostics(model,test_ds,test_df,tokenizer,base_ck,adapt_args,metadata,ranges,fallback,
                    device,output_dir,run_info,shot,essay_limit=64,rubric_limit=16,make_plots=True):
    """Call from same V15 LoRA process, with the fully loaded model at 0/8/64 shots."""
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    model.eval()
    indices=choose_indices(test_df,adapt_args.trait,essay_limit)
    if not indices:raise ValueError('No diagnostic essays')
    per_essay=[];per_level=[];per_pairs=[];attn_records=[]
    condition_rows=[];reps={'joint_mean':[],'refined_mean':[],'refined_weighted':[]}
    repr_ids=[];gold_groups=[]
    confusion_rows=[]
    for idx in indices:
        sample=test_ds[idx];pid=test_ds.prompt_ids[idx]
        valid=int(sample['candidate_mask'][0].sum())
        ids=sample['input_ids'].unsqueeze(0).to(device)
        masks=sample['attention_mask'].unsqueeze(0).to(device)
        cmask=sample['candidate_mask'].unsqueeze(0).to(device)
        pos=sample['candidate_values_norm'].unsqueeze(0).to(device)
        with torch.inference_mode():
            out=model(ids,masks,candidate_mask=cmask,candidate_values_norm=pos,return_alignment=True)
            h=out['joint_representations'];z=out['refined_representations']
            actual_logits=out['level_logits'][0,0,:valid].detach().float().cpu().numpy()
            p=softmax(actual_logits)
            base_logits=_val(out['base_logits'][0,:valid])
            correction=_val(out['logit_corrections'][0,:valid])
            attn=_val(out['cross_level_attention'][0,:,:valid,:valid])
            hv=_val(h[0,:valid]);zv=_val(z[0,:valid])
            pos_np=_val(pos[0,0,:valid]);
            cond_logits={}
            for condition in ('base_linear_only','correction_only','no_attention','no_ffn','no_position',
                              'constant_positions','shuffle_positions','no_refinement'):
                cl=logits_from_joint(model,h,pos[:,0,:],cmask[:,0,:].bool(),condition)
                cond_logits[condition]=_val(cl[0,:valid])
        rng=get_range_for_trait(ranges,pid,adapt_args.trait,fallback)
        lo=float(rng['min']);hi=float(rng['max']);gold=float(test_df.iloc[idx][adapt_args.trait])
        y=(gold-lo)/(hi-lo)
        q=_val(sample['soft_score_targets'][0,:valid]); levels=[r for r,_ in test_ds.rubric_items[pid][adapt_args.trait]]
        raw=expected_score(p,pos_np,lo,hi); pred=rounded(raw,lo,hi,adapt_args.round_step)
        weighted_target_mass=float(p[q>0].sum())
        ce=float(-np.dot(q,np.log(np.maximum(p,1e-12))))
        m=.5*(p+q);jsd=.5*(np.sum(p*np.log(np.maximum(p,1e-12)/np.maximum(m,1e-12)))+
                     np.sum(q*np.log(np.maximum(q,1e-12)/np.maximum(m,1e-12))))
        rinfo=_rank_info(actual_logits,pos_np,y,adapt_args.ranking_margin)
        entropy=float(-(p*np.log(np.maximum(p,1e-12))).sum())
        nearest=np.abs(pos_np-y);nearest_idx=np.where(np.isclose(nearest,nearest.min(),atol=1e-6))[0]
        margin_sort=np.sort(actual_logits)
        info={'essay_idx':idx,'essay_id':str(test_df.iloc[idx].get(adapt_args.id_col,idx)),'prompt_id':pid,
              'gold':gold,'gold_norm':y,'pred_continuous':raw,'pred_round':pred,
              'prediction_error':raw-gold,'abs_error':abs(pred-gold),
              'argmax_score':expected_score(np.eye(valid)[np.argmax(p)],pos_np,lo,hi),
              'argmax_nearest':int(np.argmax(p) in nearest_idx),
              'soft_target_ce':ce,'soft_target_jsd':float(jsd),
              'target_probability_mass':weighted_target_mass,
              'normalized_regression_sq_error':float((np.dot(p,pos_np)-y)**2),
              'rank_violation_rate':rinfo['rank_violation_rate'],
              'rank_violation_mean':rinfo['rank_violation_mean'],
              'rank_pair_count':rinfo['rank_pair_count'],
              'max_probability':float(p.max()),'entropy':entropy,
              'top2_logit_margin':float(margin_sort[-1]-margin_sort[-2]) if valid>1 else np.nan,
              'probabilities':json.dumps(p.tolist()),'soft_targets':json.dumps(q.tolist()),
              'rubric_levels':json.dumps(levels)}
        per_essay.append(info)
        for c in range(valid):
            per_level.append({'essay_idx':idx,'gold':gold,'rubric_level':levels[c],
                              'rubric_normalized':float(pos_np[c]),'soft_target':float(q[c]),
                              'predicted_probability':float(p[c]),'base_logit':float(base_logits[c]),
                              'correction_logit':float(correction[c]),'final_logit':float(actual_logits[c]),
                              'distance_to_gold':float(abs(pos_np[c]-y))})
        for a in range(valid):
            for b in range(a+1,valid):
                for kind,v in [('joint',hv),('refined',zv)]:
                    per_pairs.append({'essay_idx':idx,'gold':gold,'rep_kind':kind,
                        'rubric_a':levels[a],'rubric_b':levels[b],
                        'rubric_distance':abs(levels[a]-levels[b]),'cosine':cosine(v[a],v[b])})
        for head in range(attn.shape[0]):
            for a in range(valid):
                for b in range(valid):
                    attn_records.append({'essay_idx':idx,'head':head,'query_idx':a,'key_idx':b,
                                         'level_query':levels[a],'level_key':levels[b],
                                         'score_distance':abs(levels[a]-levels[b]),
                                         'weight':float(attn[head,a,b])})
        repr_ids.append(str(info['essay_id']));gold_groups.append(gold)
        reps['joint_mean'].append(hv.mean(0))
        reps['refined_mean'].append(zv.mean(0))
        reps['refined_weighted'].append((p[:,None]*zv).sum(0))
        # Matched interventions: original score value positions never change.
        cond_predictions={'full':raw}
        for condition,cl in cond_logits.items():
            cond_predictions[condition]=expected_score(softmax(cl),pos_np,lo,hi)
        for temp in [0.5,2.0]:cond_predictions[f'temperature_{temp:g}']=expected_score(softmax(actual_logits,temp),pos_np,lo,hi)
        cond_predictions['argmax']=expected_score(np.eye(valid)[np.argmax(p)],pos_np,lo,hi)
        cond_predictions['median']=expected_score(np.eye(valid)[np.searchsorted(np.cumsum(p),0.5)],pos_np,lo,hi)
        for condition,value in cond_predictions.items():
            condition_rows.append({'essay_idx':idx,'condition':condition,'scope':'main_subset',
                                   'gold':gold,'pred_continuous':value,
                                   'pred_round':rounded(value,lo,hi,adapt_args.round_step)})
    essay_df=pd.DataFrame(per_essay)
    level_df=pd.DataFrame(per_level)
    pair_df=pd.DataFrame(per_pairs)
    attn_df=pd.DataFrame(attn_records)
    cond_df=pd.DataFrame(condition_rows)
    for name,df in [('essay_diagnostics',essay_df),('level_diagnostics',level_df),
                    ('within_essay_level_cosines',pair_df),('attention_per_essay',attn_df),
                    ('component_interventions_per_essay',cond_df)]:df.to_csv(output_dir/f'{name}.csv',index=False)
    # Aggregated score-group centroids by GOLD group, with no gold input to the model.
    group_pairs=[]
    rep_np={k:np.stack(v) for k,v in reps.items()}
    for name,vecs in rep_np.items():
        centers={g:vecs[np.isclose(gold_groups,g)].mean(0) for g in sorted(set(gold_groups))}
        for a,va in centers.items():
            for b,vb in centers.items():
                group_pairs.append({'rep_kind':name,'gold_a':a,'gold_b':b,
                                    'score_distance':abs(a-b),'cosine':cosine(va,vb),
                                    'n_group_a':int(np.isclose(gold_groups,a).sum()),
                                    'n_group_b':int(np.isclose(gold_groups,b).sum())})
    group_df=pd.DataFrame(group_pairs)
    group_df.to_csv(output_dir/'score_group_centroid_cosines.csv',index=False)
    np.savez_compressed(output_dir/'representation_vectors.npz',essay_ids=np.asarray(repr_ids),
                        gold=np.asarray(gold_groups),essay_indices=np.asarray(indices),**rep_np)
    group_by_score=essay_df.groupby('gold').agg(n=('pred_round','size'),
        mean_pred=('pred_continuous','mean'),sd_pred=('pred_continuous','std'),
        mean_ce=('soft_target_ce','mean'),mean_rank_violation=('rank_violation_rate','mean'),
        mean_max_probability=('max_probability','mean'),mean_entropy=('entropy','mean'),
        mean_abs_error=('abs_error','mean')).reset_index()
    group_by_score.to_csv(output_dir/'score_group_diagnostics.csv',index=False)
    level_df.groupby(['gold','rubric_level'],as_index=False).agg(
        mean_probability=('predicted_probability','mean'),
        mean_soft_target=('soft_target','mean'),
        mean_logit=('final_logit','mean'),
        n=('essay_idx','size')).to_csv(output_dir/'mean_matching_by_gold_score.csv',index=False)
    cal=essay_df.copy()
    cal['confidence_bin']=pd.cut(cal.max_probability,bins=[0,.2,.4,.6,.8,1.00001],include_lowest=True)
    cal['score_correct']=(cal.pred_round==cal.gold).astype(float)
    cal.groupby('confidence_bin',observed=True).agg(
        n=('essay_idx','size'),mean_confidence=('max_probability','mean'),
        exact_score_accuracy=('score_correct','mean'),mean_abs_error=('abs_error','mean')
    ).reset_index().to_csv(output_dir/'confidence_reliability.csv',index=False)
    mean_attn=attn_df.groupby(['head','query_idx','key_idx'],as_index=False).weight.mean()
    mean_attn.to_csv(output_dir/'attention_head_means.csv',index=False)
    means=pair_df.groupby(['rep_kind','rubric_distance'],as_index=False).cosine.agg(['mean','std','count']).reset_index()
    means.to_csv(output_dir/'within_essay_cosine_by_distance.csv',index=False)
    condition_summary=[dict(condition=c,scope='main_subset',**scored_metrics(g)) for c,g in cond_df.groupby('condition')]
    # Rubric-text interventions use separate small subset, never the model's gold labels.
    rubric_summary=[]
    if rubric_limit>0:
        rubric_summary=_compute_rubric_interventions(model,indices,test_df,metadata,
            test_ds.prompt_ids[indices[0]],adapt_args.trait,tokenizer,base_ck,adapt_args,
            ranges,fallback,device,rubric_limit,output_dir)
    conditions=pd.DataFrame(condition_summary+rubric_summary)
    # Deltas are computed against the MATCHED normal condition in each subset.
    baselines={}
    for scope,normal in [('main_subset','full'),('rubric_subset','normal_rubric')]:
        z=conditions[(conditions.scope==scope)&(conditions.condition==normal)]
        if len(z):baselines[scope]=z.iloc[0]
    conditions['delta_qwk_vs_normal']=conditions.apply(
        lambda r:float(r['qwk']-baselines[r['scope']]['qwk']) if
        r['scope'] in baselines and pd.notna(r['qwk']) and pd.notna(baselines[r['scope']]['qwk']) else np.nan,axis=1)
    conditions['delta_rmse_vs_normal']=conditions.apply(
        lambda r:float(r['rmse']-baselines[r['scope']]['rmse']) if
        r['scope'] in baselines and pd.notna(r['rmse']) and pd.notna(baselines[r['scope']]['rmse']) else np.nan,axis=1)
    # Never conflate main and rubric subsets; each intervention must be paired with its own normal.
    conditions.to_csv(output_dir/'intervention_metrics.csv',index=False)
    main_metrics=scored_metrics(cond_df[cond_df.condition=='full'])
    summary={'stage':f'{shot}_shot','shot':shot,'run_id':run_info['run_id'],
             'base_seed':run_info['base_seed'],'split_seed':run_info['split_seed'],
             'adaptation_seed':run_info['adaptation_seed'],
             'trait':adapt_args.trait,'heldout_prompt':run_info['heldout_prompt'],
             'diagnostic_essays':len(indices),'rubric_intervention_essays':min(rubric_limit,len(indices)),
             'main_metrics':main_metrics,
             'mean_soft_target_ce':float(essay_df.soft_target_ce.mean()),
             'mean_soft_target_jsd':float(essay_df.soft_target_jsd.mean()),
             'mean_ranking_violation_rate':float(essay_df.rank_violation_rate.mean()),
             'mean_target_probability_mass':float(essay_df.target_probability_mass.mean()),
             'nearest_level_top1_accuracy':float(essay_df.argmax_nearest.mean()),
             'mean_entropy':float(essay_df.entropy.mean()),
             'mean_within_joint_cosine':float(pair_df[pair_df.rep_kind=='joint'].cosine.mean()),
             'mean_within_refined_cosine':float(pair_df[pair_df.rep_kind=='refined'].cosine.mean()),
             'interventions':conditions.to_dict('records'),
             'interpretation_note':'Test-time interventions measure dependence, not retraining ablation gains.'}
    save_json_obj(output_dir/'diagnostic_summary.json',summary)
    if make_plots:_plot_all(output_dir,essay_df,level_df,pair_df,group_df,mean_attn,conditions)
    return summary


def aggregate_diagnostics(root):
    """Create cumulative summaries and matched 0/8/64 representation comparisons."""
    root=Path(root)
    records=[];cond=[];vectors=[]
    for path in sorted(root.rglob('diagnostic_summary.json')):
        s=json.loads(path.read_text(encoding='utf-8'))
        r={k:v for k,v in s.items() if k not in ('main_metrics','interventions')}
        r.update({f'metric_{k}':v for k,v in s['main_metrics'].items()})
        r['diagnostic_path']=str(path.parent)
        records.append(r)
        for x in s['interventions']:cond.append({**{k:s[k] for k in ['shot','run_id','base_seed','split_seed','heldout_prompt']},**x})
        vecpath=path.parent/'representation_vectors.npz'
        if vecpath.exists():vectors.append((s,vecpath))
    if not records:return
    out=root/'diagnostics_aggregate';out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(records)
    df.to_csv(out/'all_stage_diagnostics.csv',index=False)
    pd.DataFrame(cond).to_csv(out/'all_intervention_metrics.csv',index=False)
    df.groupby('shot',as_index=False).agg(n_checkpoints=('run_id','size'),
        mean_qwk=('metric_qwk','mean'),sd_qwk=('metric_qwk','std'),
        mean_soft_ce=('mean_soft_target_ce','mean'),
        mean_ranking_violations=('mean_ranking_violation_rate','mean'),
        mean_joint_cosine=('mean_within_joint_cosine','mean'),
        mean_refined_cosine=('mean_within_refined_cosine','mean')).to_csv(out/'stage_summary.csv',index=False)
    # Base zero-shot is stored separately by base seed and is not replicated as independent runs.
    zero={s['base_seed']:p for s,p in vectors if int(s['shot'])==0}
    comparisons=[]
    for s,path in vectors:
        if int(s['shot'])==0 or s['base_seed'] not in zero:continue
        with np.load(zero[s['base_seed']]) as base,np.load(path) as adapted:
            ids1=base['essay_indices'];ids2=adapted['essay_indices']
            if not np.array_equal(ids1,ids2):
                raise ValueError('Diagnostic essay selections differ across stages')
            for rep in ['joint_mean','refined_mean','refined_weighted']:
                for idx,gv,a,b in zip(ids1,base['gold'],base[rep],adapted[rep]):
                    comparisons.append({'run_id':s['run_id'],'base_seed':s['base_seed'],
                        'split_seed':s['split_seed'],'shot':s['shot'],'essay_idx':int(idx),
                        'gold':float(gv),'rep_kind':rep,'base_adapted_cosine':cosine(a,b),
                        'base_adapted_l2':float(np.linalg.norm(a-b))})
    if comparisons:
        c=pd.DataFrame(comparisons)
        c.to_csv(out/'base_to_adapted_representation_changes.csv',index=False)
        c.groupby(['shot','rep_kind'],as_index=False).agg(n=('base_adapted_cosine','size'),
            mean_cosine=('base_adapted_cosine','mean'),mean_l2=('base_adapted_l2','mean')).to_csv(
            out/'representation_change_summary.csv',index=False)
