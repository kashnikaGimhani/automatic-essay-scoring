#!/usr/bin/env python3
"""V23 fixed-test diagnostics; all candidate comparisons are NON-ORACLE.

Gold test scores are used solely for retrospective evaluation, gold-group
geometry, and calibration. All reference prototypes derive from TRAINING data.
"""
import glob,json,os
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from base_aes import forward_batch,attach_prototype_predictions
from utils import get_range_for_trait,denormalize_score,round_to_step


def cosine(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>1e-12 else float('nan')

def avg(it):
    a=np.array(list(it),dtype=float)
    return float(np.nanmean(a)) if a.size and np.isfinite(a).any() else float('nan')

def safe_entropy(a):
    a=np.asarray(a,dtype=float);a=a[a>1e-10]
    return float(-(a*np.log(a)).sum())

@torch.no_grad()
def run_diagnostics(model,loader,ds,args,device,outdir,bank,source_transfer,meta,
                    ranges,fallback,losses):
    os.makedirs(outdir,exist_ok=True)
    model.eval();essays=[];candidates=[];geometry=[];matrix=[];centroid_records=[]
    for raw in loader:
        if args.diagnostic_max_essays and len(essays)>=args.diagnostic_max_essays:break
        out=model(raw['input_ids'].to(device),raw['attention_mask'].to(device),
            candidate_mask=raw['candidate_mask'].to(device),
            candidate_values_norm=raw['candidate_values_norm'].to(device),
            essay_segment_mask=raw['essay_segment_mask'].to(device),
            rubric_segment_mask=raw['rubric_segment_mask'].to(device),return_alignment=True)
        out=attach_prototype_predictions(out,raw,ds,bank,device,losses['prototype_temperature'],
                                         training=False,source_transfer=source_transfer)
        v=out['proto_features'].detach().float().cpu().numpy()
        evidence=out['evidence_level_representations'].detach().float().cpu().numpy()
        rel=out['level_relative_evidence_representations'].detach().float().cpu().numpy()
        pooled=out['regression_representation'].detach().float().cpu().numpy()
        essaypre=out['pre_cross_essay_representations'].detach().float().cpu().numpy()
        rubricpre=out['pre_cross_rubric_representations'].detach().float().cpu().numpy()
        logits=out['prototype_logits'][:,0].detach().cpu().numpy()
        probs=out['prototype_probs'][:,0].detach().cpu().numpy()
        mask=out['prototype_available'][:,0].detach().cpu().numpy().astype(bool)
        ml=out['level_logits'][:,0].detach().cpu().numpy()
        mp=out['matching_probs'][:,0].detach().cpu().numpy()
        wp=out['level_weights'][:,0].detach().cpu().numpy()
        norm_reg=out['preds'][:,0].detach().cpu().numpy()
        valid_levels=raw['candidate_mask'][:,0].to(device).float()
        uniform=valid_levels/valid_levels.sum(-1,keepdim=True).clamp_min(1)
        evidence_t=out['evidence_level_representations'].float()
        uniform_norm=torch.sigmoid(model.regression_head((uniform.unsqueeze(-1)*evidence_t).sum(1)).float())[:,0].cpu().numpy()
        matching_norm=torch.sigmoid(model.regression_head((out['matching_probs'][:,0,:].float().unsqueeze(-1)*evidence_t).sum(1)).float())[:,0].cpu().numpy()
        norm_proto=out['prototype_pred'][:,0].detach().cpu().numpy()
        for i,index in enumerate(raw['idx'].tolist()):
            if args.diagnostic_max_essays and len(essays)>=args.diagnostic_max_essays:break
            if not raw['label_mask'][i,0]:continue
            pid=ds.prompt_ids[index]; goldnorm=float(raw['labels'][i,0]);
            n=int(raw['candidate_mask'][i,0].sum())
            pos=raw['candidate_values_norm'][i,0,:n].numpy()
            mu,avail,mass=bank.prototype_bank(pid,pos,source_transfer)
            gold_targets=raw['soft_targets'][i,0,:n].numpy()
            sims=logits[i,:n]*losses['prototype_temperature']
            full=v[i,:n]@mu.T
            gold_indices=np.flatnonzero(gold_targets>1e-7)
            supported=[j for j in gold_indices if avail[j]]
            incorrect=[j for j in range(n) if avail[j] and j not in gold_indices]
            covered=len(supported)>0
            top=int(np.argmax(np.where(avail,sims,-np.inf))) if avail.any() else -1
            margin=float(np.max(sims[supported])-np.max(sims[incorrect])) if covered and incorrect else float('nan')
            ordinal=[]
            for x,y in combinations(range(n),2):
                dx,dy=abs(float(pos[x]-goldnorm)),abs(float(pos[y]-goldnorm))
                if abs(dx-dy)<=1e-7 or not (avail[x] and avail[y]):continue
                closer,farther=(x,y) if dx<dy else (y,x)
                ordinal.append(float(sims[closer]>sims[farther]))
            sr=get_range_for_trait(ranges,pid,args.trait,fallback)
            lo,hi=float(sr['min']),float(sr['max'])
            rnd=lambda x:float(np.clip(round_to_step(denormalize_score(float(x),lo,hi),args.round_step),lo,hi))
            gold=rnd(goldnorm);reg=rnd(norm_reg[i]);pro=rnd(norm_proto[i]) if avail.any() else float('nan')
            expmatch=rnd(float(np.dot(mp[i,:n],pos)))
            fused=rnd((1-losses['fusion_weight'])*float(norm_reg[i])+losses['fusion_weight']*float(norm_proto[i])) if avail.any() else reg
            row={**meta,'essay_row':int(index),'gold_score':gold,
                'regression_score':reg,'prototype_score':pro,'matching_expected_score':expmatch,
                'uniform_pool_score':rnd(uniform_norm[i]),'matching_pool_score':rnd(matching_norm[i]),
                'fused_score':fused,'gold_prototype_covered':int(covered),
                'prototype_available_count':int(avail.sum()),
                'prototype_top1_index':top,'prototype_top1_correct_on_covered':int(top in gold_indices) if covered else float('nan'),
                'prototype_gold_vs_wrong_margin':margin,
                'prototype_pairwise_ordinal_accuracy':avg(ordinal),
                'prototype_gold_target_prob_mass':float(np.dot(gold_targets,probs[i,:n])),
                'prototype_entropy':safe_entropy(probs[i,:n]),
                'matching_top1_correct':int(np.argmax(ml[i,:n]) in gold_indices),
                'matching_gold_target_prob_mass':float(np.dot(gold_targets,mp[i,:n])),
                'pooling_entropy':safe_entropy(wp[i,:n]),
                'prototype_argmax_confidence':float(probs[i,:n].max()),
                'prototype_reference_masses':json.dumps([float(z) for z in mass]),
                'reference_kind':'source_training' if source_transfer else 'target_fewshot_training'}
            essays.append(row)
            centroid_records.append({'gold_score':gold,'pooled':pooled[i].copy(),
                                      'gold_prototype':(gold_targets[:,None]*v[i,:n]).sum(0)})
            for j in range(n):
                candidates.append({**meta,'essay_row':int(index),'gold_score':gold,'candidate_index':j,
                    'candidate_norm':float(pos[j]),'gold_target_weight':float(gold_targets[j]),
                    'available':int(avail[j]),'reference_mass':float(mass[j]),
                    'proto_cosine':float(sims[j]) if avail[j] else float('nan'),
                    'proto_probability':float(probs[i,j]),'matching_logit':float(ml[i,j]),
                    'matching_probability':float(mp[i,j]),'pooling_weight':float(wp[i,j])})
                for k in range(n):
                    if avail[k]:matrix.append({**meta,'essay_row':int(index),
                        'conditioned_level':j,'prototype_level':k,'cosine':float(full[j,k]),
                        'gold_score':gold})
            for feat,mat in [('essay_before_cross',essaypre[i,:n]),('rubric_before_cross',rubricpre[i,:n]),
                             ('raw_evidence',evidence[i,:n]),('relative_evidence',rel[i,:n]),
                             ('prototype_projected',v[i,:n])]:
                for j,k in combinations(range(n),2):
                    geometry.append({**meta,'essay_row':int(index),'feature':feat,
                        'level_a':j,'level_b':k,'score_gap':float(abs(pos[k]-pos[j])),
                        'ordinal_gap':k-j,'cosine':cosine(mat[j],mat[k])})
    for name,rows in [('per_essay_diagnostics',essays),('per_candidate_diagnostics',candidates),
                      ('cross_condition_similarity',matrix),('within_essay_level_pairs',geometry)]:
        pd.DataFrame(rows).to_csv(os.path.join(outdir,name+'.csv'),index=False)
    # GOLD centroids are diagnostic only, after predictions, never inference prototypes.
    centroid=[]
    for feat in ('pooled','gold_prototype'):
        groups={g:[q[feat] for q in centroid_records if q['gold_score']==g]
                for g in sorted({q['gold_score'] for q in centroid_records})}
        centers={g:np.mean(vec,axis=0) for g,vec in groups.items()}
        for a,b in combinations(sorted(centers),2):
            centroid.append({**meta,'feature':feat,'gold_a':a,'gold_b':b,'gold_distance':abs(a-b),
                            'cosine':cosine(centers[a],centers[b]),'n_a':len(groups[a]),'n_b':len(groups[b])})
    pd.DataFrame(centroid).to_csv(os.path.join(outdir,'gold_centroid_pairs.csv'),index=False)
    d=pd.DataFrame(essays)
    calibration=[]
    for name in ('regression','prototype','matching_expected','fused','uniform_pool','matching_pool'):
        for gold,part in d.groupby('gold_score'):
            valid=part[name+'_score'].dropna()
            calibration.append({**meta,'method':name,'gold_score':gold,'n':len(valid),
                    'mean_prediction':float(valid.mean()) if len(valid) else float('nan'),
                    'mean_error':float((valid-gold).mean()) if len(valid) else float('nan'),
                    'within_one':float((abs(valid-gold)<=args.round_step+1e-7).mean()) if len(valid) else float('nan')})
    pd.DataFrame(calibration).to_csv(os.path.join(outdir,'calibration_by_gold.csv'),index=False)
    intervention=[]
    for name in ('regression','prototype','matching_expected','fused','uniform_pool','matching_pool'):
        scores=d[name+'_score'].to_numpy(dtype=float)
        golds=d['gold_score'].to_numpy(dtype=float)
        valid=np.isfinite(scores)&np.isfinite(golds)
        qwk=float(cohen_kappa_score(golds[valid],scores[valid],weights='quadratic')) if valid.sum()>=2 and len(set(golds[valid]))>1 else float('nan')
        intervention.append({**meta,'method':name,'qwk':qwk,'rmse':float(np.sqrt(np.mean((scores[valid]-golds[valid])**2))) if valid.any() else float('nan'),
             'mae':float(np.mean(np.abs(scores[valid]-golds[valid]))) if valid.any() else float('nan'),
             'within_one':float(np.mean(abs(scores[valid]-golds[valid])<=args.round_step+1e-6)) if valid.any() else float('nan'),
             'n':int(valid.sum())})
    pd.DataFrame(intervention).to_csv(os.path.join(outdir,'pooling_intervention_metrics.csv'),index=False)
    summary={**meta,'reference_kind':'source_training' if source_transfer else 'target_fewshot_training',
             'n_essays':len(essays),'n_reference':len(bank.records),
             'prototype_top1_covered':avg(d['prototype_top1_correct_on_covered']) if len(d) else float('nan'),
             'prototype_top1_all':avg(d['prototype_top1_correct_on_covered'].fillna(0)) if len(d) else float('nan'),
             'prototype_gold_coverage':avg(d['gold_prototype_covered']) if len(d) else float('nan'),
             'prototype_available_levels_mean':avg(d['prototype_available_count']) if len(d) else float('nan'),
             'prototype_gold_vs_wrong_margin':avg(d['prototype_gold_vs_wrong_margin']) if len(d) else float('nan'),
             'prototype_positive_margin_fraction':avg(d['prototype_gold_vs_wrong_margin'].dropna()>0) if len(d) else float('nan'),
             'prototype_pairwise_ordinal_accuracy':avg(d['prototype_pairwise_ordinal_accuracy']) if len(d) else float('nan'),
             'prototype_gold_target_prob_mass':avg(d['prototype_gold_target_prob_mass']) if len(d) else float('nan'),
             'matching_gold_target_prob_mass':avg(d['matching_gold_target_prob_mass']) if len(d) else float('nan')}
    dump(summary,os.path.join(outdir,'diagnostic_summary.json'))
    return summary

def dump(o,p):
    with open(p,'w') as f:json.dump(o,f,indent=2,default=lambda x:float(x) if isinstance(x,np.generic) else str(x),allow_nan=True)

def aggregate_diagnostics(root):
    directory=os.path.join(root,'diagnostics_aggregate');os.makedirs(directory,exist_ok=True)
    for name in ('per_essay_diagnostics','per_candidate_diagnostics','cross_condition_similarity',
                 'within_essay_level_pairs','gold_centroid_pairs','calibration_by_gold','pooling_intervention_metrics'):
        paths=sorted(set(glob.glob(os.path.join(root,'heldout_*','**','diagnostics',name+'.csv'),recursive=True)
                        +glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*',name+'.csv'))))
        frames=[]
        for path in paths:
            try:
                f=pd.read_csv(path)
                if not f.empty:frames.append(f)
            except (OSError,pd.errors.EmptyDataError):continue
        if frames:
            d=pd.concat(frames,ignore_index=True)
            d.to_csv(os.path.join(directory,'all_'+name+'.csv'),index=False)
            group=[x for x in ('heldout_prompt','fewshot_k','feature','method','gold_score','ordinal_gap',
                              'candidate_index','conditioned_level','prototype_level','gold_distance') if x in d]
            vals=[x for x in d.select_dtypes(include='number').columns if x not in group and x not in
                  ('run_id','base_seed','split_seed','adaptation_seed','essay_row','level_a','level_b')]
            if group and vals:
                g=d.groupby(group,dropna=False)[vals].agg(['mean','std','count']).reset_index()
                g.columns=['_'.join(str(q) for q in col if q) for col in g.columns]
                g.to_csv(os.path.join(directory,'aggregate_'+name+'.csv'),index=False)
    paths=sorted(set(glob.glob(os.path.join(root,'heldout_*','**','diagnostics','diagnostic_summary.json'),recursive=True)
                     +glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*','diagnostic_summary.json'))))
    rows=[]
    for p in paths:
        try:
            with open(p) as f:rows.append(json.load(f))
        except (OSError,ValueError):continue
    if rows:
        d=pd.DataFrame(rows)
        d=d.drop_duplicates(subset=[x for x in ('heldout_prompt','fewshot_k','base_seed',
                                               'split_seed','adaptation_seed') if x in d],keep='last')
        d.to_csv(os.path.join(directory,'diagnostic_run_summary_all.csv'),index=False)
        keys=['heldout_prompt','fewshot_k'];metrics=[x for x in d if x.startswith(('prototype_','matching_'))]
        summary=d.groupby(keys)[metrics].agg(['mean','std','count']).reset_index()
        summary.columns=['_'.join(str(q) for q in col if q) for col in summary.columns]
        summary.to_csv(os.path.join(directory,'diagnostic_run_summary_aggregate.csv'),index=False)
