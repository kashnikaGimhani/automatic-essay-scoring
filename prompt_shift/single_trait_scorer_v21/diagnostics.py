#!/usr/bin/env python3
"""V21 test-only representation diagnostics, compatible with V21 raw evidence model.

Records evidence same-essay level geometry, gold-conditioned evidence centroids,
and (most importantly) gold-score centroids of FINAL pooled regression vectors.
All centroid grouping uses test gold ONLY after inference, never inside the model.
"""
import json, os
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from base_aes import forward_batch


def cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    denom=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/denom) if denom>1e-12 else float('nan')


def centroid_tables(rows, features, prefix, directory, run, k, level=None):
    groups=defaultdict(list)
    for x in rows:
        if level is not None and level not in x['by_level']:continue
        gold=x['gold_norm']
        v=x['by_level'][level] if level is not None else x[features]
        groups[round(float(gold),6)].append(v)
    cent={g:np.mean(v,axis=0) for g,v in groups.items()}
    meta=dict(run);meta['fewshot_k']=k
    feature=(f'fixed_rubric_level_{level}' if level is not None else features)
    group_rows=[];pairs=[]
    for g,vecs in sorted(groups.items()):
        group_rows.append({**meta,'feature':feature,'gold_norm':g,'n':len(vecs),
          'within_group_cosine':float(np.mean([cosine(x,cent[g]) for x in vecs]))})
    for a,b in combinations(sorted(cent),2):
        pairs.append({**meta,'feature':feature,'gold_norm_a':a,'gold_norm_b':b,
          'gold_distance':abs(a-b),'centroid_cosine':cosine(cent[a],cent[b]),
          'centroid_euclidean':float(np.linalg.norm(cent[a]-cent[b])),
          'n_a':len(groups[a]),'n_b':len(groups[b])})
    return group_rows,pairs


def run_diagnostics(model, loader, ds, args, device, directory, shot, run, score_ranges=None, global_trait_fallback=None):
    os.makedirs(directory,exist_ok=True)
    model.eval()
    meta={**run,'fewshot_k':shot,'heldout_prompt':str(ds.prompt_ids[0])}
    rows=[];within=[];pre_cross_pairs=[];candidates=[];all_essays=[]
    limit=int(getattr(args,'diagnostic_max_essays',0))
    with torch.no_grad():
        for raw in loader:
            if limit and len(all_essays)>=limit:break
            batch={name:(val.to(device) if torch.is_tensor(val) else val) for name,val in raw.items()}
            # V21 returns raw evidence, independently learned matching/pooling
            # distributions, and the SAME pooled tensor used by regression.
            out=model(batch['input_ids'],batch['attention_mask'],
                      candidate_mask=batch['candidate_mask'],
                      candidate_values_norm=batch['candidate_values_norm'],
                      essay_segment_mask=batch['essay_segment_mask'],
                      rubric_segment_mask=batch['rubric_segment_mask'],
                      return_alignment=True)
            evidence=out['evidence_level_representations'].detach().float().cpu().numpy()
            pooled=out['regression_representation'].detach().float().cpu().numpy()
            essay_pre=out['pre_cross_essay_representations'].detach().float().cpu().numpy()
            rubric_pre=out['pre_cross_rubric_representations'].detach().float().cpu().numpy()
            probs=out['matching_probs'][:,0,:].detach().float().cpu().numpy()
            weights=out['level_weights'][:,0,:].detach().float().cpu().numpy()
            logits=out['level_logits'][:,0,:].detach().float().cpu().numpy()
            gold=batch['labels'][:,0].detach().cpu().numpy()
            target=batch['soft_targets'][:,0,:].detach().cpu().numpy()
            mask=batch['candidate_mask'][:,0,:].detach().cpu().numpy().astype(bool)
            pred=out['preds'][:,0].detach().float().cpu().numpy()
            for i in range(len(gold)):
                if limit and len(all_essays)>=limit:break
                idx=int(raw['idx'][i].item());pid=ds.prompt_ids[idx]
                if not bool(raw['label_mask'][i,0].item()):continue
                levels=np.array([float(s) for s,_ in ds.rubric_items[pid][ds.trait]],float)
                n=int(mask[i].sum());vec=evidence[i,:n];pr=probs[i,:n];pw=weights[i,:n]
                tg=target[i,:n];mm=logits[i,:n]
                # Compare level-conditioned mean-pooled DeBERTa token states.
                # These are NOT the downstream cross-attention evidence vectors.
                pre_vectors={'essay_pre_cross':essay_pre[i,:n],
                             'rubric_pre_cross':rubric_pre[i,:n]}
                pre_stats={}
                for kind,vectors in pre_vectors.items():
                    for a,b in combinations(range(n),2):
                        similarity=cosine(vectors[a],vectors[b])
                        pre_cross_pairs.append({**meta,'essay_idx':idx,'gold_norm':float(gold[i]),
                            'feature':kind,'candidate_a':a,'candidate_b':b,
                            'score_a':float(levels[a]),'score_b':float(levels[b]),
                            'ordinal_distance':abs(a-b),'score_distance':abs(float(levels[a]-levels[b])),
                            'adjacent':int(abs(a-b)==1),'cosine':similarity})
                    sims=[q for q in pre_cross_pairs if q['essay_idx']==idx and q['feature']==kind
                          and q['run_name']==meta['run_name']]
                    for label,condition in [('all',lambda r:True),
                                             ('adjacent',lambda r:r['adjacent']==1),
                                             ('nonadjacent',lambda r:r['adjacent']==0)]:
                        values=[r['cosine'] for r in sims if condition(r)]
                        pre_stats[f'{kind}_{label}_cosine']=float(np.nanmean(values)) if values else float('nan')
                pair=[];adj=[];nonadj=[]
                for a,b in combinations(range(n),2):
                    sim=cosine(vec[a],vec[b]);distance=abs(a-b)
                    within.append({**meta,'essay_idx':idx,'candidate_a':a,'candidate_b':b,
                                   'ordinal_distance':distance,'cosine':sim})
                    pair.append(sim)
                    (adj if distance==1 else nonadj).append(sim)
                supported=int(np.argmax(tg)) if tg.sum()>0 else -1
                if tg.sum()>0:
                    correct=np.flatnonzero(tg>1e-8)
                    wrong=np.flatnonzero(tg<=1e-8)
                    correct_margin=float(np.max(mm[correct])-np.max(mm[wrong])) if len(wrong)>0 else float('nan')
                    gold_ok=int(np.argmax(mm) in correct)
                else:correct_margin=float('nan');gold_ok=0
                r={**meta,'essay_idx':idx,'gold_norm':float(gold[i]),'pred_norm':float(pred[i]),
                   'gold_supported_top1':gold_ok,'matching_target_mass':float(np.dot(pr,tg)),
                   'matching_gold_vs_wrong_margin':correct_margin,
                   'evidence_within_essay_cosine':float(np.mean(pair)) if pair else float('nan'),
                   'evidence_adjacent_cosine':float(np.mean(adj)) if adj else float('nan'),
                   'evidence_nonadjacent_cosine':float(np.mean(nonadj)) if nonadj else float('nan'),
                   'pooling_entropy':float(-np.sum(pw*np.log(np.maximum(pw,1e-9)))/np.log(n)) if n>1 else 0.,
                   'matching_pooling_cosine':cosine(pr,pw),**pre_stats}
                rows.append(r)
                for j in range(n):
                    candidates.append({**meta,'essay_idx':idx,'candidate_index':j,
                        'candidate_score':levels[j],'vector_norm':float(np.linalg.norm(vec[j])),
                        'matching_logit':float(mm[j]),'matching_probability':float(pr[j]),
                        'pooling_weight':float(pw[j]),'target_weight':float(tg[j])})
                # The gold-conditioned feature is diagnostic-only, NEVER fed into regressor.
                gold_evidence=np.sum(tg[:,None]*vec,axis=0)
                all_essays.append({'gold_norm':float(gold[i]),'evidence_gold_conditioned':gold_evidence,
                    'regression_pooled':pooled[i],
                    'by_level':{int(j):vec[j] for j in range(n)}})
    pd.DataFrame(rows).to_csv(os.path.join(directory,'per_essay_diagnostics.csv'),index=False)
    pd.DataFrame(within).to_csv(os.path.join(directory,'within_essay_level_pairs.csv'),index=False)
    pd.DataFrame(pre_cross_pairs).to_csv(os.path.join(directory,'pre_cross_level_pairs.csv'),index=False)
    pd.DataFrame(candidates).to_csv(os.path.join(directory,'candidate_level_features.csv'),index=False)
    gc=[];gp=[]
    # Include heldout_prompt in every centroid CSV, not only essay-level CSVs.
    centroid_run={**run,'heldout_prompt':meta['heldout_prompt']}
    c,p=centroid_tables(all_essays,'evidence_gold_conditioned',None,directory,centroid_run,shot)
    gc.extend(c);gp.extend(p)
    # For V21 final regression has ONE representation per essay, so it has
    # centroid geometry but no same-essay cross-level comparison.
    rc,rp=centroid_tables(all_essays,'regression_pooled',None,directory,centroid_run,shot)
    fixedc=[];fixedp=[]
    max_levels=max((len(a['by_level']) for a in all_essays),default=0)
    for level in range(max_levels):
        a,b=centroid_tables(all_essays,'',None,directory,centroid_run,shot,level=level)
        fixedc.extend(a);fixedp.extend(b)
    pd.DataFrame(gc).rename(columns={'within_group_cosine':'mean_within_group_cosine'}).to_csv(os.path.join(directory,'gold_score_centroids.csv'),index=False)
    pd.DataFrame(gp).to_csv(os.path.join(directory,'gold_centroid_pairs.csv'),index=False)
    pd.DataFrame(rc).to_csv(os.path.join(directory,'regression_gold_centroids.csv'),index=False)
    pd.DataFrame(rp).to_csv(os.path.join(directory,'regression_centroid_pairs.csv'),index=False)
    pd.DataFrame(fixedc).to_csv(os.path.join(directory,'fixed_rubric_gold_centroids.csv'),index=False)
    pd.DataFrame(fixedp).to_csv(os.path.join(directory,'fixed_rubric_centroid_pairs.csv'),index=False)
    summary={**meta,'n_essays':len(rows)}
    for key in ('gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin',
                'evidence_within_essay_cosine','evidence_adjacent_cosine','evidence_nonadjacent_cosine',
                'pooling_entropy','matching_pooling_cosine',
                'essay_pre_cross_all_cosine','essay_pre_cross_adjacent_cosine',
                'essay_pre_cross_nonadjacent_cosine',
                'rubric_pre_cross_all_cosine','rubric_pre_cross_adjacent_cosine',
                'rubric_pre_cross_nonadjacent_cosine'):
        summary[key+'_mean']=float(np.nanmean([r[key] for r in rows])) if rows else float('nan')
    for key,pr in [('evidence',gp),('regression_pooled',rp)]:
        summary[key+'_gold_centroid_cosine_mean']=float(np.nanmean([x['centroid_cosine'] for x in pr])) if pr else float('nan')
    with open(os.path.join(directory,'diagnostic_summary.json'),'w') as f:
        json.dump(summary,f,indent=2,allow_nan=True)
    return summary
