#!/usr/bin/env python3
"""V22 TEST-only diagnostics: evidence geometry, relative matching, ordinal ranking,
regression calibration, frozen-head pooling ablations, D1/D2 train-to-test prototypes.
Gold test labels are used ONLY to evaluate diagnostics, NEVER to form predictions.
D1 is oracle gold-conditioned, NOT a deployable classifier.
"""
import json, math, os
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from utils import get_range_for_trait, denormalize_score, round_to_step


def cos(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/den) if den>1e-12 else float('nan')


def save(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False)


def mean(values):
    v=np.asarray(list(values),dtype=float)
    return float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else float('nan')


def extract(model,loader,ds,device,limit=0,with_attention=False):
    """One inference per dataset, collecting ONLY detached CPU vectors."""
    model.eval();records=[]
    with torch.no_grad():
        for raw in loader:
            if limit and len(records)>=limit:break
            b={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in raw.items()}
            o=model(b['input_ids'],b['attention_mask'],candidate_mask=b['candidate_mask'],
                candidate_values_norm=b['candidate_values_norm'],
                essay_segment_mask=b['essay_segment_mask'],rubric_segment_mask=b['rubric_segment_mask'],
                return_alignment=True)
            keys=['evidence_level_representations','level_relative_evidence_representations',
                  'regression_representation','pre_cross_essay_representations',
                  'pre_cross_rubric_representations','level_logits','matching_probs','level_weights','preds']
            q={k:o[k].detach().float().cpu().numpy() for k in keys}
            cm=b['candidate_mask'][:,0,:].detach().cpu().numpy()
            cv=b['candidate_values_norm'][:,0,:].detach().cpu().numpy()
            gold=b['labels'][:,0].detach().cpu().numpy()
            tgt=b['soft_targets'][:,0,:].detach().cpu().numpy()
            lm=b['label_mask'][:,0].detach().cpu().numpy()
            # Frozen regression head interventions (same head, no adaptation/retraining).
            evidence=o['evidence_level_representations'].float()
            mask=b['candidate_mask'][:,0,:].bool()
            uniform=mask.float()/mask.float().sum(dim=1,keepdim=True).clamp_min(1.)
            pw=o['matching_probs'][:,0,:].float()
            intervention={
                'learned':o['preds'][:,0].float(),
                'uniform':torch.sigmoid(model.regression_head((uniform.unsqueeze(-1)*evidence).sum(1)).float())[:,0],
                'matching_pool':torch.sigmoid(model.regression_head((pw.unsqueeze(-1)*evidence).sum(1)).float())[:,0],
                'matching_expected':(pw*b['candidate_values_norm'][:,0,:].float()).sum(1),
            }
            inter={k:v.detach().cpu().numpy() for k,v in intervention.items()}
            # Explicit cross-attention concentration. Only valid query/key tokens;
            # does NOT imply faithful causal evidence attribution.
            attention=o.get('cross_token_attention')
            attention_stats={}
            if attention is not None:
                valid_pairs=torch.nonzero(mask.reshape(-1),as_tuple=True)[0].detach().cpu().tolist()
                pair_attention=attention.detach().float().cpu()
                essay_lengths=b['essay_segment_mask'].sum(-1).reshape(-1).detach().cpu().tolist()
                rubric_lengths=b['rubric_segment_mask'].sum(-1).reshape(-1).detach().cpu().tolist()
                for slot,flat_idx in enumerate(valid_pairs):
                    qcount=int(rubric_lengths[flat_idx]);kcount=int(essay_lengths[flat_idx])
                    if qcount<1 or kcount<1:continue
                    p=pair_attention[slot,:,:qcount,:kcount].clamp_min(1e-12)
                    ent=float((-(p*p.log()).sum(-1)/math.log(kcount)).mean()) if kcount>1 else 0.
                    top=float(p.max(-1).values.mean())
                    bi=int(flat_idx//b['input_ids'].shape[1])
                    attention_stats.setdefault(bi,[]).append((ent,top))
            for i in range(len(lm)):
                if limit and len(records)>=limit:break
                if lm[i]<.5:continue
                idx=int(raw['idx'][i]);pid=ds.prompt_ids[idx]
                n=int(cm[i].sum());tgt_i=tgt[i,:n].copy()
                vectors=q['evidence_level_representations'][i,:n]
                rec={
                    'essay_idx':idx,'pid':pid,'gold_norm':float(gold[i]),
                    'candidate_norm':cv[i,:n].copy(),
                    'candidate_rubric_scores':np.array([v for v,_ in ds.rubric_items[pid][ds.trait]],float),
                    'target':tgt_i,'raw_evidence':vectors.copy(),
                    'relative_evidence':q['level_relative_evidence_representations'][i,:n].copy(),
                    'essay_pre':q['pre_cross_essay_representations'][i,:n].copy(),
                    'rubric_pre':q['pre_cross_rubric_representations'][i,:n].copy(),
                    'pooled':q['regression_representation'][i].copy(),
                    'logits':q['level_logits'][i,0,:n].copy(),
                    'match_probs':q['matching_probs'][i,0,:n].copy(),
                    'pool_weights':q['level_weights'][i,0,:n].copy(),
                    'preds':{k:float(v[i]) for k,v in inter.items()},
                    'gold_evidence':(tgt_i[:,None]*vectors).sum(0),
                    'cross_attention_entropy':mean(x[0] for x in attention_stats.get(i,[])),
                    'cross_attention_top_token':mean(x[1] for x in attention_stats.get(i,[])),
                }
                records.append(rec)
    return records


def score_metrics(rows,mode,score_ranges,global_fallback,trait,round_step):
    gold=[];rounded=[];raw=[];bias=[];within=[];score_rows=[]
    for r in rows:
        sr=get_range_for_trait(score_ranges,r['pid'],trait,global_fallback)
        lo,hi=float(sr['min']),float(sr['max'])
        g=float(denormalize_score(r['gold_norm'],lo,hi))
        p=float(np.clip(denormalize_score(r['preds'][mode],lo,hi),lo,hi))
        gr=float(np.clip(round_to_step(g,round_step),lo,hi))
        pr=float(np.clip(round_to_step(p,round_step),lo,hi))
        gold.append(gr);rounded.append(pr);raw.append(p);bias.append(pr-gr)
        within.append(float(abs(pr-gr)<=round_step+1e-5))
        score_rows.append({'essay_idx':r['essay_idx'],'gold_score':gr,'raw_prediction':p,
                           'rounded_prediction':pr,'error':pr-gr,'abs_error':abs(pr-gr),
                           'within_one':int(abs(pr-gr)<=round_step+1e-5)})
    result={'qwk':float(cohen_kappa_score(gold,rounded,weights='quadratic')) if len(set(gold))>1 else float('nan'),
            'rmse':float(np.sqrt(np.mean((np.array(rounded)-gold)**2))),
            'raw_rmse':float(np.sqrt(np.mean((np.array(raw)-gold)**2))),
            'mae':float(np.mean(np.abs(np.array(rounded)-gold))),
            'bias':mean(bias),'within_one':mean(within),'n':len(gold)}
    return result,score_rows


def make_centroids(records,feature,reference=None):
    # Gold is used strictly to GROUP examples AFTER inference.
    groups=defaultdict(list)
    for r in records:
        groups[round(r['gold_norm'],6)].append(r[feature])
    center={g:np.mean(v,axis=0) for g,v in groups.items()}
    rows=[];pairs=[]
    for g,v in sorted(groups.items()):
        rows.append({'feature':feature,'gold_norm':g,'n':len(v),
                     'within_centroid_cosine':mean(cos(a,center[g]) for a in v)})
    for ga,gb in combinations(sorted(center),2):
        pairs.append({'feature':feature,'gold_a':ga,'gold_b':gb,'gold_distance':abs(ga-gb),
                      'cosine':cos(center[ga],center[gb]),
                      'euclidean':float(np.linalg.norm(center[ga]-center[gb]))})
    return rows,pairs


def prototype_metrics(test,train,feature,candidates,meta):
    """D1 uses gold-weighted z, D2 uses score-independent pooled z.

    Reference groups: normalize gold to [0,1] and bin against TEST rubric's
    normalized candidate levels; this is an explicit approximate class mapping
    in cross-prompt zero-shot, not a direct source->target rubric mapping.
    """
    centers=defaultdict(list)
    for r in train:
        j=int(np.argmin(np.abs(candidates-r['gold_norm'])))
        centers[j].append(r[feature])
    ct={j:np.mean(v,axis=0) for j,v in centers.items()}
    rows=[]
    for r in test:
        gold_idx=int(np.argmin(np.abs(candidates-r['gold_norm'])))
        similarities={j:cos(r[feature],c) for j,c in ct.items()}
        if not similarities:continue
        nearest=max(similarities,key=similarities.get)
        coverage=int(gold_idx in ct)
        wrong=[v for j,v in similarities.items() if j!=gold_idx]
        right=similarities.get(gold_idx,float('nan'))
        rows.append({**meta,'essay_idx':r['essay_idx'],'gold_norm':r['gold_norm'],
           'gold_class':gold_idx,'nearest_class':nearest,'n_reference_classes':len(ct),
           'coverage':coverage,'nearest_accuracy_on_covered':int(gold_idx==nearest) if coverage else float('nan'),
           'nearest_accuracy_all_test':int(gold_idx==nearest) if coverage else 0,
           'within_one_class':int(abs(gold_idx-nearest)<=1),
           'same_gold_cosine':right,
           'gold_vs_wrong_margin':right-max(wrong) if coverage and wrong else float('nan'),
           'normalized_score_mae':abs(float(candidates[nearest])-r['gold_norm'])})
    summary={**meta,'feature':feature,'n_test':len(rows),'n_reference':len(train),
             'n_reference_classes':len(ct),'coverage':mean(r['coverage'] for r in rows)}
    for key in ('nearest_accuracy_on_covered','nearest_accuracy_all_test','within_one_class',
                'same_gold_cosine','gold_vs_wrong_margin','normalized_score_mae'):
        summary[key]=mean(r[key] for r in rows)
    return rows,summary


def run_diagnostics(model,loader,ds,args,device,directory,shot,run,
                    score_ranges=None,global_trait_fallback=None,
                    reference_loader=None,reference_ds=None,reference_kind='none'):
    os.makedirs(directory,exist_ok=True)
    meta={**run,'heldout_prompt':str(ds.prompt_ids[0]),'fewshot_k':int(shot)}
    test=extract(model,loader,ds,device,limit=int(getattr(args,'diagnostic_max_essays',0)))
    if not test:raise ValueError('No labelled test essays found for V22 diagnostics')
    candidate_norm=test[0]['candidate_norm']
    for r in test:
        if not np.allclose(r['candidate_norm'],candidate_norm,atol=1e-5):
            raise ValueError('Test essays have incompatible rubric candidate scales')
    ref=extract(model,reference_loader,reference_ds,device) if reference_loader is not None else []
    if not ref:raise ValueError('D1/D2 requested but reference dataset is missing or empty')
    per=[];pairs=[];features=[];calibration=[];pooling=[];centroids=[];centroid_pairs=[]
    # D1/D2 prototype alignment against SOURCE training at zero shot and TARGET support after adaptation.
    for name,feature in [('D1_gold_conditioned','gold_evidence'),('D2_regression_pooled','pooled')]:
        rr,ss=prototype_metrics(test,ref,feature,candidate_norm,{
             **meta,'reference_kind':reference_kind})
        save(rr,os.path.join(directory,name+'_per_essay.csv'))
        save([ss],os.path.join(directory,name+'_summary.csv'))
    for r in test:
        n=len(r['candidate_norm']);y=r['gold_norm'];pr=r['match_probs'];w=r['pool_weights']
        logits=r['logits'];dist=np.abs(r['candidate_norm']-y);target=r['target']
        selected=np.flatnonzero(target>1e-8);other=np.flatnonzero(target<=1e-8)
        ordered_pairs=[(i,j) for i,j in combinations(range(n),2) if abs(float(dist[i]-dist[j]))>1e-6]
        ranks=[int((logits[i]-logits[j])*(dist[j]-dist[i])>0) for i,j in ordered_pairs]
        margins=[]
        for i in selected:
            for j in range(n):
                if dist[j]>dist[i]+1e-6:
                    margins.append(float(logits[i]-logits[j]-.5*(dist[j]-dist[i])))
        info={**meta,'essay_idx':r['essay_idx'],'gold_norm':y,'pred_norm':r['preds']['learned'],
              'gold_supported_top1':int(np.argmax(logits) in selected),
              'matching_target_mass':float(target@pr),
              'matching_gold_vs_wrong_margin':float(max(logits[selected])-max(logits[other])) if len(other) else float('nan'),
              'ordinal_pair_accuracy':mean(ranks),'ordinal_margin_satisfaction':mean(x>=0 for x in margins),
              'ordinal_pair_count':len(ranks),'pooling_entropy':float(-sum(w*np.log(np.maximum(w,1e-12)))/np.log(n)) if n>1 else 0.,
              'matching_entropy':float(-sum(pr*np.log(np.maximum(pr,1e-12)))/np.log(n)) if n>1 else 0.,
              'matching_pooling_cosine':cos(w,pr),
              'cross_attention_entropy':r['cross_attention_entropy'],
              'cross_attention_top_token':r['cross_attention_top_token'],
              'relative_norm':float(np.mean(np.linalg.norm(r['relative_evidence'],axis=-1))),
              'raw_evidence_norm':float(np.mean(np.linalg.norm(r['raw_evidence'],axis=-1)))}
        for label,key in [('essay_pre','essay_pre'),('rubric_pre','rubric_pre'),
                          ('evidence','raw_evidence'),('relative_evidence','relative_evidence')]:
            cosines=[];adj=[];nonadj=[]
            for i,j in combinations(range(n),2):
                cs=cos(r[key][i],r[key][j]);gap=j-i
                pairs.append({**meta,'essay_idx':r['essay_idx'],'gold_norm':y,
                  'feature':label,'level_a':i,'level_b':j,'ordinal_gap':gap,
                  'score_gap':abs(float(r['candidate_norm'][j]-r['candidate_norm'][i])),
                  'cosine':cs,'adjacent':int(gap==1)})
                cosines.append(cs);(adj if gap==1 else nonadj).append(cs)
            info[label+'_cosine_mean']=mean(cosines)
            info[label+'_adjacent_cosine']=mean(adj)
            info[label+'_nonadjacent_cosine']=mean(nonadj)
        per.append(info)
        for j in range(n):
            features.append({**meta,'essay_idx':r['essay_idx'],'candidate_index':j,
                'candidate_score':r['candidate_rubric_scores'][j],
                'candidate_norm':r['candidate_norm'][j],
                'distance_to_gold':dist[j],
                'matching_logit':logits[j],'matching_probability':pr[j],
                'pooling_weight':w[j],'target_weight':target[j],
                'raw_evidence_norm':float(np.linalg.norm(r['raw_evidence'][j])),
                'relative_evidence_norm':float(np.linalg.norm(r['relative_evidence'][j]))})
    save(per,os.path.join(directory,'per_essay_diagnostics.csv'))
    save(pairs,os.path.join(directory,'within_essay_level_pairs.csv'))
    save(features,os.path.join(directory,'candidate_level_features.csv'))
    # Group gold-ordered centroid geometry: includes V22 relative evidence gold-conditioned oracle.
    for feature in ('gold_evidence','pooled'):
        c,cp=make_centroids(test,feature)
        centroids.extend([{**meta,**row} for row in c]);centroid_pairs.extend([{**meta,**row} for row in cp])
    # fixed rubric index vectors and relative evidence vectors grouped by gold.
    for feature in ('raw_evidence','relative_evidence'):
        for j in range(len(candidate_norm)):
            tmp=[{**r,'fixed_vec':r[feature][j]} for r in test]
            c,cp=make_centroids(tmp,'fixed_vec')
            centroids.extend([{**meta,**row,'feature':feature+'_level_'+str(j)} for row in c])
            centroid_pairs.extend([{**meta,**row,'feature':feature+'_level_'+str(j)} for row in cp])
    save(centroids,os.path.join(directory,'gold_score_centroids.csv'))
    save(centroid_pairs,os.path.join(directory,'gold_centroid_pairs.csv'))
    for mode in ('learned','uniform','matching_pool','matching_expected'):
        met,score_rows=score_metrics(test,mode,score_ranges,global_trait_fallback,
                                     args.trait,args.round_step)
        pooling.append({**meta,'mode':mode,**met})
        calibration.extend([{**meta,'mode':mode,**row} for row in score_rows])
    save(pooling,os.path.join(directory,'pooling_intervention_metrics.csv'))
    save(calibration,os.path.join(directory,'calibration_per_essay.csv'))
    gold_cal=[]
    if calibration:
        frame=pd.DataFrame(calibration)
        for (mode,gold),part in frame.groupby(['mode','gold_score']):
            gold_cal.append({**meta,'mode':mode,'gold_score':gold,'n':len(part),
                             'mean_pred':part['rounded_prediction'].mean(),
                             'mean_raw_pred':part['raw_prediction'].mean(),
                             'mean_error':part['error'].mean(),
                             'mae':part['abs_error'].mean(),
                             'within_one':part['within_one'].mean()})
    save(gold_cal,os.path.join(directory,'calibration_by_gold.csv'))
    # Correlation of prediction errors for testing expected-score complementarity.
    ca=pd.DataFrame(calibration)
    err=ca.pivot(index='essay_idx',columns='mode',values='error')
    errcorr=float(err['learned'].corr(err['matching_expected'])) if len(err)>2 else float('nan')
    summary={**meta,'n_essays':len(test),'reference_kind':reference_kind,'n_reference':len(ref),
             'regression_matching_error_correlation':errcorr}
    for key in ('gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin',
                'ordinal_pair_accuracy','ordinal_margin_satisfaction','pooling_entropy',
                'matching_entropy','matching_pooling_cosine','cross_attention_entropy',
                'cross_attention_top_token','raw_evidence_norm','relative_norm',
                'essay_pre_cosine_mean','rubric_pre_cosine_mean','evidence_cosine_mean',
                'relative_evidence_cosine_mean','evidence_adjacent_cosine','evidence_nonadjacent_cosine'):
        summary[key+'_mean']=mean(r.get(key,float('nan')) for r in per)
    summary['baseline_qwk']=float(next(row['qwk'] for row in pooling if row['mode']=='learned'))
    summary['baseline_rmse']=float(next(row['rmse'] for row in pooling if row['mode']=='learned'))
    with open(os.path.join(directory,'diagnostic_summary.json'),'w') as f:
        json.dump(summary,f,indent=2,allow_nan=True)
    return summary
