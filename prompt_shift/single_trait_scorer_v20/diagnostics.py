#!/usr/bin/env python3
"""V20 sequential attention diagnostics. Test-set evaluation ONLY; no training/gold input to model.

Diagnostics are observational or counterfactual test-time ablations. The gold score is
used only AFTER prediction for evaluation and geometry grouping. Aggregation is done
in lora_adaptor.py across all base/split/adaptation runs.
"""
import json, math, os
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from utils import get_range_for_trait, denormalize_score, round_to_step


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a,b)/(max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)))


def pack_evidence(output, candidate_mask):
    # Base model stores evidence only for valid flattened candidate pairs.
    b, c = candidate_mask.shape
    vals = output['cross_evidence_representations']
    packed = vals.new_zeros((b*c,vals.shape[-1]))
    packed[candidate_mask.reshape(-1)] = vals
    return packed.reshape(b,c,-1)


def pred_from_repr(model, z, cls, valid, variant):
    """Recompute only prediction head; no extra encoder pass. All variants are test-time interventions."""
    v = valid.float(); n = v.sum(-1,keepdim=True).clamp_min(1)
    global_mean=(cls.float()*v.unsqueeze(-1)).sum(1)/n
    if variant in ('no_evidence','no_evidence_pool'):
        # Exactly remove cross-attention contribution inside fusion.
        z = model.fusion_norm(cls.float())
    logits = model.pooling_head(z).squeeze(-1).float().masked_fill(~valid,-1e9)
    if variant in ('uniform_pool','no_evidence_pool'):
        weights=v/n
    else:
        weights=F.softmax(logits,dim=-1)
    pooled=(weights.unsqueeze(-1)*z.float()).sum(1)
    beta = model.pooling_residual_scale.float()
    if variant=='no_pool': beta=beta*0
    if variant=='pool_only': global_mean=global_mean*0
    fused=model.regression_norm(global_mean+beta*pooled)
    return torch.sigmoid(model.regression_head(fused).float()).squeeze(-1)


def metrics(gold, pred):
    if not gold:
        return {'n':0,'qwk':np.nan,'rmse':np.nan,'mae':np.nan,'within_1':np.nan}
    a=np.array(gold,dtype=float); b=np.array(pred,dtype=float)
    try:qwk=float(cohen_kappa_score(a,b,weights='quadratic')) if len(np.unique(a))>1 else np.nan
    except ValueError:qwk=np.nan
    return {'n':len(a),'qwk':qwk,'rmse':float(np.sqrt(np.mean((a-b)**2))),
            'mae':float(np.mean(np.abs(a-b))),'within_1':float(np.mean(np.abs(a-b)<=1))}


def scalar_summary(rows, keys, run, shot):
    out={**run,'fewshot_k':shot,'n_essays':len(rows)}
    for key in keys:
        vals=np.asarray([r.get(key,np.nan) for r in rows],dtype=float)
        out[key+'_mean']=float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        out[key+'_std']=float(np.nanstd(vals)) if np.isfinite(vals).any() else np.nan
    return out


@torch.no_grad()
def run_diagnostics(model, loader, ds, args, device, directory, shot, run, score_ranges, global_trait_fallback):
    os.makedirs(directory,exist_ok=True)
    model.eval()
    trait=args.trait
    per=[]; pairrows=[]; candrows=[]; geomrows=[]; components=defaultdict(lambda: {'gold':[],'pred':[],'raw':[]})
    level_vectors=[]; gold_group=[]; supported_vectors=defaultdict(list)
    count=0
    for raw in loader:
        batch={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in raw.items()}
        out=model(batch['input_ids'],batch['attention_mask'],candidate_mask=batch['candidate_mask'],
                  candidate_values_norm=batch['candidate_values_norm'],
                  essay_segment_mask=batch['essay_segment_mask'],rubric_segment_mask=batch['rubric_segment_mask'],
                  return_alignment=True)
        valid=batch['candidate_mask'][:,0].bool(); cls=out['joint_representations']; z=out['fused_representations']
        evidence=pack_evidence(out,valid)
        prob=out['matching_probs'][:,0].float(); weights=out['level_weights'][:,0].float()
        logits=out['level_logits'][:,0].float()
        preds={condition:pred_from_repr(model,z,cls,valid,condition) for condition in
               ('original','no_evidence','uniform_pool','no_pool','pool_only','no_evidence_pool')}
        # Diagnostic matching-as-score is NOT final output of this architecture.
        preds['matching_expectation']=(prob*batch['candidate_values_norm'][:,0]).sum(-1)
        # Raw cross-attention weights: [number_of_valid_pairs, heads, rubric_tokens, essay_tokens].
        all_att=out.get('cross_token_attention')
        flat_valid=valid.reshape(-1); att_cursor=0
        for j,idx in enumerate(raw['idx'].tolist()):
            if args.diagnostic_max_essays and count>=args.diagnostic_max_essays:break
            if raw['label_mask'][j,0].item()<.5:
                att_cursor+=int(valid[j].sum().item());continue
            pid=ds.prompt_ids[idx]
            vals=ds.rubric_items[pid][trait]; n=len(vals)
            score=np.asarray([v for v,_ in vals],float)
            tgt=raw['soft_targets'][j,0,:n].numpy().astype(float)
            positive=np.where(tgt>1e-8)[0]; negative=np.where(tgt<=1e-8)[0]
            gold_norm=float(raw['labels'][j,0]);
            rng=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
            lo,hi=float(rng['min']),float(rng['max']); gold=float(denormalize_score(gold_norm,lo,hi))
            gold_round=float(np.clip(round_to_step(gold,args.round_step),lo,hi))
            p=prob[j,:n].cpu().numpy(); w=weights[j,:n].cpu().numpy(); m=logits[j,:n].cpu().numpy()
            cls_np=cls[j,:n].float().cpu().numpy(); ev_np=evidence[j,:n].float().cpu().numpy()
            z_np=z[j,:n].float().cpu().numpy()
            title={'heldout_prompt':pid,**run,'fewshot_k':shot,'row_idx':int(idx),
                   'essay_id':str(ds.df.iloc[idx].get(args.id_col,idx)),
                   'gold_score':gold,'gold_score_norm':gold_norm,'gold_round':gold_round,'n_levels':n}
            rec=dict(title)
            rec.update({'matching_top_level':int(np.argmax(p)),
                        'matching_top_score':float(score[np.argmax(p)]),
                        'gold_supported_top1':float(np.argmax(p) in positive),
                        'matching_target_mass':float(np.dot(p,tgt)),
                        'matching_gold_vs_wrong_margin':float(np.max(m[positive])-np.max(m[negative])) if len(negative) else np.nan,
                        'matching_soft_ce':float(-np.sum(tgt*np.log(np.maximum(p,1e-12)))),
                        'matching_entropy':float(-np.sum(p*np.log(np.maximum(p,1e-12)))),
                        'pooling_entropy':float(-np.sum(w*np.log(np.maximum(w,1e-12)))),
                        'matching_pooling_l1':float(np.sum(np.abs(p-w))),
                        'matching_pooling_cosine':cosine(p,w),
                        'matching_weight_on_gold':float(np.sum(w[positive])),
                        'matching_expected_norm':float(preds['matching_expectation'][j]),
                        'evidence_scale':float(model.evidence_scale),
                        'pooling_residual_scale':float(model.pooling_residual_scale)})
            for feature, vec in [('joint',cls_np),('evidence',ev_np),('fused',z_np)]:
                if n>1:
                    cs=[cosine(vec[a],vec[b]) for a in range(n) for b in range(a+1,n)]
                    rec[feature+'_within_essay_cosine']=float(np.mean(cs))
                    rec[feature+'_adjacent_cosine']=float(np.mean([cosine(vec[a],vec[a+1]) for a in range(n-1)]))
                    rec[feature+'_nonadjacent_cosine']=float(np.mean([cosine(vec[a],vec[b]) for a in range(n) for b in range(a+2,n)])) if n>2 else np.nan
                    rec[feature+'_level_distance_vs_cosine_corr']=float(np.corrcoef([abs(a-b) for a in range(n) for b in range(a+1,n)],cs)[0,1]) if n>2 and np.std(cs)>1e-10 else np.nan
                for a in range(n):
                    for b in range(a+1,n):
                        pairrows.append({**title,'feature':feature,'level_a':a,'level_b':b,
                                         'score_a':float(score[a]),'score_b':float(score[b]),
                                         'ordinal_distance':b-a,'cosine':cosine(vec[a],vec[b]),
                                         'gold_supported_a':int(a in positive),'gold_supported_b':int(b in positive)})
                for k in range(n):
                    candrows.append({**title,'feature':feature,'candidate_index':k,'candidate_score':float(score[k]),
                                     'target_weight':float(tgt[k]),'matching_logit':float(m[k]),
                                     'matching_probability':float(p[k]),'pooling_weight':float(w[k]),
                                     'vector_norm':float(np.linalg.norm(vec[k]))})
                supported_vectors[feature].append((gold_norm,np.sum(tgt[:,None]*vec,axis=0)))
            attention_entropies=[]; top_attention=[]
            for k in range(n):
                if all_att is not None:
                    a=all_att[att_cursor+k].float().cpu().numpy() # [heads, R, E]
                    emask=raw['essay_segment_mask'][j,k].numpy(); rmask=raw['rubric_segment_mask'][j,k].numpy()
                    valid_essay=int(emask.sum()); valid_rubric=int(rmask.sum())
                    if valid_essay and valid_rubric:
                        aa=a[:,:valid_rubric,:valid_essay].mean(axis=(0,1))
                        aa=aa/np.maximum(aa.sum(),1e-12)
                        ent=float(-np.sum(aa*np.log(np.maximum(aa,1e-12))))
                        attention_entropies.append(ent/max(math.log(valid_essay),1e-12))
                        top_attention.append(float(np.max(aa)))
            att_cursor+=int(valid[j].sum().item())
            rec['cross_attention_normalized_entropy']=float(np.mean(attention_entropies)) if attention_entropies else np.nan
            rec['cross_attention_mean_top_token_weight']=float(np.mean(top_attention)) if top_attention else np.nan
            for condition, tensor in preds.items():
                normalized=float(tensor[j]); raw_pred=float(lo+normalized*(hi-lo)); rounded=float(np.clip(round_to_step(raw_pred,args.round_step),lo,hi))
                rec['pred_'+condition]=rounded; rec['raw_pred_'+condition]=raw_pred
                components[condition]['gold'].append(gold_round)
                components[condition]['pred'].append(rounded)
                components[condition]['raw'].append(raw_pred)
            per.append(rec)
            count+=1
        if args.diagnostic_max_essays and count>=args.diagnostic_max_essays:break
    if not per:
        raise ValueError('Diagnostics found no labelled test essays')
    pd.DataFrame(per).to_csv(os.path.join(directory,'per_essay_diagnostics.csv'),index=False)
    pd.DataFrame(pairrows).to_csv(os.path.join(directory,'within_essay_level_pairs.csv'),index=False)
    pd.DataFrame(candrows).to_csv(os.path.join(directory,'candidate_level_features.csv'),index=False)
    comp=[]
    baseline=metrics(components['original']['gold'],components['original']['pred'])
    for key, data in components.items():
        val=metrics(data['gold'],data['pred'])
        raw=np.array(data['raw'],float); gold=np.array(data['gold'],float)
        comp.append({**run,'fewshot_k':shot,'condition':key,**val,
                     'delta_qwk_vs_original':val['qwk']-baseline['qwk'],
                     'delta_rmse_vs_original':val['rmse']-baseline['rmse'],
                     'continuous_rmse':float(np.sqrt(np.mean((raw-gold)**2)))})
    pd.DataFrame(comp).to_csv(os.path.join(directory,'component_interventions.csv'),index=False)
    # Gold-score centroid differentiation: gold-conditioned weighted candidate feature
    # compared across DIFFERENT essays, grouped by continuous normalized target score.
    centroids=[]; centroid_pairs=[]
    for feature, rows in supported_vectors.items():
        groups=defaultdict(list)
        for goldnorm,vec in rows: groups[round(goldnorm,6)].append(vec)
        means={key:np.mean(vecs,axis=0) for key,vecs in groups.items()}
        for key,vecs in groups.items():
            centroids.append({**run,'fewshot_k':shot,'feature':feature,'gold_norm':key,
                              'n':len(vecs),'mean_within_group_cosine':float(np.mean([cosine(x,means[key]) for x in vecs]))})
        keys=sorted(groups)
        for a in keys:
            for b in keys:
                if a>=b:continue
                centroid_pairs.append({**run,'fewshot_k':shot,'feature':feature,
                                       'gold_norm_a':a,'gold_norm_b':b,'gold_distance':abs(a-b),
                                       'centroid_cosine':cosine(means[a],means[b]),
                                       'centroid_euclidean':float(np.linalg.norm(means[a]-means[b])),
                                       'n_a':len(groups[a]),'n_b':len(groups[b])})
    pd.DataFrame(centroids).to_csv(os.path.join(directory,'gold_score_centroids.csv'),index=False)
    pd.DataFrame(centroid_pairs).to_csv(os.path.join(directory,'gold_centroid_pairs.csv'),index=False)
    keys=['gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin','matching_soft_ce',
          'matching_entropy','pooling_entropy','matching_pooling_l1','matching_pooling_cosine',
          'matching_weight_on_gold','joint_within_essay_cosine','evidence_within_essay_cosine',
          'fused_within_essay_cosine','joint_adjacent_cosine','evidence_adjacent_cosine',
          'fused_adjacent_cosine','joint_nonadjacent_cosine','evidence_nonadjacent_cosine',
          'fused_nonadjacent_cosine','joint_level_distance_vs_cosine_corr',
          'evidence_level_distance_vs_cosine_corr','fused_level_distance_vs_cosine_corr',
          'cross_attention_normalized_entropy','cross_attention_mean_top_token_weight']
    summary=scalar_summary(per,keys,run,shot)
    summary['baseline_qwk']=baseline['qwk'];summary['baseline_rmse']=baseline['rmse']
    with open(os.path.join(directory,'diagnostic_summary.json'),'w') as f:json.dump(summary,f,indent=2,allow_nan=True)
    return summary
