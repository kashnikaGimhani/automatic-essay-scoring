#!/usr/bin/env python3
"""TEST-ONLY R3 diagnostics. No optimizer, checkpoint edits or test-label model selection.

A single DeBERTa forward per batch yields CLS features; downstream interventions
recompute only cross-level refinement/pooling/fusion/regression from cached CLS.
All conditions share the same original essay and mask, and run in eval mode.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, mean_squared_error

CONDITIONS = ('normal','no_position','no_cross_attention','no_ffn',
              'uniform_pooling','argmax_pooling','reversed_pooling',
              'global_only','pooled_only','half_pool_strength','double_pool_strength')

def _cos(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    return float(a@b / max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))

def _avg_cos_within(x):
    if len(x)<2:return np.nan
    v=F.normalize(torch.as_tensor(x,dtype=torch.float32),dim=-1)
    m=v@v.T
    n=len(x)
    return float((m.sum()-n)/(n*(n-1)))

def _scoring_from_cached(model,h,positions,valid,condition='normal'):
    """Exact normal downstream math of R3; controlled alternatives require no retraining."""
    cl=model.cross_level
    # NOTE: no gold label is passed to the model or intervention.
    pos=cl.position_encoder(positions.unsqueeze(-1).to(h.dtype))
    conditioned=h + (0 if condition=='no_position' else cl.position_scale)*pos
    qkv=cl.input_norm(conditioned)
    if condition=='no_cross_attention':
        attn=torch.zeros_like(h)
    else:
        attn,_=cl.cross_attention(qkv,qkv,qkv,key_padding_mask=~valid,
                                  need_weights=False)
    z=h+cl.attention_scale*attn
    if condition!='no_ffn':z=z+cl.ffn_scale*cl.ffn(cl.ffn_norm(z))
    z=z.masked_fill(~valid.unsqueeze(-1),0.)
    logits=model.pooling_head(z).squeeze(-1).float().masked_fill(~valid,-1e4)
    weights=torch.softmax(logits,dim=-1)
    if condition=='uniform_pooling':
        weights=valid.float()/valid.float().sum(-1,keepdim=True)
    elif condition=='argmax_pooling':
        weights=F.one_hot(weights.argmax(-1),num_classes=weights.size(-1)).float()
    elif condition=='reversed_pooling':
        # Reverse weights only within the valid rubric positions.
        reversed_weights=[]
        for row,m in zip(weights,valid):
            count=int(m.sum().item())
            reversed_weights.append(torch.cat((row[:count].flip(0),row[count:]),0))
        weights=torch.stack(reversed_weights)
    pooled=(weights.unsqueeze(-1)*z.float()).sum(1)
    global_mean=(h.float()*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
    scale=model.pooling_residual_scale.float()
    if condition=='global_only':
        combined=global_mean
    elif condition=='pooled_only':
        combined=scale*pooled
    elif condition=='half_pool_strength':
        combined=global_mean+0.5*scale*pooled
    elif condition=='double_pool_strength':
        combined=global_mean+2*scale*pooled
    else:
        combined=global_mean+scale*pooled
    fused=model.regression_norm(combined)
    pred=torch.sigmoid(model.regression_head(fused).float()).squeeze(-1)
    return dict(pred=pred,refined=z,weights=weights,global_mean=global_mean,
                pooled=pooled,fused=fused,logits=logits)

def _metric(y,p,score_lo,score_hi,round_step=1.):
    y=np.asarray(y,float); p=np.asarray(p,float)
    target=y*(score_hi-score_lo)+score_lo
    raw=p*(score_hi-score_lo)+score_lo
    pred=np.clip(np.round(raw/round_step)*round_step,score_lo,score_hi)
    gold=np.clip(np.round(target/round_step)*round_step,score_lo,score_hi)
    qwk=float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(np.unique(gold))>1 else np.nan
    return dict(qwk=qwk,rmse=float(np.sqrt(np.mean((pred-gold)**2))),
                mae=float(np.mean(np.abs(pred-gold))),raw_rmse=float(np.sqrt(np.mean((raw-target)**2))),
                mean_pred=float(np.mean(raw)),pred_sd=float(np.std(raw)),
                extreme_pred_rate=float(np.mean((p<.05)|(p>.95))))

def _centroids(tab,representation,outdir):
    # All centers calculated descriptively from test labels; never train using test centers.
    reps=np.stack(tab[representation].to_list()).astype(np.float32)
    scores=tab['gold_resolved'].to_numpy(float)
    centers={float(s):reps[scores==s].mean(0) for s in sorted(set(scores))}
    rows=[]
    for s1,c1 in centers.items():
        for s2,c2 in centers.items():
            rows.append({'representation':representation,'gold_score_a':s1,'gold_score_b':s2,
                         'score_distance':abs(s1-s2),'cosine':_cos(c1,c2),
                         'n_score_a':int(np.sum(scores==s1)),'n_score_b':int(np.sum(scores==s2))})
    return rows

def run_diagnostics(model,test_loader,test_ds,test_df,score_ranges,trait,round_step,output_dir,
                    run,shot,zero_reference=None,save_reference=False,
                    tokenizer=None,metadata=None,rubric_interventions=False,rubric_sample_size=64):
    from utils import get_range_for_trait
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    was_training=model.training;model.eval()
    predictions=[];pair_rows=[];attn_rows=[];pool_rows=[];reps=[]
    embeddings={k:[] for k in ('mean_joint','mean_refined','global','pooled','fused')}
    case_scores=[];case_indices=[]
    with torch.inference_mode():
        for batch in test_loader:
            device=next(model.parameters()).device
            result=model(batch['input_ids'].to(device),batch['attention_mask'].to(device),
                         candidate_mask=batch['candidate_mask'].to(device),
                         candidate_values_norm=batch['candidate_values_norm'].to(device),return_alignment=True)
            h=result['joint_representations'].float()
            z=result['refined_representations'].float()
            valid=batch['candidate_mask'][:,0,:].to(device).bool()
            positions=batch['candidate_values_norm'][:,0,:].to(device)
            baseline=result['preds'].float().reshape(-1)
            cache={condition:_scoring_from_cached(model,h,positions,valid,condition)
                   for condition in CONDITIONS}
            if not torch.allclose(cache['normal']['pred'],baseline,atol=3e-4,rtol=3e-4):
                raise AssertionError('Cached normal inference differs from model forward')
            # Always report the actual model's forward output as the baseline.
            cache['normal']['pred']=baseline
            att=result['cross_level_attention']
            if att is not None:att=att.float().cpu()
            for b,idx in enumerate(batch['idx'].tolist()):
                pid=test_ds.prompt_ids[idx]
                rng=get_range_for_trait(score_ranges,pid,trait,None)
                lo,hi=float(rng['min']),float(rng['max'])
                n=int(valid[b].sum().item())
                y=float(batch['labels'][b,0].item())
                if batch['label_mask'][b,0].item()<.5:continue
                gold=float(test_df.iloc[idx][trait])
                scores=[float(v) for v,_ in test_ds.rubric_items[pid][trait]]
                row={'row_idx':idx,'essay_id':str(test_df.iloc[idx].get('essay_id',idx)),
                     'prompt_id':pid,'gold_resolved':gold,'gold_norm':y,
                     'score_lo':lo,'score_hi':hi,'shot':shot,
                     'run_id':run['run_id'],'base_seed':run['base_seed'],
                     'split_seed':run['split_seed'],'adaptation_seed':run['adaptation_seed']}
                for condition,value in cache.items():
                    pn=float(value['pred'][b].item());raw=lo+(hi-lo)*pn
                    row['pred_norm_'+condition]=pn
                    row['pred_raw_'+condition]=raw
                    row['pred_rounded_'+condition]=float(np.clip(round(raw/round_step)*round_step,lo,hi))
                predictions.append(row)
                hv=h[b,:n].cpu().numpy();zv=z[b,:n].cpu().numpy()
                for i in range(n):
                    for j in range(i+1,n):
                        pair_rows.append({**{k:row[k] for k in ('row_idx','essay_id','gold_resolved','run_id','shot')},
                            'level_i':scores[i],'level_j':scores[j],
                            'distance':abs(scores[i]-scores[j]),
                            'joint_cosine':_cos(hv[i],hv[j]),'refined_cosine':_cos(zv[i],zv[j])})
                w=result['level_weights'][b,0,:n].float().cpu().numpy()
                w=np.clip(w,1e-12,1)
                pool_rows.append({**{k:row[k] for k in ('row_idx','essay_id','gold_resolved','run_id','shot')},
                    'weights_json':json.dumps(w.tolist()),'candidate_scores_json':json.dumps(scores),
                    'normalized_entropy':float(-(w*np.log(w)).sum()/np.log(n)) if n>1 else 0,
                    'max_weight':float(w.max()),'max_weight_level':float(scores[int(w.argmax())]),
                    'weighted_position':float(np.dot(w,positions[b,:n].cpu().numpy())),
                    'global_norm':float(result['global_mean_representation'][b].float().norm()),
                    'scaled_pooled_norm':float((model.pooling_residual_scale*result['attention_pooled_representation'][b]).float().norm()),
                    'global_pooled_cosine':_cos(result['global_mean_representation'][b].float().cpu().numpy(),
                                                result['attention_pooled_representation'][b].float().cpu().numpy())})
                if att is not None:
                    for head in range(att.shape[1]):
                        mat=att[b,head,:n,:n].numpy()
                        attn_rows.append({'row_idx':idx,'essay_id':row['essay_id'],'shot':shot,
                            'run_id':run['run_id'],'head':head,'matrix_json':json.dumps(mat.tolist()),
                            'diagonal_mass':float(np.trace(mat)/n),
                            'off_diagonal_mass':float(1-np.trace(mat)/n),
                            'attention_entropy':float(np.mean(-np.sum(np.maximum(mat,1e-12)*np.log(np.maximum(mat,1e-12)),axis=-1)/np.log(n))) if n>1 else 0})
                tensors={
                  'mean_joint':hv.mean(axis=0),
                  'mean_refined':zv.mean(axis=0),
                  'global':result['global_mean_representation'][b].float().cpu().numpy(),
                  'pooled':result['attention_pooled_representation'][b].float().cpu().numpy(),
                  'fused':result['fused_representation'][b].float().cpu().numpy()}
                for key,x in tensors.items():embeddings[key].append(np.array(x,dtype=np.float32))
                case_scores.append(gold);case_indices.append(idx)
    pred=pd.DataFrame(predictions)
    if len(pred)==0:raise ValueError('No labeled diagnostic test essays')
    pred.to_csv(out/'condition_predictions_by_essay.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(out/'within_essay_level_pairs.csv',index=False)
    pd.DataFrame(attn_rows).to_csv(out/'cross_level_attention_by_essay_head.csv',index=False)
    pd.DataFrame(pool_rows).to_csv(out/'pooling_and_fusion_by_essay.csv',index=False)
    # Gold-score grouped bias in original resolved-score units (diagnostic only).
    bias=pred.groupby('gold_resolved',as_index=False).agg(
        n=('row_idx','size'),mean_pred=('pred_raw_normal','mean'),
        sd_pred=('pred_raw_normal','std'),mean_rounded_pred=('pred_rounded_normal','mean'))
    bias['mean_bias']=bias['mean_pred']-bias['gold_resolved']
    bias.to_csv(out/'prediction_bias_by_gold_score.csv',index=False)
    # Score-position conditioned pooling vs empirical score: descriptive association only.
    pool_df=pd.DataFrame(pool_rows)
    pool_df.groupby('gold_resolved',as_index=False).agg(
        n=('row_idx','size'),mean_entropy=('normalized_entropy','mean'),
        mean_max_weight=('max_weight','mean'),mean_weighted_position=('weighted_position','mean'),
        mean_global_norm=('global_norm','mean'),mean_scaled_pooled_norm=('scaled_pooled_norm','mean')
    ).to_csv(out/'pooling_by_gold_score.csv',index=False)
    metrics=[]
    baseline=pred['pred_norm_normal'].to_numpy()
    for condition in CONDITIONS:
        c=pred['pred_norm_'+condition].to_numpy()
        # Works even with unusual score ranges when all rows share a prompt.
        if pred['prompt_id'].nunique()!=1:raise ValueError('Diagnostics expects one heldout prompt')
        lo=float(pred['score_lo'].iloc[0]);hi=float(pred['score_hi'].iloc[0]);
        met=_metric(pred['gold_norm'],c,lo,hi,round_step)
        met.update(condition=condition,shot=shot,run_id=run['run_id'],base_seed=run['base_seed'],
                   split_seed=run['split_seed'],adaptation_seed=run['adaptation_seed'],
                   mean_absolute_prediction_change=float(np.mean(np.abs(c-baseline))*(hi-lo)),
                   fraction_changed_rounded=float(np.mean(pred['pred_rounded_'+condition]!=pred['pred_rounded_normal'])))
        metrics.append(met)
    baseline_metrics=metrics[0]
    for m in metrics:
        m['delta_qwk']=m['qwk']-baseline_metrics['qwk']
        m['delta_rmse']=m['rmse']-baseline_metrics['rmse']
    pd.DataFrame(metrics).to_csv(out/'condition_metrics.csv',index=False)
    embedding_arrays={k:np.asarray(v,dtype=np.float32) for k,v in embeddings.items()}
    data=pd.DataFrame({'row_idx':case_indices,'gold_resolved':case_scores})
    for key,a in embedding_arrays.items():data[key]=list(a)
    centroids=[]
    for key in embedding_arrays:centroids.extend(_centroids(data,key,out))
    cent_df=pd.DataFrame(centroids)
    cent_df.to_csv(out/'score_group_centroid_cosines.csv',index=False)
    cent_df[cent_df['gold_score_a']!=cent_df['gold_score_b']].groupby('representation',as_index=False).agg(
        mean_cross_score_centroid_cosine=('cosine','mean'),
        mean_cross_score_gap=('score_distance','mean')
    ).to_csv(out/'centroid_separation_summary.csv',index=False)
    # Heuristic per-essay level separation, before/after cross-level refinement.
    if pair_rows:
        pd.DataFrame(pair_rows).groupby('gold_resolved',as_index=False).agg(
            mean_joint_cosine=('joint_cosine','mean'),
            mean_refined_cosine=('refined_cosine','mean'),n_pairs=('row_idx','size')
        ).to_csv(out/'within_essay_level_similarity_by_gold_score.csv',index=False)
    if save_reference:
        np.savez_compressed(out/'zero_reference_representations.npz',idx=np.array(case_indices),
                            **{k:v.astype(np.float16) for k,v in embedding_arrays.items()})
    if zero_reference is not None:
        reference=np.load(zero_reference)
        if not np.array_equal(reference['idx'],np.asarray(case_indices)):
            raise ValueError('Drift reference essay ordering mismatch')
        drift=[]
        for k,a in embedding_arrays.items():
            old=reference[k].astype(np.float32)
            sims=np.sum(F.normalize(torch.tensor(old),dim=-1).numpy()*
                        F.normalize(torch.tensor(a),dim=-1).numpy(),axis=-1)
            for idx,similarity in zip(case_indices,sims):
                drift.append({'row_idx':idx,'shot':shot,'run_id':run['run_id'],
                              'representation':k,'cosine_from_zero_shot':float(similarity)})
        pd.DataFrame(drift).to_csv(out/'representation_drift_from_zero_shot.csv',index=False)
    # Test-only rubric text interventions are optional and not applied to training.
    if rubric_interventions:
        if tokenizer is None or metadata is None:raise ValueError('Rubric interventions require tokenizer and metadata')
        _rubric_text_investigations(model,test_loader,test_ds,test_df,tokenizer,metadata,trait,score_ranges,
                                    round_step,out,run,shot,rubric_sample_size)
    if was_training:model.train()
    print(f'Diagnostics done run={run["run_id"]} shot={shot} essays={len(pred)} dir={out}',flush=True)
    return metrics

def _rubric_text_investigations(model,test_loader,ds,test_df,tok,meta,trait,ranges,round_step,out,run,shot,max_essays):
    """Rebuild rubric text only on a fixed deterministic subset. No parameter updates."""
    from utils import get_range_for_trait
    pid=ds.prompt_ids[0]; levels=ds.rubric_items[pid][trait]
    if any(x!=pid for x in ds.prompt_ids):raise ValueError('Rubric interventions require a single target prompt')
    conditions=('correct','neutral_all','reversed_descriptions','rubric_text_removed')
    indices=list(range(min(len(ds),max_essays)))
    records=[]
    device=next(model.parameters()).device
    rng=get_range_for_trait(ranges,pid,trait,None);lo=float(rng['min']);hi=float(rng['max'])
    with torch.inference_mode():
        for idx in indices:
            item=ds[idx]
            base_ids=item['input_ids'][:len(levels)].clone()
            base_mask=item['attention_mask'][:len(levels)].clone()
            row=test_df.iloc[idx]
            desc=meta[pid].get('description','')
            ctx=f'Prompt description: {desc}. '
            # Pull original essay portion from original first pair to preserve exact prompt context,
            # including 'include_prompt_id' and original token budget without re-tokenization.
            original=base_ids[0].tolist()
            sep=tok.sep_token_id
            # DeBERTa-v3 pair format contains [CLS] essay [SEP] [SEP] rubric [SEP]
            # To avoid tokenizer-dependent separator parsing, retokenize from the dataset's
            # stored metadata and the exact same prompt construction flag.
            source_excerpt=bool(getattr(ds,'include_source_excerpt',False))
            prompt_context=f'Prompt description: {desc}. '
            # Determine prefixed prompt ID by comparing to original pair tokens.
            possible=[f'Prompt ID: {pid}. '+prompt_context,prompt_context]
            essay_candidates=[x+'Essay: '+str(row.get('essay','')) for x in possible]
            selected=None
            for text in essay_candidates:
                x=tok.encode(text,add_special_tokens=False,truncation=True,max_length=ds.essay_token_budget)
                if tok.prepare_for_model(x, tok.encode('Trait: '+trait.replace('_',' ')+'. Criteria: '+levels[0][1],add_special_tokens=False,
                   truncation=True,max_length=ds.rubric_token_budget),add_special_tokens=True,truncation=False,
                   padding='max_length',max_length=ds.max_length,return_attention_mask=True)['input_ids']==original:
                    selected=x;break
            if selected is None:
                # Skip rather than silently compare non-equivalent essay inputs.
                raise AssertionError('Cannot reconstruct exact source essay tokens for rubric intervention')
            normal_desc=[x[1] for x in levels]
            for condition in conditions:
                if condition=='correct':descriptions=normal_desc
                elif condition=='neutral_all':descriptions=['Writing quality criteria.']*len(levels)
                elif condition=='reversed_descriptions':descriptions=list(reversed(normal_desc))
                else:descriptions=['']*len(levels)
                ids=[];masks=[]
                for d in descriptions:
                    rub=f'Trait: {trait.replace("_"," ")}. Criteria: '+d
                    token=tok.encode(rub,add_special_tokens=False,truncation=True,max_length=ds.rubric_token_budget)
                    enc=tok.prepare_for_model(selected,token,add_special_tokens=True,truncation=False,
                        padding='max_length',max_length=ds.max_length,return_attention_mask=True)
                    ids.append(enc['input_ids']);masks.append(enc['attention_mask'])
                tensor_ids=torch.tensor([ids],device=device)
                tensor_mask=torch.tensor([masks],device=device)
                v=item['candidate_values_norm'].unsqueeze(0).to(device)
                cm=item['candidate_mask'].unsqueeze(0).to(device)
                p=float(model(tensor_ids,tensor_mask,candidate_mask=cm,candidate_values_norm=v)['preds'][0,0])
                records.append({'row_idx':idx,'essay_id':str(row.get('essay_id',idx)),
                                'run_id':run['run_id'],'shot':shot,'condition':condition,
                                'gold':float(row[trait]),'pred_raw':lo+(hi-lo)*p,
                                'pred_rounded':np.clip(round((lo+(hi-lo)*p)/round_step)*round_step,lo,hi)})
    frame=pd.DataFrame(records);frame.to_csv(out/'rubric_intervention_predictions_subset.csv',index=False)
    summary=[]
    for name,g in frame.groupby('condition'):
        gold=g.gold.to_numpy(float);p=g.pred_rounded.to_numpy(float)
        summary.append({'condition':name,'run_id':run['run_id'],'shot':shot,'n':len(g),
                        'qwk':float(cohen_kappa_score(gold,p,weights='quadratic')) if len(np.unique(gold))>1 else np.nan,
                        'rmse':float(np.sqrt(np.mean((gold-p)**2)))})
    pd.DataFrame(summary).to_csv(out/'rubric_intervention_metrics_subset.csv',index=False)
