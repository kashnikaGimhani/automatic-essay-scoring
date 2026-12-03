#!/usr/bin/env python3
"""No-training, fixed-test V17 prototype-only diagnostic suite D1-D11.

Run from lora_adaptor.py after base zero-shot or selected adapted checkpoint.
Interventions use the same essay encoding per batch and recompute only affected
components. No test labels enter model forward or any prototype update.
"""
import json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from base_aes import get_range_for_trait, round_to_step


def cosine(a, b, dim=-1):
    return F.cosine_similarity(a.float(), b.float(), dim=dim, eps=1e-8)


def _csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _stats(gold, pred):
    gold = np.asarray(gold, dtype=np.float64); pred = np.asarray(pred, dtype=np.float64)
    ok = np.isfinite(gold) & np.isfinite(pred)
    if not ok.any():
        return dict(n=0, qwk=float('nan'), rmse=float('nan'), mae=float('nan'), bias=float('nan'))
    gold, pred = gold[ok], pred[ok]
    qwk = float('nan')
    if len(gold) > 1 and np.unique(gold).size > 1:
        try: qwk = float(cohen_kappa_score(gold.astype(int), pred.astype(int), weights='quadratic'))
        except (ValueError, ZeroDivisionError): pass
    return dict(n=len(gold), qwk=qwk, rmse=float(np.sqrt(np.mean((pred-gold)**2))),
                mae=float(np.mean(np.abs(pred-gold))), bias=float(np.mean(pred-gold)))


def _to_cpu(x):
    return x.detach().float().cpu()


def _arrays(bundle):
    return {k: _to_cpu(v).numpy() for k, v in bundle.items() if torch.is_tensor(v)}


def _pack(model, H, evidence, rubrics, candidate_norm, candidate_mask,
          alpha=None, temperature=None, centroids=None, omit=None):
    """Compute V17 projection, prototypes and matching with optional frozen interventions."""
    if omit is None: omit = ()
    h = H.unsqueeze(2).expand_as(evidence)
    z_in = torch.cat([h * (0 if 'mil' in omit else 1),
                      evidence * (0 if 'evidence' in omit else 1),
                      rubrics * (0 if 'rubric' in omit else 1)], dim=-1)
    z = F.normalize(model.evidence_projection(z_in).float(), dim=-1)
    center = model.level_centroids(candidate_norm) if centroids is None else centroids
    empirical = model.essay_prototype_projection(center).float()
    rubric = model.rubric_prototype_projection(rubrics).float()
    weight = model.prototype_alpha if alpha is None else alpha
    prototypes = F.normalize(weight * rubric + (1.0-weight) * empirical, dim=-1)
    sim = (z * prototypes).sum(dim=-1)
    temp = model.prototype_temperature if temperature is None else temperature
    logits = (sim / temp).masked_fill(~candidate_mask, -1e9)
    probs = torch.softmax(logits.float(), dim=-1)
    preds = (probs * candidate_norm.float()).sum(-1).clamp(0,1)
    return dict(H=H, E=evidence, R=rubrics, Z=z, P=prototypes, similarity=sim,
                logits=logits, probs=probs, preds=preds)


def _recompute_evidence(model, R, sentences, present, mil_w, adapted, name):
    if name == 'normal':
        return model.hierarchical_score_attention(R, sentences, present, mil_w,
                                                   model.trait_cols, adapted)
    if name == 'common_evidence':
        return torch.einsum('btn,btnh->bth', mil_w.to(adapted.dtype), adapted).unsqueeze(2).expand_as(R)
    if name == 'uniform_cross':
        # Cross-attention still receives score-specific rubric queries, but
        # its MIL prior is replaced with uniform weights on real sentences.
        uniform = present.float().unsqueeze(1).expand(-1,mil_w.size(1),-1)
        uniform = uniform / uniform.sum(-1,keepdim=True).clamp_min(1)
        return model.hierarchical_score_attention(R, sentences, present, uniform,
                                                   model.trait_cols, adapted)
    raise ValueError(name)


def _core(model, batch):
    hidden = model.essay_encoder(input_ids=batch['input_ids'],
                                 attention_mask=batch['attention_mask']).last_hidden_state
    R = model.encode_score_rubrics(batch['score_rubric_input_ids'],
                                   batch['score_rubric_attention_mask'])
    definitions = model.encode_score_rubrics(batch['trait_definition_ids'].unsqueeze(2),
                                             batch['trait_definition_mask'].unsqueeze(2)).squeeze(2)
    sentences,present,w,adapted = model.trait_mil_evidence(hidden,batch['sentence_ids'], definitions,model.trait_cols)
    H = torch.einsum('btn,btnh->bth',w.to(adapted.dtype),adapted)
    E = model.hierarchical_score_attention(R,sentences,present,w,model.trait_cols,adapted)
    return dict(R=R,H=H,E=E,sentences=sentences,present=present,w=w,adapted=adapted)


def _swap_rubric(R, mode):
    n = R.size(2)
    if mode == 'reverse_rubric': return R.flip(2)
    if mode == 'same_rubric': return R[:,:,:1].expand_as(R)
    raise ValueError(mode)


def _remove_score_numbers(text):
    # Does not alter the rubric level or candidate score; removes explicit
    # score identities within the *rubric text* before encoding.
    text = re.sub(r'(?i)\bscore\s*level\s*[:=]?\s*[-+]?\d+(?:\.\d+)?\b', 'score level', text)
    text = re.sub(r'(?i)\bscore\s*[:=]\s*[-+]?\d+(?:\.\d+)?\b', 'score', text)
    return text


def _rubric_no_numbers(model, batch, rubric_tokenizer, ds, pid, device):
    texts = [t for _,t in ds.rubric_items[pid][ds.trait_cols[0]]]
    tok = rubric_tokenizer([_remove_score_numbers(t) for t in texts],
                           truncation=True,padding='max_length',
                           max_length=batch['score_rubric_input_ids'].size(-1),
                           return_tensors='pt')
    nc = batch['score_rubric_input_ids'].size(2)
    ids = batch['score_rubric_input_ids'].clone()
    mask = batch['score_rubric_attention_mask'].clone()
    c = len(texts)
    ids[:,0,:c] = tok['input_ids'].to(device).unsqueeze(0).expand(ids.size(0),-1,-1)
    mask[:,0,:c] = tok['attention_mask'].to(device).unsqueeze(0).expand(ids.size(0),-1,-1)
    return model.encode_score_rubrics(ids,mask)


def run_diagnostics(model, loader, dataset, source_df, device, output_dir, *,
                    shot, run_info, rubric_tokenizer=None, baseline_reference=None,
                    top_drop_fraction=0.2, temperatures=(0.05,0.2,0.5,1.0),
                    max_essays=0, save_reference=False, round_step=1.0):
    """Execute D1-D11 on fixed test, write CSVs; optionally return MIL baseline reference.

    Reference is a dictionary essay_id -> MIL vector obtained from 0-shot base;
    this is NEVER used to update weights or empirical prototype buffers.
    """
    output_dir=Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if not bool(model.prototype_ready.item()): raise RuntimeError('Prototype bank not ready')
    if model.trait_cols != dataset.trait_cols or len(dataset.trait_cols) != 1:
        raise ValueError('Diagnostics require same single trait as trained model')
    info={**run_info,'shot':int(shot)}
    conditions=[]; level_rows=[]; essay_rows=[]; rep_pairs=[]; proto_rows=[]; mil_rows=[]
    projection_rows=[]; temp_rows=[]; similarity_matrices=[]; records=[]
    ref_out={}; seen=0
    df=source_df.reset_index(drop=True)
    pid_set=set(dataset.prompt_ids)
    if len(pid_set)!=1: raise ValueError('Diagnostics expect a single held-out prompt')
    pid=next(iter(pid_set)); trait=dataset.trait_cols[0]
    rng=get_range_for_trait(dataset.score_ranges,pid,trait,dataset.global_trait_fallback)
    mn,mx=float(rng['min']),float(rng['max']); span=mx-mn
    if span<=0:raise ValueError('Invalid score range')
    with torch.inference_mode():
        for raw in loader:
            if max_essays and seen>=max_essays: break
            batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in raw.items()}
            n=batch['input_ids'].size(0)
            if max_essays and seen+n>max_essays:
                n=max_essays-seen
                batch={k:(v[:n] if torch.is_tensor(v) and v.ndim>0 and v.size(0)==len(raw['idx']) else v) for k,v in batch.items()}
            seen+=n
            indices=batch['idx'].cpu().numpy().astype(int)
            ids=[str(df.iloc[i].get('essay_id',i)) for i in indices]
            cmask=batch['candidate_mask'].bool(); vals=batch['candidate_values_norm']
            gold=batch['labels'][:,0].float().cpu().numpy()*span+mn
            target=batch['soft_targets'][:,0].float().cpu().numpy()
            core=_core(model,batch)
            H,R,E=core['H'],core['R'],core['E']
            pack=_pack(model,H,E,R,vals,cmask)
            p=pack['probs'][:,0].cpu().numpy()
            pred=pack['preds'][:,0].cpu().numpy()*span+mn
            mlog=pack['logits'][:,0].cpu().numpy()
            orig=pack['similarity'][:,0].cpu().numpy()
            norm_vals=vals[:,0].cpu().numpy()
            valid=cmask[:,0].cpu().numpy()
            for i,eid in enumerate(ids):
                if save_reference: ref_out[eid]=_to_cpu(H[i,0]).numpy()
                entropy=-(p[i,valid[i]]*np.log(np.maximum(p[i,valid[i]],1e-12))).sum()
                support=target[i]>1e-7
                nonsupport=valid[i] & ~support
                sup_prob=float(p[i,support].sum())
                margin=(float(np.max(mlog[i,support]))-float(np.max(mlog[i,nonsupport]))) if nonsupport.any() and support.any() else float('nan')
                target_rank=np.where(support)[0]
                anchored=(len(target_rank)==1)
                row={**info,'idx':int(indices[i]),'essay_id':eid,'gold':float(gold[i]),'pred_raw':float(pred[i]),
                     'pred_rounded':float(np.clip(round_to_step(float(pred[i]),round_step),mn,mx)),
                     'abs_error':float(abs(gold[i]-pred[i])),'entropy':float(entropy),
                     'entropy_normalized':float(entropy/max(math.log(int(valid[i].sum())),1e-8)),
                     'top_probability':float(np.max(p[i,valid[i]])),
                     'support_probability':sup_prob,
                     'soft_ce':float(-np.sum(target[i,valid[i]]*np.log(np.maximum(p[i,valid[i]],1e-12)))),
                     'support_logit_margin':margin,
                     'anchor_top1_correct':float(np.argmax(p[i])==target_rank[0]) if anchored else np.nan,
                     'nearest_target_anchor_distance':float(np.min(np.abs(norm_vals[i,target_rank]-norm_vals[i,np.argmax(p[i])])))}
                essay_rows.append(row)
                records.append(dict(essay_id=eid,gold=float(gold[i]),pred=float(pred[i])))
                for c in np.where(valid[i])[0]:
                    level_rows.append({**info,'idx':int(indices[i]),'essay_id':eid,'gold':float(gold[i]),
                        'rubric_level':float(batch['candidate_values_raw'][i,0,c].item()),
                        'candidate_dataset_score':float(mn+span*norm_vals[i,c]),
                        'target_probability':float(target[i,c]),'matching_probability':float(p[i,c]),
                        'logit':float(mlog[i,c]),'cosine_match':float(orig[i,c])})
                # D2: within essay across rubric levels, including full Z_i--P_j matrix.
                ind=np.flatnonzero(valid[i]); a={k:pack[k][i,0,ind].float() for k in ('R','E','Z','P')}
                for jj,x in enumerate(ind):
                    for yy in ind[jj+1:]:
                        pair={'R':cosine(pack['R'][i,0,x],pack['R'][i,0,yy]),
                              'E':cosine(pack['E'][i,0,x],pack['E'][i,0,yy]),
                              'Z':cosine(pack['Z'][i,0,x],pack['Z'][i,0,yy]),
                              'P':cosine(pack['P'][i,0,x],pack['P'][i,0,yy])}
                        for nm,sim in pair.items():
                            rep_pairs.append({**info,'essay_id':eid,'gold':float(gold[i]),'component':nm,
                                'level_a':int(x),'level_b':int(yy),'level_distance':int(yy-x),
                                'cosine':float(sim.item())})
                mat=F.normalize(pack['Z'][i,0,ind],dim=-1)@F.normalize(pack['P'][i,0,ind],dim=-1).T
                for ai,x in enumerate(ind):
                    for aj,y in enumerate(ind):
                        similarity_matrices.append({**info,'essay_id':eid,'z_level':int(x),'prototype_level':int(y),
                                                    'cosine':float(mat[ai,aj].item())})
                # D4: MIL vs empirical anchors and adapted-base representation drift.
                anchor_cos=cosine(H[i,0].unsqueeze(0),model.prototype_centroids).cpu().numpy()
                index=int(np.argmax(anchor_cos)); target_loc=float((gold[i]-mn)/span)
                rrow={**info,'essay_id':eid,'gold':float(gold[i]),'nearest_anchor':index,
                      'nearest_anchor_position':index/max(len(anchor_cos)-1,1),
                      'anchor_error_normalized':float(abs(index/max(len(anchor_cos)-1,1)-target_loc)),
                      'nearest_anchor_cosine':float(np.max(anchor_cos))}
                if baseline_reference is not None and eid in baseline_reference:
                    b=torch.tensor(baseline_reference[eid],device=H.device,dtype=H.dtype)
                    rrow['adapted_vs_base_mil_cosine']=float(cosine(H[i,0],b).item())
                    rrow['adapted_vs_base_mil_drift']=1-rrow['adapted_vs_base_mil_cosine']
                proto_rows.append(rrow)
                w=core['w'][i,0].float(); present=core['present'][i]
                v=w[present]; ent=float(-(v*torch.log(v.clamp_min(1e-9))).sum())
                mil_rows.append({**info,'essay_id':eid,'gold':float(gold[i]),
                                 'mil_entropy_normalized':ent/max(math.log(int(present.sum().item())),1e-8),
                                 'max_mil_weight':float(v.max().item()),
                                 'valid_sentence_count':int(present.sum().item())})

            def add_condition(name, pk, category):
                q=pk['preds'][:,0].detach().float().cpu().numpy()*span+mn
                for i,eid in enumerate(ids):
                    conditions.append({**info,'condition':name,'category':category,'essay_id':eid,
                        'gold':float(gold[i]),'pred_raw':float(q[i]),
                        'pred_rounded':float(np.clip(round_to_step(float(q[i]),round_step),mn,mx)),
                        'baseline_pred':float(pred[i]),'abs_prediction_change':float(abs(q[i]-pred[i]))})
            add_condition('baseline',pack,'baseline')
            # D6: prototype fusion and source-centroid interventions.
            add_condition('rubric_prototype_only_alpha1',_pack(model,H,E,R,vals,cmask,alpha=1.0),'D6')
            add_condition('empirical_prototype_only_alpha0',_pack(model,H,E,R,vals,cmask,alpha=0.0),'D6')
            centroids=model.level_centroids(vals)
            common=model.prototype_centroids.mean(0).reshape(1,1,1,-1).expand_as(centroids)
            add_condition('mean_empirical_centroids',_pack(model,H,E,R,vals,cmask,centroids=common),'D6')
            reversed_centroids=model.level_centroids(1-vals.float())
            add_condition('reverse_empirical_anchors',_pack(model,H,E,R,vals,cmask,centroids=reversed_centroids),'D6')
            # D5: rubric content variations, score targets unchanged.
            for mode in ('reverse_rubric','same_rubric'):
                r2=_swap_rubric(R,mode)
                e2=_recompute_evidence(model,r2,core['sentences'],core['present'],core['w'],core['adapted'],'normal')
                add_condition(mode,_pack(model,H,e2,r2,vals,cmask),'D5')
            if rubric_tokenizer is not None:
                r2=_rubric_no_numbers(model,batch,rubric_tokenizer,dataset,pid,device)
                e2=_recompute_evidence(model,r2,core['sentences'],core['present'],core['w'],core['adapted'],'normal')
                add_condition('rubric_without_score_numbers',_pack(model,H,e2,r2,vals,cmask),'D5')
            # D7: MIL weight changes and their downstream effects.
            present=core['present']; adapted=core['adapted']; weights=core['w']
            new_weights={}
            w_uniform=present[:,None,:].float().expand_as(weights)
            new_weights['uniform_mil']=w_uniform/w_uniform.sum(-1,keepdim=True).clamp_min(1)
            w_reverse=(weights.max(-1,keepdim=True).values-weights+1e-6)*present[:,None,:]
            new_weights['reverse_mil']=w_reverse/w_reverse.sum(-1,keepdim=True).clamp_min(1e-9)
            w_drop=weights.clone()
            for i in range(n):
                valid_n=int(present[i].sum().item())
                if valid_n<=1:continue
                count=min(valid_n-1,max(1,int(math.ceil(valid_n*top_drop_fraction))))
                top=torch.topk(weights[i,0].masked_fill(~present[i],-1),count).indices
                w_drop[i,:,top]=0
            new_weights['remove_top_mil']=w_drop/w_drop.sum(-1,keepdim=True).clamp_min(1e-9)
            for name,w2 in new_weights.items():
                h2=torch.einsum('btn,btnh->bth',w2.to(adapted.dtype),adapted)
                e2=model.hierarchical_score_attention(R,core['sentences'],present,w2,model.trait_cols,adapted)
                add_condition(name,_pack(model,h2,e2,R,vals,cmask),'D7')
            # D8: no score-specific evidence vs uniform cross-attention prior.
            for name in ('common_evidence','uniform_cross'):
                e2=_recompute_evidence(model,R,core['sentences'],present,weights,adapted,name)
                add_condition(name,_pack(model,H,e2,R,vals,cmask),'D8')
            # D9: projection input removal (prototype paths unchanged).
            for name,omit in [('no_mil_proj',('mil',)),('no_evidence_proj',('evidence',)),
                              ('no_rubric_proj',('rubric',)),('only_mil_proj',('evidence','rubric')),
                              ('only_rubric_proj',('mil','evidence'))]:
                add_condition(name,_pack(model,H,E,R,vals,cmask,omit=omit),'D9')
            # D10: exact same embeddings/logits but altered temperature.
            for t in temperatures:
                if t<=0:raise ValueError('Temperature must be positive')
                pk=_pack(model,H,E,R,vals,cmask,temperature=t)
                add_condition('temperature_'+str(t),pk,'D10')
                for i,eid in enumerate(ids):
                    px=pk['probs'][i,0][cmask[i,0]].float()
                    entr=float(-(px*torch.log(px.clamp_min(1e-12))).sum())
                    temp_rows.append({**info,'essay_id':eid,'temperature':t,
                                      'entropy':entr,'top_probability':float(px.max().item()),
                                      'pred_raw':float(pk['preds'][i,0].item()*span+mn)})
    # D3: gold score group centroids, same representation definition for each essay.
    # D3 requires representations: another small pass over test (no gradients).
    centroid_rows=[]; centroid_pairs=[]
    features={'MIL':[], 'rubric_conditioned_gold_support':[], 'projected_gold_support':[]}
    gold_all=[]; essay_order=[]
    with torch.inference_mode():
        count=0
        for raw in loader:
            if max_essays and count>=max_essays:break
            batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in raw.items()}
            n=batch['input_ids'].size(0)
            if max_essays and count+n>max_essays:
                n=max_essays-count
                batch={k:(v[:n] if torch.is_tensor(v) and v.ndim>0 and v.size(0)==len(raw['idx']) else v) for k,v in batch.items()}
            count+=n
            cor=_core(model,batch); pk=_pack(model,cor['H'],cor['E'],cor['R'],batch['candidate_values_norm'],batch['candidate_mask'].bool())
            soft=batch['soft_targets'][:,0].float()
            for j in range(n):
                w=soft[j].to(device); w=w/w.sum().clamp_min(1e-9)
                features['MIL'].append(_to_cpu(cor['H'][j,0]).numpy())
                features['rubric_conditioned_gold_support'].append(_to_cpu((cor['E'][j,0]*w[:,None]).sum(0)).numpy())
                features['projected_gold_support'].append(_to_cpu((pk['Z'][j,0]*w[:,None]).sum(0)).numpy())
                gold_all.append(float(batch['labels'][j,0].item()*span+mn))
                essay_order.append(str(df.iloc[int(batch['idx'][j])].get('essay_id',int(batch['idx'][j]))))
    unique_scores=np.sort(np.unique(gold_all))
    for name,vecs in features.items():
        vecs=np.asarray(vecs,dtype=np.float64)
        cs={}
        for goldscore in unique_scores:
            subset=vecs[np.isclose(gold_all,goldscore)]
            cen=subset.mean(0);cs[goldscore]=cen
            norm=np.linalg.norm(subset,axis=1)*max(np.linalg.norm(cen),1e-10)
            group_sim=float(np.mean((subset@cen)/np.maximum(norm,1e-10)))
            centroid_rows.append({**info,'component':name,'gold_score':goldscore,'n':len(subset),
                                  'mean_within_group_cosine':group_sim,'centroid_norm':float(np.linalg.norm(cen))})
        for i,a in enumerate(unique_scores):
            for b in unique_scores[i+1:]:
                ca,cb=cs[a],cs[b]
                similarity=float(np.dot(ca,cb)/max(np.linalg.norm(ca)*np.linalg.norm(cb),1e-10))
                centroid_pairs.append({**info,'component':name,'score_a':a,'score_b':b,
                                       'score_distance':b-a,'cosine':similarity})
    # Diagnostic per-condition QWK / RMSE and prediction changes.
    dfcond=pd.DataFrame(conditions)
    condmetrics=[]
    if len(dfcond):
        for (condition,category),grp in dfcond.groupby(['condition','category'],sort=True):
            stats=_stats(grp.gold.to_numpy(),grp.pred_rounded.to_numpy())
            condmetrics.append({**info,'condition':condition,'category':category,**stats,
                                'mean_abs_prediction_change':float(grp.abs_prediction_change.mean())})
    # D11: gold-vs-predicted distribution (integer scores, all intermediate values).
    distribution=[]
    for score in range(int(mn),int(mx)+1):
        distribution.append({**info,'dataset_score':score,
            'gold_count':sum(int(round_to_step(float(r['gold']),round_step)==score) for r in records),
            'pred_count':sum(int(np.clip(round_to_step(float(r['pred']),round_step),mn,mx)==score) for r in records)})
    # D11: conditional prediction bias and within-score dispersion.
    score_bias=[]
    for score in range(int(mn),int(mx)+1):
        sample=[r for r in records if round_to_step(float(r['gold']),round_step)==score]
        if sample:
            predictions=np.asarray([r['pred'] for r in sample])
            score_bias.append({**info,'gold_score':score,'n':len(sample),
                               'mean_prediction':float(predictions.mean()),
                               'prediction_sd':float(predictions.std(ddof=1)) if len(sample)>1 else 0.,
                               'mean_error':float(np.mean(predictions-score)),
                               'mean_absolute_error':float(np.mean(abs(predictions-score)))})
    # Prototype geometry as additional D4 / D12 diagnostic: fixed anchor centroid similarity.
    anchorpairs=[]
    proto=model.prototype_centroids.float().detach().cpu()
    for i in range(proto.size(0)):
        for j in range(i+1,proto.size(0)):
            anchorpairs.append({**info,'anchor_a':i,'anchor_b':j,'distance':j-i,
                                'cosine':float(cosine(proto[i],proto[j]).item())})
    files={
        'd1_essay_matching.csv':essay_rows,
        'd1_level_matching.csv':level_rows,
        'd2_within_essay_representation_pairs.csv':rep_pairs,
        'd2_cross_level_Z_vs_P.csv':similarity_matrices,
        'd3_gold_score_group_representations.csv':centroid_rows,
        'd3_gold_score_centroid_pairs.csv':centroid_pairs,
        'd4_prototype_reliability.csv':proto_rows,
        'd4_source_prototype_anchor_pairs.csv':anchorpairs,
        'd7_mil_reliability.csv':mil_rows,
        'd10_temperature_per_essay.csv':temp_rows,
        'd11_score_distribution.csv':distribution,
        'd11_score_group_bias.csv':score_bias,
        'all_condition_predictions.csv':conditions,
        'condition_metrics.csv':condmetrics,
    }
    for filename,items in files.items(): _csv(output_dir/filename,items)
    report={**info,'n_essays':len(essay_rows),'n_conditions':len(condmetrics),
            'baseline_metrics':next((r for r in condmetrics if r['condition']=='baseline'),None),
            'diagnostics':['D1','D2','D3','D4','D5','D6','D7','D8','D9','D10','D11'],
            'notes':{'D5':'Embedding-level rubric permutations; number removal retokenizes rubric descriptions',
                     'D7':'MIL evidence interventions change both global H and downstream score attention',
                     'D8':'common_evidence uses MIL vector; uniform_cross changes prior only',
                     'D3':'Gold scores used for grouping after inference, never model input',
                     'D4':'Nearest prototype anchor is diagnostic, not prediction rule',
                     'D9':'Projection input zeroing is off-distribution ablation'}}
    (output_dir/'diagnostic_summary.json').write_text(json.dumps(report,indent=2,default=str))
    print(f'[V17 DIAG] shot={shot}, essays={len(essay_rows)}, interventions={len(condmetrics)}, dir={output_dir}',flush=True)
    return report, ref_out
