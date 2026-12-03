#!/usr/bin/env python3
"""Read-only V18 joint essay/rubric prototype diagnostics.

No gradient updates, no prototype refresh, no selection based on test labels.
Test labels are read strictly for post-hoc statistics. Works with unmodified
base_aes.py, and optional controlled counterfactual joint-input rebuilding.
"""
import os, json, warnings
from contextlib import contextmanager
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import cohen_kappa_score, mean_squared_error


def _mean(x):
    v=np.asarray(list(x),dtype=float);v=v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float('nan')


def _cos(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    return float(a@b/(max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)))


def _pairs(mat):
    m=np.asarray(mat)
    return m[np.triu_indices(len(m),1)] if len(m)>1 else np.array([])


def _normalized(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def _json_write(path,obj):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(np.floating,float)):
            v=float(x);return v if np.isfinite(v) else None
        if isinstance(x,(np.bool_,)):return bool(x)
        return x
    with open(path,'w') as f: json.dump(clean(obj),f,indent=2)


class _Tap:
    """Read-only forward taps preserve actual chunk ordering in encode_pairs()."""
    def __init__(self,model): self.model=model;self.hooks=[];self.data=defaultdict(list)
    def __enter__(self):
        def attach(name,mod,fn):
            self.hooks.append(mod.register_forward_hook(lambda m,inp,out: self.data[name].append(fn(inp,out).detach().float().cpu())))
        attach('joint_cls',self.model.essay_encoder,lambda inp,out:out.last_hidden_state[:,0])
        attach('before_projection',self.model.pair_projection,lambda inp,out:inp[0])
        attach('after_projection',self.model.pair_projection,lambda inp,out:out)
        attach('modulation',self.model.rubric_modulation,lambda inp,out:out)
        return self
    def pop(self,B,C,valid):
        ans={};idx=np.flatnonzero(valid.reshape(-1))
        for k,chunks in self.data.items():
            cat=torch.cat(chunks,0).numpy() if chunks else np.zeros((0,1),dtype=np.float32)
            if len(cat)!=len(idx): raise RuntimeError(f'Tap {k}: {len(cat)} pairs, expected {len(idx)}')
            dest=np.zeros((B*C,cat.shape[-1]),dtype=np.float32);dest[idx]=cat
            ans[k]=dest.reshape(B,C,-1)
        self.data.clear();return ans
    def __exit__(self,*args):
        for h in self.hooks:h.remove()
        self.hooks.clear();self.data.clear()


def _move(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


def _forward(model,batch,align=True):
    return model(batch['input_ids'],batch['attention_mask'],batch['essay_mask'],batch['rubric_mask'],batch['candidate_mask'],batch['candidate_values_norm'],return_alignment=align)


def _rebuild_pair(ds,index,new_rubric_ids,device):
    # Create correct token boundaries; no score text or raw labels used here.
    tok=ds.tokenizer;essay=ds.essays[index];pair=tok.build_inputs_with_special_tokens(essay,new_rubric_ids)
    L=ds.max_length
    if len(pair)>L:raise ValueError('Counterfactual pair exceeds max_length')
    ids=torch.full((L,),tok.pad_token_id,device=device,dtype=torch.long)
    att=torch.zeros(L,device=device,dtype=torch.long)
    em=torch.zeros(L,device=device,dtype=torch.float32)
    rm=torch.zeros(L,device=device,dtype=torch.float32)
    ids[:len(pair)]=torch.tensor(pair,device=device)
    att[:len(pair)]=1
    def start(segment,from_index):
        for k in range(from_index,len(pair)-len(segment)+1):
            if pair[k:k+len(segment)]==segment:return k
        raise RuntimeError('Cannot identify counterfactual token span')
    a=start(essay,0);b=start(new_rubric_ids,a+len(essay))
    em[a:a+len(essay)]=1;rm[b:b+len(new_rubric_ids)]=1
    return ids,att,em,rm


def _counterfactual_batch(batch,ds,condition,device,alternate_rubrics=None):
    result={k:v.clone() if torch.is_tensor(v) else v for k,v in batch.items()}
    B,C,L=result['input_ids'].shape
    if condition=='permuted_positions':
        for i in range(B):
            n=int(result['candidate_mask'][i].sum().item())
            result['candidate_values_norm'][i,:n]=torch.flip(batch['candidate_values_norm'][i,:n],[0])
        return result
    for i in range(B):
        ix=int(batch['idx'][i].item());pid=ds.prompt_ids[ix]
        n=len(ds.rubric_tokens[pid]);tokens=ds.rubric_tokens[pid]
        if condition=='switched_levels': repl=list(reversed(tokens))
        elif condition=='generic_rubric':
            generic=f'Trait: {ds.trait.replace("_"," ")}. Criteria: Evaluate the quality of this writing trait.'
            t=ds.tokenizer.encode(generic,add_special_tokens=False,truncation=True,max_length=max(map(len,tokens)))
            repl=[t]*n
        elif condition=='wrong_prompt_rubric':
            if alternate_rubrics is None: raise RuntimeError('Alternate prompt rubrics not provided')
            keys=sorted(alternate_rubrics)
            if not keys:raise RuntimeError('No alternate source prompt rubric descriptions found')
            other=alternate_rubrics[keys[0]]
            # Map each target relative level to nearest source relative level.
            mapped=np.linspace(0,len(other)-1,n)
            repl=[other[int(round(x))] for x in mapped]
        else:raise ValueError(condition)
        for c,ids in enumerate(repl):
            new=_rebuild_pair(ds,ix,ids,device)
            for field,x in zip(('input_ids','attention_mask','essay_mask','rubric_mask'),new):
                result[field][i,c]=x
    return result


def _eval_condition(model,batch,ds,condition,device,alternate_rubrics,alpha=None):
    changed=_counterfactual_batch(batch,ds,condition,device,alternate_rubrics) if condition else batch
    old=model.prototype_alpha
    try:
        if alpha is not None:model.prototype_alpha=alpha
        return _forward(model,changed,align=True)
    finally:model.prototype_alpha=old


def _stats_for_conditions(out,raw,ds,args,condition):
    p=out['preds'][:,0].detach().float().cpu().numpy()
    probs=out['level_weights'][:,0].detach().float().cpu().numpy()
    rows=[]
    for i,ix in enumerate(raw['idx'].tolist()):
        if raw['label_mask'][i].item()<=.5:continue
        pid=ds.prompt_ids[ix];lo,hi=ds.resolved_ranges[pid]
        gold=float(raw['labels'][i]); y=lo+gold*(hi-lo)
        pred=lo+float(p[i])*(hi-lo)
        n=len(ds.items[pid]);soft=raw['soft_targets'][i,:n].numpy()
        # permuted position is a position intervention, so labels remain original.
        rows.append({'row_idx':int(ix),'condition':condition,'gold':y,'pred_raw':pred,
                     'pred_rounded':float(np.clip(round(pred/args.round_step)*args.round_step,lo,hi)),
                     'gold_supported_prob':float(probs[i,:n][soft>1e-7].sum()),
                     'max_probability':float(probs[i,:n].max()),
                     'probabilities':json.dumps(probs[i,:n].tolist())})
    return rows


def _metrics(rows):
    if not rows:return dict(n=0,qwk=float('nan'),rmse=float('nan'),mae=float('nan'))
    y=np.array([x['gold'] for x in rows]);p=np.array([x['pred_rounded'] for x in rows]);raw=np.array([x['pred_raw'] for x in rows])
    try:q=float(cohen_kappa_score(y,p,weights='quadratic')) if len(np.unique(y))>1 else float('nan')
    except Exception:q=float('nan')
    return {'n':len(rows),'qwk':q,'rmse':float(np.sqrt(np.mean((p-y)**2))),
            'mae':float(np.mean(np.abs(p-y))),'mean_absolute_raw_change':float('nan'),
            'mean_supported_probability':_mean(x['gold_supported_prob'] for x in rows)}


def _cross_essay(embeddings,scores,max_pairs=50000):
    """Deterministically sample upper triangle for large fixed test sets."""
    x=np.asarray(embeddings,dtype=np.float32);y=np.asarray(scores)
    if len(x)<2:return {'within':float('nan'),'between':float('nan'),'difference':float('nan'),'pairs':0}
    rng=np.random.default_rng(12042)
    total=len(x)*(len(x)-1)//2
    if total<=max_pairs:i,j=np.triu_indices(len(x),1)
    else:
        i=rng.integers(0,len(x),max_pairs*2);j=rng.integers(0,len(x),max_pairs*2)
        select=i<j;i,j=i[select][:max_pairs],j[select][:max_pairs]
    sim=np.sum(_normalized(x[i])*_normalized(x[j]),axis=1)
    same=np.isclose(y[i],y[j]);w=_mean(sim[same]);b=_mean(sim[~same]);
    return {'within':w,'between':b,'difference':w-b,'pairs':len(sim)}


@torch.no_grad()
def run_full_diagnostics(model,loader,ds,args,device,path,shot,run,
                         baseline_reference=None,alternate_rubrics=None):
    os.makedirs(path,exist_ok=True);model.eval()
    maximum=int(getattr(args,'diagnostic_max_essays',0) or 0)
    conditions=getattr(args,'diagnostic_interventions',True)
    temp=[float(t) for t in args.diagnostic_temperatures.split(',') if t.strip()]
    rows=[];condition_rows=[];records=[];proto_records=[];group_embeds=[];group_scores=[]
    basemap={}
    if baseline_reference and os.path.isfile(baseline_reference):
        ref=np.load(baseline_reference,allow_pickle=False)
        basemap={int(k):ref['z'][i] for i,k in enumerate(ref['indices'])}
    baseline_embeddings=[];baseline_indices=[];stored_z=[];gram_z=[];gram_proto=[];gram_anchor=None
    anchor=_normalized(model.prototype_centroids.detach().float().cpu().numpy());gram_anchor=anchor@anchor.T
    n_seen=0
    with _Tap(model) as tap:
        for raw in loader:
            if maximum and n_seen>=maximum:break
            batch=_move(raw,device)
            out=_forward(model,batch,align=True)
            B,C,_=batch['input_ids'].shape
            taps=tap.pop(B,C,batch['candidate_mask'].detach().cpu().numpy()>0.5)
            z=out['projected_evidence'].detach().float().cpu().numpy()
            prot=out['prototype_vectors'].detach().float().cpu().numpy()
            rv=out['rubric_vec'].detach().float().cpu().numpy()
            logits=out['level_logits'][:,0].detach().float().cpu().numpy()
            probs=out['level_weights'][:,0].detach().float().cpu().numpy()
            values=raw['candidate_values_norm'].numpy()
            gold=raw['labels'].numpy();mask=raw['label_mask'].numpy()
            for i,ix in enumerate(raw['idx'].tolist()):
                if maximum and n_seen>=maximum:break
                if mask[i]<=.5:continue
                pid=ds.prompt_ids[ix];n=len(ds.items[pid]);lo,hi=ds.resolved_ranges[pid]
                target=raw['soft_targets'][i,:n].numpy();pos=np.flatnonzero(target>1e-7);neg=np.flatnonzero(target<=1e-7)
                if not len(pos):continue
                stage={}
                for name in ('joint_cls','before_projection','after_projection','modulation'):
                    v=taps[name][i,:n];sim=_normalized(v)@_normalized(v).T
                    stage[name]=_mean(_pairs(sim))
                gram=_normalized(z[i,:n])@_normalized(z[i,:n]).T
                pg=_normalized(prot[i,:n])@_normalized(prot[i,:n]).T
                goldsim=np.sum(z[i,:n]*prot[i,:n],axis=1)
                best=int(np.argmax(goldsim));gp=float(np.max(goldsim[pos]));gn=float(np.max(goldsim[neg])) if len(neg) else np.nan
                expected=float(np.sum(probs[i,:n]*values[i,:n]));ypred=lo+expected*(hi-lo);ygold=lo+float(gold[i])*(hi-lo)
                pnorm=_normalized(taps['after_projection'][i,:n]);znorm=_normalized(z[i,:n])
                mod_shift=float(np.mean(1-np.sum(pnorm*znorm,axis=-1)))
                record={'row_idx':int(ix),'essay_id':str(ds.df.iloc[ix].get(args.id_col,ix)),
                        'prompt':pid,'shot':shot,'gold':ygold,'pred_raw':ypred,
                        'pred_rounded':float(np.clip(round(ypred/args.round_step)*args.round_step,lo,hi)),
                        'raw_error':ypred-ygold,'winning_rubric_key':float(ds.candidate_raw[pid][best]),
                        'gold_supported_top1':int(best in pos),'gold_vs_competitor_cosine_margin':gp-gn,
                        'gold_supported_probability':float(probs[i,:n][pos].sum()),
                        'gold_target_weighted_probability':float((probs[i,:n]*target).sum()),
                        'same_essay_projected_mean_cosine':_mean(_pairs(gram)),
                        'same_essay_prototype_mean_cosine':_mean(_pairs(pg)),
                        'joint_cls_mean_cosine':stage['joint_cls'],
                        'before_projection_mean_cosine':stage['before_projection'],
                        'after_projection_mean_cosine':stage['after_projection'],
                        'modulation_mean_cosine':stage['modulation'],
                        'modulation_mean_cosine_shift':mod_shift,
                        'joint_to_final_cosine_change':stage['joint_cls']-_mean(_pairs(gram)),
                        'level_cosines':json.dumps(goldsim.tolist()),
                        'probabilities':json.dumps(probs[i,:n].tolist()),
                        'rubric_levels':json.dumps(ds.candidate_raw[pid].tolist()),
                        'prototype_positions':json.dumps(values[i,:n].tolist())}
                if ix in basemap and basemap[ix].shape==z[i].shape:
                    bm=basemap[ix][:n];record['zero_to_k_mean_cosine']=float(np.mean(np.sum(_normalized(bm)*_normalized(z[i,:n]),axis=1)))
                for t in temp:
                    newp=F.softmax(torch.tensor(logits[i,:n]/t*model.prototype_temperature),dim=-1).numpy()
                    record[f'prediction_T{t:g}']=float(lo+np.sum(newp*values[i,:n])*(hi-lo))
                rows.append(record)
                group_embeds.append(_normalized((z[i,:n]*target[:,None]).sum(axis=0)))
                group_scores.append(float(gold[i]))
                gram_z.append(gram);gram_proto.append(pg)
                baseline_indices.append(int(ix));stored_z.append(z[i]);n_seen+=1
            # Counterfactuals are additional forward passes, kept out of the base encoding taps.
            if conditions:
                for alpha in (0.,.5,1.):
                    modified=_eval_condition(model,batch,ds,None,device,alternate_rubrics,alpha=alpha)
                    condition_rows.extend(_stats_for_conditions(modified,raw,ds,args,f'alpha_{alpha:g}'))
                for condition in ('switched_levels','generic_rubric','permuted_positions','wrong_prompt_rubric'):
                    if condition=='wrong_prompt_rubric' and not alternate_rubrics:continue
                    modified=_eval_condition(model,batch,ds,condition,device,alternate_rubrics)
                    condition_rows.extend(_stats_for_conditions(modified,raw,ds,args,condition))
                tap.data.clear()  # read-only forward hooks captured extra passes; discard
    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(path,'per_essay_geometry.csv'),index=False)
    pd.DataFrame({'anchor_a':np.repeat(np.arange(len(anchor)),len(anchor)),
                  'anchor_b':np.tile(np.arange(len(anchor)),len(anchor)),
                  'cosine':gram_anchor.reshape(-1)}).to_csv(os.path.join(path,'anchor_pairwise_cosine.csv'),index=False)
    by_level=[]
    for label,mats in (('projected',gram_z),('prototype',gram_proto)):
        if mats:
            for i,j in zip(*np.triu_indices(min(m.shape[0] for m in mats),1)):
                by_level.append({'representation':label,'level_a_index':int(i),'level_b_index':int(j),
                                 'mean_cosine':_mean(m[i,j] for m in mats)})
    pd.DataFrame(by_level).to_csv(os.path.join(path,'mean_level_pairwise_cosine.csv'),index=False)
    pd.DataFrame(condition_rows).to_csv(os.path.join(path,'intervention_per_essay.csv'),index=False)
    comparisons=[];standard={r['row_idx']:r for r in rows}
    for key,group in pd.DataFrame(condition_rows).groupby('condition') if condition_rows else []:
        rec=group.to_dict('records');met=_metrics(rec)
        diffs=[abs(x['pred_raw']-standard[x['row_idx']]['pred_raw']) for x in rec if x['row_idx'] in standard]
        met.update({'condition':key,'mean_absolute_raw_change':_mean(diffs)})
        comparisons.append(met)
    baseline_cond=_metrics([{'gold':r['gold'],'pred_rounded':r['pred_rounded'],'pred_raw':r['pred_raw'],'gold_supported_prob':r['gold_supported_probability']} for r in rows])
    baseline_cond.update(condition='baseline',mean_absolute_raw_change=0.)
    comparisons.insert(0,baseline_cond)
    pd.DataFrame(comparisons).to_csv(os.path.join(path,'intervention_metrics.csv'),index=False)
    cross=_cross_essay(group_embeds,group_scores)
    summary={'shot':int(shot),'run_id':int(run['run_id']),'base_seed':int(run['base_seed']),
             'split_seed':int(run['split_seed']),'adaptation_seed':int(run['adaptation_seed']),
             'n':len(rows),'mean_gold_competitor_margin':_mean(r['gold_vs_competitor_cosine_margin'] for r in rows),
             'gold_supported_top1_accuracy':_mean(r['gold_supported_top1'] for r in rows),
             'mean_same_essay_cross_level_cosine':_mean(r['same_essay_projected_mean_cosine'] for r in rows),
             'mean_joint_cls_cross_level_cosine':_mean(r['joint_cls_mean_cosine'] for r in rows),
             'mean_projection_cosine_change':_mean(r['joint_to_final_cosine_change'] for r in rows),
             'mean_prototype_cross_level_cosine':_mean(r['same_essay_prototype_mean_cosine'] for r in rows),
             'mean_gold_supported_probability':_mean(r['gold_supported_probability'] for r in rows),
             'mean_zero_to_k_cosine':_mean(r.get('zero_to_k_mean_cosine',np.nan) for r in rows),
             'mean_anchor_offdiagonal_cosine':_mean(_pairs(gram_anchor)),
             'gold_same_score_cosine':cross['within'],
             'gold_different_score_cosine':cross['between'],
             'gold_score_cluster_separation':cross['difference'],
             'test_qwk':baseline_cond['qwk'],'test_rmse':baseline_cond['rmse']}
    for c in comparisons:
        tag=c['condition'];summary[f'qwk_{tag}']=c['qwk'];summary[f'prediction_shift_{tag}']=c['mean_absolute_raw_change']
    _json_write(os.path.join(path,'diagnostic_summary.json'),summary)
    pd.DataFrame([summary]).to_csv(os.path.join(path,'diagnostic_summary.csv'),index=False)
    reference=os.path.join(path,'baseline_embeddings.npz')
    if shot==0:
        np.savez_compressed(reference,indices=np.asarray(baseline_indices,dtype=np.int64),z=np.asarray(stored_z,dtype=np.float32))
    return summary,reference if shot==0 else None


def source_rubric_tokens(meta,trait,field,tokenizer,budget,exclude_prompt):
    from base_aes import rubric_items
    out={}
    for pid in sorted(meta):
        if str(pid)==str(exclude_prompt):continue
        items=rubric_items(meta,pid,trait,field)
        if items:
            out[pid]=[tokenizer.encode(f'Trait: {trait.replace("_"," ")}. Criteria: {txt}',
                         add_special_tokens=False,truncation=True,max_length=budget) for _,txt in items]
    return out
