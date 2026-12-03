#!/usr/bin/env python3
"""Inference-only diagnostics for E1 rubric cross-attention + gated residual fusion.
Reconstruct saved base + LoRA checkpoints, evaluate held-out essays for multiple K.
No training, adaptation, optimizer, or backward calls.
"""
import argparse, gc, json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project_dir', default='single_trait_scorer_v3')
    p.add_argument('--data_path', default='../data/asap_train_with_all_traits.tsv')
    p.add_argument('--prompt_meta_json', default='../data/asap_prompt_meta_v4.json')
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--base_root', default='outputs_single_trait_v3')
    p.add_argument('--adapt_root', default='outputs_single_trait_lora_v3/run_30_crossed')
    p.add_argument('--output_dir', default='diagnostics_residual_v3')
    p.add_argument('--heldout_prompt', default='2')
    p.add_argument('--trait', default='organization')
    p.add_argument('--k', default='8,64', help='Comma-separated few-shot K values')
    p.add_argument('--runs', default='all', help='all or comma-separated run IDs')
    p.add_argument('--stage', default='adapted', choices=['base','adapted','both'])
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--max_essays', type=int, default=0)
    p.add_argument('--top_tokens', type=int, default=8)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query,value,key')
    p.add_argument('--lora_bias', default='none')
    p.add_argument('--use_rslora', action='store_true')
    p.add_argument('--use_dora', action='store_true')
    p.add_argument('--freeze_head', action='store_true')
    p.add_argument('--allow_missing', action='store_true')
    return p.parse_args()


def cos(a, b):
    return float(F.cosine_similarity(a.reshape(1,-1).float(), b.reshape(1,-1).float()).item())


def entropy(x):
    x = x.float().clamp_min(1e-12)
    return float((-(x*x.log()).sum() / math.log(max(2,len(x)))).item())


def metric(y, raw, mn, mx):
    y=np.asarray(y,float);raw=np.asarray(raw,float)
    ok=np.isfinite(y)&np.isfinite(raw); y=y[ok];raw=raw[ok]
    if not len(y):return dict(n=0,qwk=np.nan,rmse=np.nan,mae=np.nan,accuracy=np.nan,within_one=np.nan,bias=np.nan)
    # Original project's round_to_step rounds to nearest step; np.floor(x+.5) for positive score ranges.
    rounded=np.clip(np.floor(raw+.5),mn,mx)
    q=np.nan
    if len(np.unique(y))>1:
        try:q=float(cohen_kappa_score(y,rounded,weights='quadratic'))
        except ValueError:pass
    return dict(n=len(y),qwk=q,rmse=float(np.sqrt(np.mean((rounded-y)**2))),
                mae=float(np.mean(np.abs(rounded-y))),accuracy=float(np.mean(rounded==y)),
                within_one=float(np.mean(np.abs(rounded-y)<=1)),bias=float(np.mean(raw-y)))


def write_csv(dirpath, name, rows):
    pd.DataFrame(rows).to_csv(dirpath/name, index=False)


def run_single(a, k):
    output=Path(a.output_dir)/f'k_{k}';output.mkdir(parents=True,exist_ok=True)
    project=Path(a.project_dir).resolve()
    sys.path.insert(0,str(project));sys.path.insert(0,str(project.parent))
    from base_aes import EssayOnlyScorer, RubricEssayDataset, ARCH, rubric_levels
    from lora_adaptor import add_lora
    from utils import (normalize_prompt_id,build_score_ranges_from_hardcoded,
        build_global_trait_fallback,build_prompt_text_map,load_json,get_range_for_trait,denormalize_score)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full=pd.read_csv(a.data_path,sep='\t');full['essay_set']=full['essay_set'].map(normalize_prompt_id)
    prompt=normalize_prompt_id(a.heldout_prompt)
    meta=load_json(a.prompt_meta_json);meta=meta.get('prompts',meta)
    meta={normalize_prompt_id(pid):v for pid,v in meta.items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(full,[a.trait])
    prompt_map=build_prompt_text_map()
    run_root=Path(a.adapt_root)/f'heldout_{prompt}'
    schedule_path=run_root/'run_schedule_30.csv'
    if not schedule_path.exists():raise FileNotFoundError(schedule_path)
    schedule=pd.read_csv(schedule_path)
    if a.runs!='all':
        selected={int(x.strip()) for x in a.runs.split(',')}
        schedule=schedule[schedule.run_id.isin(selected)]
    if schedule.empty:raise ValueError('Empty run schedule')
    test_path=Path(a.split_root)/f'heldout_{prompt}'/'test.tsv'
    test=pd.read_csv(test_path,sep='\t')
    if a.max_essays:test=test.iloc[:a.max_essays].copy()
    test['essay_set']=test['essay_set'].map(normalize_prompt_id)
    if not (test['essay_set']==prompt).all():raise ValueError('Test set has other prompts')
    essays=[];variants=[];pairs=[];levels_out=[];attentions=[];centroid_rows=[];issues=[]
    for _,sr in schedule.iterrows():
        rid=int(sr.run_id);bseed=int(sr.base_seed)
        stages=['base','adapted'] if a.stage=='both' else [a.stage]
        for stage in stages:
            run_name=str(sr.run_name)
            base_dir=Path(a.base_root)/f'base_prompt{prompt}'/f'seed_{bseed}'/'best_checkpoint'
            adapt_dir=run_root/run_name/f'k_{k}'
            state_file=adapt_dir/'best_e1_trainable.pt'
            tag=f'K={k} run={rid:02d} stage={stage}'
            model=None
            try:
                if not (base_dir/'best_model.pt').is_file():raise FileNotFoundError(base_dir/'best_model.pt')
                if stage=='adapted' and not state_file.is_file():raise FileNotFoundError(state_file)
                ck=torch.load(base_dir/'best_model.pt',map_location='cpu',weights_only=False)
                if ck['model_architecture']!=ARCH or ck['trait']!=a.trait:
                    raise ValueError('Incompatible architecture or trait')
                if int(ck['seed'])!=bseed or normalize_prompt_id(ck['heldout_prompt'])!=prompt:
                    raise ValueError('Base seed / heldout mismatch')
                tok=AutoTokenizer.from_pretrained(base_dir,use_fast=True)
                rtok=AutoTokenizer.from_pretrained(base_dir/'rubric_tokenizer',use_fast=True)
                ds=RubricEssayDataset(test,tokenizer=tok,trait=a.trait,prompt_col='essay_set',text_col='essay',
                    prompt_text_map=prompt_map,score_ranges=ranges,global_trait_fallback=fallback,
                    max_length=int(ck['max_length']),include_prompt_id=bool(ck['include_prompt_id_in_essay_encoder']),
                    prompt_meta=meta,rubric_tokenizer=rtok,rubric_max_length=int(ck['rubric_max_length']),
                    score_rubric_text_field=ck['score_rubric_text_field'])
                dl=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers)
                model=EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
                    ck['cross_attn_heads'],ck['freeze_rubric_encoder'])
                model.load_state_dict(ck['model_state_dict'],strict=True)
                if stage=='adapted':
                    model=add_lora(model,a)
                    saved=torch.load(state_file,map_location='cpu',weights_only=False)
                    sd=saved['trainable_state_dict']
                    missing,unexpected=model.load_state_dict(sd,strict=False)
                    if unexpected or any(x not in model.state_dict() for x in sd):
                        raise RuntimeError(f'Unexpected adapter state keys: {unexpected[:5]}')
                    if not any('lora_' in x for x in sd):raise ValueError('Adapter contains no LoRA weights')
                model=model.to(device).eval()
                print(f'[{tag}] processing {len(ds)} held-out essays',flush=True)
                h=model.essay_encoder.config.hidden_size
                local=[];rep_buckets={'essay':{},'fused':{}}
                with torch.inference_mode():
                    for batch in dl:
                        ids=batch['input_ids'].to(device); mask=batch['attention_mask'].to(device)
                        rubric_ids=batch['rubric_ids'].to(device);rubric_mask=batch['rubric_mask'].to(device)
                        cmask=batch['candidate_mask'].to(device).bool()
                        if not cmask.all(dim=1).any() and (~cmask.any(dim=1)).any():
                            raise ValueError('Missing rubrics: cannot compute diagnostic attention')
                        E_tokens=model.essay_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
                        E=(E_tokens*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
                        b,l,rl=rubric_ids.shape
                        packed=torch.cat([rubric_ids.reshape(b*l,rl),rubric_mask.reshape(b*l,rl)],dim=-1)
                        uniq,inverse=torch.unique(packed,dim=0,return_inverse=True)
                        rv=model.rubric_encoder(input_ids=uniq[:,:rl],attention_mask=uniq[:,rl:]).last_hidden_state
                        R0=(rv*uniq[:,rl:].unsqueeze(-1)).sum(1)/uniq[:,rl:].sum(1,keepdim=True).clamp(min=1)
                        R=model.rubric_projection(R0[inverse].reshape(b,l,-1))
                        Z,attn=model.cross_attention(R,E_tokens,E_tokens,key_padding_mask=~mask.bool(),
                            need_weights=True,average_attn_weights=False)
                        logits=model.attention_pool(torch.tanh(Z)).squeeze(-1).float().masked_fill(~cmask,-1e9)
                        W=torch.softmax(logits,dim=1)
                        Zv=(W.unsqueeze(-1)*Z).sum(1)
                        P=model.evidence_projection(Zv)
                        gate=torch.tanh(model.residual_gate)
                        fused=E+gate*P
                        yfull=model.regression_head(fused).squeeze(-1)
                        yzero=model.regression_head(E).squeeze(-1)
                        U=cmask.float()/cmask.sum(1,keepdim=True).clamp_min(1)
                        yuniform=model.regression_head(E+gate*model.evidence_projection((U.unsqueeze(-1)*Z).sum(1))).squeeze(-1)
                        ynoev=model.regression_head(E+gate*model.evidence_projection(torch.zeros_like(Zv))).squeeze(-1)
                        Vproj=F.linear(E_tokens,model.cross_attention.in_proj_weight[2*h:],
                                       model.cross_attention.in_proj_bias[2*h:])
                        Vmean=(Vproj*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
                        Vref=model.cross_attention.out_proj(Vmean)
                        yref=model.regression_head(E+gate*model.evidence_projection(Vref)).squeeze(-1)
                        ylevels=torch.stack([model.regression_head(E+gate*model.evidence_projection(Z[:,j])).squeeze(-1)
                                             for j in range(l)],dim=1)
                        attn=attn.mean(1)
                        for j in range(b):
                            ix=int(batch['idx'][j]);pid=ds.prompt_ids[ix]
                            minmax=get_range_for_trait(ranges,pid,a.trait,fallback)
                            mn=float(minmax['min']);mx=float(minmax['max'])
                            raw=lambda t:float(denormalize_score(float(t),mn,mx))
                            gold=float(test.iloc[ix][a.trait]) if bool(ds.label_mask[ix]) else np.nan
                            actual_levels=rubric_levels(meta,pid,a.trait,ck['score_rubric_text_field'])
                            n=int(cmask[j].sum());nums=[float(x[0]) for x in actual_levels][:n]
                            if len(nums)!=n:raise ValueError('Rubric score levels missing or misaligned')
                            weights=W[j,:n].float();rr=R[j,:n].float();zz=Z[j,:n].float()
                            ee=E[j].float();ff=fused[j].float();pp=P[j].float()
                            num_tokens=int(mask[j].sum()); tokens=tok.convert_ids_to_tokens(ids[j,:num_tokens].tolist())
                            aa=attn[j,:n,:num_tokens].float()
                            row=dict(run_id=rid,stage=stage,k=k if stage=='adapted' else 0,
                                base_seed=bseed,split_seed=int(sr.split_seed),adaptation_seed=int(sr.adaptation_seed),
                                essay_index=ix,essay_id=str(test.iloc[ix].get('essay_id',ix)),true_score=gold,
                                predicted_raw=raw(yfull[j]),zero_gate_raw=raw(yzero[j]),
                                uniform_pool_raw=raw(yuniform[j]),zero_evidence_raw=raw(ynoev[j]),
                                query_independent_raw=raw(yref[j]),gate=float(gate),
                                essay_norm=float(ee.norm()),projected_evidence_norm=float(pp.norm()),
                                gated_update_norm=float((gate*pp).norm()),
                                update_to_essay_norm=float((gate*pp).norm()/ee.norm().clamp_min(1e-8)),
                                essay_fused_cosine=cos(ee,ff),pool_entropy=entropy(weights),
                                pool_max_weight=float(weights.max()),pool_argmax_level=nums[int(weights.argmax())],
                                pool_gold_weight=float(weights[nums.index(gold)]) if gold in nums else np.nan,
                                pool_weights=json.dumps(dict(zip(map(str,nums),map(float,weights)))))
                            row['delta_from_zero_gate']=row['predicted_raw']-row['zero_gate_raw']
                            row['delta_from_uniform']=row['predicted_raw']-row['uniform_pool_raw']
                            local.append(row)
                            if np.isfinite(gold):
                                for name,emb in [('essay',ee),('fused',ff)]:
                                    rep_buckets[name].setdefault(gold,[]).append(emb.cpu().numpy())
                            srub=F.normalize(rr,dim=-1)@F.normalize(rr,dim=-1).T
                            sev=F.normalize(zz,dim=-1)@F.normalize(zz,dim=-1).T
                            for u in range(n):
                                levels_out.append(dict(run_id=rid,stage=stage,k=row['k'],essay_index=ix,
                                    true_score=gold,level=nums[u],pool_weight=float(weights[u]),
                                    individual_level_prediction=raw(ylevels[j,u]),
                                    level_evidence_to_essay_cosine=cos(zz[u],ee)))
                                top=torch.topk(aa[u],min(a.top_tokens,num_tokens))
                                attentions.append(dict(run_id=rid,stage=stage,k=row['k'],essay_index=ix,
                                    essay_id=row['essay_id'],true_score=gold,level=nums[u],
                                    top_token_positions=json.dumps(top.indices.tolist()),
                                    top_tokens=json.dumps([tokens[t] for t in top.indices.tolist()]),
                                    top_token_weights=json.dumps(top.values.tolist()),
                                    attention_entropy=entropy(aa[u])))
                                for v in range(u+1,n):
                                    au=aa[u].clamp_min(1e-12);av=aa[v].clamp_min(1e-12);am=(au+av)/2
                                    js=.5*((au*(au/am).log()).sum()+(av*(av/am).log()).sum())
                                    pairs.append(dict(run_id=rid,stage=stage,k=row['k'],essay_index=ix,
                                        true_score=gold,level_a=nums[u],level_b=nums[v],
                                        score_distance=abs(nums[u]-nums[v]),rubric_cosine=float(srub[u,v]),
                                        cross_attention_evidence_cosine=float(sev[u,v]),
                                        attention_js_divergence=float(js)))
                for repname,group in rep_buckets.items():
                    centroids={score:torch.tensor(np.stack(vecs).mean(0)) for score,vecs in group.items()}
                    for u in centroids:
                        for v in centroids:
                            if v<=u:continue
                            centroid_rows.append(dict(run_id=rid,stage=stage,k=k if stage=='adapted' else 0,
                                representation=repname,score_a=u,score_b=v,score_distance=abs(u-v),
                                centroid_cosine=cos(centroids[u],centroids[v]),n_a=len(group[u]),n_b=len(group[v])))
                local_df=pd.DataFrame(local)
                if stage=='adapted' and not a.max_essays:
                    saved_preds=adapt_dir/'final_test_predictions.csv'
                    if saved_preds.exists():
                        previous=pd.read_csv(saved_preds)
                        col=f'raw_pred_{a.trait}'
                        if col in previous and len(previous)==len(local_df):
                            error=np.nanmax(abs(previous[col].to_numpy(dtype=float)-local_df.sort_values('essay_index')['predicted_raw'].to_numpy(dtype=float)))
                            print(f'[{tag}] max reconstruction deviation: {error:.6g}',flush=True)
                            if error>0.02:raise RuntimeError(f'Checkpoint reconstruction mismatch {error:.5f}')
                # Save only validated rows from this run.
                essays.extend(local)
                y=local_df.true_score.to_numpy(float)
                mnr=float(get_range_for_trait(ranges,prompt,a.trait,fallback)['min'])
                mxr=float(get_range_for_trait(ranges,prompt,a.trait,fallback)['max'])
                for var,col in [('full','predicted_raw'),('gate_zero','zero_gate_raw'),
                                ('uniform_pool','uniform_pool_raw'),('zero_evidence','zero_evidence_raw'),
                                ('query_independent','query_independent_raw')]:
                    variants.append(dict(run_id=rid,stage=stage,k=k if stage=='adapted' else 0,
                                         variant=var,**metric(y,local_df[col],mnr,mxr)))
                for score,gg in local_df.groupby('true_score',dropna=True):
                    variants.append(dict(run_id=rid,stage=stage,k=k if stage=='adapted' else 0,
                                         variant=f'full_true_{score:g}',**metric(gg.true_score,gg.predicted_raw,mnr,mxr)))
                print(f'[{tag}] completed {len(local)} essays',flush=True)
            except Exception as exc:
                issues.append(dict(k=k,run_id=rid,stage=stage,error=str(exc)))
                print(f'[{tag}] ERROR: {exc}',flush=True)
                if not a.allow_missing:raise
            finally:
                if model is not None:del model
                gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    outputs={'essay_diagnostics.csv':essays,'run_variant_metrics.csv':variants,
             'representation_pairs.csv':pairs,'level_predictions.csv':levels_out,
             'top_attended_tokens.csv':attentions,'representation_centroid_pairs.csv':centroid_rows,
             'missing_or_failed.csv':issues}
    for name,rows in outputs.items():write_csv(output,name,rows)
    if variants:
        dd=pd.DataFrame(variants)
        agg=dd.groupby(['stage','k','variant'],dropna=False).agg(
            runs=('run_id','nunique'),mean_qwk=('qwk','mean'),sd_qwk=('qwk','std'),
            mean_rmse=('rmse','mean'),mean_accuracy=('accuracy','mean'),
            mean_within_one=('within_one','mean'),mean_bias=('bias','mean')).reset_index()
        agg.to_csv(output/'aggregate_variant_metrics.csv',index=False)
    if pairs:
        pd.DataFrame(pairs).groupby(['stage','k','score_distance'],dropna=False).agg(
            mean_rubric_cos=('rubric_cosine','mean'),mean_evidence_cos=('cross_attention_evidence_cosine','mean'),
            mean_attention_js=('attention_js_divergence','mean'),n=('essay_index','size')).reset_index().to_csv(
                output/'representation_by_level_distance.csv',index=False)
    (output/'README.txt').write_text('Inference-only diagnostics. No training/adaptation. '
        'Pooling weights are not score probabilities. Counterfactuals are not retrained baselines.\n')
    return len(essays),len(variants),len(issues)


def main():
    a=parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    ks=list(dict.fromkeys(int(x.strip()) for x in a.k.split(',') if x.strip()))
    if not ks or any(k<=0 for k in ks):raise ValueError('Specify positive K values, e.g. --k 8,64')
    report=[]
    for k in ks:
        n,v,errors=run_single(a,k)
        report.append(dict(k=k,essay_rows=n,variant_rows=v,errors=errors))
    for fname in ('essay_diagnostics.csv','run_variant_metrics.csv','aggregate_variant_metrics.csv',
                  'representation_pairs.csv','representation_by_level_distance.csv',
                  'representation_centroid_pairs.csv','level_predictions.csv',
                  'top_attended_tokens.csv','missing_or_failed.csv'):
        frames=[]
        for k in ks:
            path=out/f'k_{k}'/fname
            if path.exists():
                try:
                    frame=pd.read_csv(path)
                    if not frame.empty:frames.append(frame)
                except pd.errors.EmptyDataError:pass
        if frames:pd.concat(frames,ignore_index=True).to_csv(out/f'combined_{fname}',index=False)
    pd.DataFrame(report).to_csv(out/'execution_summary.csv',index=False)
    print('COMPLETED:',report,flush=True)
    if sum(x['essay_rows'] for x in report)==0:raise RuntimeError('No diagnostic essays processed!')


if __name__=='__main__':main()
