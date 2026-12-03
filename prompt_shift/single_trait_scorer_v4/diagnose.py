#!/usr/bin/env python3
"""Inference-only Model B diagnostics. No optimizer, backward, or adaptation.
Place beside base_aes.py, lora_adaptor.py, protocol.py in single_trait_scorer_v4.
Outputs per-essay, score-level, representation-pair, condition, and run-level CSVs.
"""
import argparse, json, math, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score
from base_aes import EssayOnlyScorer, RubricEssayDataset, ARCH
from utils import (normalize_prompt_id, build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, get_range_for_trait, load_json, set_seed)


def args_parse():
    p=argparse.ArgumentParser(description='Test-only diagnostics for Model B checkpoint')
    p.add_argument('--data_path',required=True)
    p.add_argument('--prompt_meta_json',required=True)
    p.add_argument('--base_root',required=True,help='e.g. outputs_single_trait_v4')
    p.add_argument('--adapt_root',default='',help='e.g. outputs_single_trait_lora_v4/run_30_crossed')
    p.add_argument('--split_root',default='',help='e.g. target_splits_v3; provides exact fixed test.tsv')
    p.add_argument('--test_path',default='',help='Override test TSV path')
    p.add_argument('--output_dir',required=True)
    p.add_argument('--heldout_prompt',default='2');p.add_argument('--trait',default='organization')
    p.add_argument('--base_seeds',default='12,22,32,42,52');p.add_argument('--fewshot_sizes',default='0,8,64')
    p.add_argument('--run_ids',default='all',help='Adaptation run IDs, e.g. 1,2 or all')
    p.add_argument('--batch_size',type=int,default=2);p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--max_essays',type=int,default=0,help='0=all, otherwise first N for debugging')
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--sigma_values',default='0.10,0.18,0.30,0.50')
    p.add_argument('--gate_values',default='0,0.12,0.5,1')
    p.add_argument('--rubric_swap',action='store_true',help='Reversed rubric descriptions; scores stay fixed')
    p.add_argument('--topk_tokens',type=int,default=6)
    p.add_argument('--device',default='auto');p.add_argument('--strict',action='store_true')
    return p.parse_args()


def metrics(gold,pred,step=1.):
    gold=np.asarray(gold,float);pred=np.asarray(pred,float)
    good=np.isfinite(gold)&np.isfinite(pred);gold=gold[good];pred=pred[good]
    if not len(gold):return {'n':0,'qwk':np.nan,'rmse':np.nan,'mae':np.nan,'accuracy':np.nan,'within_one':np.nan,'bias':np.nan}
    err=pred-gold
    return {'n':len(gold),'qwk':float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(np.unique(gold))>1 else np.nan,
            'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(np.abs(err))),
            'accuracy':float(np.mean(abs(err)<1e-6)),'within_one':float(np.mean(abs(err)<=step+1e-6)),
            'bias':float(np.mean(err))}


def cos(a,b):
    return F.cosine_similarity(a.float(),b.float(),dim=-1).detach().cpu().numpy()


def entropy(p):
    p=p.clamp_min(1e-10);return float((-p*p.log()).sum())


def make_model(ck,device):
    if ck.get('model_architecture')!=ARCH:raise ValueError('Incorrect Model B architecture')
    m=EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
                      ck['cross_attn_heads'],ck['freeze_rubric_encoder'],ck.get('prior_sigma',.18))
    m.load_state_dict(ck['model_state_dict'],strict=True)
    return m.to(device)


def adapted_model(model,path,device):
    # Important: LoRA adapters exist only after reconstructing the PEFT-wrapped encoder.
    from lora_adaptor import add_lora
    from argparse import Namespace
    # The original adaptation job uses these PEFT settings (see uploaded run script).
    cfg=Namespace(lora_r=8,lora_alpha=16,lora_dropout=.1,lora_target_modules='query,value,key',
                  lora_bias='none',use_rslora=False,use_dora=False,freeze_head=False)
    model=add_lora(model,cfg)
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('base_architecture')!=ARCH:raise ValueError('Wrong adaptation architecture')
    current=model.state_dict()
    incoming=state['trainable_state_dict']
    missing=[k for k in incoming if k not in current]
    if missing:raise ValueError(f'Adapter parameter names mismatch: {missing[:5]}')
    absent=[k for k in current if ('lora_A' in k or 'lora_B' in k) and k not in incoming]
    if absent:raise ValueError(f'Adapter missing LoRA tensors: {absent[:5]}')
    model.load_state_dict(incoming,strict=False)
    return model.to(device)


def infer(m,loader,ds,raw,ck,device,a,run):
    m.eval()
    rows=[];level_rows=[];pair_rows=[];condition_rows=[]
    captures={}
    def hook_essay(_module,_input,output):captures['essay']=output.last_hidden_state.detach()
    def hook_rubric(_module,_input,output):captures['rubric']=output.last_hidden_state.detach()
    def hook_attention(_module,_input,output):captures['evidence']=output[0].detach()
    hooks=[m.essay_encoder.register_forward_hook(hook_essay),m.rubric_encoder.register_forward_hook(hook_rubric),
           m.cross_attention.register_forward_hook(hook_attention)]
    sigma_values=[float(v) for v in a.sigma_values.split(',')]
    gate_values=[float(v) for v in a.gate_values.split(',')]
    try:
      with torch.inference_mode():
       for batch in loader:
        captures.clear()
        tensor={k:v.to(device) for k,v in batch.items() if isinstance(v,torch.Tensor)}
        out=m(tensor['input_ids'],tensor['attention_mask'],tensor['rubric_ids'],tensor['rubric_mask'],
              tensor['candidate_mask'],tensor['candidate_values'])
        B,L,R=tensor['rubric_ids'].shape
        # Hook: cross-attention output includes all rubric-level queries, in B*L order.
        essay=captures['essay'];evidence=captures['evidence'].reshape(B,L,R,-1)
        # Rubric encoder can deduplicate descriptors; reconstruct exact projected rubric representations
        # through a no-gradient encoding of the rubric inputs (does not modify model state).
        ids=tensor['rubric_ids'].reshape(-1,R);rm=tensor['rubric_mask'].reshape(-1,R)
        unique,inverse=torch.unique(torch.cat([ids,rm],dim=-1),dim=0,return_inverse=True)
        enc=m.rubric_encoder(input_ids=unique[:,:R],attention_mask=unique[:,R:]).last_hidden_state
        rubric=m.rubric_projection(enc[inverse].reshape(B,L,R,-1))
        qmask=tensor['rubric_mask'].bool();emask=tensor['attention_mask'].bool()
        pooled_e=(essay*emask.unsqueeze(-1)).sum(1)/emask.sum(1,keepdim=True).clamp_min(1)
        rubric_pool=(rubric*qmask.unsqueeze(-1)).sum(2)/qmask.sum(2,keepdim=True).clamp_min(1)
        weights=m.attention_pool(torch.tanh(evidence)).squeeze(-1).float().masked_fill(~qmask,-1e4).softmax(-1)
        evidence_pool=(weights.unsqueeze(-1)*evidence).sum(2)
        logits=out['rubric_logits'].float();valid=tensor['candidate_mask'].bool()
        p_match=logits.masked_fill(~valid,-1e4).softmax(-1)
        base=out['base_preds'].float();values=tensor['candidate_values'].float()
        centered=logits.masked_fill(~valid,0)
        centered-=centered.sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)
        gate=float(out['fusion_gate'].item());sigma=float(m.prior_sigma)
        prior=(-.5*((values-base[:,None])/sigma)**2).masked_fill(~valid,-1e4)
        prior_only=prior.softmax(-1)
        posterior=out['posterior'].float()
        # Detect hook/diagnostic inconsistencies rather than silently returning wrong analyses.
        if not torch.allclose(posterior,(prior+gate*centered).masked_fill(~valid,-1e4).softmax(-1),atol=2e-4):
            raise RuntimeError('Posterior reconstruction disagrees with checkpoint model')
        swapped=None
        if a.rubric_swap:
          # Reversal is a diagnostic intervention: swap descriptors, but keep level values fixed.
          sid=tensor['rubric_ids'].clone();sm=tensor['rubric_mask'].clone()
          for jj in range(B):
            nn=int(valid[jj].sum())
            sid[jj,:nn]=tensor['rubric_ids'][jj,:nn].flip(0)
            sm[jj,:nn]=tensor['rubric_mask'][jj,:nn].flip(0)
          swapped=m(tensor['input_ids'],tensor['attention_mask'],sid,sm,
                    tensor['candidate_mask'],tensor['candidate_values'])['preds'].float()
        for j in range(B):
          idx=int(batch['idx'][j]);pid=ds.prompt_ids[idx];n=int(valid[j].sum())
          if n<2:continue
          r=get_range_for_trait(ds.score_ranges,pid,a.trait,ds.global_trait_fallback)
          mn,mx=float(r['min']),float(r['max']);span=mx-mn
          levels=np.array(ds.levels_by_prompt[pid],float)
          gold=float(raw.iloc[idx][a.trait]) if pd.notna(raw.iloc[idx][a.trait]) else np.nan
          gold_idx=int(batch['target_index'][j]);essay_id=raw.iloc[idx][a.id_col] if a.id_col in raw else idx
          v=values[j,:n];lm=logits[j,:n];pm=p_match[j,:n];post=posterior[j,:n]
          base_raw=mn+float(base[j])*span;final_raw=mn+float(out['preds'][j])*span
          match_idx=int(lm.argmax());post_idx=int(post.argmax())
          prior_idx=int(prior[j,:n].argmax())
          order=torch.argsort(lm,descending=True).tolist()[:n]
          margin=float(lm[gold_idx]-lm[torch.arange(n,device=device)!=gold_idx].max()) if gold_idx>=0 else np.nan
          def round_score(x):return float(np.clip(round(x/a.round_step)*a.round_step,mn,mx))
          common=dict(**run,essay_id=essay_id,essay_index=idx,gold=gold)
          row={**common,'base_raw':base_raw,'final_raw':final_raw,'base_round':round_score(base_raw),
               'final_round':round_score(final_raw),'match_argmax':float(levels[match_idx]),
               'posterior_argmax':float(levels[post_idx]),'prior_argmax':float(levels[prior_idx]),
               'rubric_only_expectation':mn+float((pm*v).sum())*span,
               'prior_only_expectation':mn+float((prior_only[j,:n]*v).sum())*span,
               'match_gold_rank':order.index(gold_idx)+1 if gold_idx>=0 else np.nan,
               'match_gold_margin':margin,'match_entropy':entropy(pm),'posterior_entropy':entropy(post),
               'gate':gate,'sigma':sigma,'max_match_prob':float(pm.max()),
               'max_posterior_prob':float(post.max()),
               'base_absolute_error':abs(base_raw-gold),'final_absolute_error':abs(final_raw-gold),
               'base_round_error':abs(round_score(base_raw)-gold),
               'final_round_error':abs(round_score(final_raw)-gold)}
          rows.append(row)
          condition_preds={'base':base_raw,'final':final_raw,'rubric_only_expected':row['rubric_only_expectation'],
                            'prior_only_expected':row['prior_only_expectation'],
                            'rubric_argmax':float(levels[match_idx]),'posterior_argmax':float(levels[post_idx])}
          for sig in sigma_values:
            pr=(-.5*((v-base[j])/sig)**2)
            fused=(pr+gate*centered[j,:n]).softmax(-1)
            condition_preds[f'sigma_{sig:g}']=mn+float((fused*v).sum())*span
          for g in gate_values:
            pr=prior[j,:n]
            fused=(pr+g*centered[j,:n]).softmax(-1)
            condition_preds[f'gate_{g:g}']=mn+float((fused*v).sum())*span
          if swapped is not None:
            condition_preds['reversed_rubric_descriptions']=mn+float(swapped[j])*span
          for condition,pred in condition_preds.items():
            condition_rows.append({**common,'condition':condition,'continuous_prediction':pred,
                                   'rounded_prediction':round_score(pred)})
          norm_essay=pooled_e[j]
          for l in range(n):
            ev=evidence_pool[j,l];rb=rubric_pool[j,l]
            similarity=float(F.cosine_similarity(ev.float()[None],rb.float()[None]).item())
            sim_essay=float(F.cosine_similarity(norm_essay.float()[None],rb.float()[None]).item())
            valid_w=weights[j,l,qmask[j,l]]
            # Attention pooling weights are over RUBRIC tokens, not essay words.
            level_rows.append({**common,'level':levels[l],'is_gold_level':int(l==gold_idx),
                'is_adjacent_to_gold':int(np.isfinite(gold) and abs(levels[l]-gold)<=a.round_step+1e-6),
                'match_logit':float(lm[l]),'match_probability':float(pm[l]),
                'prior_logit':float(prior[j,l]),'posterior_probability':float(post[l]),
                'evidence_rubric_cosine':similarity,'essay_rubric_cosine':sim_essay,
                'evidence_norm':float(ev.float().norm()),'rubric_norm':float(rb.float().norm()),
                'rubric_token_pool_entropy':entropy(valid_w)})
          for l in range(n):
            for k in range(l+1,n):
              pair_rows.append({**common,'level_a':levels[l],'level_b':levels[k],
                 'score_distance':abs(levels[l]-levels[k]),
                 'rubric_cosine':float(F.cosine_similarity(rubric_pool[j,l].float()[None],rubric_pool[j,k].float()[None])),
                 'evidence_cosine':float(F.cosine_similarity(evidence_pool[j,l].float()[None],evidence_pool[j,k].float()[None])),
                 'logit_distance':abs(float(lm[l]-lm[k]))})
    finally:
      for h in hooks:h.remove()
    return pd.DataFrame(rows),pd.DataFrame(level_rows),pd.DataFrame(pair_rows),pd.DataFrame(condition_rows)


def run_diagnostics(a):
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    pid=normalize_prompt_id(a.heldout_prompt)
    df=pd.read_csv(a.data_path,sep=a.sep);df[a.prompt_col]=df[a.prompt_col].map(normalize_prompt_id)
    if a.test_path:test=pd.read_csv(a.test_path,sep=a.sep)
    elif a.split_root:test=pd.read_csv(Path(a.split_root)/f'heldout_{pid}'/'test.tsv',sep='\t')
    else:test=df.loc[df[a.prompt_col]==pid].copy()
    test[a.prompt_col]=test[a.prompt_col].map(normalize_prompt_id)
    test=test.loc[test[a.prompt_col]==pid].reset_index(drop=True)
    if a.max_essays:test=test.head(a.max_essays).copy()
    if test.empty:raise ValueError('No test data found for heldout prompt')
    if a.trait not in test:raise ValueError('Test missing trait labels')
    meta=load_json(a.prompt_meta_json);meta=meta.get('prompts',meta)
    meta={normalize_prompt_id(k):v for k,v in meta.items()}
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[a.trait])
    seeds=[int(v) for v in a.base_seeds.split(',') if v.strip()]
    ks=[int(v) for v in a.fewshot_sizes.split(',') if v.strip()]
    schedule=None
    if a.adapt_root:
        schedule_path=Path(a.adapt_root)/f'heldout_{pid}'/'run_schedule_30.csv'
        if not schedule_path.exists():raise FileNotFoundError(f'Adapted runs require {schedule_path}')
        schedule=pd.read_csv(schedule_path)
        if a.run_ids!='all':schedule=schedule[schedule['run_id'].isin([int(v) for v in a.run_ids.split(',')])]
    jobs=[]
    if 0 in ks:
        for seed in seeds:jobs.append({'stage':'zero_shot','k':0,'base_seed':seed,'run_id':0,'split_seed':np.nan,'adaptation_seed':np.nan,'adapter_path':''})
    if any(k>0 for k in ks):
        if schedule is None:raise ValueError('Adapted k requested but --adapt_root not provided')
        for _,sr in schedule.iterrows():
            for k in ks:
                if k<=0:continue
                adapter=Path(a.adapt_root)/f'heldout_{pid}'/str(sr['run_name'])/f'k_{k}'/'best_model_b_trainable.pt'
                jobs.append({'stage':'adapted','k':k,'base_seed':int(sr['base_seed']),
                             'run_id':int(sr['run_id']),'split_seed':int(sr['split_seed']),
                             'adaptation_seed':int(sr['adaptation_seed']),'adapter_path':str(adapter)})
    all_e=[];all_l=[];all_p=[];all_c=[];missing=[]
    for job in jobs:
        ckdir=Path(a.base_root)/f'base_prompt{pid}'/f'seed_{job["base_seed"]}'/'best_checkpoint'
        ckpath=ckdir/'best_model.pt'
        if not ckpath.exists() or (job['stage']=='adapted' and not Path(job['adapter_path']).exists()):
            missing.append({**job,'base_checkpoint':str(ckpath),'reason':'checkpoint missing'});continue
        try:
          print('Evaluating',job['stage'],'k',job['k'],'base seed',job['base_seed'],'run',job['run_id'],flush=True)
          ck=torch.load(ckpath,map_location='cpu',weights_only=False)
          if ck.get('trait')!=a.trait or normalize_prompt_id(ck['heldout_prompt'])!=pid:
              raise ValueError('Checkpoint trait or heldout prompt mismatch')
          tok=AutoTokenizer.from_pretrained(ckdir,use_fast=True)
          rtok=AutoTokenizer.from_pretrained(ckdir/'rubric_tokenizer',use_fast=True)
          ds=RubricEssayDataset(test,tokenizer=tok,trait=a.trait,prompt_col=a.prompt_col,text_col=a.text_col,
              prompt_text_map=build_prompt_text_map(),score_ranges=ranges,global_trait_fallback=fallback,
              max_length=ck['max_length'],include_prompt_id=ck.get('include_prompt_id_in_essay_encoder',True),
              prompt_meta=meta,rubric_tokenizer=rtok,rubric_max_length=ck['rubric_max_length'],
              score_rubric_text_field=ck['score_rubric_text_field'])
          loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers)
          model=make_model(ck,device)
          if job['stage']=='adapted':model=adapted_model(model,job['adapter_path'],device)
          label={k:v for k,v in job.items() if k!='adapter_path'}
          e,l,p,c=infer(model,loader,ds,test,ck,device,a,label)
          for frame,name in [(e,'essay'),(l,'levels'),(p,'pairs'),(c,'conditions')]:
              if not frame.empty:frame.to_csv(out/f'{name}_k{job["k"]}_base{job["base_seed"]}_run{job["run_id"]}.csv',index=False)
          all_e.append(e);all_l.append(l);all_p.append(p);all_c.append(c)
          del model
          if device.type=='cuda':torch.cuda.empty_cache()
        except Exception as ex:
          if a.strict:raise
          warnings.warn(f'Failed {job}: {ex}')
          missing.append({**job,'base_checkpoint':str(ckpath),'reason':repr(ex)})
    pd.DataFrame(missing).to_csv(out/'missing_checkpoints_or_errors.csv',index=False)
    for frames,name in [(all_e,'all_essays'),(all_l,'all_score_levels'),(all_p,'all_representation_pairs'),(all_c,'all_conditions')]:
        if frames:pd.concat(frames,ignore_index=True).to_csv(out/f'{name}.csv',index=False)
    if not all_c:raise RuntimeError('No successful runs. Inspect missing_checkpoints_or_errors.csv')
    conditions=pd.concat(all_c,ignore_index=True)
    group=['stage','k','base_seed','run_id']
    summary=[]
    for key,g in conditions.groupby(group+['condition'],dropna=False):
        info=dict(zip(group+['condition'],key));summary.append({**info,**metrics(g.gold,g.rounded_prediction,a.round_step),
                   'continuous_rmse':float(np.sqrt(np.mean((g.continuous_prediction-g.gold)**2))),
                   'continuous_mae':float(np.mean(abs(g.continuous_prediction-g.gold)))})
    s=pd.DataFrame(summary);s.to_csv(out/'condition_metrics_by_run.csv',index=False)
    by=s.groupby(['stage','k','condition'],dropna=False).agg(
        runs=('run_id','size'),mean_qwk=('qwk','mean'),sd_qwk=('qwk','std'),
        mean_rmse=('rmse','mean'),mean_accuracy=('accuracy','mean'),
        mean_continuous_rmse=('continuous_rmse','mean')).reset_index()
    by.to_csv(out/'condition_metrics_aggregate.csv',index=False)
    essays=pd.concat(all_e,ignore_index=True)
    diagnostic=essays.groupby(['stage','k','base_seed','run_id'],dropna=False).agg(
        n=('gold','size'),mean_match_gold_rank=('match_gold_rank','mean'),
        mean_match_gold_margin=('match_gold_margin','mean'),
        match_argmax_accuracy=('match_argmax',lambda x:np.nan),
        mean_match_entropy=('match_entropy','mean'),mean_posterior_entropy=('posterior_entropy','mean'),
        mean_gate=('gate','mean')).reset_index()
    diagnostic['match_argmax_accuracy']=[np.mean(g['match_argmax'].to_numpy()==g['gold'].to_numpy()) for _,g in essays.groupby(['stage','k','base_seed','run_id'],dropna=False)]
    diagnostic.to_csv(out/'matching_diagnostics_by_run.csv',index=False)
    pairs=pd.concat(all_p,ignore_index=True)
    pairs['distance_group']=np.where(pairs.score_distance<=a.round_step+1e-8,'adjacent','nonadjacent')
    pairs.groupby(['stage','k','distance_group'],dropna=False).agg(
        count=('rubric_cosine','size'),rubric_cosine_mean=('rubric_cosine','mean'),
        evidence_cosine_mean=('evidence_cosine','mean'),logit_distance_mean=('logit_distance','mean')
    ).reset_index().to_csv(out/'representation_distance_summary.csv',index=False)
    print('Saved diagnostics to',out.resolve(),flush=True)

if __name__=='__main__':
    run_diagnostics(args_parse())
