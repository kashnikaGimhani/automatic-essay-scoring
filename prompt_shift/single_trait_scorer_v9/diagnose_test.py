#!/usr/bin/env python3
"""Read-only test diagnostics for E1 DeBERTa essay-only / LoRA 30-run checkpoints.
NO optimizer, backward, training, fitting, or test-label-driven calibration.
Run from single_trait_scorer_v9/ beside base_aes.py, lora_adaptor.py and protocol.py.
"""
import argparse, json, os, sys, gc, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base_aes import EssayDataset
from lora_adaptor import load_base_model, add_lora
from protocol import discover_split_runs, build_crossed_30_run_schedule, resolve_template_path
from utils import (normalize_prompt_id, build_score_ranges_from_hardcoded,
    build_global_trait_fallback, build_prompt_text_map, load_json,
    get_range_for_trait, denormalize_score, round_to_step)


def args_parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data_path',required=True);p.add_argument('--split_root',required=True)
 p.add_argument('--base_root',required=True);p.add_argument('--adapt_root',required=True)
 p.add_argument('--output_dir',required=True);p.add_argument('--prompt_meta_json',default=None)
 p.add_argument('--heldout_prompt',default='2');p.add_argument('--trait',default='organization')
 p.add_argument('--fewshot_sizes',default='8,64');p.add_argument('--run_ids',default='all',help='all or comma-separated run IDs')
 p.add_argument('--base_seeds',default='12,22,32,42,52');p.add_argument('--split_seeds',default='12,22,32,42,52')
 p.add_argument('--adaptation_seed',type=int,default=1001);p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
 p.add_argument('--base_ckpt_prefix',default='base_prompt')
 p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
 p.add_argument('--max_length',type=int,default=480);p.add_argument('--eval_batch_size',type=int,default=8)
 p.add_argument('--num_workers',type=int,default=2);p.add_argument('--round_step',type=float,default=1.)
 p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
 p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
 p.add_argument('--lora_dropout',type=float,default=.1);p.add_argument('--lora_target_modules',default='query_proj,value_proj,key_proj')
 p.add_argument('--lora_bias',default='none');p.add_argument('--use_rslora',action='store_true');p.add_argument('--use_dora',action='store_true')
 p.add_argument('--freeze_head',action='store_true');p.add_argument('--skip_missing',action='store_true')
 p.add_argument('--save_embeddings',action='store_true',help='save pooled feature arrays for each run')
 return p.parse_args()


def safe_float(x):
 try:
  x=float(x)
  return x if np.isfinite(x) else None
 except (ValueError,TypeError):return None

def extract(model, ds, bs, workers, device, trait, ranges, fallback, step):
 model.eval()
 loader=DataLoader(ds,batch_size=bs,shuffle=False,num_workers=workers,pin_memory=device.type=='cuda')
 emb=[];pred=[];logits=[];head_hidden=[]
 with torch.inference_mode():
  for batch in loader:
   ids=batch['input_ids'].to(device);mask=batch['attention_mask'].to(device)
   tokens=model.essay_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
   pooled=(tokens*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
   head=model.regression_head
   # fixed architecture: LayerNorm, Dropout, Linear, GELU, Dropout, Linear, Sigmoid
   z=head[4](head[3](head[2](head[1](head[0](pooled)))) )
   logit=head[5](z).squeeze(-1)
   output=head[6](logit)
   emb.append(pooled.cpu().numpy());head_hidden.append(z.cpu().numpy())
   pred.append(output.cpu().numpy());logits.append(logit.cpu().numpy())
 E=np.concatenate(emb);Z=np.concatenate(head_hidden);P=np.concatenate(pred);L=np.concatenate(logits)
 records=[]
 for i,(pid,p) in enumerate(zip(ds.prompt_ids,P)):
  r=get_range_for_trait(ranges,pid,trait,fallback)
  lo,hi=float(r['min']),float(r['max'])
  raw=float(denormalize_score(float(p),lo,hi))
  rounded=float(np.clip(round_to_step(raw,step),lo,hi))
  valid=bool(ds.label_mask[i]);gold=float(ds.df.iloc[i][trait]) if valid else np.nan
  records.append({'row_index':i,'prompt_id':pid,'gold':gold,'pred_norm':float(p),'raw_pred':raw,
   'rounded_pred':rounded,'logit':float(L[i]),'abs_error_raw':abs(raw-gold) if valid else np.nan,
   'abs_error_rounded':abs(rounded-gold) if valid else np.nan,
   'sigmoid_derivative':float(p*(1-p))})
 return E,Z,pd.DataFrame(records)


def normalize_rows(x):
 x=np.asarray(x,dtype=np.float64)
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def representations(E,gold,stage,run_id,k,space):
 """Descriptive diagnostics only: uses test labels for reporting, NOT fitting predictions."""
 valid=np.isfinite(gold);X=normalize_rows(E[valid]);y=gold[valid]
 scores=np.sort(np.unique(y));out=[];pair_rows=[]
 centers={s:normalize_rows(X[y==s].mean(0)[None,:])[0] for s in scores}
 for s in scores:
  subset=X[y==s];center=centers[s]
  cohesion=float(np.mean(subset @ center))
  row={'run_id':run_id,'stage':stage,'k':k,'space':space,'score':s,'n':len(subset),'mean_cosine_to_own_centroid':cohesion}
  if s+1 in centers:
   row['adjacent_centroid_cosine']=float(center @ centers[s+1])
   row['adjacent_centroid_distance']=float(1-center @ centers[s+1])
  out.append(row)
 for i,a in enumerate(scores):
  for b in scores[i+1:]:
   A=X[y==a];B=X[y==b]
   sim=A@B.T
   pair_rows.append({'run_id':run_id,'stage':stage,'k':k,'space':space,'score_a':a,'score_b':b,
    'score_gap':abs(b-a),'centroid_cosine':float(centers[a]@centers[b]),
    'mean_cross_score_cosine':float(sim.mean()),'n_a':len(A),'n_b':len(B)})
 # global between/within mean pairwise cosine; ignore self comparisons and avoid giant NxN allocations
 sample=[]
 rng=np.random.default_rng(123)
 for _ in range(12000):
  ii,jj=rng.integers(len(y),size=2)
  if ii!=jj:sample.append((ii,jj))
 if sample:
  ix,jx=np.asarray(sample).T;sim=np.einsum('ij,ij->i',X[ix],X[jx])
  same=y[ix]==y[jx];gap=np.abs(y[ix]-y[jx])
  stat={'run_id':run_id,'stage':stage,'k':k,'space':space,'n':len(y),
   'same_score_pair_cosine':safe_float(sim[same].mean()) if same.any() else None,
   'different_score_pair_cosine':safe_float(sim[~same].mean()) if (~same).any() else None,
   'score_gap_vs_cosine_spearman':safe_float(spearmanr(gap,sim).statistic) if np.unique(gap).size>1 else None}
 else:stat={}
 return out,pair_rows,stat


def prediction_stats(df,run_id,k,stage):
 d=df.dropna(subset=['gold']).copy();y=d.gold.to_numpy();p=d.raw_pred.to_numpy();r=d.rounded_pred.to_numpy()
 overall={'run_id':run_id,'k':k,'stage':stage,'n':len(d),
  'mae_raw':float(np.mean(abs(p-y))),'rmse_raw':float(np.sqrt(np.mean((p-y)**2))),
  'rmse_rounded':float(np.sqrt(np.mean((r-y)**2))),
  'exact_accuracy':float(np.mean(r==y)),'within_one':float(np.mean(abs(r-y)<=1)),
  'qwk':safe_float(cohen_kappa_score(y,r,weights='quadratic')) if np.unique(y).size>1 else None,
  'pearson_raw':safe_float(np.corrcoef(y,p)[0,1]) if np.std(p)>0 and np.std(y)>0 else None,
  'spearman_raw':safe_float(spearmanr(y,p).statistic) if np.unique(y).size>1 else None,
  'prediction_range_p95_p5':float(np.percentile(p,95)-np.percentile(p,5)),
  'gold_range_p95_p5':float(np.percentile(y,95)-np.percentile(y,5)),
  'fraction_norm_below_0_05':float(np.mean(d.pred_norm<.05)),
  'fraction_norm_above_0_95':float(np.mean(d.pred_norm>.95)),
  'mean_sigmoid_derivative':float(d.sigmoid_derivative.mean())}
 groups=[]
 for s,g in d.groupby('gold'):
  gp=g.raw_pred.to_numpy();gr=g.rounded_pred.to_numpy()
  groups.append({'run_id':run_id,'stage':stage,'k':k,'score':float(s),'n':len(g),
   'mean_raw':float(gp.mean()),'sd_raw_across_essays':float(gp.std(ddof=0)),
   'bias_raw':float(gp.mean()-s),'mae_raw':float(np.mean(abs(gp-s))),
   'exact_accuracy':float(np.mean(gr==s)),
   'within_one':float(np.mean(abs(gr-s)<=1)),
   'mean_logit':float(g.logit.mean())})
 pairs=[]
 for a,b in zip(sorted(d.gold.unique())[:-1],sorted(d.gold.unique())[1:]):
  A=d.loc[d.gold==a,'raw_pred'].to_numpy();B=d.loc[d.gold==b,'raw_pred'].to_numpy()
  # Probability a higher-scored essay gets a greater prediction (ties=.5)
  concord=float(np.mean((B[:,None]>A[None,:])+0.5*(B[:,None]==A[None,:])))
  pairs.append({'run_id':run_id,'stage':stage,'k':k,'score_low':a,'score_high':b,
   'raw_mean_gap':float(B.mean()-A.mean()),'pairwise_concordance':concord,
   'standardized_gap':float((B.mean()-A.mean())/max(np.sqrt((A.var()+B.var())/2),1e-8)),
   'n_low':len(A),'n_high':len(B)})
 return overall,groups,pairs


def plot_summary(pred,group,pairs,out):
 for k in sorted(pred.k.unique(),key=lambda z:(str(z))):
  d=pred[pred.k==k];g=group[group.k==k];pr=pairs[pairs.k==k]
  fig,axes=plt.subplots(1,3,figsize=(17,4.5))
  g2=g.groupby('score').agg(gold=('score','first'),mean=('mean_raw','mean'),sd=('mean_raw','std')).reset_index(drop=True)
  axes[0].plot(g2.gold,g2.gold,'--',color='gray',label='Ideal')
  axes[0].errorbar(g2.gold,g2['mean'],yerr=g2.sd.fillna(0),fmt='o-',capsize=3,label='Runs mean ± SD')
  axes[0].set(xlabel='True score',ylabel='Mean raw prediction',title='Score compression');axes[0].legend()
  for score,values in d.groupby('gold'):
   axes[1].hist(values.raw_pred,bins=np.linspace(0.5,6.5,31),alpha=.3,density=True,label=f'Gold {score}')
  axes[1].set(xlabel='Raw predicted score',ylabel='Density',title='Prediction overlap');axes[1].legend(fontsize=7,ncol=2)
  z=pr.groupby(['score_low','score_high'])['pairwise_concordance'].mean()
  axes[2].bar([f'{int(a)}→{int(b)}' for a,b in z.index],z.to_numpy());axes[2].axhline(.5,ls='--',color='gray')
  axes[2].set(ylim=(0,1),ylabel='Pairwise concordance',title='Adjacent score ordering')
  fig.suptitle(f'E1 held-out diagnostic — {k} (runs with checkpoints)');fig.tight_layout()
  fig.savefig(out/f'prediction_diagnostics_{k}.png',dpi=160);plt.close(fig)


def save_csv(rows,path):
 pd.DataFrame(rows).to_csv(path,index=False)


def main():
 a=args_parser();o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 full=pd.read_csv(a.data_path,sep='\t');full['essay_set']=full['essay_set'].map(normalize_prompt_id)
 ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[a.trait]);prompt_map=build_prompt_text_map()
 meta=load_json(a.prompt_meta_json) if a.prompt_meta_json else {}
 meta=meta.get('prompts',meta);meta={normalize_prompt_id(k):v for k,v in meta.items()}
 split=discover_split_runs(os.path.join(a.split_root,f'heldout_{a.heldout_prompt}'),a.split_seeds)
 schedule=build_crossed_30_run_schedule(split,[int(x) for x in a.base_seeds.split(',')],a.adaptation_seed,a.repeat_adaptation_seed)
 requested={int(x) for x in a.run_ids.split(',')} if a.run_ids!='all' else None
 klist=[int(x) for x in a.fewshot_sizes.split(',')]
 pred_all=[];group_all=[];pairs_all=[];rgroup=[];rpair=[];rstats=[];metrics=[];failed=[]
 for run in schedule:
  rid=int(run['run_id'])
  if requested is not None and rid not in requested:continue
  bseed=int(run['base_seed']);ckdir=resolve_template_path(a.base_root,a.base_checkpoint_template,a.heldout_prompt,bseed,a.base_ckpt_prefix)
  run_dir=Path(a.adapt_root)/f'heldout_{a.heldout_prompt}'/run['run_name']
  # reuse fixed target test defined by split protocol (avoid evaluating few-shot/dev essays)
  test=pd.read_csv(run['test_path'],sep='\t')
  test['essay_set']=test['essay_set'].map(normalize_prompt_id)
  if not all(test.essay_set==normalize_prompt_id(a.heldout_prompt)):raise ValueError('Test file has unexpected prompt')
  for k in klist:
   st=run_dir/f'k_{k}'/'best_e1_trainable.pt'
   if not st.is_file() or not (Path(ckdir)/'best_model.pt').is_file():
    reason=f'missing checkpoint {st} or {ckdir}'
    if a.skip_missing:failed.append({'run_id':rid,'k':k,'reason':reason});print('SKIP',reason,flush=True);continue
    raise FileNotFoundError(reason)
   print(f'[TEST ONLY] run={rid}/30 k={k}',flush=True)
   model,ck=load_base_model(ckdir,device,a.trait)
   if ck.get('max_length')!=a.max_length or ck.get('include_prompt_id_in_essay_encoder')!=(not a.exclude_prompt_id_in_essay_encoder) or bool(ck.get('prompt_meta_used',False))!=bool(a.prompt_meta_json):
    raise ValueError('Tokenization differs from checkpoint settings')
   model=add_lora(model,a).to(device)
   saved=torch.load(st,map_location='cpu',weights_only=False)
   if saved.get('trait')!=a.trait or saved.get('base_architecture')!=ck['model_architecture']:
    raise ValueError('Adapted checkpoint trait or architecture mismatch')
   incompatible=model.load_state_dict(saved['trainable_state_dict'],strict=False)
   if incompatible.unexpected_keys:raise ValueError('Unexpected LoRA keys '+str(incompatible.unexpected_keys))
   required={n for n,p in model.named_parameters() if p.requires_grad}
   if not required.issubset(set(saved['trainable_state_dict'])):raise ValueError('Saved adapted checkpoint missing trainable parameters: '+str(required-set(saved['trainable_state_dict'])))
   tokenizer=AutoTokenizer.from_pretrained(ckdir,use_fast=True)
   ds=EssayDataset(test,tokenizer,a.trait,'essay_set','essay',prompt_map,ranges,fallback,a.max_length,not a.exclude_prompt_id_in_essay_encoder,meta)
   E,Z,df=extract(model,ds,a.eval_batch_size,a.num_workers,device,a.trait,ranges,fallback,a.round_step)
   df['run_id']=rid;df['k']=k;df['stage']='adapted';df['base_seed']=bseed;df['split_seed']=int(run['split_seed'])
   df['essay_id']=test['essay_id'].to_numpy() if 'essay_id' in test else np.arange(len(test))
   # Save row predictions per run and optional embeddings; no modifications to trained weights.
   dest=o/f'run_{rid:02d}'/f'k_{k}';dest.mkdir(parents=True,exist_ok=True)
   df.to_csv(dest/'predictions.csv',index=False)
   if a.save_embeddings:np.savez_compressed(dest/'representations.npz',pooled=E,pre_sigmoid_head=Z,gold=df.gold.to_numpy(),essay_id=df.essay_id.to_numpy())
   overall,g,p=prediction_stats(df,rid,k,'adapted');metrics.append(overall);group_all.extend(g);pairs_all.extend(p)
   for space,V in [('pooled_encoder',E),('penultimate_head',Z)]:
    gr,pr,stt=representations(V,df.gold.to_numpy(),'adapted',rid,k,space)
    rgroup.extend(gr);rpair.extend(pr);rstats.append(stt)
   pred_all.append(df)
   del model,E,Z,ds
   gc.collect()
   if device.type=='cuda':torch.cuda.empty_cache()
 save_csv(metrics,o/'run_metrics.csv');save_csv(group_all,o/'score_group_metrics.csv');save_csv(pairs_all,o/'adjacent_score_predictions.csv')
 save_csv(rgroup,o/'representation_by_score.csv');save_csv(rpair,o/'representation_pairwise.csv')
 save_csv(rstats,o/'representation_overall.csv');save_csv(failed,o/'missing_checkpoints.csv')
 if not pred_all:raise RuntimeError('No adapted checkpoints analyzed')
 predictions=pd.concat(pred_all,ignore_index=True)
 # For replicated test essays, these are descriptive plots, NOT independent observations.
 plot_summary(predictions,pd.DataFrame(group_all),pd.DataFrame(pairs_all),o)
 for fn,df in [('run_metrics',pd.DataFrame(metrics)),('score_group_metrics',pd.DataFrame(group_all)),
               ('adjacent_score_predictions',pd.DataFrame(pairs_all)),('representation_overall',pd.DataFrame(rstats)),
               ('representation_by_score',pd.DataFrame(rgroup))]:
  cols=['k','stage']
  numeric=[c for c in df.select_dtypes(include='number').columns if c not in ['run_id','k','score','score_a','score_b','n','n_low','n_high','score_gap']]
  if fn in ('score_group_metrics','representation_by_score'):cols+=['score']
  if fn=='representation_by_score':cols+=['space']
  if fn=='representation_overall':cols+=['space']
  if fn=='adjacent_score_predictions':cols+=['score_low','score_high']
  agg=df.groupby(cols,dropna=False)[numeric].agg(['mean','std']) if numeric else pd.DataFrame()
  if len(agg):agg.to_csv(o/f'{fn}_across_runs.csv')
 with open(o/'README_results.txt','w') as f:
  f.write('TEST ONLY: existing base and adapted checkpoints were loaded, no training, fitting, or calibration.\n')
  f.write('Pooled encoder: masked mean DeBERTa token features. Penultimate head: GELU features before final linear+sigmoid.\n')
  f.write('Centroid similarities use gold TEST labels and are DESCRIPTIVE ONLY; do NOT treat as deployable accuracy or learned classifiers.\n')
  f.write('Adjacent pairwise concordance >0.5 means the higher-scored essay tends to have a higher raw prediction.\n')
  f.write('If encoder score separation is weak: representation may limit scoring. If encoder separates but output does not: head/score mapping may be limiting. Neither proves causality.\n')
  f.write('Runs share heldout test essays; avoid treating 30*N rows as independent. Score 6 has very few essays.\n')
 print('Saved test-only diagnostics to',o,flush=True)

if __name__=='__main__':main()
