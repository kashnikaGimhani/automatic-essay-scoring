#!/usr/bin/env python3
"""Inference-only evidence-adapter diagnostics for Model C1.
Requires the project's utils.py as the parent folder's utils.py (or on PYTHONPATH).
Loads original base and optionally LoRA checkpoints; NEVER optimizes or adapts.
"""
import os, sys, json, argparse, math, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm
from base_aes import EssayOnlyScorer, RubricEssayDataset, ARCH, forward_batch
from utils import (normalize_prompt_id,build_score_ranges_from_hardcoded,
  build_global_trait_fallback,build_prompt_text_map,get_range_for_trait,load_json,
  denormalize_score,round_to_step)


def args_parser():
 p=argparse.ArgumentParser(description='Test-only Model C1 adapter and prediction diagnostics')
 p.add_argument('--data_path',required=True);p.add_argument('--prompt_meta_json',required=True)
 p.add_argument('--output_dir',required=True);p.add_argument('--base_root',required=True)
 p.add_argument('--heldout_prompt',default='2');p.add_argument('--trait',default='organization')
 p.add_argument('--seeds',default='12,22,32,42,52')
 p.add_argument('--test_path',default='',help='Optional fixed test.tsv; otherwise uses heldout prompt in data_path')
 p.add_argument('--checkpoint_dir',default='',help='Single base checkpoint directory, overrides base_root/seed paths')
 p.add_argument('--adapted_root',default='',help='Optional saved adaptation output root (e.g. outputs_single_trait_lora_v5/run_30_crossed)')
 p.add_argument('--adapted_run',default='',help='Optional explicit run folder under heldout_<prompt>')
 p.add_argument('--fewshot_sizes',default='8,64',help='Existing K checkpoints to inspect, not train')
 p.add_argument('--max_adapted_runs',type=int,default=0,help='0=all matching existing runs')
 p.add_argument('--eval_batch_size',type=int,default=2);p.add_argument('--num_workers',type=int,default=0)
 p.add_argument('--max_essays',type=int,default=0);p.add_argument('--token_top_k',type=int,default=12)
 p.add_argument('--round_step',type=float,default=1.);p.add_argument('--id_col',default='essay_id')
 p.add_argument('--prompt_col',default='essay_set');p.add_argument('--text_col',default='essay')
 p.add_argument('--sep',default='\t');p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
 p.add_argument('--skip_reference_check',action='store_true')
 return p.parse_args()


def safe_cos(x,y,dim=-1):return F.cosine_similarity(x,y,dim=dim,eps=1e-8)
def stats(x):
 a=np.asarray(x,dtype=float);a=a[np.isfinite(a)]
 return {'mean':float(a.mean()) if len(a) else np.nan,'sd':float(a.std()) if len(a) else np.nan}
def metrics(df, col, gold='gold'):
 g=df[[gold,col]].dropna()
 if len(g)==0:return {'n':0,'qwk':np.nan,'rmse':np.nan,'mae':np.nan,'exact':np.nan,'within_one':np.nan,'bias':np.nan}
 y=g[gold].to_numpy(dtype=float);p=g[col].to_numpy(dtype=float)
 try: q=float(cohen_kappa_score(y,p,weights='quadratic')) if len(np.unique(y))>1 else np.nan
 except Exception:q=np.nan
 return {'n':len(y),'qwk':q,'rmse':float(np.sqrt(np.mean((p-y)**2))),
   'mae':float(np.mean(np.abs(p-y))),'exact':float(np.mean(y==p)),
   'within_one':float(np.mean(np.abs(y-p)<=1.000001)), 'bias':float(np.mean(p-y))}


def load_model(ckdir,device,trait,adapted_path=''):
 cp=Path(ckdir)/'best_model.pt'
 if not cp.is_file():raise FileNotFoundError(cp)
 ck=torch.load(cp,map_location='cpu',weights_only=False)
 if ck.get('model_architecture')!=ARCH or ck.get('trait')!=trait:raise ValueError(f'Wrong architecture/trait in {cp}')
 m=EssayOnlyScorer(ck['essay_model_name'],ck.get('dropout',.1),ck['rubric_model_name'],
    ck['cross_attn_heads'],ck['freeze_rubric_encoder'],ck.get('prior_sigma',.18),
    ck.get('adapter_bottleneck',64),ck.get('adapter_dropout',.1),ck.get('adapter_scale_init',.1))
 m.load_state_dict(ck['model_state_dict'],strict=True)
 if adapted_path:
  from peft import LoraConfig,TaskType,get_peft_model
  config_path=Path(adapted_path).parent/'run_config.json'
  # PEFT LoRA parameters saved in training checkpoint, infer rank and scale from original shell defaults.
  d=torch.load(adapted_path,map_location='cpu',weights_only=False)
  sd=d['trainable_state_dict'];names=[k for k in sd if 'lora_A.' in k]
  if not names:raise ValueError(f'No LoRA A weights in {adapted_path}')
  rank=int(sd[names[0]].shape[0]); mods=[]
  for name in names:
   parts=name.split('.')
   if 'lora_A' in parts:
    mods.append(parts[parts.index('lora_A')-1])
  mods=sorted(set(mods))
  # Original adaptation script defaults: alpha=16; can be overridden via env for different jobs.
  alpha=int(os.environ.get('C1_LORA_ALPHA','16'))
  lc=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,r=rank,lora_alpha=alpha,
     lora_dropout=0.1,target_modules=mods,bias='none')
  m.essay_encoder=get_peft_model(m.essay_encoder,lc)
  incompatible=m.load_state_dict(sd,strict=False)
  unexpected=incompatible.unexpected_keys
  if unexpected:raise ValueError(f'Unexpected adapted state keys: {unexpected[:8]}')
  # Verify all expected trainable saved keys actually loaded.
  absent=[k for k in sd if k not in m.state_dict()]
  if absent:raise ValueError(f'Missing adapted state keys {absent[:8]}')
 m.to(device).eval()
 return m,ck

@torch.inference_mode()
def analyze_batch(m,b,device,ck,tokenizer,top_k):
 """Compute original and counterfactual without-adapter forward paths using identical frozen weights."""
 ids=b['input_ids'].to(device);am=b['attention_mask'].to(device)
 ri=b['rubric_ids'].to(device);rm=b['rubric_mask'].to(device)
 valid=b['candidate_mask'].to(device).bool(); levels=b['candidate_values'].to(device).float()
 B,L,R=ri.shape
 tokens=m.essay_encoder(input_ids=ids,attention_mask=am).last_hidden_state
 adapted=m.criterion_adapter(tokens)
 diff=adapted-tokens
 mask=am.bool();T=mask.sum(-1).clamp(min=1)
 pooled=(tokens*mask.unsqueeze(-1)).sum(1)/T.unsqueeze(-1)
 base=m.regression_head(pooled).squeeze(-1)
 # Rubric cache de-duplication as in base_aes; supports differing rubrics by essay.
 flatids=ri.reshape(-1,R);flatmask=rm.reshape(-1,R)
 uniq,inv=torch.unique(torch.cat([flatids,flatmask],-1),dim=0,return_inverse=True)
 enc=m.rubric_encoder(input_ids=uniq[:,:R],attention_mask=uniq[:,R:]).last_hidden_state
 rubric=m.rubric_projection(enc[inv].reshape(B,L,R,-1))
 q=rubric.reshape(B*L,R,-1); qmask=rm.reshape(B*L,R).bool()
 rubric_pool=(rubric*rm.unsqueeze(-1)).sum(2)/rm.sum(2).clamp(min=1).unsqueeze(-1)
 gate=float(torch.sigmoid(m.fusion_gate))
 cond={}; attn={}
 for mode,tok in [('normal',adapted),('no_adapter',tokens)]:
  kv=tok.unsqueeze(1).expand(-1,L,-1,-1).reshape(B*L,tokens.shape[1],-1)
  km=(~mask).unsqueeze(1).expand(-1,L,-1).reshape(B*L,-1)
  evidence,weights=m.cross_attention(q,kv,kv,key_padding_mask=km,need_weights=True,average_attn_weights=True)
  a=m.attention_pool(torch.tanh(evidence)).squeeze(-1).float().masked_fill(~qmask,-1e4).softmax(-1)
  ep=(a.unsqueeze(-1)*evidence).sum(1).reshape(B,L,-1)
  relation=torch.cat([ep,rubric_pool,ep*rubric_pool,torch.abs(ep-rubric_pool)],-1)
  logits=m.relationship_head(relation).squeeze(-1).float().masked_fill(~valid,-1e4)
  prior=(-.5*((levels-base[:,None].float())/m.prior_sigma)**2).masked_fill(~valid,-1e4)
  centered=logits.masked_fill(~valid,0)
  centered=centered-centered.sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp(min=1)
  posterior=(prior+gate*centered).masked_fill(~valid,-1e4).softmax(-1)
  prior_post=prior.softmax(-1)
  rubric_only=(gate*centered).masked_fill(~valid,-1e4).softmax(-1)
  pred=(posterior*levels).sum(-1)
  cond[mode]={'logits':logits,'posterior':posterior,'pred':pred,'rubric_only':(rubric_only*levels).sum(-1),
              'prior_only':(prior_post*levels).sum(-1),'match_level':levels.gather(1,logits.argmax(-1)[:,None]).squeeze(-1),
              'evidence':ep,'match_prob':logits.softmax(-1)}
  # attention returned [B*L,R,T]; combine through rubric token pooling; not faithful sentence evidence.
  token_imp=(a.unsqueeze(-1)*weights).sum(1).reshape(B,L,-1)
  attn[mode]=token_imp
 # Diagnostics per essay and per score level.
 essay_rows=[];lev_rows=[];tok_rows=[];rep_rows=[]
 for i in range(B):
  n=int(valid[i].sum());n_token=int(mask[i].sum());ix=int(b['idx'][i])
  if n<2:continue
  rid=b['input_ids'][i,:n_token].tolist();tstrings=tokenizer.convert_ids_to_tokens(rid)
  d=diff[i,:n_token];orig=tokens[i,:n_token];adapt=adapted[i,:n_token]
  dnorm=d.float().norm(dim=-1);onorm=orig.float().norm(dim=-1)
  cosine=safe_cos(orig.float(),adapt.float())
  raw_cos=safe_cos(orig.float().mean(0),adapt.float().mean(0),dim=0)
  row={'idx':ix,'base_norm':float(base[i]),'fusion_gate':gate,
       'adapter_scale':float(m.criterion_adapter.scale),
       'adapter_mean_relative_change':float((dnorm/(onorm+1e-8)).mean()),
       'adapter_mean_delta_norm':float(dnorm.mean()),
       'adapter_mean_cosine_before_after':float(cosine.mean()),
       'adapter_mean_pool_cosine':float(raw_cos),
       'adapter_change_cv':float(dnorm.std(unbiased=False)/(dnorm.mean()+1e-8)),
       'adapter_token_count':n_token}
  for mode in cond:
   c=cond[mode];p=c['posterior'][i,:n].float();mprob=c['match_prob'][i,:n].float()
   row.update({f'{mode}_final_norm':float(c['pred'][i]),
     f'{mode}_prior_only_norm':float(c['prior_only'][i]),
     f'{mode}_rubric_only_norm':float(c['rubric_only'][i]),
     f'{mode}_match_level_norm':float(c['match_level'][i]),
     f'{mode}_match_top_prob':float(mprob.max()),
     f'{mode}_posterior_top_prob':float(p.max()),
     f'{mode}_posterior_entropy':float(-(p*p.clamp_min(1e-12).log()).sum()),
     f'{mode}_match_entropy':float(-(mprob*mprob.clamp_min(1e-12).log()).sum())})
  row['adapter_final_change_norm']=row['normal_final_norm']-row['no_adapter_final_norm']
  row['adapter_matching_rank_changed']=int(cond['normal']['logits'][i,:n].argmax()!=cond['no_adapter']['logits'][i,:n].argmax())
  essay_rows.append(row)
  # Save per level representation geometry and score-dependent attention properties.
  for j in range(n):
   rv=rubric_pool[i,j].float();ev=cond['normal']['evidence'][i,j].float()
   ev0=cond['no_adapter']['evidence'][i,j].float()
   a=attn['normal'][i,j,:n_token].float();a0=attn['no_adapter'][i,j,:n_token].float()
   a=a/a.sum().clamp_min(1e-12);a0=a0/a0.sum().clamp_min(1e-12)
   lev_rows.append({'idx':ix,'level_index':j,'level_norm':float(levels[i,j]),
    'normal_matching_logit':float(cond['normal']['logits'][i,j]),
    'no_adapter_matching_logit':float(cond['no_adapter']['logits'][i,j]),
    'normal_matching_prob':float(cond['normal']['match_prob'][i,j]),
    'no_adapter_matching_prob':float(cond['no_adapter']['match_prob'][i,j]),
    'normal_posterior':float(cond['normal']['posterior'][i,j]),
    'no_adapter_posterior':float(cond['no_adapter']['posterior'][i,j]),
    'normal_ev_rubric_cos':float(safe_cos(ev,rv,dim=0)),
    'no_adapter_ev_rubric_cos':float(safe_cos(ev0,rv,dim=0)),
    'ev_before_after_cos':float(safe_cos(ev0,ev,dim=0)),
    'evidence_delta_norm':float((ev-ev0).norm()),
    'attention_top5_mass':float(a.topk(min(5,n_token)).values.sum()),
    'attention_entropy':float(-(a*a.clamp_min(1e-12).log()).sum()),
    'attention_change_l1':float((a-a0).abs().sum()),
    'attention_before_after_cos':float(safe_cos(a,a0,dim=0))})
   for t in a.topk(min(top_k,n_token)).indices.tolist():
    tok_rows.append({'idx':ix,'level_index':j,'level_norm':float(levels[i,j]),
        'token_index':t,'token':tstrings[t],'attention_weight':float(a[t]),
        'attention_weight_no_adapter':float(a0[t]),'adapter_delta_norm':float(dnorm[t]),
        'adapter_relative_delta':float(dnorm[t]/(onorm[t]+1e-8))})
  for j in range(n):
   for k in range(j+1,n):
    rep_rows.append({'idx':ix,'level_i':j,'level_j':k,
      'distance_levels':float((levels[i,j]-levels[i,k]).abs()),
      'normal_evidence_cos':float(safe_cos(cond['normal']['evidence'][i,j].float(),cond['normal']['evidence'][i,k].float(),dim=0)),
      'no_adapter_evidence_cos':float(safe_cos(cond['no_adapter']['evidence'][i,j].float(),cond['no_adapter']['evidence'][i,k].float(),dim=0)),
      'rubric_cos':float(safe_cos(rubric_pool[i,j].float(),rubric_pool[i,k].float(),dim=0))})
 return essay_rows,lev_rows,tok_rows,rep_rows,cond


def run_checkpoint(m,ck,df,meta,args,device,outdir,full):
 os.makedirs(outdir,exist_ok=True)
 tok=AutoTokenizer.from_pretrained(str(Path(ck['_checkpoint_dir'])),use_fast=True)
 rtok=AutoTokenizer.from_pretrained(str(Path(ck['_checkpoint_dir'])/'rubric_tokenizer'),use_fast=True)
 ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[args.trait]);prompts=build_prompt_text_map()
 kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,
     prompt_text_map=prompts,score_ranges=ranges,global_trait_fallback=fallback,
     max_length=ck['max_length'],include_prompt_id=ck['include_prompt_id_in_essay_encoder'],
     prompt_meta=meta,rubric_tokenizer=rtok,rubric_max_length=ck['rubric_max_length'],
     score_rubric_text_field=ck['score_rubric_text_field'])
 ds=RubricEssayDataset(df,**kw)
 loader=DataLoader(ds,batch_size=args.eval_batch_size,shuffle=False,num_workers=args.num_workers)
 er=[];lr=[];tr=[];rr=[];max_ref_diff=0
 with torch.inference_mode():
  for b in tqdm(loader,desc=Path(outdir).name,leave=False):
   e,l,t,r,c=analyze_batch(m,b,device,ck,tok,args.token_top_k)
   if not args.skip_reference_check:
    official=forward_batch(m,b,device)
    refdiff=(official['preds'].float()-c['normal']['pred'].float()).abs().max().item()
    max_ref_diff=max(max_ref_diff,refdiff)
    if refdiff>5e-5:raise RuntimeError(f'Diagnostic forward differs from original forward by {refdiff}; aborting')
   er+=e;lr+=l;tr+=t;rr+=r
 if not er:raise RuntimeError('No valid rubric examples in test')
 essays=pd.DataFrame(er);lev=pd.DataFrame(lr);tokens=pd.DataFrame(tr);pairs=pd.DataFrame(rr)
 for i,row in essays.iterrows():
  ix=int(row.idx);pid=ds.prompt_ids[ix]
  r=get_range_for_trait(ranges,pid,args.trait,fallback)
  mn,mx=float(r['min']),float(r['max']);scale=mx-mn
  essays.loc[i,'essay_id']=str(df.iloc[ix].get(args.id_col,ix))
  essays.loc[i,'prompt']=pid
  essays.loc[i,'gold']=float(df.iloc[ix][args.trait]) if pd.notna(df.iloc[ix][args.trait]) else np.nan
  essays.loc[i,'gold_norm']=float(ds.labels[ix]) if ds.label_mask[ix] else np.nan
  essays.loc[i,'num_levels']=len(ds.levels_by_prompt[pid])
  essays.loc[i,'base_raw']=mn+scale*row.base_norm
  for mode in ['normal','no_adapter']:
   for key in ['final','prior_only','rubric_only','match_level']:
    raw=mn+scale*row[f'{mode}_{key}_norm']
    essays.loc[i,f'{mode}_{key}_raw']=raw
    essays.loc[i,f'{mode}_{key}_rounded']=float(np.clip(round_to_step(raw,args.round_step),mn,mx))
  essays.loc[i,'base_rounded']=float(np.clip(round_to_step(mn+scale*row.base_norm,args.round_step),mn,mx))
  essays.loc[i,'adapter_final_change_raw']=scale*row.adapter_final_change_norm
  if np.isfinite(essays.loc[i,'gold_norm']):
   correct_level=np.argmin(np.abs(np.asarray(ds.levels_by_prompt[pid],dtype=float)-(essays.loc[i,'gold'])))
   essays.loc[i,'gold_level_index']=correct_level
 for i,row in lev.iterrows():
  pid=ds.prompt_ids[int(row.idx)];r=get_range_for_trait(ranges,pid,args.trait,fallback)
  lev.loc[i,'score_level']=r['min']+(r['max']-r['min'])*row.level_norm
  lev.loc[i,'gold']=essays.set_index('idx').loc[int(row.idx),'gold']
  lev.loc[i,'is_gold_level']=int(np.isfinite(lev.loc[i,'gold']) and abs(lev.loc[i,'score_level']-lev.loc[i,'gold'])<1e-3)
 emap=essays.set_index('idx')
 for mode in ['normal','no_adapter']:
  highest=lev.loc[lev.groupby('idx')[f'{mode}_matching_logit'].idxmax()].set_index('idx')
  essays[f'{mode}_match_correct']=[int(highest.loc[x,'is_gold_level']) if pd.notna(emap.loc[x,'gold']) else np.nan for x in essays.idx]
  essays[f'{mode}_correct_level_prob']=[float(lev[(lev.idx==x)&(lev.is_gold_level==1)][f'{mode}_matching_prob'].iloc[0]) if ((lev.idx==x)&(lev.is_gold_level==1)).any() else np.nan for x in essays.idx]
  essays[f'{mode}_gold_posterior']=[float(lev[(lev.idx==x)&(lev.is_gold_level==1)][f'{mode}_posterior'].iloc[0]) if ((lev.idx==x)&(lev.is_gold_level==1)).any() else np.nan for x in essays.idx]
  essays[f'{mode}_gold_ev_rubric_cos']=[float(lev[(lev.idx==x)&(lev.is_gold_level==1)][f'{mode}_ev_rubric_cos'].iloc[0]) if ((lev.idx==x)&(lev.is_gold_level==1)).any() else np.nan for x in essays.idx]
 essays['adapter_improves_abs_error']=((essays.normal_final_raw-essays.gold).abs()<(essays.no_adapter_final_raw-essays.gold).abs()).astype(float)
 essays['adapter_worsens_abs_error']=((essays.normal_final_raw-essays.gold).abs()>(essays.no_adapter_final_raw-essays.gold).abs()).astype(float)
 essays['adapter_improves_matching']=essays.normal_match_correct-essays.no_adapter_match_correct
 essays.to_csv(Path(outdir)/'essay_diagnostics.csv',index=False)
 lev.to_csv(Path(outdir)/'score_level_diagnostics.csv',index=False)
 tokens.to_csv(Path(outdir)/'top_attended_tokens.csv',index=False)
 pairs.to_csv(Path(outdir)/'representation_level_pairs.csv',index=False)
 summary=[]
 for label,col in [('normal_final','normal_final_rounded'),('no_adapter_final','no_adapter_final_rounded'),
  ('essay_only','base_rounded'),('prior_only','normal_prior_only_rounded'),
  ('rubric_only','normal_rubric_only_rounded'),('match_argmax','normal_match_level_rounded')]:
  summary.append({'condition':label,**metrics(essays,col)})
 pd.DataFrame(summary).to_csv(Path(outdir)/'condition_metrics.csv',index=False)
 s={'n':len(essays),'reference_forward_max_abs_diff':max_ref_diff,'adapter_scale':float(m.criterion_adapter.scale.detach()),
   'fusion_gate':float(torch.sigmoid(m.fusion_gate).detach()),
   'adapter_mean_relative_change':stats(essays.adapter_mean_relative_change)['mean'],
   'adapter_mean_cosine_before_after':stats(essays.adapter_mean_cosine_before_after)['mean'],
   'adapter_matching_rank_change_fraction':stats(essays.adapter_matching_rank_changed)['mean'],
   'adapter_improves_error_fraction':stats(essays.adapter_improves_abs_error)['mean'],
   'adapter_worsens_error_fraction':stats(essays.adapter_worsens_abs_error)['mean'],
   'normal_matching_accuracy':stats(essays.normal_match_correct)['mean'],
   'no_adapter_matching_accuracy':stats(essays.no_adapter_match_correct)['mean'],
   'normal_gold_matching_probability':stats(essays.normal_correct_level_prob)['mean'],
   'no_adapter_gold_matching_probability':stats(essays.no_adapter_correct_level_prob)['mean'],
   'normal_gold_posterior':stats(essays.normal_gold_posterior)['mean'],
   'no_adapter_gold_posterior':stats(essays.no_adapter_gold_posterior)['mean'],
   'normal_gold_evidence_rubric_cos':stats(essays.normal_gold_ev_rubric_cos)['mean'],
   'no_adapter_gold_evidence_rubric_cos':stats(essays.no_adapter_gold_ev_rubric_cos)['mean'],
   'mean_attention_change_l1':stats(lev.attention_change_l1)['mean'],
   'normal_mean_level_pair_cos':stats(pairs.normal_evidence_cos)['mean'],
   'no_adapter_mean_level_pair_cos':stats(pairs.no_adapter_evidence_cos)['mean']}
 with open(Path(outdir)/'diagnostics_summary.json','w') as f:json.dump(s,f,indent=2)
 return summary,s


def main():
 args=args_parser();torch.set_grad_enabled(False)
 device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
 os.makedirs(args.output_dir,exist_ok=True)
 full=pd.read_csv(args.data_path,sep=args.sep);full[args.prompt_col]=full[args.prompt_col].map(normalize_prompt_id)
 held=normalize_prompt_id(args.heldout_prompt)
 if args.test_path:
  test=pd.read_csv(args.test_path,sep=args.sep);test[args.prompt_col]=test[args.prompt_col].map(normalize_prompt_id)
 else:test=full[full[args.prompt_col]==held].copy()
 test=test.reset_index(drop=True)
 if args.max_essays:test=test.iloc[:args.max_essays].copy()
 if test.empty:raise ValueError('No test essays')
 if not all(x==held for x in test[args.prompt_col]):raise ValueError('Test dataset contains non-heldout prompts')
 meta=load_json(args.prompt_meta_json);meta=meta.get('prompts',meta)
 meta={normalize_prompt_id(k):v for k,v in meta.items()}
 tasks=[]
 if args.checkpoint_dir:
  tasks=[('base_custom',args.checkpoint_dir,'')]
 else:
  for s in args.seeds.split(','):
   ckdir=os.path.join(args.base_root,f'base_prompt{held}',f'seed_{s}','best_checkpoint')
   if os.path.isfile(os.path.join(ckdir,'best_model.pt')):tasks.append((f'base_seed_{s}',ckdir,''))
   else:print('MISSING BASE:',ckdir,flush=True)
 if args.adapted_root:
  runroot=Path(args.adapted_root)/f'heldout_{held}'
  runs=[runroot/args.adapted_run] if args.adapted_run else sorted(runroot.glob('run_*_B*_S*_A*'))
  if args.max_adapted_runs:runs=runs[:args.max_adapted_runs]
  for run in runs:
   bseed=run.name.split('_B')[1].split('_')[0] if '_B' in run.name else None
   if not bseed:continue
   ckdir=os.path.join(args.base_root,f'base_prompt{held}',f'seed_{bseed}','best_checkpoint')
   for k in args.fewshot_sizes.split(','):
    adapt=str(run/f'k_{k}'/'best_model_c1_trainable.pt')
    if os.path.isfile(adapt):tasks.append((f'{run.name}_k_{k}',ckdir,adapt))
 if not tasks:raise FileNotFoundError('No checkpoints found; inspect --base_root / --checkpoint_dir / --adapted_root')
 agg=[];summ=[];failed=[]
 for name,ckdir,adapt in tasks:
  try:
   print('DIAGNOSING',name,flush=True)
   m,ck=load_model(ckdir,device,args.trait,adapt)
   ck['_checkpoint_dir']=ckdir
   rows,s=run_checkpoint(m,ck,test,meta,args,device,os.path.join(args.output_dir,name),full)
   for r in rows:agg.append({'run':name,'stage':'adapted' if adapt else 'base',**r})
   summ.append({'run':name,'stage':'adapted' if adapt else 'base',**s})
   del m
   if torch.cuda.is_available():torch.cuda.empty_cache()
  except Exception as e:
   failed.append({'run':name,'error':repr(e),'traceback':traceback.format_exc()})
   print('FAILED',name,repr(e),flush=True)
 pd.DataFrame(agg).to_csv(Path(args.output_dir)/'all_condition_metrics.csv',index=False)
 pd.DataFrame(summ).to_csv(Path(args.output_dir)/'all_diagnostics_summaries.csv',index=False)
 if agg:
  g=pd.DataFrame(agg).groupby(['stage','condition'],as_index=False)
  g[['qwk','rmse','mae','exact','within_one','bias']].agg(['mean','std']).to_csv(Path(args.output_dir)/'aggregate_condition_metrics.csv')
 with open(Path(args.output_dir)/'execution_summary.json','w') as f:
  json.dump({'completed':len(summ),'failed':failed,'test_essays':len(test),'warning':'Test-only counterfactuals do not establish causal evidence validity; no weights changed.'},f,indent=2)
 print(f'Completed {len(summ)}/{len(tasks)} diagnostic checkpoints. Results: {args.output_dir}',flush=True)
 if not summ:sys.exit(1)

if __name__=='__main__':main()
