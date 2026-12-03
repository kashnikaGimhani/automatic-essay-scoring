#!/usr/bin/env python3
"""Inference-only E2 rubric-level diagnostic suite. Place beside base_aes.py/lora_adaptor.py/protocol.py.
Reads saved base + LoRA checkpoints, runs no training/adaptation, and exports per-essay,
per-level, representation, matching, prediction and across-run diagnostics.
"""
import argparse, json, math, os, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from tqdm.auto import tqdm
from base_aes import RubricLevelDataset, rubric_levels
from lora_adaptor import load_base_model, add_lora
from protocol import resolve_template_path, discover_split_runs, build_crossed_30_run_schedule
from utils import (normalize_prompt_id, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, build_prompt_text_map, get_range_for_trait, load_json)


def args_parser():
 p=argparse.ArgumentParser(description='E2 one-pass test-only representation + prediction diagnostics')
 p.add_argument('--data_path',required=True);p.add_argument('--split_root',required=True)
 p.add_argument('--base_root',required=True);p.add_argument('--adapt_root',required=True)
 p.add_argument('--prompt_meta_json',required=True);p.add_argument('--output_dir',required=True)
 p.add_argument('--trait',default='organization');p.add_argument('--heldout_prompt',default='2')
 p.add_argument('--fewshot_sizes',default='8,64');p.add_argument('--base_seeds',default='12,22,32,42,52')
 p.add_argument('--split_seeds',default='12,22,32,42,52')
 p.add_argument('--primary_adaptation_seed',type=int,default=1001)
 p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
 p.add_argument('--base_ckpt_prefix',default='base_prompt')
 p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
 p.add_argument('--test_path',default='',help='Optional shared heldout test TSV override')
 p.add_argument('--run_ids',default='all',help='Optional comma-separated run IDs, e.g. 1,2,26')
 p.add_argument('--batch_size',type=int,default=4);p.add_argument('--num_workers',type=int,default=0)
 p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
 p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
 p.add_argument('--round_step',type=float,default=1.0)
 p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
 p.add_argument('--lora_dropout',type=float,default=.1);p.add_argument('--lora_target_modules',default='query,value,key')
 p.add_argument('--lora_bias',default='none');p.add_argument('--use_rslora',action='store_true')
 p.add_argument('--use_dora',action='store_true');p.add_argument('--freeze_head',action='store_true')
 p.add_argument('--save_token_evidence',action='store_true',help='Export top tokens using attention weights (extra compute)')
 p.add_argument('--top_tokens',type=int,default=8)
 p.add_argument('--skip_existing',action='store_true')
 return p.parse_args()


def json_dump(path,obj):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w') as f:json.dump(obj,f,indent=2,allow_nan=False,default=lambda x:float(x))


def cosine_matrix(v):
 v=F.normalize(v.float(),p=2,dim=-1,eps=1e-8)
 return torch.matmul(v,v.transpose(-1,-2))

@torch.inference_mode()
def diagnostic_forward(model,b,device,attention=False):
 """Reproduces original forward exactly, exposing intermediate vectors and logits."""
 ids=b['input_ids'].to(device);am=b['attention_mask'].to(device)
 rids=b['rubric_ids'].to(device);rm=b['rubric_mask'].to(device)
 cm=b['candidate_mask'].to(device);cv=b['candidate_values'].to(device)
 essays=model.essay_encoder(input_ids=ids,attention_mask=am).last_hidden_state
 bs,c,r=rids.shape
 flat_ids=rids.reshape(bs*c,r); flat_mask=rm.reshape(bs*c,r)
 concat=torch.cat([flat_ids,flat_mask],dim=-1)
 unique,inverse=torch.unique(concat,dim=0,return_inverse=True)
 ui=unique[:,:r];um=unique[:,r:]
 encoded=model.rubric_encoder(input_ids=ui,attention_mask=um).last_hidden_state
 pooled=(encoded*um.unsqueeze(-1)).sum(1)/um.sum(1,keepdim=True).clamp(min=1)
 rubric=model.rubric_projection(pooled)[inverse].reshape(bs,c,-1)
 ev,attn=model.cross_attention(rubric,essays,essays,key_padding_mask=~am.bool(),need_weights=attention,average_attn_weights=False)
 ev=model.evidence_norm(ev)
 pair=torch.cat([rubric,ev,rubric*ev,torch.abs(rubric-ev)],dim=-1)
 logit=model.matching_head(pair).squeeze(-1).float().masked_fill(cm<.5,-1e9)
 prob=F.softmax(logit,dim=-1)*cm.float()
 prob=prob/prob.sum(-1,keepdim=True).clamp(min=1e-8)
 expectation=(prob*cv.float()).sum(-1)
 return {'rubric':rubric.cpu(),'evidence':ev.cpu(),'logits':logit.cpu(),'prob':prob.cpu(),
         'expected':expectation.cpu(),'attn':None if attn is None else attn.cpu()}


def metric(gold,pred,continuous=False):
 gold=np.asarray(gold,dtype=float);pred=np.asarray(pred,dtype=float)
 valid=np.isfinite(gold)&np.isfinite(pred);gold=gold[valid];pred=pred[valid]
 if not len(gold):return {'n':0,'rmse':None,'mae':None}
 d={'n':len(gold),'rmse':float(np.sqrt(np.mean((gold-pred)**2))),
    'mae':float(np.mean(np.abs(gold-pred)))}
 if not continuous:
  d.update({'accuracy':float(np.mean(gold==pred)),
            'within_one':float(np.mean(np.abs(gold-pred)<=1.0000001)),
            'qwk':float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(np.unique(gold))>1 else None})
 return d


def score_round(x,low,high,step):
 return float(np.clip(np.floor((x-low)/step+0.5)*step+low,low,high))


def safe_mean(values):
 a=np.asarray(values,dtype=float);return float(np.nanmean(a)) if np.any(np.isfinite(a)) else None


def inference_run(args,model,test,ds,device,run_dir,meta_info):
 loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=device.type=='cuda')
 essays=[];levels_rows=[];rep_rows=[];tokens=[]
 model.eval()
 for batch in tqdm(loader,desc=meta_info['run_name']+' k='+str(meta_info['fewshot_k']),leave=False):
  out=diagnostic_forward(model,batch,device,args.save_token_evidence)
  ids=batch['idx'].numpy().tolist();rm=batch['candidate_mask'].numpy();cv=batch['candidate_values'].numpy()
  for j,i in enumerate(ids):
   pid=ds.prompt_ids[i]; levs=ds.rubric_bank[pid];n=len(levs)
   if n<2:continue
   vals=np.array([lv for lv,_ in levs]);logit=out['logits'][j,:n].numpy();prob=out['prob'][j,:n].numpy()
   R=out['rubric'][j,:n];E=out['evidence'][j,:n]
   rcos=cosine_matrix(R).numpy();ecos=cosine_matrix(E).numpy()
   rr= get_range_for_trait(ds.score_ranges,pid,args.trait,ds.global_trait_fallback)
   low=float(rr['min']);high=float(rr['max']);expected=float(out['expected'][j])
   continuous=low+(high-low)*expected
   expected_round=score_round(continuous,low,high,args.round_step)
   argidx=int(np.argmax(prob));argval=float(vals[argidx]);gold_raw=pd.to_numeric(pd.Series([test.iloc[i][args.trait]]),errors='coerce').iloc[0]
   gold=float(gold_raw) if pd.notna(gold_raw) else np.nan
   nearest=int(np.argmin(np.abs(vals-gold))) if np.isfinite(gold) else None
   gold_in_levels=nearest is not None and abs(vals[nearest]-gold)<1e-5
   goldidx=nearest if gold_in_levels else None
   neighbor_idxs=([q for q in (goldidx-1,goldidx+1) if 0<=q<n] if goldidx is not None else [])
   nearest_neighbor=max(neighbor_idxs,key=lambda q:logit[q]) if neighbor_idxs else None
   entropy=float(-(prob*np.log(np.maximum(prob,1e-12))).sum());gap=float(np.sort(logit)[-1]-np.sort(logit)[-2])
   evidence_pair=float(np.mean([ecos[q,q+1] for q in range(n-1)]))
   rubric_pair=float(np.mean([rcos[q,q+1] for q in range(n-1)]))
   essay_id=test.iloc[i][args.id_col] if args.id_col in test.columns else i
   row={**meta_info,'idx':i,'essay_id':essay_id,'actual':gold,'expectation_raw':continuous,
      'expectation_rounded':expected_round,'argmax_score':argval,
      'argmax_vs_expected_disagree':bool(argval!=expected_round),
      'expectation_exact':bool(expected_round==gold) if np.isfinite(gold) else None,
      'argmax_exact':bool(argval==gold) if np.isfinite(gold) else None,
      'argmax_correct_expectation_wrong':bool(argval==gold and expected_round!=gold) if np.isfinite(gold) else None,
      'expectation_correct_argmax_wrong':bool(expected_round==gold and argval!=gold) if np.isfinite(gold) else None,
      'entropy':entropy,'normalized_entropy':entropy/math.log(n),'max_probability':float(prob[argidx]),
      'top2_logit_margin':gap,'gold_probability':float(prob[goldidx]) if goldidx is not None else np.nan,
      'gold_logit':float(logit[goldidx]) if goldidx is not None else np.nan,
      'gold_rank':int(1+sum(logit>logit[goldidx])) if goldidx is not None else np.nan,
      'gold_vs_best_adjacent_logit_margin':float(logit[goldidx]-logit[nearest_neighbor]) if nearest_neighbor is not None else np.nan,
      'rubric_adjacent_cos_mean':rubric_pair,'evidence_adjacent_cos_mean':evidence_pair,
      'logits_json':json.dumps(logit.tolist()),'probabilities_json':json.dumps(prob.tolist()),
      'levels_json':json.dumps(vals.tolist())}
   essays.append(row)
   for k,(score,description) in enumerate(levs):
    levels_rows.append({**meta_info,'idx':i,'essay_id':essay_id,'actual':gold,'score_level':float(score),
      'is_gold_level':bool(goldidx==k),'logit':float(logit[k]),'probability':float(prob[k]),
      'rubric_text':description,'rubric_norm':float(torch.linalg.vector_norm(R[k])),
      'evidence_norm':float(torch.linalg.vector_norm(E[k])),
      'rubric_evidence_cosine':float(F.cosine_similarity(R[k:k+1],E[k:k+1]).item())})
   for a in range(n):
    for bb in range(a+1,n):
     rep_rows.append({**meta_info,'idx':i,'essay_id':essay_id,'actual':gold,
                      'level_a':float(vals[a]),'level_b':float(vals[bb]),'distance':float(vals[bb]-vals[a]),
                      'rubric_cosine':float(rcos[a,bb]),'evidence_cosine':float(ecos[a,bb])})
   if args.save_token_evidence and out['attn'] is not None:
    a=out['attn'][j,:,:n,:].mean(dim=0).numpy()
    am=batch['attention_mask'][j].numpy();ti=batch['input_ids'][j].numpy()
    for k in range(n):
     order=np.argsort(-np.where(am==1,a[k],-1.))[:args.top_tokens]
     for rank,t in enumerate(order,1):
      tokens.append({**meta_info,'idx':i,'essay_id':essay_id,'score_level':float(vals[k]),
        'rank':rank,'token_index':int(t),'token_id':int(ti[t]),
        'token':ds_tokenizer.convert_ids_to_tokens([int(ti[t])])[0],
        'attention_weight':float(a[k,t])})
 result=pd.DataFrame(essays); levels=pd.DataFrame(levels_rows); reps=pd.DataFrame(rep_rows)
 run_dir.mkdir(parents=True,exist_ok=True)
 result.to_csv(run_dir/'per_essay_diagnostics.csv',index=False)
 levels.to_csv(run_dir/'per_level_logits_probabilities.csv',index=False)
 reps.to_csv(run_dir/'representation_pairwise_cosines.csv',index=False)
 if tokens:pd.DataFrame(tokens).to_csv(run_dir/'attention_top_tokens.csv',index=False)
 if result.empty:raise RuntimeError('No valid rubric levels for test essays')
 valid=result.dropna(subset=['actual'])
 summary={**meta_info,'n_test':len(result),'n_labeled':len(valid),
    'weighted_expectation_rounded':metric(valid.actual,valid.expectation_rounded),
    'argmax_score':metric(valid.actual,valid.argmax_score),
    'weighted_expectation_raw':metric(valid.actual,valid.expectation_raw,continuous=True),
    'argmax_correct_expectation_wrong_n':int(valid.argmax_correct_expectation_wrong.sum()),
    'expectation_correct_argmax_wrong_n':int(valid.expectation_correct_argmax_wrong.sum()),
    'argmax_vs_expectation_disagreement_rate':float(result.argmax_vs_expected_disagree.mean()),
    'mean_probability_entropy':safe_mean(result.entropy),
    'mean_normalized_entropy':safe_mean(result.normalized_entropy),
    'mean_gold_probability':safe_mean(result.gold_probability),
    'gold_top1_rate':float((valid.gold_rank==1).mean()) if len(valid) else None,
    'mean_gold_vs_adjacent_margin':safe_mean(result.gold_vs_best_adjacent_logit_margin),
    'mean_rubric_adjacent_cosine':safe_mean(result.rubric_adjacent_cos_mean),
    'mean_evidence_adjacent_cosine':safe_mean(result.evidence_adjacent_cos_mean)}
 json_dump(run_dir/'summary.json',summary)
 byscore=[]
 for score,df in valid.groupby('actual'):
  byscore.append({**meta_info,'actual':score,'n':len(df),
     'mean_raw_prediction':float(df.expectation_raw.mean()),
     'bias':float((df.expectation_raw-df.actual).mean()),
     'argmax_exact':float(df.argmax_exact.mean()),'expectation_exact':float(df.expectation_exact.mean()),
     'argmax_correct_expectation_wrong':float(df.argmax_correct_expectation_wrong.mean()),
     'mean_gold_probability':safe_mean(df.gold_probability),
     'gold_top1_rate':float((df.gold_rank==1).mean()),
     'mean_gold_adjacent_margin':safe_mean(df.gold_vs_best_adjacent_logit_margin),
     'mean_evidence_adjacent_cosine':safe_mean(df.evidence_adjacent_cos_mean)})
 pd.DataFrame(byscore).to_csv(run_dir/'by_actual_score.csv',index=False)
 return summary,pd.DataFrame(byscore),reps,levels


def plot_overviews(out,summary,by_score,reps,levels):
 try:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
 except ImportError:
  print('matplotlib unavailable; CSV and JSON diagnostics are saved');return
 if not summary.empty:
  for metric_key,label in [('weighted_expectation_rounded_qwk','Rounded expectation QWK'),('argmax_score_qwk','Argmax QWK'),
                            ('mean_evidence_adjacent_cosine','Evidence adjacent cosine'),('mean_normalized_entropy','Normalized entropy')]:
   if metric_key not in summary:continue
   g=summary.groupby('fewshot_k')[metric_key].agg(['mean','std','count']).reset_index()
   fig,ax=plt.subplots(figsize=(7,4));ax.errorbar(g.fewshot_k.astype(str),g['mean'],yerr=g['std'].fillna(0),marker='o',capsize=4)
   ax.set_xlabel('Few-shot K');ax.set_ylabel(label);ax.set_title(label+' across runs');fig.tight_layout()
   fig.savefig(out/(metric_key+'.png'),dpi=160);plt.close(fig)
 if not by_score.empty:
  g=by_score.groupby(['fewshot_k','actual']).agg(bias=('bias','mean'),gold_top1=('gold_top1_rate','mean'),
     expectation_exact=('expectation_exact','mean'),argmax_exact=('argmax_exact','mean')).reset_index()
  for col,ylabel in [('bias','Mean prediction bias'),('gold_top1','Gold level top-1 rate'),
                     ('expectation_exact','Expected score accuracy'),('argmax_exact','Argmax score accuracy')]:
   fig,ax=plt.subplots(figsize=(7,4))
   for k,df in g.groupby('fewshot_k'):ax.plot(df.actual,df[col],marker='o',label=f'K={k}')
   if col=='bias':ax.axhline(0,linestyle='--',color='gray')
   ax.set_xlabel('Actual score');ax.set_ylabel(ylabel);ax.set_title(ylabel+' by actual score');ax.legend();fig.tight_layout()
   fig.savefig(out/(col+'_by_actual.png'),dpi=160);plt.close(fig)
 if not reps.empty:
  for k,df in reps.groupby('fewshot_k'):
   for col in ['rubric_cosine','evidence_cosine']:
    tab=df.groupby(['level_a','level_b'])[col].mean().unstack()
    labels=sorted(set(df.level_a)|set(df.level_b));arr=np.eye(len(labels))
    for a in labels:
     for b in labels:
      if a==b:continue
      pair=tab.loc[a,b] if a in tab.index and b in tab.columns else (tab.loc[b,a] if b in tab.index and a in tab.columns else np.nan)
      arr[labels.index(a),labels.index(b)]=pair
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(arr,vmin=-1,vmax=1,cmap='coolwarm')
    ax.set_xticks(range(len(labels)),labels);ax.set_yticks(range(len(labels)),labels)
    ax.set_title(f'K={k}: {col}');fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(out/(f'k{k}_{col}_heatmap.png'),dpi=160);plt.close(fig)


def main():
 global ds_tokenizer
 a=args_parser();a.heldout_prompt=normalize_prompt_id(a.heldout_prompt)
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 full=pd.read_csv(a.data_path,sep=a.sep)
 full[a.prompt_col]=full[a.prompt_col].map(normalize_prompt_id)
 ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[a.trait]);prompt_map=build_prompt_text_map()
 meta=load_json(a.prompt_meta_json);meta=meta.get('prompts',meta)
 meta={normalize_prompt_id(k):v for k,v in meta.items()}
 split_dir=os.path.join(a.split_root,f'heldout_{a.heldout_prompt}')
 splits=discover_split_runs(split_dir,a.split_seeds)
 base_seeds=[int(v) for v in a.base_seeds.split(',')]
 schedule=build_crossed_30_run_schedule(splits,base_seeds,a.primary_adaptation_seed,a.repeat_adaptation_seed)
 pd.DataFrame(schedule).to_csv(out/'run_schedule.csv',index=False)
 chosen=None if a.run_ids=='all' else {int(v) for v in a.run_ids.split(',')}
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 summaries=[];by_scores=[];all_reps=[]
 for run in schedule:
  rid=int(run['run_id'])
  if chosen is not None and rid not in chosen:continue
  bs=int(run['base_seed']);ckdir=resolve_template_path(a.base_root,a.base_checkpoint_template,a.heldout_prompt,bs,a.base_ckpt_prefix)
  if not os.path.isfile(os.path.join(ckdir,'best_model.pt')):raise FileNotFoundError(ckdir)
  tok=AutoTokenizer.from_pretrained(ckdir,use_fast=True)
  rtok=AutoTokenizer.from_pretrained(os.path.join(ckdir,'rubric_tokenizer'),use_fast=True)
  ds_tokenizer=tok
  path=a.test_path or run['test_path'];test=pd.read_csv(path,sep=a.sep)
  test[a.prompt_col]=test[a.prompt_col].map(normalize_prompt_id)
  if not (test[a.prompt_col]==a.heldout_prompt).all():raise ValueError('Test file contains non-heldout prompts')
  ckmeta=torch.load(os.path.join(ckdir,'best_model.pt'),map_location='cpu',weights_only=False)
  kw=dict(tokenizer=tok,trait=a.trait,prompt_col=a.prompt_col,text_col=a.text_col,prompt_text_map=prompt_map,
    score_ranges=ranges,global_trait_fallback=fallback,max_length=int(ckmeta['max_length']),
    include_prompt_id=bool(ckmeta['include_prompt_id_in_essay_encoder']),prompt_meta=meta,
    rubric_tokenizer=rtok,rubric_max_length=int(ckmeta['rubric_max_length']),
    score_rubric_text_field=ckmeta['score_rubric_text_field'])
  dataset=RubricLevelDataset(test,**kw)
  for k in [int(v) for v in a.fewshot_sizes.split(',')]:
   root=Path(a.adapt_root)/f'heldout_{a.heldout_prompt}'/run['run_name']/f'k_{k}'
   adapt=root/'best_e2_trainable.pt'
   if not adapt.exists():
    print(f'SKIP missing adapted checkpoint: {adapt}',flush=True);continue
   run_out=out/f'k_{k}'/run['run_name']
   if a.skip_existing and (run_out/'summary.json').exists():
    with open(run_out/'summary.json') as f:summaries.append(json.load(f))
    by_scores.append(pd.read_csv(run_out/'by_actual_score.csv'))
    all_reps.append(pd.read_csv(run_out/'representation_pairwise_cosines.csv'))
    continue
   model,_=load_base_model(ckdir,device,a.trait)
   model=add_lora(model,a)
   saved=torch.load(adapt,map_location='cpu',weights_only=False)
   state=saved['trainable_state_dict']
   expected={n for n,p in model.named_parameters() if p.requires_grad}
   if set(state)!=expected:
    raise RuntimeError(f'Checkpoint/config mismatch for {adapt}: missing={sorted(expected-set(state))[:8]}; unexpected={sorted(set(state)-expected)[:8]}. Check LoRA config flags.')
   model.load_state_dict(state,strict=False)
   model.to(device).eval()
   info={'run_id':rid,'run_name':run['run_name'],'fewshot_k':k,'base_seed':bs,'split_seed':int(run['split_seed']),
         'adaptation_seed':int(run['adaptation_seed']),'is_repeat':bool(run['is_repeat'])}
   summary,by,rep,_=inference_run(a,model,test,dataset,device,run_out,info)
   summaries.append(summary);by_scores.append(by);all_reps.append(rep)
   print(f"Finished run={rid} k={k}: expected QWK={summary['weighted_expectation_rounded']['qwk']}, argmax QWK={summary['argmax_score']['qwk']}",flush=True)
   del model;gc.collect()
   if torch.cuda.is_available():torch.cuda.empty_cache()
  del dataset
 if not summaries:raise RuntimeError('No checkpoints were processed. Check --adapt_root and run folders.')
 flat=[]
 for s in summaries:
  row={k:v for k,v in s.items() if not isinstance(v,dict)}
  for key,val in s.items():
   if isinstance(val,dict):row.update({f'{key}_{sub}':value for sub,value in val.items()})
  flat.append(row)
 summary=pd.DataFrame(flat);summary.to_csv(out/'all_runs_summary.csv',index=False)
 byscore=pd.concat(by_scores,ignore_index=True);byscore.to_csv(out/'all_runs_by_actual_score.csv',index=False)
 reps=pd.concat(all_reps,ignore_index=True);reps.to_csv(out/'all_runs_representation_pairs.csv',index=False)
 group_cols=['fewshot_k']
 numeric=summary.select_dtypes(include=[np.number]).columns.difference(['run_id','base_seed','split_seed','adaptation_seed','fewshot_k'])
 aggregate=summary.groupby(group_cols)[list(numeric)].agg(['mean','std','count'])
 aggregate.columns=['_'.join(c) for c in aggregate.columns]
 aggregate.reset_index().to_csv(out/'aggregate_by_k.csv',index=False)
 plot_overviews(out,summary,byscore,reps,None)
 print('Complete. All diagnostic files:',out,flush=True)

if __name__=='__main__':main()
