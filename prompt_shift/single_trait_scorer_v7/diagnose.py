#!/usr/bin/env python3
"""TEST-ONLY V7/V6 rubric-gated evidence adapter diagnostics.
Run from the AES_Baseline/prompt_shift project directory. Never updates weights.
Supports zero-shot and K=8/64 adapted trainable-state checkpoints in one execution.
"""
import os, sys, json, argparse, importlib.util, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score

def cli():
 p=argparse.ArgumentParser()
 for s in ('v7','v6'):
  p.add_argument('--'+s+'-module',required=True,help='Path to that version base_aes.py')
  p.add_argument('--'+s+'-root',required=True,help='base checkpoint root containing base_prompt2/seed_12/best_checkpoint')
  p.add_argument('--'+s+'-adapt-root',required=True,help='Adaptation root containing heldout_2/run_schedule_30.csv')
 p.add_argument('--data-path',required=True); p.add_argument('--prompt-meta-json',required=True)
 p.add_argument('--out-dir',default='diagnostics_v7_v6'); p.add_argument('--heldout-prompt',default='2')
 p.add_argument('--trait',default='organization'); p.add_argument('--seeds',default='12,22,32,42,52')
 p.add_argument('--batch-size',type=int,default=1); p.add_argument('--max-essays',type=int,default=0)
 p.add_argument('--stages',default='0,8,64',help='Comma-separated K values: 0,8,64')
 p.add_argument('--run-id',type=int,default=0,help='Optional specific adaptation run ID; defaults to first matched run per base seed')
 p.add_argument('--strict-checkpoints',action=argparse.BooleanOptionalAction,default=True)
 p.add_argument('--essay-id-col',default='essay_id'); p.add_argument('--text-col',default='essay')
 p.add_argument('--prompt-col',default='essay_set'); p.add_argument('--sep',default='\t')
 p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
 return p.parse_args()

def module_from_file(name,path):
 path=str(Path(path).resolve())
 spec=importlib.util.spec_from_file_location(name,path)
 mod=importlib.util.module_from_spec(spec)
 sys.path.insert(0,str(Path(path).parent))
 sys.path.insert(0,str(Path(path).parent.parent))
 spec.loader.exec_module(mod)
 return mod

def checkpoint_dir(root,prompt,seed):
 return Path(root)/f'base_prompt{prompt}'/f'seed_{seed}'/'best_checkpoint'

def load_model(mod,folder,version,device,adapted=''):
 ck=torch.load(folder/'best_model.pt',map_location='cpu',weights_only=False)
 if ck.get('trait') is None: raise ValueError('checkpoint lacks trait')
 extra=[]
 if version=='v7':
  c=ck['rubric_lora_config']
  extra=[c['r'],c['lora_alpha'],c['lora_dropout'],c['target_modules']]
 model=mod.EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
  ck['cross_attn_heads'],ck['freeze_rubric_encoder'],ck.get('prior_sigma',.18),
  ck.get('adapter_bottleneck',64),ck.get('adapter_dropout',.1),ck.get('adapter_scale_init',.1),*extra)
 model.load_state_dict(ck['model_state_dict'],strict=True)
 if adapted:
  from peft import LoraConfig,TaskType,get_peft_model
  # Match original adaptation scripts' essay LoRA targets.
  targets='query_proj,value_proj' if version=='v7' else 'query,value,key'
  cfg=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,r=8,lora_alpha=16,
     lora_dropout=.1,target_modules=targets.split(','),bias='none')
  model.essay_encoder=get_peft_model(model.essay_encoder,cfg)
  st=torch.load(adapted,map_location='cpu',weights_only=False)
  weights=st.get('trainable_state_dict',st)
  result=model.load_state_dict(weights,strict=False)
  if result.unexpected_keys: raise ValueError(f'Unexpected adapted weights: {result.unexpected_keys}')
  essay_lora=[k for k in weights if k.startswith('essay_encoder.') and 'lora_' in k]
  if not essay_lora: raise ValueError('adapted state has no essay LoRA weights')
  missing_lora=[k for k in model.state_dict() if k.startswith('essay_encoder.') and 'lora_' in k and k not in weights]
  if missing_lora: raise ValueError(f'Adapted state incomplete: missing {missing_lora[:8]}')
  if st.get('trait') != ck['trait'] or st.get('base_architecture') != ck['model_architecture']:
   raise ValueError('Adapted checkpoint architecture/trait mismatch')
 model.to(device).eval()
 for param in model.parameters():param.requires_grad_(False)
 tok=AutoTokenizer.from_pretrained(folder,use_fast=True)
 rtok=AutoTokenizer.from_pretrained(folder/'rubric_tokenizer',use_fast=True)
 return model,ck,tok,rtok

def cosine(x,y):return F.cosine_similarity(x.float(),y.float(),dim=-1)
def mean_pairs(mat):
 if mat.shape[0]<2:return float('nan'),float('nan')
 pairs=[(i,j,float(cosine(mat[i],mat[j]))) for i,j in itertools.combinations(range(len(mat)),2)]
 return float(np.mean([p[2] for p in pairs])),float(np.min([p[2] for p in pairs]))

def forward_probe(model,b,mode='normal'):
 """Reimplements original forward without gradient; same numerical equations in eval mode.
 Modes: normal, no_adapter, constant_gate, permuted_gate.
 Note: rubric encoder and all heads are kept unchanged.
 """
 essay=model.essay_encoder(input_ids=b['input_ids'],attention_mask=b['attention_mask']).last_hidden_state
 m=b['attention_mask']; pool=(essay*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp(min=1)
 base=model.regression_head(pool).squeeze(-1)
 B,L,R=b['rubric_ids'].shape
 ids=b['rubric_ids'].reshape(B*L,R); mask=b['rubric_mask'].reshape(B*L,R)
 unique,inverse=torch.unique(torch.cat([ids,mask],dim=1),dim=0,return_inverse=True)
 enc=model.rubric_encoder(input_ids=unique[:,:R],attention_mask=unique[:,R:]).last_hidden_state
 rubric=model.rubric_projection(enc[inverse].reshape(B,L,R,-1))
 rmask=b['rubric_mask'].unsqueeze(-1)
 rubpool=(rubric*rmask).sum(2)/rmask.sum(2).clamp(min=1)
 adapter=model.criterion_adapter
 hidden=adapter.dropout(F.gelu(adapter.down(essay)))
 gates=torch.sigmoid(adapter.rubric_gate(rubpool))
 if mode=='constant_gate': used_gates=gates.mean(dim=1,keepdim=True).expand_as(gates)
 elif mode=='permuted_gate': used_gates=gates.flip(dims=[1])
 else:used_gates=gates
 delta=adapter.scale*adapter.up(hidden[:,None,:,:]*used_gates[:,:,None,:])
 if mode=='no_adapter':delta=torch.zeros_like(delta)
 adapted=essay[:,None,:,:]+delta
 q=rubric.reshape(B*L,R,-1);k=adapted.reshape(B*L,essay.shape[1],-1)
 pad=(~m.bool())[:,None].expand(-1,L,-1).reshape(B*L,-1)
 evidence,_=model.cross_attention(q,k,k,key_padding_mask=pad,need_weights=False)
 qmask=b['rubric_mask'].reshape(B*L,R).bool()
 weights=model.attention_pool(torch.tanh(evidence)).squeeze(-1).float().masked_fill(~qmask,-1e4).softmax(-1)
 evid=(weights.unsqueeze(-1)*evidence).sum(1).reshape(B,L,-1)
 relation=torch.cat([evid,rubpool,evid*rubpool,torch.abs(evid-rubpool)],dim=-1)
 valid=b['candidate_mask'].bool()
 logits=model.relationship_head(relation).squeeze(-1).float().masked_fill(~valid,-1e4)
 levels=b['candidate_values'].float()
 prior=(-.5*((levels-base[:,None].float())/model.prior_sigma)**2).masked_fill(~valid,-1e4)
 centered=logits.masked_fill(~valid,0);centered=centered-centered.sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp(min=1)
 g=torch.sigmoid(model.fusion_gate)
 posterior=(prior+g*centered).masked_fill(~valid,-1e4).softmax(-1)
 pred=(posterior*levels).sum(-1)
 prior_prob=prior.softmax(-1);match_prob=logits.softmax(-1)
 return dict(base=base,pred=pred,logits=logits,posterior=posterior,prior_prob=prior_prob,
    match_prob=match_prob,rubpool=rubpool,evid=evid,essay=essay,adapted=adapted,
    gates=gates,delta=delta,hidden=hidden,gate_strength=g,prior=prior)

def make_metrics(rows):
 f=pd.DataFrame(rows);f=f[f.gold.notna()]
 if f.empty:return {'n':0}
 y=f.gold.to_numpy(float);p=f.pred_rounded.to_numpy(float)
 q=float('nan')
 if len(np.unique(y))>1:
  try:q=float(cohen_kappa_score(y,p,weights='quadratic'))
  except Exception:pass
 return {'n':len(f),'qwk':q,'rmse_rounded':float(np.sqrt(np.mean((p-y)**2))),
  'rmse_raw':float(np.sqrt(np.mean((f.pred_raw.to_numpy(float)-y)**2))),
  'exact':float(np.mean(y==p)),'within_1':float(np.mean(abs(y-p)<=1.00001)),
  'mean_signed_error':float(np.mean(p-y))}

def analyze(version,mod,root,args,full,meta,outdir,adapted_by_seed):
 from utils import build_score_ranges_from_hardcoded,build_global_trait_fallback,build_prompt_text_map,get_range_for_trait,denormalize_score,normalize_prompt_id
 ranges=build_score_ranges_from_hardcoded(); fallback=build_global_trait_fallback(full,[args.trait]);prompt_map=build_prompt_text_map()
 results=[]; levels_rows=[]; pair_rows=[]; summary=[]; variants=[]; rubric_rows=[]
 for seed in [int(v) for v in args.seeds.split(',') if v]:
  folder=checkpoint_dir(root,args.heldout_prompt,seed)
  if not (folder/'best_model.pt').exists():
   if args.strict_checkpoints:raise FileNotFoundError(folder/'best_model.pt')
   print('MISSING',version,folder,flush=True);continue
  adapted=adapted_by_seed.get(seed, '')
  model,ck,tok,rtok=load_model(mod,folder,version,args.device,adapted)
  if ck['trait']!=args.trait:raise ValueError(f'{version} checkpoint trait={ck["trait"]}')
  if str(ck['heldout_prompt'])!=str(args.heldout_prompt):raise ValueError('heldout prompt mismatch')
  if bool(ck.get('include_prompt_id_in_essay_encoder',True)) is False: include_id=False
  else:include_id=True
  test=full[full[args.prompt_col].astype(str).map(normalize_prompt_id)==normalize_prompt_id(args.heldout_prompt)].copy().reset_index(drop=True)
  if args.max_essays>0:test=test.head(args.max_essays)
  kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompt_map,
     score_ranges=ranges,global_trait_fallback=fallback,max_length=ck['max_length'],include_prompt_id=include_id,
     prompt_meta=meta,rubric_tokenizer=rtok,rubric_max_length=ck['rubric_max_length'],score_rubric_text_field=ck['score_rubric_text_field'])
  ds=mod.RubricEssayDataset(test,**kw)
  from torch.utils.data import DataLoader
  loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
  print(f'{version} seed={seed}: {len(ds)} essays',flush=True)
  all_variants={s:[] for s in ['normal','no_adapter','constant_gate','permuted_gate','prior_only','match_only','base_only']}
  for batch in loader:
   device_batch={k:(v.to(args.device) if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
   with torch.inference_mode():
    o=forward_probe(model,device_batch)
    off=forward_probe(model,device_batch,'no_adapter')
    const=forward_probe(model,device_batch,'constant_gate')
    perm=forward_probe(model,device_batch,'permuted_gate')
   for bi,idx_tensor in enumerate(batch['idx']):
    idx=int(idx_tensor); pid=ds.prompt_ids[idx];rg=get_range_for_trait(ranges,pid,args.trait,fallback)
    mn,mx=float(rg['min']),float(rg['max']);scale=mx-mn
    vals=np.array(ds.levels_by_prompt[pid]);L=len(vals)
    gold=float(test.iloc[idx][args.trait]) if pd.notna(test.iloc[idx][args.trait]) else np.nan
    eid=str(test.iloc[idx][args.essay_id_col]) if args.essay_id_col in test.columns else str(idx)
    pr={name:float(t[bi]) for name,t in [('normal',o['pred']),('no_adapter',off['pred']),('constant_gate',const['pred']),
       ('permuted_gate',perm['pred']),('prior_only',(o['prior_prob']*device_batch['candidate_values']).sum(-1)),
       ('match_only',(o['match_prob']*device_batch['candidate_values']).sum(-1)),('base_only',o['base'])]}
    for name,norm in pr.items():
     raw=mn+scale*norm;rounded=float(np.clip(np.round(raw),mn,mx))
     all_variants[name].append(dict(model=version,seed=seed,essay_id=eid,index=idx,gold=gold,
        variant=name,pred_norm=norm,pred_raw=raw,pred_rounded=rounded))
    gates=o['gates'][bi,:L].float().cpu(); delta=o['delta'][bi,:L].float().cpu()
    baseessay=o['essay'][bi].float().cpu(); adapted=o['adapted'][bi,:L].float().cpu()
    validmask=batch['attention_mask'][bi].bool().cpu();
    essaynorm=baseessay[validmask].norm(dim=-1).mean().item()
    dnorm=delta[:,validmask].norm(dim=-1).mean(dim=-1).numpy()
    gateavg=gates.mean(-1).numpy()
    gatevar=float(gates.std(dim=0).mean())
    gatepair,gatemin=mean_pairs(gates)
    delta_pool=delta[:,validmask].mean(1)
    deltacos,deltamin=mean_pairs(delta_pool)
    rubric=o['rubpool'][bi,:L].float().cpu();evidence=o['evid'][bi,:L].float().cpu()
    rcos,_=mean_pairs(rubric);ecos,_=mean_pairs(evidence)
    log=o['logits'][bi,:L].float().cpu().numpy()
    post=o['posterior'][bi,:L].float().cpu().numpy()
    match=o['match_prob'][bi,:L].float().cpu().numpy()
    prior=o['prior_prob'][bi,:L].float().cpu().numpy()
    base=float(o['base'][bi]);final=float(o['pred'][bi]);
    top_match=float(vals[np.argmax(log)]);top_post=float(vals[np.argmax(post)])
    best_dist=abs(top_match-gold) if np.isfinite(gold) else np.nan
    results.append(dict(model=version,seed=seed,essay_id=eid,index=idx,gold=gold,
      base_raw=mn+scale*base,final_raw=mn+scale*final,base_rounded=np.clip(np.round(mn+scale*base),mn,mx),
      final_rounded=np.clip(np.round(mn+scale*final),mn,mx),matching_top=top_match,
      matching_correct=float(top_match==gold) if np.isfinite(gold) else np.nan,
      matching_abs_error=best_dist,posterior_top=top_post,
      fusion_gate=float(o['gate_strength']),adapter_scale=float(model.criterion_adapter.scale),
      adapter_relative_delta=float(np.mean(dnorm)/(essaynorm+1e-8)),
      adapter_delta_norm=float(np.mean(dnorm)),gate_mean=float(np.mean(gateavg)),
      gate_level_std=gatevar,gate_pair_cos=gatepair,gate_min_pair_cos=gatemin,
      delta_pair_cos=deltacos,delta_min_pair_cos=deltamin,rubric_level_pair_cos=rcos,
      evidence_level_pair_cos=ecos,match_logit_span=float(log.max()-log.min()),
      prior_entropy=float(-(prior*np.log(prior+1e-12)).sum()),
      posterior_entropy=float(-(post*np.log(post+1e-12)).sum()),
      shift_no_adapter=float(scale*(final-float(off['pred'][bi]))),
      shift_constant_gate=float(scale*(final-float(const['pred'][bi]))),
      shift_permuted_gate=float(scale*(final-float(perm['pred'][bi])))))
    for j,level in enumerate(vals):
     levels_rows.append(dict(model=version,seed=seed,essay_id=eid,gold=gold,score_level=level,
       rubric_cos_to_evidence=float(cosine(rubric[j],evidence[j])),
       gate_mean=float(gateavg[j]),gate_std=float(gates[j].std()),
       delta_norm=float(dnorm[j]),delta_relative_norm=float(dnorm[j]/(essaynorm+1e-8)),
       logit=float(log[j]),posterior=float(post[j]),matching_probability=float(match[j]),
       prior_probability=float(prior[j]),is_gold=int(np.isfinite(gold) and level==gold)))
    for i,j in itertools.combinations(range(L),2):
     pair_rows.append(dict(model=version,seed=seed,essay_id=eid,gold=gold,
       score_a=vals[i],score_b=vals[j],score_distance=abs(vals[i]-vals[j]),
       rubric_cos=float(cosine(rubric[i],rubric[j])),gate_cos=float(cosine(gates[i],gates[j])),
       gate_l2=float(torch.linalg.vector_norm(gates[i]-gates[j])),
       delta_cos=float(cosine(delta_pool[i],delta_pool[j])),
       evidence_cos=float(cosine(evidence[i],evidence[j])),
       logit_gap=float(abs(log[i]-log[j]))))
  for name,rows in all_variants.items():
   variants.extend(rows);summary.append(dict(model=version,seed=seed,variant=name,**make_metrics(rows)))
  # Rubric-only per score-level geometric diagnostics; avoids repeated weighting by essays.
  for level,gp in pd.DataFrame(levels_rows).query('model == @version and seed == @seed').groupby('score_level'):
   rubric_rows.append(dict(model=version,seed=seed,score_level=level,gate_mean=gp.gate_mean.mean(),
       delta_relative_norm=gp.delta_relative_norm.mean(),rubric_evidence_cos=gp.rubric_cos_to_evidence.mean()))
  del model
  if torch.cuda.is_available():torch.cuda.empty_cache()
 return results,levels_rows,pair_rows,summary,variants,rubric_rows

def discover_adapted_states(root,prompt,seeds,k,run_id=0,strict=True):
 """Use protocol's 30-run schedule to locate exact base-seed/run-specific K checkpoints.
 Prefer a run with split_seed == base_seed; otherwise first available by run_id.
 One paired run per base seed is selected consistently for K=8 and K=64.
 """
 schedule_path=Path(root)/f'heldout_{prompt}'/'run_schedule_30.csv'
 if not schedule_path.is_file():
  raise FileNotFoundError(f'Missing adaptation run schedule: {schedule_path}')
 schedule=pd.read_csv(schedule_path)
 needed={'base_seed','run_name','run_id'}
 if not needed.issubset(schedule.columns):
  raise ValueError(f'{schedule_path} lacks columns {needed-set(schedule.columns)}')
 chosen={}; metadata=[]
 for seed in seeds:
  eligible=schedule[schedule.base_seed.astype(int)==seed].copy()
  if run_id:eligible=eligible[eligible.run_id.astype(int)==run_id]
  if eligible.empty:raise ValueError(f'No adaptation run for base seed {seed} in {schedule_path}')
  eligible['_match']=(eligible.split_seed.astype(int)==seed).astype(int) if 'split_seed' in eligible else 0
  eligible=eligible.sort_values(['_match','run_id'],ascending=[False,True])
  picked=None
  for _,r in eligible.iterrows():
   name=str(r.run_name)
   expected=[Path(root)/f'heldout_{prompt}'/name/f'k_{j}'/'best_model_c2_trainable.pt' for j in k if j>0]
   if all(x.is_file() for x in expected):
    picked=r;break
  if picked is None:
   message=f'No single run has all requested K checkpoints for base seed {seed}. Inspected {len(eligible)} candidates in {root}'
   if strict:raise FileNotFoundError(message)
   print('WARNING:',message,flush=True)
   continue
  name=str(picked.run_name)
  chosen[seed]={j:str(Path(root)/f'heldout_{prompt}'/name/f'k_{j}'/'best_model_c2_trainable.pt') for j in k if j>0}
  metadata.append({'base_seed':seed,'run_id':int(picked.run_id),'run_name':name,
                   'split_seed':int(picked.split_seed) if 'split_seed' in picked else None})
 return chosen,metadata

def main():
 args=cli();Path(args.out_dir).mkdir(parents=True,exist_ok=True)
 stages=[int(v) for v in args.stages.split(',') if v.strip()]
 if not stages or len(set(stages))!=len(stages) or any(k not in (0,8,64) for k in stages):
  raise ValueError('Stages must be unique and drawn from 0,8,64')
 seeds=[int(v) for v in args.seeds.split(',') if v.strip()]
 sys.path.insert(0,str(Path(args.v7_module).resolve().parent.parent))
 from utils import normalize_prompt_id
 full=pd.read_csv(args.data_path,sep=args.sep)
 full[args.prompt_col]=full[args.prompt_col].map(normalize_prompt_id)
 meta=json.loads(Path(args.prompt_meta_json).read_text());meta=meta.get('prompts',meta)
 meta={normalize_prompt_id(k):v for k,v in meta.items()}
 all_rows=[[],[],[],[],[],[]]; run_rows=[]
 adaptations={}
 if any(k>0 for k in stages):
  for version in ('v7','v6'):
   states,run_meta=discover_adapted_states(getattr(args,version+'_adapt_root'),args.heldout_prompt,seeds,stages,
       args.run_id,args.strict_checkpoints)
   adaptations[version]=states
   for r in run_meta:run_rows.append({'model':version,**r})
 for version in ('v7','v6'):
  mod=module_from_file('diagnostic_'+version,getattr(args,version+'_module'))
  for k in stages:
   state_map={seed:adaptations.get(version,{}).get(seed,{}).get(k,'') for seed in seeds} if k else {}
   if k:
    missing=[seed for seed in seeds if not state_map.get(seed)]
    if missing and args.strict_checkpoints:raise FileNotFoundError(f'No K={k} adapted states for {version} seeds {missing}')
   # Filter the seed list if nonstrict allows missing adapted runs.
   stage_args=argparse.Namespace(**vars(args))
   stage_args.seeds=','.join(str(seed) for seed in seeds if not k or state_map.get(seed))
   if not stage_args.seeds:continue
   print(f'BEGIN {version} K={k} seeds={stage_args.seeds}',flush=True)
   res=analyze(version,mod,getattr(args,version+'_root'),stage_args,full,meta,args.out_dir,state_map)
   for dest,part in zip(all_rows,res):
    for row in part:row.update(stage_k=k,stage=('zero_shot' if k==0 else f'{k}_shot'))
    dest.extend(part)
 filenames=['essay_diagnostics.csv','level_diagnostics.csv','level_pairs.csv','condition_metrics.csv',
            'all_condition_predictions.csv','rubric_level_summary.csv']
 for name,rows in zip(filenames,all_rows):pd.DataFrame(rows).to_csv(Path(args.out_dir)/name,index=False)
 essay,level,pairs,metrics,variant,rub=all_rows
 if essay:
  e=pd.DataFrame(essay)
  e.groupby(['stage_k','stage','model']).agg(n=('essay_id','size'),gate_level_std=('gate_level_std','mean'),
   gate_pair_cos=('gate_pair_cos','mean'),adapter_relative_delta=('adapter_relative_delta','mean'),
   delta_pair_cos=('delta_pair_cos','mean'),rubric_level_pair_cos=('rubric_level_pair_cos','mean'),
   evidence_level_pair_cos=('evidence_level_pair_cos','mean'),
   match_logit_span=('match_logit_span','mean'),shift_no_adapter_abs=('shift_no_adapter',lambda x:x.abs().mean()),
   fusion_gate=('fusion_gate','mean')).reset_index().to_csv(Path(args.out_dir)/'model_representation_summary.csv',index=False)
  cols=['stage_k','stage','model','seed','essay_id','gold','base_raw','final_raw','final_rounded','adapter_relative_delta','gate_level_std','match_logit_span']
  pivot=e[cols].pivot_table(index=['stage_k','stage','seed','essay_id','gold'],columns='model',values=cols[6:],aggfunc='first')
  pivot.columns=['_'.join(map(str,c)) for c in pivot.columns]
  pivot.reset_index().to_csv(Path(args.out_dir)/'paired_essay_comparison.csv',index=False)
 if pairs:
  pp=pd.DataFrame(pairs)
  pp.groupby(['stage_k','stage','model','score_distance']).agg(n=('rubric_cos','size'),
   rubric_cos=('rubric_cos','mean'),gate_cos=('gate_cos','mean'),gate_l2=('gate_l2','mean'),
   delta_cos=('delta_cos','mean'),evidence_cos=('evidence_cos','mean'),
   logit_gap=('logit_gap','mean')).reset_index().to_csv(Path(args.out_dir)/'representation_by_level_distance.csv',index=False)
 if metrics:
  met=pd.DataFrame(metrics)
  met.groupby(['stage_k','stage','model','variant']).agg(n_runs=('seed','nunique'),
   qwk_mean=('qwk','mean'),qwk_sd=('qwk','std'),rmse_mean=('rmse_rounded','mean'),
   exact_mean=('exact','mean'),within_1_mean=('within_1','mean')).reset_index().to_csv(Path(args.out_dir)/'condition_aggregate.csv',index=False)
 pd.DataFrame(run_rows).to_csv(Path(args.out_dir)/'selected_adaptation_runs.csv',index=False)
 (Path(args.out_dir)/'diagnostic_config.json').write_text(json.dumps(vars(args),indent=2))
 print('Saved zero-shot and few-shot diagnostics into',args.out_dir,flush=True)

if __name__=='__main__': main()
