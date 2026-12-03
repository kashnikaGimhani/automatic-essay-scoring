#!/usr/bin/env python3
"""Inference-only diagnostics for single_trait_scorer_v8; V3 zero-/8-/64-shot comparison.
NO optimizer, backward, training, adaptation or checkpoint writing. Gold labels are
used for evaluation and explicitly labeled oracle counterfactuals only.
Place beside base_aes.py, lora_adaptor.py, protocol.py in single_trait_scorer_v8/.
"""
import argparse, os, sys, json, math, gc, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(HERE.parent))
import base_aes as v8
from utils import (normalize_prompt_id,build_prompt_text_map,build_score_ranges_from_hardcoded,
                   build_global_trait_fallback,get_range_for_trait,denormalize_score,
                   round_to_step,load_json)
from protocol import discover_split_runs,build_crossed_30_run_schedule


def args_parse():
 p=argparse.ArgumentParser(description='V8 testing-only representation, scoring, counterfactual diagnostics')
 p.add_argument('--data_path',required=True);p.add_argument('--prompt_meta_json',required=True)
 p.add_argument('--split_root',default='target_splits_v3')
 p.add_argument('--base_root',default='outputs_single_trait_v8')
 p.add_argument('--adapt_root',default='outputs_single_trait_lora_v8/run_30_crossed')
 p.add_argument('--output_dir',default='outputs_diagnose_v8')
 p.add_argument('--heldout_prompt',default='2');p.add_argument('--trait',default='organization')
 p.add_argument('--ks',default='0,8,64');p.add_argument('--base_seeds',default='12,22,32,42,52')
 p.add_argument('--split_seeds',default='12,22,32,42,52')
 p.add_argument('--run_ids',default='',help='Comma separated; blank = all 30 runs')
 p.add_argument('--max_runs',type=int,default=0,help='0 = all; useful for smoke test')
 p.add_argument('--batch_size',type=int,default=4);p.add_argument('--max_essays',type=int,default=0)
 p.add_argument('--max_pair_essays',type=int,default=200,help='Save per-essay level pairs for up to N essays/run')
 p.add_argument('--device',default='auto');p.add_argument('--sep',default='\t')
 p.add_argument('--prompt_col',default='essay_set');p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
 p.add_argument('--adapt_lora_targets',default='query_proj,value_proj,key_proj')
 p.add_argument('--adapt_lora_r',type=int,default=8);p.add_argument('--adapt_lora_alpha',type=int,default=16)
 p.add_argument('--adapt_lora_dropout',type=float,default=.1)
 p.add_argument('--adapt_use_rslora',action='store_true');p.add_argument('--adapt_use_dora',action='store_true')
 p.add_argument('--v3_base_root',default='',help='Optional V3 base checkpoint root')
 p.add_argument('--v3_base_py',default='',help='V3 base_aes.py path; required with v3_base_root')
 p.add_argument('--v3_adapt_root',default='',help='V3 30-run adaptation output root (required for V3 K>0)')
 p.add_argument('--v3_adapt_checkpoint',default='best_e1_trainable.pt',help='Name of the V3 adapted state in each k_N folder')
 p.add_argument('--v3_adapt_lora_targets',default='query_proj,value_proj,key_proj')
 p.add_argument('--v3_adapt_lora_r',type=int,default=8)
 p.add_argument('--v3_adapt_lora_alpha',type=int,default=16)
 p.add_argument('--v3_adapt_lora_dropout',type=float,default=.1)
 p.add_argument('--v3_adapt_use_rslora',action='store_true')
 p.add_argument('--v3_adapt_use_dora',action='store_true')
 p.add_argument('--token_probe_essays',type=int,default=0,help='If >0, save attention token concentration for first N essays/run')
 p.add_argument('--skip_missing',action='store_true',help='Skip missing checkpoints instead of raising')
 return p.parse_args()


def num(x):
 try:
  x=float(x);return x if np.isfinite(x) else np.nan
 except Exception:return np.nan

def cosine(a,b):
 a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.dot(a,b)/den) if den>1e-12 else np.nan

def ent(p):
 p=np.asarray(p,dtype=np.float64);p=p[p>0]
 return float(-(p*np.log(p)).sum()) if len(p) else np.nan

def scalar(t):return float(t.detach().float().cpu())

def decode_scores(arr,ds,idx):
 pid=ds.prompt_ids[idx]
 r=get_range_for_trait(ds.score_ranges,pid,ds.trait,ds.global_trait_fallback)
 lo,hi=float(r['min']),float(r['max'])
 z=np.asarray(arr,dtype=np.float64)
 raw=np.clip(lo+(hi-lo)*z,lo,hi)
 pred=np.clip(np.round(raw),lo,hi)  # replace with project round_to_step below
 pred=np.array([np.clip(round_to_step(float(q),1.),lo,hi) for q in raw])
 return raw,pred

def metric(y,p):
 y=np.asarray(y,float);p=np.asarray(p,float);ok=np.isfinite(y)&np.isfinite(p)
 y=y[ok];p=p[ok]
 if not len(y):return dict(n=0,qwk=np.nan,rmse=np.nan,mae=np.nan,exact=np.nan,within_one=np.nan,bias=np.nan)
 try:qwk=float(cohen_kappa_score(y,p,weights='quadratic')) if len(np.unique(y))>1 else np.nan
 except Exception:qwk=np.nan
 return dict(n=len(y),qwk=qwk,rmse=float(np.sqrt(np.mean((y-p)**2))),mae=float(np.mean(np.abs(y-p))),
             exact=float(np.mean(y==p)),within_one=float(np.mean(np.abs(y-p)<=1)),bias=float(np.mean(p-y)))


def rebuild_v8(base_dir,k,adapt_path,args,device):
 ck=torch.load(str(Path(base_dir)/'best_model.pt'),map_location='cpu',weights_only=False)
 if ck['model_architecture']!=v8.ARCH:raise ValueError('Base checkpoint architecture mismatch: '+str(base_dir))
 model=v8.EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
    ck['cross_attn_heads'],ck['freeze_rubric_encoder'],ck.get('rubric_lora_r',8),
    ck.get('rubric_lora_alpha',16),ck.get('rubric_lora_dropout',.1),
    ck.get('rubric_lora_targets','query_proj,value_proj,key_proj'),
    ck.get('gate_init',-1.),ck.get('rubric_temperature',1.))
 model.load_state_dict(ck['model_state_dict'],strict=True)
 if k:
  from peft import LoraConfig,get_peft_model,TaskType
  config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
    r=args.adapt_lora_r,lora_alpha=args.adapt_lora_alpha,
    lora_dropout=args.adapt_lora_dropout,
    target_modules=[s.strip() for s in args.adapt_lora_targets.split(',')],
    bias='none',use_rslora=args.adapt_use_rslora,use_dora=args.adapt_use_dora)
  model.essay_encoder=get_peft_model(model.essay_encoder,config)
  saved=torch.load(str(adapt_path),map_location='cpu',weights_only=False)
  if saved.get('base_architecture')!=v8.ARCH:raise ValueError('Wrong adaptation checkpoint architecture '+str(adapt_path))
  state=saved['trainable_state_dict'];current=model.state_dict()
  unknown=[name for name in state if name not in current]
  shape=[name for name,v in state.items() if name in current and current[name].shape!=v.shape]
  if unknown or shape:raise RuntimeError(f'Adapted weights incompatible: unknown={unknown[:8]}, shape={shape[:8]}')
  lora=[n for n in current if n.startswith('essay_encoder.') and 'lora_' in n]
  missing=[n for n in lora if n not in state]
  if missing:raise RuntimeError('Missing adapted LoRA tensors: '+str(missing[:8]))
  model.load_state_dict(state,strict=False)
 # explicitly disable gradient tracking globally during all probing
 model.to(device).eval()
 return model,ck


def load_v3(args,base_dir,k,adapt_path,device,v3_module):
 """Reconstruct V3 from base plus the LoRA/other trainable tensors saved by adaptation.

 Checkpoint validation is strict for adapter tensors to avoid accidentally comparing an
 unadapted model at k=8 or 64. Supports the trainable_state_dict protocol used by V8,
 and a full model_state_dict when present.
 """
 ck=torch.load(str(Path(base_dir)/'best_model.pt'),map_location='cpu',weights_only=False)
 model=v3_module.EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
                ck['cross_attn_heads'],ck['freeze_rubric_encoder'])
 model.load_state_dict(ck['model_state_dict'],strict=True)
 if k:
  from peft import LoraConfig,get_peft_model,TaskType
  saved=torch.load(str(adapt_path),map_location='cpu',weights_only=False)
  if not isinstance(saved,dict):raise ValueError('Expected dictionary V3 adapted checkpoint')
  arch=saved.get('base_architecture')
  if arch is not None and arch!=ck.get('model_architecture'):
   raise ValueError(f'V3 adapted checkpoint architecture mismatch: {arch} vs {ck.get("model_architecture")}')
  if saved.get('trait') is not None and saved['trait']!=ck.get('trait'):
   raise ValueError('V3 adapted checkpoint trait mismatch')
  cfg=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
    r=args.v3_adapt_lora_r,lora_alpha=args.v3_adapt_lora_alpha,
    lora_dropout=args.v3_adapt_lora_dropout,
    target_modules=[x.strip() for x in args.v3_adapt_lora_targets.split(',') if x.strip()],
    bias='none',use_rslora=args.v3_adapt_use_rslora,use_dora=args.v3_adapt_use_dora)
  model.essay_encoder=get_peft_model(model.essay_encoder,cfg)
  state=saved.get('trainable_state_dict',saved.get('model_state_dict'))
  if state is None:raise ValueError('V3 adapted checkpoint missing trainable_state_dict/model_state_dict')
  current=model.state_dict()
  unknown=[n for n in state if n not in current]
  mismatch=[n for n,t in state.items() if n in current and current[n].shape!=t.shape]
  if unknown or mismatch:
   raise RuntimeError(f'V3 adapted tensors incompatible: unknown={unknown[:8]}; shapes={mismatch[:8]}')
  expected=[n for n in current if n.startswith('essay_encoder.') and 'lora_' in n]
  missing=[n for n in expected if n not in state]
  if missing:raise RuntimeError('V3 missing essay LoRA tensors: '+str(missing[:8]))
  if not any(n.startswith(('regression_head.','cross_attention.','attention_pool.','evidence_projection.')) for n in state):
   warnings.warn('V3 adapted checkpoint contains no head/fusion tensors; verify V3 adaptation settings')
  model.load_state_dict(state,strict=False)
 return model.to(device).eval(),ck


def make_dataset(module,ck,base_dir,test_df,args,meta,ranges,fallback):
 tok=AutoTokenizer.from_pretrained(str(base_dir),use_fast=True)
 rtok=AutoTokenizer.from_pretrained(str(Path(base_dir)/'rubric_tokenizer'),use_fast=True)
 kw=dict(tokenizer=tok,rubric_tokenizer=rtok,trait=args.trait,
      prompt_col=args.prompt_col,text_col=args.text_col,
      prompt_text_map=build_prompt_text_map(),score_ranges=ranges,
      global_trait_fallback=fallback,max_length=int(ck['max_length']),
      include_prompt_id=bool(ck['include_prompt_id_in_essay_encoder']),
      prompt_meta=meta,rubric_max_length=int(ck['rubric_max_length']),
      score_rubric_text_field=ck['score_rubric_text_field'])
 ds=module.RubricEssayDataset(test_df,**kw)
 return ds,tok


def probe(model,b,kind,token_probe=False):
 # Full deterministic recomputation of architecture to expose hidden representations.
 ids=b['input_ids'];mask=b['attention_mask'];B=ids.shape[0]
 H=model.essay_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
 h=(H*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
 ri=b['rubric_ids'];rm=b['rubric_mask'];cm=b['candidate_mask']
 L,R=ri.shape[1:]; valid=cm.bool();has=valid.any(1)
 rv=torch.zeros((B,L,h.shape[-1]),device=h.device,dtype=h.dtype)
 ev=torch.zeros_like(rv)
 if bool(has.any()):
  ix=has.nonzero(as_tuple=True)[0]
  flatids=ri[ix].reshape(-1,R);flatmask=rm[ix].reshape(-1,R)
  packed=torch.cat([flatids,flatmask],-1)
  unique,inv=torch.unique(packed,dim=0,return_inverse=True)
  ux,um=unique[:,:R],unique[:,R:]
  rub=model.rubric_encoder(input_ids=ux,attention_mask=um).last_hidden_state
  pooled=(rub*um.unsqueeze(-1)).sum(1)/um.sum(1,keepdim=True).clamp(min=1)
  proj=model.rubric_projection(pooled[inv].reshape(len(ix),L,-1))
  rv[ix]=proj
  evidence,token_weights=model.cross_attention(proj,H[ix],H[ix],
         key_padding_mask=~mask[ix].bool(),need_weights=token_probe,average_attn_weights=True)
  ev[ix]=evidence
 else:token_weights=None
 if kind=='v8':
  relation=torch.cat([rv,ev,rv*ev,(rv-ev).abs()],dim=-1)
  logits=model.matching_head(relation).squeeze(-1).float().masked_fill(~valid,-1e4)
  # Avoid NaN on all-masked rows
  weights=torch.where(has[:,None],torch.softmax(logits/model.rubric_temperature,dim=-1),0.)
  expected=(weights*b['candidate_values'].float()).sum(1)
  correction=model.rubric_norm(model.evidence_projection((weights[...,None]*ev).sum(1)))
  gate=torch.sigmoid(model.residual_gate)
  def predict(w,gate_scale=1.0):
   c=model.rubric_norm(model.evidence_projection((w[...,None]*ev).sum(1)))
   fusion=model.fusion_norm(h+gate*gate_scale*c*has[:,None])
   return torch.where(has,model.regression_head(fusion).squeeze(-1),model.regression_head(h).squeeze(-1)),fusion
  base=model.regression_head(h).squeeze(-1)
  final,fused=predict(weights)
  uniform=torch.where(valid,1./valid.sum(1,keepdim=True).clamp(min=1),0.)
  uniform_pred,_=predict(uniform)
  reversed_w=torch.flip(weights,[1]);reversed_w=torch.where(valid,reversed_w,0.)
  reversed_w=reversed_w/reversed_w.sum(1,keepdim=True).clamp(min=1e-8)
  reversed_pred,_=predict(reversed_w)
  hard=F.one_hot(weights.argmax(1),L).float()*valid.float()
  hard_pred,_=predict(hard)
  # Diagnostic oracle uses test labels, NOT a valid deployable prediction.
  goldidx=b['target_index'].long();goldw=F.one_hot(goldidx.clamp(min=0),L).float()*valid.float()
  goldpred,_=predict(goldw)
  noscale,_=predict(weights,0.)
  out={'final':final,'base':base,'rubric_only':expected,'uniform':uniform_pred,
       'reverse_weights':reversed_pred,'hard_match':hard_pred,'oracle_gold_weights':goldpred,
       'gate_zero':noscale}
 else:
  logits=model.attention_pool(torch.tanh(ev)).squeeze(-1).float().masked_fill(~valid,-1e4)
  weights=torch.where(has[:,None],torch.softmax(logits,dim=-1),0.)
  gate=torch.tanh(model.residual_gate)
  base=model.regression_head(h).squeeze(-1)
  def predict(w,gate_scale=1.):
   c=model.evidence_projection((w[...,None]*ev).sum(1))
   f=h+gate*gate_scale*c*has[:,None]
   return model.regression_head(f).squeeze(-1),f
  final,fused=predict(weights)
  uniform=torch.where(valid,1./valid.sum(1,keepdim=True).clamp(min=1),0.)
  uniform_pred,_=predict(uniform)
  hard=F.one_hot(weights.argmax(1),L).float()*valid.float()
  hardpred,_=predict(hard)
  no,_=predict(weights,0.)
  out={'final':final,'base':base,'uniform':uniform_pred,'hard_match':hardpred,'gate_zero':no}
  expected=torch.full_like(base,float('nan'))
  correction=model.evidence_projection((weights[...,None]*ev).sum(1))
 return {'pred':out,'h':h,'H':H,'rv':rv,'ev':ev,'fused':fused,'correction':correction,
         'weights':weights,'logits':logits,'gate':gate,'expected':expected,
         'attention':token_weights,'has':has,'valid':valid}


def collect_one(model,module,ck,base_dir,test,args,meta,ranges,fallback,device,model_label,k,run):
 ds,tok=make_dataset(module,ck,base_dir,test,args,meta,ranges,fallback)
 loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=0)
 conditions=[];essays=[];levels=[];pairs=[];tokens=[];representation={}
 # Store score-group centroid embeddings by collection of model representations
 reps={'essay':[], 'fused':[], 'correction':[]};ys=[]
 sample_count=0
 with torch.inference_mode():
  for b in loader:
   ix=b['idx'].tolist();bd={key:val.to(device) if torch.is_tensor(val) else val for key,val in b.items()}
   need_token=args.token_probe_essays>sample_count
   r=probe(model,bd,model_label,need_token)
   # Ensure recomputed main output reproduces original forward (important checkpoint sanity)
   original=module.forward_batch(model,bd,device)['preds']
   error=(original-r['pred']['final']).abs().max().item()
   if error>2e-4:raise RuntimeError(f'Forward reconstruction diverges: {error:.6g}; model={model_label},k={k}')
   for j,i in enumerate(ix):
    gold=np.nan
    pid=ds.prompt_ids[i]
    rr=get_range_for_trait(ranges,pid,args.trait,fallback)
    lo,hi=float(rr['min']),float(rr['max'])
    if ds.label_mask[i]>.5:gold=float(denormalize_score(float(ds.labels[i]),lo,hi))
    key={'model':model_label,'k':k,'run_id':int(run['run_id']),
         'base_seed':int(run['base_seed']),'split_seed':int(run['split_seed']),
         'adaptation_seed':int(run['adaptation_seed']),
         'essay_id':str(test.iloc[i][args.id_col]) if args.id_col in test else str(i),
         'essay_row':i,'gold':gold,'prompt_id':pid}
    w=r['weights'][j].float().cpu().numpy(); logits=r['logits'][j].float().cpu().numpy()
    rv=r['rv'][j].float().cpu().numpy();ev=r['ev'][j].float().cpu().numpy()
    valid=np.flatnonzero(r['valid'][j].cpu().numpy());gidx=int(b['target_index'][j]) if 'target_index' in b else -1
    if gidx<0 or gidx>=len(valid):
     candidate_levels=[float(q) for q,_ in v8.rubric_levels(meta,pid,args.trait,ck['score_rubric_text_field'])]
     gidx=next((jj for jj,q in enumerate(candidate_levels) if np.isfinite(gold) and abs(q-gold)<1e-3),-1)
    if gidx<0 or gidx>=len(valid):gidx=-1
    candidate_levels=[float(q) for q,_ in v8.rubric_levels(meta,pid,args.trait,ck['score_rubric_text_field'])]
    wv=w[valid];sv=logits[valid]
    t_row={**key,'gate':scalar(r['gate']), 'n_levels':len(valid),
           'weight_entropy':ent(wv),'weight_entropy_relative':ent(wv)/np.log(len(valid)) if len(valid)>1 else np.nan,
           'weight_max':num(wv.max()) if len(wv) else np.nan,
           'weight_gold':num(w[gidx]) if gidx>=0 else np.nan,
           'top_level_index':int(valid[np.argmax(wv)]) if len(valid) else -1,
           'gold_level_index':gidx,
           'match_top_correct':float(np.argmax(wv)==gidx) if gidx>=0 else np.nan,
           'match_expected_score':float(lo+(hi-lo)*scalar(r['expected'][j])) if model_label=='v8' else np.nan,
           'essay_vector_norm':float(np.linalg.norm(r['h'][j].float().cpu().numpy())),
           'fused_vector_norm':float(np.linalg.norm(r['fused'][j].float().cpu().numpy())),
           'correction_norm':float(np.linalg.norm(r['correction'][j].float().cpu().numpy())),
           'essay_fused_cosine':cosine(r['h'][j].float().cpu().numpy(),r['fused'][j].float().cpu().numpy()),
           'essay_correction_cosine':cosine(r['h'][j].float().cpu().numpy(),r['correction'][j].float().cpu().numpy())}
    if gidx>=0 and len(valid)>1:
     other=np.array([sv[a] for a in range(len(valid)) if a!=gidx]);
     t_row['gold_margin_vs_best_wrong']=float(sv[gidx]-other.max())
     t_row['gold_logit_rank']=int(1+sum(sv>sv[gidx]))
     t_row['gold_adjacent_probability']=float(sum(wv[a] for a,z in enumerate(valid) if z<len(candidate_levels) and abs(float(candidate_levels[z])-gold)==1)) if candidate_levels else np.nan
     if model_label=='v8':
      t_row['matching_ce']=float(-np.log(max(float(w[gidx]),1e-12)))
      t_row['rubric_mse_normalized']=float((scalar(r['expected'][j])-float(ds.labels[i]))**2)
      t_row['contrast_margin_hinge']=float(max(0.,0.2-t_row['gold_margin_vs_best_wrong']))
    else:t_row.update(gold_margin_vs_best_wrong=np.nan,gold_logit_rank=np.nan,gold_adjacent_probability=np.nan)
    for name,pred in r['pred'].items():
     v=scalar(pred[j]);raw=lo+(hi-lo)*v; rounded=float(np.clip(round_to_step(raw,1.),lo,hi))
     conditions.append({**key,'condition':name,'raw_pred':raw,'pred':rounded,'signed_error':rounded-gold if np.isfinite(gold) else np.nan,
                        'abs_error':abs(rounded-gold) if np.isfinite(gold) else np.nan})
     t_row[name+'_raw']=raw;t_row[name+'_pred']=rounded
    t_row['fusion_change_raw']=t_row['final_raw']-t_row['base_raw']
    t_row['fusion_improves_abs_error']=float(abs(t_row['final_raw']-gold)<abs(t_row['base_raw']-gold)) if np.isfinite(gold) else np.nan
    essays.append(t_row)
    for a in valid:
     label=float(candidate_levels[a]) if a<len(candidate_levels) else float(a)
     levels.append({**key,'level_index':int(a),'score_level':label,
       'probability':float(w[a]),'logit':float(logits[a]),'is_gold':int(gidx==a),
       'rubric_norm':float(np.linalg.norm(rv[a])), 'evidence_norm':float(np.linalg.norm(ev[a])),
       'rubric_evidence_cosine':cosine(rv[a],ev[a]),
       'rubric_essay_cosine':cosine(rv[a],r['h'][j].float().cpu().numpy()),
       'evidence_essay_cosine':cosine(ev[a],r['h'][j].float().cpu().numpy())})
    if sample_count<args.max_pair_essays:
     for x,a in enumerate(valid):
      for z in valid[x+1:]:
       levela=float(candidate_levels[a]) if a<len(candidate_levels) else float(a)
       levelz=float(candidate_levels[z]) if z<len(candidate_levels) else float(z)
       pairs.append({**key,'level_a':levela,'level_b':levelz,'distance':abs(levela-levelz),
                     'adjacent':int(abs(levela-levelz)==1),
                     'rubric_cosine':cosine(rv[a],rv[z]),'evidence_cosine':cosine(ev[a],ev[z]),
                     'rubric_evidence_gap':cosine(rv[a],rv[z])-cosine(ev[a],ev[z])})
    if need_token and j+sample_count<args.token_probe_essays and r['attention'] is not None:
     # attention: [batch_with_rubric,level,essay_seq]; this batch contains rubrics for all labelled essays.
     att=r['attention'][j].detach().float().cpu().numpy() if bool(r['has'].all()) else None
     if att is not None:
      for a in valid:
       v=att[a];n=int(b['attention_mask'][j].sum());v=v[:n]
       toks=tok.convert_ids_to_tokens(b['input_ids'][j,:n].tolist())
       top=np.argsort(-v)[:10]
       tokens.append({**key,'level':int(a),'attention_entropy':ent(v),
                      'attention_top5_mass':float(np.sort(v)[-5:].sum()),
                      'top_tokens':json.dumps([{'token':toks[t],'weight':float(v[t])} for t in top])})
    sample_count+=1
    if np.isfinite(gold):
     ys.append(gold)
     for typ,v in [('essay',r['h'][j]),('fused',r['fused'][j]),('correction',r['correction'][j])]:
      reps[typ].append(v.detach().float().cpu().numpy())
 # Aggregate score-conditioned centroids and within/between representation similarities
 for typ,array in reps.items():
  if len(array)<2:continue
  matrix=np.stack(array);y=np.asarray(ys)
  groups=sorted(np.unique(y));c={q:matrix[y==q].mean(0) for q in groups}
  for q in groups:
   same=matrix[y==q]; norm=np.linalg.norm(same-c[q],axis=1)
   representation[(typ,float(q))]={'model':model_label,'k':k,'run_id':run['run_id'],
        'representation':typ,'gold_level':q,'n':len(same),'mean_distance_to_centroid':float(norm.mean()),
        'centroid_norm':float(np.linalg.norm(c[q]))}
  for ia,q in enumerate(groups):
   for z in groups[ia+1:]:
    representation[(typ,float(q),float(z))]={'model':model_label,'k':k,'run_id':run['run_id'],
       'representation':typ,'gold_level_a':q,'gold_level_b':z,'level_distance':abs(z-q),
       'centroid_cosine':cosine(c[q],c[z])}
 return conditions,essays,levels,pairs,tokens,list(representation.values())


def save_table(path,rows):
 if rows:pd.DataFrame(rows).to_csv(path,index=False)

def summarize_conditions(df):
 rows=[]
 for keys,g in df.groupby(['model','k','run_id','base_seed','split_seed','adaptation_seed','condition'],dropna=False):
  z=dict(zip(['model','k','run_id','base_seed','split_seed','adaptation_seed','condition'],keys))
  z.update(metric(g.gold,g.pred));rows.append(z)
 return pd.DataFrame(rows)

def grouped_mean(df,group,measure):
 if df.empty:return pd.DataFrame()
 return df.groupby(group,dropna=False)[measure].agg(['count','mean','std','median']).reset_index()


def main():
 args=args_parse();torch.set_grad_enabled(False)
 device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
 root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
 ks=[int(z) for z in args.ks.split(',') if z.strip()];allowed={0,8,64}
 if not set(ks)<=allowed:raise ValueError('Supported k are 0,8,64')
 df=pd.read_csv(args.data_path,sep=args.sep);df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
 pid=normalize_prompt_id(args.heldout_prompt)
 ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[args.trait])
 meta=load_json(args.prompt_meta_json);meta=meta.get('prompts',meta)
 meta={normalize_prompt_id(key):value for key,value in meta.items()}
 schedule_path=Path(args.adapt_root)/f'heldout_{pid}'/'run_schedule_30.csv'
 if schedule_path.exists():
  sched=pd.read_csv(schedule_path).to_dict('records')
 else:
  sr=discover_split_runs(str(Path(args.split_root)/f'heldout_{pid}'),args.split_seeds)
  sched=build_crossed_30_run_schedule(sr,[int(s) for s in args.base_seeds.split(',')],1001,2001)
 if args.run_ids:
  chosen={int(z) for z in args.run_ids.split(',')};sched=[s for s in sched if int(s['run_id']) in chosen]
 if args.max_runs:sched=sched[:args.max_runs]
 v3module=None
 if args.v3_base_root:
  if not args.v3_base_py:raise ValueError('--v3_base_py required for V3 comparison')
  if any(k>0 for k in ks) and not args.v3_adapt_root:
   raise ValueError('--v3_adapt_root required for V3 8/64-shot comparison')
  import importlib.util
  spec=importlib.util.spec_from_file_location('v3_diagnostic_module',args.v3_base_py)
  v3module=importlib.util.module_from_spec(spec);spec.loader.exec_module(v3module)
 all_conditions=[];all_essays=[];all_levels=[];all_pairs=[];all_tokens=[];all_reps=[];status=[]
 for z in sched:
  rid=int(z['run_id']);bs=int(z['base_seed']);testpath=Path(str(z['test_path']))
  if not testpath.exists():
   alternative=Path(args.split_root)/f'heldout_{pid}'/'test.tsv'
   if alternative.exists():testpath=alternative
   else:raise FileNotFoundError(f'Test file missing: {testpath}')
  test=pd.read_csv(testpath,sep='\t');test[args.prompt_col]=test[args.prompt_col].map(normalize_prompt_id)
  if args.max_essays:test=test.iloc[:args.max_essays].copy()
  print(f'Run {rid}/{len(sched)} base seed {bs}, test essays {len(test)}',flush=True)
  for model_type in ['v8']+(['v3'] if v3module else []):
   for k in ks:
    base_root=args.base_root if model_type=='v8' else args.v3_base_root
    bdir=Path(base_root)/f'base_prompt{pid}'/f'seed_{bs}'/'best_checkpoint'
    name=str(z['run_name'])
    adapt_root=args.adapt_root if model_type=='v8' else args.v3_adapt_root
    adapted_filename='best_e1_trainable.pt' if model_type=='v8' else args.v3_adapt_checkpoint
    apath=Path(adapt_root)/f'heldout_{pid}'/name/f'k_{k}'/adapted_filename if k else None
    tag={'run_id':rid,'base_seed':bs,'model':model_type,'k':k,'adapt_checkpoint':str(apath) if apath else ''}
    if not (bdir/'best_model.pt').is_file() or (k and not apath.is_file()):
     message=f'Missing base/adapt checkpoint: {bdir} or {apath}'
     if args.skip_missing:status.append({**tag,'status':'missing','message':message});print(message);continue
     raise FileNotFoundError(message)
    try:
     if model_type=='v8':model,ck=rebuild_v8(bdir,k,apath,args,device);module=v8
     else:
      model,ck=load_v3(args,bdir,k,apath,device,v3module);module=v3module
     if ck.get('trait')!=args.trait:raise ValueError('Checkpoint trait mismatch')
     co,es,lv,pa,to,re=collect_one(model,module,ck,bdir,test,args,meta,ranges,fallback,device,model_type,k,z)
     all_conditions.extend(co);all_essays.extend(es);all_levels.extend(lv);all_pairs.extend(pa);all_tokens.extend(to);all_reps.extend(re)
     status.append({**tag,'status':'ok','message':'','n_essays':len(es)})
     print(f'  {model_type} K={k}: {len(es)} essays, {len(pa)} representation pairs',flush=True)
    except Exception as exc:
     if not args.skip_missing:raise
     status.append({**tag,'status':'error','message':repr(exc)});print('  FAILED:',repr(exc),flush=True)
    finally:
     if 'model' in locals():del model
     gc.collect()
     if device.type=='cuda':torch.cuda.empty_cache()
  # Persist progress after each run: interruption never loses previous finished runs.
  for filename,rows in [('condition_predictions.csv',all_conditions),('essay_diagnostics.csv',all_essays),
        ('level_diagnostics.csv',all_levels),('representation_level_pairs.csv',all_pairs),
        ('attention_top_tokens.csv',all_tokens),('score_group_representations.csv',all_reps),('execution_status.csv',status)]:
   save_table(root/filename,rows)
 if not all_conditions:raise RuntimeError('No successful diagnoses; see execution_status.csv')
 cond=pd.DataFrame(all_conditions);es=pd.DataFrame(all_essays);lv=pd.DataFrame(all_levels);pa=pd.DataFrame(all_pairs)
 met=summarize_conditions(cond);met.to_csv(root/'condition_metrics_by_run.csv',index=False)
 grouped_mean(met,['model','k','condition'],'qwk').to_csv(root/'condition_qwk_aggregate.csv',index=False)
 for metric_name in ['rmse','mae','exact','within_one','bias']:
  grouped_mean(met,['model','k','condition'],metric_name).to_csv(root/f'condition_{metric_name}_aggregate.csv',index=False)
 diag_fields=['gate','weight_entropy_relative','weight_max','weight_gold','match_top_correct',
   'gold_margin_vs_best_wrong','fusion_change_raw','fusion_improves_abs_error',
   'essay_fused_cosine','essay_correction_cosine','correction_norm',
   'matching_ce','rubric_mse_normalized','contrast_margin_hinge']
 for f in diag_fields:
  grouped_mean(es,['model','k'],f).to_csv(root/f'summary_{f}.csv',index=False)
 if len(pa):
  for f in ['rubric_cosine','evidence_cosine','rubric_evidence_gap']:
   grouped_mean(pa,['model','k','distance'],f).to_csv(root/f'pairwise_{f}_by_distance.csv',index=False)
 if len(lv):
  for f in ['probability','rubric_evidence_cosine','evidence_norm']:
   grouped_mean(lv,['model','k','is_gold'],f).to_csv(root/f'level_{f}_gold_vs_wrong.csv',index=False)
 # Within-model, matched-run fusion diagnostics.
 wide=met.pivot_table(index=['model','k','run_id'],columns='condition',values=['qwk','rmse'],aggfunc='first')
 wide.columns=[a+'_'+b for a,b in wide.columns];wide=wide.reset_index()
 for f in ['qwk','rmse']:
  if f+'_final' in wide and f+'_base' in wide:wide[f+'_fusion_minus_base']=wide[f+'_final']-wide[f+'_base']
 wide.to_csv(root/'fusion_vs_base_by_run.csv',index=False)
 # Paired V8 versus V3 metrics, matched on the same run and test essays.
 if v3module:
  final=met[met.condition=='final']
  pairs=final.pivot_table(index=['k','run_id','base_seed','split_seed'],columns='model',
                          values=['qwk','rmse','mae','exact','within_one','bias'],aggfunc='first')
  pairs.columns=[f'{measure}_{model}' for measure,model in pairs.columns]
  pairs=pairs.reset_index()
  for measure in ['qwk','rmse','mae','exact','within_one','bias']:
   if f'{measure}_v8' in pairs and f'{measure}_v3' in pairs:
    pairs[f'{measure}_v8_minus_v3']=pairs[f'{measure}_v8']-pairs[f'{measure}_v3']
  pairs.to_csv(root/'v8_vs_v3_paired_final_metrics.csv',index=False)
  diffs=[f'{m}_v8_minus_v3' for m in ['qwk','rmse','mae','exact','within_one','bias'] if f'{m}_v8_minus_v3' in pairs]
  if diffs:
   pairs.groupby('k',dropna=False)[diffs].agg(['count','mean','std']).to_csv(root/'v8_vs_v3_paired_summary.csv')

 with open(root/'diagnostic_manifest.json','w') as f:
  json.dump({'inference_only':True,'ks':ks,'runs_attempted':len(sched),
       'v3_adapt_root':args.v3_adapt_root,'v3_adapt_checkpoint':args.v3_adapt_checkpoint,
      'notes':['Oracle gold-level weights are test-label-informed and are NOT deployable scores.',
               'Attention weights describe computational attribution, not validated sentence evidence.',
               'V3 and V8 may use different encoder families; compare output/diagnostics, not raw vector coordinates.',
               'Adapted V8 and V3 reconstructed by model-specific base model + essay LoRA + saved adapted weights.',
               'Cross-entropy and margin evaluated from logits; no backward or parameter updates.']},f,indent=2)
 print('DONE. Results:',root.resolve())

if __name__=='__main__':main()
