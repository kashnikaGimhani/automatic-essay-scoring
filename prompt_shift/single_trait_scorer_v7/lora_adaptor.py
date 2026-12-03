#!/usr/bin/env python3
"""Single-trait rubric-cross-attention LoRA adaptation; missing traits are label-masked."""
import os,sys,math,argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer,get_linear_schedule_with_warmup
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from utils import (TRAIT_COLUMNS,set_seed,ensure_dir,save_json,normalize_prompt_id,parse_prompt_list,
  build_prompt_text_map,build_score_ranges_from_hardcoded,build_global_trait_fallback,load_json)
from base_aes import (EssayOnlyScorer,RubricEssayDataset,forward_batch,evaluate_model,predict_to_dataframe,combined_loss,
   count_parameters,public_metrics,ARCH)
from protocol import (parse_int_list,resolve_template_path,check_base_checkpoint_matches_seed,
    discover_split_runs,build_crossed_30_run_schedule,flatten_trait_metrics,build_test_qwk_wide_row,
    build_test_trait_qwk_rows,mean_trait_qwk,mean_qwk)

def parse_args():
 p=argparse.ArgumentParser(description='Model C2 essay-only single-trait few-shot LoRA adaptation')
 p.add_argument('--data_path',required=True);p.add_argument('--split_root',required=True)
 p.add_argument('--base_root',required=True);p.add_argument('--output_root',required=True)
 p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
 p.add_argument('--prompt_meta_json',required=True)
 p.add_argument('--base_ckpt_prefix',default='base_prompt')
 p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
 p.add_argument('--strict_seed_match',action='store_true');p.add_argument('--qwk_results_dirname',default='qwk_results')
 p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set');p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
 p.add_argument('--heldout_prompts',default='2');p.add_argument('--fewshot_sizes',default='8,16,32,64')
 p.add_argument('--seeds',default='12,22,32,42,52');p.add_argument('--base_seeds',default='12,22,32,42,52')
 p.add_argument('--dev_file_template',default='dev_{k}.tsv');p.add_argument('--seed',type=int,default=1001)
 p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
 p.add_argument('--max_length',type=int,default=480);p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
 p.add_argument('--batch_size',type=int,default=4);p.add_argument('--eval_batch_size',type=int,default=8)
 p.add_argument('--num_epochs',type=int,default=30);p.add_argument('--patience',type=int,default=5)
 p.add_argument('--num_workers',type=int,default=2);p.add_argument('--grad_accum_steps',type=int,default=1)
 p.add_argument('--max_grad_norm',type=float,default=1.);p.add_argument('--warmup_ratio',type=float,default=.1)
 p.add_argument('--weight_decay',type=float,default=.01);p.add_argument('--lr',type=float,default=5e-4)
 p.add_argument('--head_lr',type=float,default=5e-4);p.add_argument('--freeze_head',action='store_true')
 p.add_argument('--fusion_lr',type=float,default=5e-4)
 p.add_argument('--adapter_lr',type=float,default=5e-4)
 p.add_argument('--freeze_criterion_adapter',action='store_true')
 p.add_argument('--match_weight',type=float,default=1.0)
 p.add_argument('--base_weight',type=float,default=0.25)
 p.add_argument('--final_weight',type=float,default=1.0)
  
 p.add_argument('--loss_type',choices=['mse','huber'],default='mse');p.add_argument('--huber_delta',type=float,default=1.)
 p.add_argument('--round_step',type=float,default=1.)
 p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
 p.add_argument('--lora_dropout',type=float,default=.1);p.add_argument('--lora_target_modules',default='query,value,key')
 p.add_argument('--lora_bias',choices=['none','all','lora_only'],default='none')
 p.add_argument('--use_rslora',action='store_true');p.add_argument('--use_dora',action='store_true')
 p.add_argument(
    '--adapt_rubric_lora',
    action='store_true',
    help='Continue training rubric LoRA during few-shot adaptation')
 p.add_argument(
      '--rubric_lora_lr',
      type=float,
      default=1e-5,
      help='Learning rate for rubric LoRA during adaptation'
  )
 return p.parse_args()

def load_base_model(ckpt_dir,device,trait):
 ck=torch.load(os.path.join(ckpt_dir,'best_model.pt'),map_location='cpu',weights_only=False)
 if ck.get('model_architecture')!=ARCH:raise ValueError('Matching rubric-cross-attention checkpoint required; incompatible architecture')
 if ck.get('trait')!=trait:raise ValueError(f'Checkpoint trait={ck.get("trait")}, requested={trait}')
 model=EssayOnlyScorer(ck['essay_model_name'],ck['dropout'],ck['rubric_model_name'],
     ck['cross_attn_heads'],ck['freeze_rubric_encoder'],ck.get('prior_sigma',.18),ck.get('adapter_bottleneck',64),
     ck.get('adapter_dropout',.1),ck.get('adapter_scale_init',.1),
     ck['rubric_lora_config']['r'],ck['rubric_lora_config']['lora_alpha'],
     ck['rubric_lora_config']['lora_dropout'],ck['rubric_lora_config']['target_modules'])
 model.load_state_dict(ck['model_state_dict'],strict=True)
 return model.to(device),ck

def add_lora(model,args):
 from peft import LoraConfig,TaskType,get_peft_model
 config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,r=args.lora_r,
   lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
   target_modules=[v.strip() for v in args.lora_target_modules.split(',') if v.strip()],
   bias=args.lora_bias,use_rslora=args.use_rslora,use_dora=args.use_dora)
 model.essay_encoder=get_peft_model(model.essay_encoder,config)
 for p in model.parameters():p.requires_grad=False
 for name,p in model.essay_encoder.named_parameters():
  if 'lora_' in name:p.requires_grad=True
 model.rubric_lora_adapt_trainable=bool(args.adapt_rubric_lora)
 if args.adapt_rubric_lora:
  for name,p in model.rubric_encoder.named_parameters():
   if 'lora_' in name:p.requires_grad=True
 if not args.freeze_head:
  for p in model.regression_head.parameters():p.requires_grad=True
 for name,p in model.named_parameters():
  if (not args.freeze_criterion_adapter and name.startswith('criterion_adapter.')):
   p.requires_grad=True
  if name.startswith(('cross_attention.','attention_pool.','relationship_head.',
                      'rubric_projection.')) or name == 'fusion_gate':
   p.requires_grad=True
 return model

def trainable_state(model):
 names={n for n,p in model.named_parameters() if p.requires_grad}
 return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k in names}

def train_one(model,train_dl,dev_dl,dev_ds,trait,ranges,fallback,device,args,run_dir):
 groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('essay_encoder.') and 'lora_' in n],'lr':args.lr},
   {'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('rubric_encoder.') and 'lora_' in n],'lr':args.rubric_lora_lr},
   {'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('regression_head.')],'lr':args.head_lr},
   {'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('criterion_adapter.')],'lr':args.adapter_lr},
   {'params':[p for n,p in model.named_parameters() if p.requires_grad and
              (n.startswith(('cross_attention.','attention_pool.','relationship_head.',
                             'rubric_projection.')) or n=='fusion_gate')],'lr':args.fusion_lr}]
 groups=[g for g in groups if g['params']]
 opt=torch.optim.AdamW(groups,weight_decay=args.weight_decay)
 steps=max(1,math.ceil(len(train_dl)/args.grad_accum_steps)*args.num_epochs)
 scheduler=get_linear_schedule_with_warmup(opt,int(steps*args.warmup_ratio),steps)
 scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
 best=-float('inf');bad=0;history=[];best_epoch=-1
 best_path=os.path.join(run_dir,'best_model_c2_trainable.pt')
 for epoch in range(1,args.num_epochs+1):
  model.train();opt.zero_grad(set_to_none=True);losses=[]
  for step,b in enumerate(tqdm(train_dl,desc=f'Model C2 {trait} k-adapt epoch {epoch}',leave=False),1):
   with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
    out=forward_batch(model,b,device)
    loss,_=combined_loss(out,b,args.match_weight,args.base_weight,args.final_weight,args.loss_type,args.huber_delta)
   scaler.scale(loss/args.grad_accum_steps).backward()
   if step%args.grad_accum_steps==0 or step==len(train_dl):
    scaler.unscale_(opt);nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
    scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);scheduler.step()
   losses.append(float(loss.detach()))
  dev=public_metrics(evaluate_model(model,dev_dl,dev_ds,trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
  history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'dev':dev})
  q=dev['mean_qwk']
  if (not math.isnan(q) and q>best) or not os.path.exists(best_path):
   best=q if not math.isnan(q) else best;best_epoch=epoch;bad=0
   torch.save({'trainable_state_dict':trainable_state(model),'trait':trait,'base_architecture':ARCH,
       'best_epoch':epoch,'best_dev_qwk':q},best_path)
  else:bad+=1
  if bad>=args.patience:break
 saved=torch.load(best_path,map_location='cpu',weights_only=False)
 model.load_state_dict(saved['trainable_state_dict'],strict=False)
 save_json({'history':history},os.path.join(run_dir,'training_history.json'))
 return model,best_epoch,best

def main():
 args=parse_args();ensure_dir(args.output_root)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 full=pd.read_csv(args.data_path,sep=args.sep);full[args.prompt_col]=full[args.prompt_col].map(normalize_prompt_id)
 heldouts=parse_prompt_list(args.heldout_prompts,sorted(full[args.prompt_col].unique().tolist()))
 ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[args.trait]);prompt_map=build_prompt_text_map()
 meta=load_json(args.prompt_meta_json) if args.prompt_meta_json else {}
 meta=meta.get('prompts',meta);meta={normalize_prompt_id(k):v for k,v in meta.items()}
 qwk_dir=os.path.join(args.output_root,args.qwk_results_dirname);ensure_dir(qwk_dir)
 zw=[];zt=[];aw=[];at=[];summary=[]
 for heldout in heldouts:
  split_dir=os.path.join(args.split_root,f'heldout_{heldout}')
  if not os.path.isdir(split_dir):raise FileNotFoundError(split_dir)
  split_runs=discover_split_runs(split_dir,args.seeds)
  schedule=build_crossed_30_run_schedule(split_runs,parse_int_list(args.base_seeds),args.seed,args.repeat_adaptation_seed)
  heldout_dir=os.path.join(args.output_root,f'heldout_{heldout}');ensure_dir(heldout_dir)
  pd.DataFrame(schedule).to_csv(os.path.join(heldout_dir,'run_schedule_30.csv'),index=False)
  for run in schedule:
   bseed=int(run['base_seed']);sseed=int(run['split_seed']);aseed=int(run['adaptation_seed']);rid=int(run['run_id'])
   name=run['run_name'];run_dir=os.path.join(heldout_dir,name);ensure_dir(run_dir)
   ckdir=resolve_template_path(args.base_root,args.base_checkpoint_template,heldout,bseed,args.base_ckpt_prefix)
   if not os.path.isfile(os.path.join(ckdir,'best_model.pt')):raise FileNotFoundError(ckdir)
   check_base_checkpoint_matches_seed(ckdir,heldout,bseed,args.strict_seed_match)
   ck=torch.load(os.path.join(ckdir,'best_model.pt'),map_location='cpu',weights_only=False)
   if ck.get('model_architecture') != ARCH or ck.get('trait') != args.trait:
    raise ValueError('Incorrect base architecture or trait in checkpoint')
   tok=AutoTokenizer.from_pretrained(ckdir,use_fast=True)
   rtok=AutoTokenizer.from_pretrained(os.path.join(ckdir,'rubric_tokenizer'),use_fast=True)
   test=pd.read_csv(run['test_path'],sep='\t');test[args.prompt_col]=test[args.prompt_col].map(normalize_prompt_id)
   kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,
       prompt_text_map=prompt_map,score_ranges=ranges,global_trait_fallback=fallback,max_length=args.max_length,
       include_prompt_id=not args.exclude_prompt_id_in_essay_encoder,prompt_meta=meta,
        rubric_tokenizer=rtok,rubric_max_length=ck['rubric_max_length'],
        score_rubric_text_field=ck['score_rubric_text_field'])
   test_ds=RubricEssayDataset(test,**kw)
   mkloader=lambda ds,bs,shuffle=False,seed=aseed:DataLoader(ds,batch_size=bs,shuffle=shuffle,
     generator=torch.Generator().manual_seed(seed) if shuffle else None,num_workers=args.num_workers,pin_memory=device.type=='cuda')
   test_dl=mkloader(test_ds,args.eval_batch_size)
   set_seed(aseed)
   base,ck=load_base_model(ckdir,device,args.trait)
   if ck['max_length']!=args.max_length or ck['include_prompt_id_in_essay_encoder']!=(not args.exclude_prompt_id_in_essay_encoder) or ck.get('prompt_meta_used',False)!=bool(args.prompt_meta_json):
    raise ValueError('Base and adaptation tokenization settings differ')
   zero=public_metrics(evaluate_model(base,test_dl,test_ds,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
   save_json(zero,os.path.join(run_dir,'zero_shot_test_metrics.json'))
   predict_to_dataframe(base,test_dl,test_ds,test,args.trait,ranges,fallback,device,args.round_step).to_csv(os.path.join(run_dir,'zero_shot_test_predictions.csv'),index=False)
   common=(heldout,aseed,0,name,'base_zero_shot',bseed,sseed,aseed,rid,run['is_repeat'],run['schedule_phase'])
   zw.append(build_test_qwk_wide_row('zero_shot',zero,[args.trait],*common))
   zt.extend(build_test_trait_qwk_rows('zero_shot',zero,[args.trait],*common))
   del base
   if torch.cuda.is_available():torch.cuda.empty_cache()
   for k in parse_int_list(args.fewshot_sizes):
    train_path=os.path.join(run['split_dir'],f'fewshot_{k}.tsv');dev_path=os.path.join(run['split_dir'],args.dev_file_template.format(k=k))
    if not os.path.isfile(train_path) or not os.path.isfile(dev_path):
     print(f'Skip k={k} missing {train_path} or {dev_path}',flush=True);continue
    train=pd.read_csv(train_path,sep='\t');dev=pd.read_csv(dev_path,sep='\t')
    train[args.prompt_col]=train[args.prompt_col].map(normalize_prompt_id)
    dev[args.prompt_col]=dev[args.prompt_col].map(normalize_prompt_id)
    tr=RubricEssayDataset(train,**kw);dv=RubricEssayDataset(dev,**kw)
    if not tr.label_mask.any() or not dv.label_mask.any():
     print(f'Skip k={k}: no valid {args.trait} labels in train or dev');continue
    train_dl=mkloader(tr,args.batch_size,True);dev_dl=mkloader(dv,args.eval_batch_size)
    set_seed(aseed);model,_=load_base_model(ckdir,device,args.trait);model=add_lora(model,args).to(device)
    kd=os.path.join(run_dir,f'k_{k}');ensure_dir(kd)
    zd=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
    model,epoch,best=train_one(model,train_dl,dev_dl,dv,args.trait,ranges,fallback,device,args,kd)
    fd=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
    ft=public_metrics(evaluate_model(model,test_dl,test_ds,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
    for fn,obj in [('zero_shot_dev_metrics.json',zd),('final_dev_metrics.json',fd),('final_test_metrics.json',ft)]:save_json(obj,os.path.join(kd,fn))
    predict_to_dataframe(model,dev_dl,dv,dev,args.trait,ranges,fallback,device,args.round_step).to_csv(os.path.join(kd,'final_dev_predictions.csv'),index=False)
    predict_to_dataframe(model,test_dl,test_ds,test,args.trait,ranges,fallback,device,args.round_step).to_csv(os.path.join(kd,'final_test_predictions.csv'),index=False)
    cnt=count_parameters(model)
    save_json({'heldout_prompt':heldout,'trait':args.trait,'run_id':rid,'base_seed':bseed,'split_seed':sseed,
       'adaptation_seed':aseed,'fewshot_k':k,'best_epoch':epoch,'best_dev_qwk':best,
       'trainable_params':cnt['trainable'],'model_architecture':ARCH+'_lora','adapt_rubric_lora':args.adapt_rubric_lora},os.path.join(kd,'run_config.json'))
    common=(heldout,aseed,k,name,f'lora_k_{k}',bseed,sseed,aseed,rid,run['is_repeat'],run['schedule_phase'])
    aw.append(build_test_qwk_wide_row('lora_adapted',ft,[args.trait],*common))
    at.extend(build_test_trait_qwk_rows('lora_adapted',ft,[args.trait],*common))
    summary.append({'heldout_prompt':heldout,'trait':args.trait,'run_id':rid,'base_seed':bseed,'split_seed':sseed,
        'adaptation_seed':aseed,'fewshot_k':k,'best_epoch':epoch,'zero_shot_test_mean_qwk':zero['mean_qwk'],
        'final_dev_mean_qwk':fd['mean_qwk'],'final_test_mean_qwk':ft['mean_qwk'],
        'final_test_rmse':ft['mean_rmse'],'trainable_params':cnt['trainable']})
    print(f'Model C2 dual-DeBERTa trait={args.trait} run={rid}/30 k={k} QWK={ft["mean_qwk"]:.4f} RMSE={ft["mean_rmse"]:.4f}',flush=True)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
 pd.DataFrame(summary).to_csv(os.path.join(args.output_root,'rubric_attention_lora_summary.csv'),index=False)
 zw=pd.DataFrame(zw);zt=pd.DataFrame(zt);aw=pd.DataFrame(aw);at=pd.DataFrame(at)
 for fn,df in [('zero_shot_test_qwk_by_repeat.csv',zw),('zero_shot_test_trait_qwk_by_repeat.csv',zt),
   ('lora_test_qwk_by_repeat.csv',aw),('lora_test_trait_qwk_by_repeat.csv',at),
   ('all_test_qwk_by_repeat.csv',pd.concat([zw,aw],ignore_index=True)),
   ('all_test_trait_qwk_by_repeat.csv',pd.concat([zt,at],ignore_index=True)),
   ('zero_shot_test_mean_qwk_across_repeats.csv',mean_qwk(zw,['stage','heldout_prompt'])),
   ('zero_shot_test_mean_trait_qwk_across_repeats.csv',mean_trait_qwk(zt,['stage','heldout_prompt'])),
   ('lora_test_mean_qwk_across_repeats.csv',mean_qwk(aw,['stage','heldout_prompt','fewshot_k'])),
   ('lora_test_mean_trait_qwk_across_repeats.csv',mean_trait_qwk(at,['stage','heldout_prompt','fewshot_k']))]:
  df.to_csv(os.path.join(qwk_dir,fn),index=False)
 print('Model C2 adaptation complete',flush=True)
if __name__=='__main__':main()
