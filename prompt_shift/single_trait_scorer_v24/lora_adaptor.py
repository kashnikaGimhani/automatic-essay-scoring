#!/usr/bin/env python3
"""V21-M/V24 matching-weighted evidence scorer: 30-run crossed few-shot LoRA.

Uses EXACT V21-M base_aes.py interface and architecture id. Source-trained
matching MLP is shared between CE and regression evidence pooling.
Protocol: 25 crossed base/split runs + 5 repeated diagonal runs, fixed test,
8/16/32/64 shot, each adaptation independently loads fresh source base.
No V23 prototype, ordinal, or fusion machinery is imported or used.
"""
from __future__ import annotations
import argparse, copy, json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from utils import (TRAIT_COLUMNS,set_seed,normalize_prompt_id,build_prompt_text_map,
                   build_score_ranges_from_hardcoded,build_global_trait_fallback)
from base_aes import (ARCH,SequentialEvidenceRegressionScorer,make_dataset,forward_batch,
                      compute_losses,evaluate_model,predict_to_dataframe)
from diagnostics import run_diagnostics,aggregate_diagnostics,save_json

HEADS=('evidence_cross_attention','matching_head','regression_head')

def ints(s):return [int(x.strip()) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='V21-M/V24 crossed LoRA adaptation + diagnostics')
    for x in ('data_path','split_root','base_root','output_root','prompt_meta_json'):p.add_argument('--'+x,required=True)
    p.add_argument('--base_ckpt_prefix',default='base_prompt')
    p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match',action='store_true')
    p.add_argument('--qwk_results_dirname',default='qwk_results_2')
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompts',default='2');p.add_argument('--fewshot_sizes',default='8,16,32,64')
    p.add_argument('--base_seeds',default='12,22,32,42,52');p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=1001);p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
    p.add_argument('--dev_file_template',default='dev_{k}.tsv')
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--batch_size',type=int,default=1);p.add_argument('--eval_batch_size',type=int,default=2)
    p.add_argument('--grad_accum_steps',type=int,default=4);p.add_argument('--num_epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=5);p.add_argument('--num_workers',type=int,default=2)
    p.add_argument('--warmup_ratio',type=float,default=.1);p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--alignment_lr',type=float,default=5e-4)
    p.add_argument('--cross_attn_lr',type=float,default=None)
    p.add_argument('--freeze_alignment_modules',action='store_true')
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse');p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=None)
    p.add_argument('--ce_weight',type=float,default=None,help='Default from source base checkpoint, e.g. 0.2')
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=.1)
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias',choices=['none'],default='none')
    p.add_argument('--run_diagnostics',action='store_true')
    p.add_argument('--diagnostic_shots',default='0,8,64')
    p.add_argument('--diagnostic_max_essays',type=int,default=0,
        help='0=ALL fixed test essays; other values for smoke testing only')
    p.add_argument('--skip_existing',action='store_true')
    return p.parse_args()

def read_tsv(path,args):
    df=pd.read_csv(path,sep=args.sep)
    if args.prompt_col not in df:raise ValueError('Missing prompt column '+args.prompt_col+': '+str(path))
    df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
    if args.trait in df:df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    return df

def checkpoint_path(args,pid,base_seed):
    return os.path.join(args.base_root,args.base_checkpoint_template.format(
        base_ckpt_prefix=args.base_ckpt_prefix,heldout_prompt=pid,seed=base_seed))

def load_base_checkpoint(path,pid,base_seed,args):
    cp=os.path.join(path,'best_model.pt')
    if not os.path.isfile(cp):raise FileNotFoundError(cp)
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    if ck.get('model_architecture')!=ARCH:
        raise ValueError('Incompatible base checkpoint: '+str(ck.get('model_architecture'))+' != '+ARCH)
    if normalize_prompt_id(ck.get('heldout_prompt'))!=pid:raise ValueError('Heldout prompt mismatch: '+cp)
    if ck.get('trait_cols')!=[args.trait]:raise ValueError('Base trait mismatch: '+cp)
    if int(ck.get('seed',-1))!=base_seed:
        if args.strict_seed_match:raise ValueError('Base seed mismatch: '+cp)
        print('WARNING base seed mismatch',cp,flush=True)
    if ck.get('score_rubric_text_field')!=args.score_rubric_text_field:
        raise ValueError('Rubric field differs between base and adaptation')
    return ck

def dataset_config(ck,args):
    cfg=argparse.Namespace(prompt_col=args.prompt_col,text_col=args.text_col,id_col=args.id_col)
    for key in ('max_length','essay_token_budget','rubric_token_budget','score_rubric_text_field',
                'include_score_number','exclude_prompt_id_in_essay_encoder',
                'include_source_excerpt','source_excerpt_chars'):
        if key not in ck:raise ValueError('Missing essential base input parameter '+key)
        setattr(cfg,key,ck[key])
    return cfg

def create_model(ck,device):
    model=SequentialEvidenceRegressionScorer(
        essay_model_name=ck['essay_model_name'],trait_cols=ck['trait_cols'],
        dropout=float(ck.get('dropout',.1)),cross_attn_heads=int(ck['cross_attn_heads']),
        matching_hidden=int(ck['matching_hidden']),regression_hidden=int(ck['regression_hidden']))
    # strict ensures base scorer matches exactly, no V23 components.
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device)

def attach_lora(model,args):
    from peft import LoraConfig,TaskType,get_peft_model
    names=[s.strip() for s in args.lora_target_modules.split(',') if s.strip()]
    if not names:raise ValueError('No LoRA target modules')
    config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
        r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
        target_modules=names,bias=args.lora_bias)
    model.essay_encoder=get_peft_model(model.essay_encoder,config)
    return model

def trainable(model,freeze_heads):
    for p in model.parameters():p.requires_grad=False
    for name,p in model.essay_encoder.named_parameters():
        if 'lora_' in name:p.requires_grad=True
    if not freeze_heads:
        for head in HEADS:
            for p in getattr(model,head).parameters():p.requires_grad=True
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('LoRA configuration produced no trainable adapter parameters')
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def optimizer(model,args):
    groups={'lora':[],'cross':[],'head':[]}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        key='lora' if name.startswith('essay_encoder.') else ('cross' if name.startswith('evidence_cross_attention.') else 'head')
        groups[key].append(p)
    lr={'lora':args.lr,'cross':args.cross_attn_lr or args.alignment_lr,'head':args.alignment_lr}
    return torch.optim.AdamW([{'params':params,'lr':lr[key],'weight_decay':args.weight_decay}
                             for key,params in groups.items() if params])

def save_trainable(model):
    names={name for name,p in model.named_parameters() if p.requires_grad}
    state=model.state_dict()
    missing=names-set(state)
    if missing:raise RuntimeError('Missing trainable weights '+str(missing))
    return {name:state[name].detach().cpu().clone() for name in names}

def restore_trainable(model,path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck.get('model_architecture')!=ARCH+'_lora':raise ValueError('Wrong LoRA checkpoint architecture')
    saved=ck['trainable_state_dict'];current=model.state_dict()
    for name,v in saved.items():
        if name not in current or tuple(current[name].shape)!=tuple(v.shape):
            raise ValueError('Mismatched LoRA tensor '+name)
    model.load_state_dict(saved,strict=False)
    return ck

def evaluate(model,loader,ds,args,ranges,fallback,device,weights):
    return evaluate_model(model,loader,ds,[args.trait],ranges,fallback,device,
        args.round_step,args.loss_type,args.huber_delta,weights['regression_weight'],weights['ce_weight'])

def predictions(model,loader,ds,df,args,ranges,fallback,device):
    return predict_to_dataframe(model,loader,ds,df,[args.trait],ranges,fallback,device,
        args.round_step,args.id_col,args.prompt_col,args.text_col)

def train_one(model,train_loader,dev_loader,dev_ds,args,device,run_dir,ranges,fallback,weights):
    ntrain=trainable(model,args.freeze_alignment_modules)
    opt=optimizer(model,args)
    steps=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(opt,int(args.warmup_ratio*steps),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best_q=-float('inf');best_epoch=0;patience=0;hist=[]
    bestfile=Path(run_dir)/'best_lora_trainable.pt'
    for epoch in range(1,args.num_epochs+1):
        model.train();opt.zero_grad(set_to_none=True);losses=[];regloss=[];celoss=[]
        for step,raw in enumerate(tqdm(train_loader,desc=f'V24 LoRA epoch {epoch}',leave=False),1):
            # Gradients flow from regression MSE THROUGH matching probabilities to matching MLP.
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=forward_batch(model,raw,device)
                loss,reg,ce=compute_losses(out,raw,device,args.loss_type,args.huber_delta,
                    weights['regression_weight'],weights['ce_weight'])
            previous=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            denom=min(args.grad_accum_steps,len(train_loader)-previous)
            scaler.scale(loss/denom).backward()
            losses.append(float(loss.detach()));regloss.append(float(reg.detach()));celoss.append(float(ce.detach()))
            if step%args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);scheduler.step()
        dev=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,weights)
        qwk=float(dev['mean_qwk'])
        hist.append({'epoch':epoch,'train_loss':np.mean(losses),'train_regression_loss':np.mean(regloss),
            'train_matching_soft_ce':np.mean(celoss),'dev_loss':dev['loss'],
            'dev_qwk':qwk,'dev_rmse':dev['mean_rmse'],'dev_matching_ce':dev['ce_loss']})
        improved=best_epoch==0 or (np.isfinite(qwk) and qwk>best_q)
        if improved:
            best_epoch=epoch;best_q=qwk if np.isfinite(qwk) else -float('inf');patience=0
            torch.save({'model_architecture':ARCH+'_lora','trainable_state_dict':save_trainable(model),
                'best_epoch':best_epoch,'best_dev_mean_qwk':best_q,'loss_weights':weights,
                'lora_config':{'r':args.lora_r,'alpha':args.lora_alpha,'dropout':args.lora_dropout,
                               'target_modules':args.lora_target_modules},'trainable_params':ntrain},bestfile)
        else:patience+=1
        print(f'V24 epoch {epoch}: train={np.mean(losses):.5f} reg={np.mean(regloss):.5f} CE={np.mean(celoss):.5f} devQWK={qwk:.5f}',flush=True)
        if patience>=args.patience:break
    ck=restore_trainable(model,bestfile)
    save_json({'history':hist},Path(run_dir)/'training_history.json')
    return model,best_epoch,best_q,ntrain

def schedule_30(split_root,bases,splits,normal,repeat):
    if len(bases)!=5 or len(set(bases))!=5 or set(bases)!=set(splits):
        raise ValueError('Crossed 30-run protocol requires same five unique base/split seeds')
    if normal==repeat:raise ValueError('Repeat adaptation seed must be different')
    for s in splits:
        if not (Path(split_root)/('seed_'+str(s))).is_dir():
            raise FileNotFoundError('Missing split folder seed_'+str(s))
    runs=[]
    for b in bases:
        for s in sorted(splits):
            runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':s,
                         'adaptation_seed':normal,'is_repeat':False,'phase':'crossed_5x5'})
    for b in bases:
        runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':b,
                     'adaptation_seed':repeat,'is_repeat':True,'phase':'diagonal_repeat'})
    for r in runs:
        r['run_name']=f"run_{r['run_id']:02d}_B{r['base_seed']}_S{r['split_seed']}_A{r['adaptation_seed']}"
    return runs

def verify(df,args,pid,tag,k=None):
    if df.empty:raise ValueError(tag+' is empty')
    if k is not None and len(df)!=k:raise ValueError(f'{tag}: expected {k}, got {len(df)}')
    if args.trait not in df or df[args.trait].isna().any():raise ValueError(tag+' missing trait labels')
    if not (df[args.prompt_col]==pid).all():raise ValueError(tag+' wrong heldout prompt')

def disjoint(train,dev,test,args):
    if all(args.id_col in d for d in (train,dev,test)):
        ids=[set(df[args.id_col].dropna().astype(str)) for df in (train,dev,test)]
        if ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]:
            raise ValueError('Train/dev/test essay ID leakage')

def metric_row(run,k,pid,met,stage):
    out={**run,'heldout_prompt':pid,'fewshot_k':k,'stage':stage}
    out.update({'regression_qwk':met['mean_qwk'],'regression_rmse':met['mean_rmse'],
                'loss':met['loss'],'reg_loss':met['reg_loss'],'ce_loss':met['ce_loss']})
    return out

def aggregate_metrics(args,held,runs,shots,pid):
    rows=[]
    for b in sorted(set(ints(args.base_seeds))):
        path=held/'diagnostics'/('zero_base_seed_'+str(b))/'zero_shot_test_metrics.json'
        if path.is_file():rows.append(metric_row({'run_id':0,'base_seed':b,'split_seed':b,
            'adaptation_seed':0,'is_repeat':False,'run_name':'zero_base_seed_'+str(b)},0,pid,json.loads(path.read_text()),'zero_shot'))
    for run in runs:
        for k in shots:
            path=held/run['run_name']/('k_'+str(k))/'final_test_metrics.json'
            if path.is_file():rows.append(metric_row(run,k,pid,json.loads(path.read_text()),'lora_adapted'))
    if not rows:return
    frame=pd.DataFrame(rows)
    qdir=Path(args.output_root)/args.qwk_results_dirname;qdir.mkdir(parents=True,exist_ok=True)
    frame.to_csv(qdir/'all_test_qwk_by_repeat.csv',index=False)
    for k in [0]+shots:
        frame[frame.fewshot_k==k].to_csv(qdir/(('zero_shot' if k==0 else 'lora_k'+str(k))+'_test_qwk_by_repeat.csv'),index=False)
    columns=['regression_qwk','regression_rmse','loss','reg_loss','ce_loss']
    agg=frame.groupby(['heldout_prompt','fewshot_k'])[columns].agg(['mean','std','count']).reset_index()
    agg.columns=['_'.join(str(v) for v in c if v) for c in agg.columns]
    agg.to_csv(qdir/'test_metrics_aggregate.csv',index=False)

def main():
    args=parse_args()
    if args.grad_accum_steps<1 or args.num_epochs<1:raise ValueError('Invalid accumulation/epochs')
    shots=sorted(set(ints(args.fewshot_sizes)))
    diagn=set(ints(args.diagnostic_shots))
    if not diagn.issubset(set(shots)|{0}):raise ValueError('Diagnostics requested for untrained K')
    if args.diagnostic_max_essays>0:print('WARNING: PARTIAL TEST diagnostic run; not publishable',flush=True)
    outroot=Path(args.output_root);outroot.mkdir(parents=True,exist_ok=True)
    all_df=read_tsv(args.data_path,args)
    with open(args.prompt_meta_json) as f:meta=json.load(f)
    meta={normalize_prompt_id(k):v for k,v in meta.get('prompts',meta).items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(all_df,[args.trait]);pmap=build_prompt_text_map()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('V21-M/V24 LoRA',device,'shots',shots,'diagnostics',sorted(diagn),flush=True)
    for pid in [normalize_prompt_id(s) for s in args.heldout_prompts.split(',') if s.strip()]:
        splroot=Path(args.split_root)/('heldout_'+pid)
        fixed=read_tsv(splroot/'test.tsv',args);verify(fixed,args,pid,'fixed test')
        runs=schedule_30(splroot,ints(args.base_seeds),ints(args.seeds),args.seed,args.repeat_adaptation_seed)
        held=outroot/('heldout_'+pid);held.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(runs).to_csv(held/'run_schedule_30.csv',index=False)
        done_zero=set()
        for run in runs:
            base_seed=run['base_seed'];split_seed=run['split_seed']
            basepath=checkpoint_path(args,pid,base_seed)
            ck=load_base_checkpoint(basepath,pid,base_seed,args)
            cfg=dataset_config(ck,args)
            weights={'regression_weight':float(args.regression_weight if args.regression_weight is not None else ck.get('regression_weight',1.)),
                     'ce_weight':float(args.ce_weight if args.ce_weight is not None else ck.get('ce_weight',.1))}
            if weights['regression_weight']<=0 or weights['ce_weight']<0:raise ValueError('Invalid loss weights')
            tokenizer=AutoTokenizer.from_pretrained(basepath,use_fast=True)
            def ds_make(f):return make_dataset(f,tokenizer,[args.trait],cfg,pmap,ranges,fallback,meta)
            test_ds=ds_make(fixed)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                num_workers=args.num_workers,pin_memory=device.type=='cuda')
            zero_dir=held/'diagnostics'/('zero_base_seed_'+str(base_seed))
            zero_met_file=zero_dir/'zero_shot_test_metrics.json'
            if base_seed not in done_zero:
                done_zero.add(base_seed);zero_dir.mkdir(parents=True,exist_ok=True)
                if not(args.skip_existing and zero_met_file.is_file() and (
                    not(args.run_diagnostics and 0 in diagn) or (zero_dir/'diagnostic_summary.json').is_file())):
                    set_seed(base_seed);model=create_model(ck,device)
                    met=evaluate(model,test_loader,test_ds,args,ranges,fallback,device,weights)
                    save_json(met,zero_met_file)
                    predictions(model,test_loader,test_ds,fixed,args,ranges,fallback,device).to_csv(zero_dir/'zero_shot_test_predictions.csv',index=False)
                    if args.run_diagnostics and 0 in diagn:
                        meta0={'heldout_prompt':pid,'fewshot_k':0,'run_id':0,
                            'base_seed':base_seed,'split_seed':base_seed,'adaptation_seed':0,
                            'run_name':'zero_base_seed_'+str(base_seed)}
                        run_diagnostics(model,test_loader,test_ds,args,device,zero_dir,meta0,ranges,fallback)
                    del model
                    if device.type=='cuda':torch.cuda.empty_cache()
            run_dir=held/run['run_name'];run_dir.mkdir(parents=True,exist_ok=True)
            for k in shots:
                kdir=run_dir/('k_'+str(k));kdir.mkdir(parents=True,exist_ok=True)
                required=[kdir/'final_test_metrics.json',kdir/'final_test_predictions.csv',kdir/'best_lora_trainable.pt']
                if args.run_diagnostics and k in diagn:required.append(kdir/'diagnostics'/'diagnostic_summary.json')
                if args.skip_existing and all(f.is_file() for f in required):
                    print('SKIP',kdir,flush=True);continue
                trainpath=splroot/('seed_'+str(split_seed))/('fewshot_'+str(k)+'.tsv')
                devpath=splroot/('seed_'+str(split_seed))/args.dev_file_template.format(k=k)
                if not trainpath.exists() or not devpath.exists():raise FileNotFoundError(f'Missing {trainpath} or {devpath}')
                train_df=read_tsv(trainpath,args);dev_df=read_tsv(devpath,args)
                verify(train_df,args,pid,'fewshot',k);verify(dev_df,args,pid,'dev');disjoint(train_df,dev_df,fixed,args)
                train_ds=ds_make(train_df);dev_ds=ds_make(dev_df)
                generator=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=generator,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                print(f"Run={run['run_id']:02d}/30 base={base_seed} split={split_seed} adapt={run['adaptation_seed']} k={k}",flush=True)
                set_seed(run['adaptation_seed'])
                model=attach_lora(create_model(ck,device),args)
                before=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,weights)
                model,best_epoch,best_q,ntrain=train_one(model,train_loader,dev_loader,dev_ds,args,
                    device,kdir,ranges,fallback,weights)
                dev_final=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,weights)
                test_final=evaluate(model,test_loader,test_ds,args,ranges,fallback,device,weights)
                save_json(before,kdir/'before_dev_metrics.json');save_json(dev_final,kdir/'final_dev_metrics.json')
                save_json(test_final,kdir/'final_test_metrics.json')
                predictions(model,dev_loader,dev_ds,dev_df,args,ranges,fallback,device).to_csv(kdir/'final_dev_predictions.csv',index=False)
                predictions(model,test_loader,test_ds,fixed,args,ranges,fallback,device).to_csv(kdir/'final_test_predictions.csv',index=False)
                if args.run_diagnostics and k in diagn:
                    dmeta={**run,'heldout_prompt':pid,'fewshot_k':k}
                    run_diagnostics(model,test_loader,test_ds,args,device,kdir/'diagnostics',dmeta,ranges,fallback)
                save_json({**run,'heldout_prompt':pid,'fewshot_k':k,'base_checkpoint_path':basepath,
                    'fewshot_train_path':str(trainpath),'fewshot_dev_path':str(devpath),
                    'best_epoch':best_epoch,'best_dev_qwk':best_q,'trainable_params':ntrain,
                    'loss_weights':weights,'test_qwk':test_final['mean_qwk'],
                    'test_rmse':test_final['mean_rmse']},kdir/'run_config.json')
                print('Final test QWK',test_final['mean_qwk'],'RMSE',test_final['mean_rmse'],flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader
                if device.type=='cuda':torch.cuda.empty_cache()
            del test_ds,test_loader
        aggregate_metrics(args,held,runs,shots,pid)
    if args.run_diagnostics:aggregate_diagnostics(args.output_root)
    print('V21-M/V24 LoRA finished',flush=True)

if __name__=='__main__':main()
