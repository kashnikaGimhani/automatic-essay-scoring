#!/usr/bin/env python3
"""V23 full crossed-LoRA adaptation with explicit prototype supervision.

Based on the supplied V22 30-run adaptor and the EXACT accompanying V23 base_aes.py.
Every K starts from the source-trained V23 checkpoint. Target references are TRAIN
K essays only; LOO applied during training; dev/test labels never form prototypes.
Zero-shot references are saved SOURCE TRAIN records from V23 source base training.
"""
import argparse, copy, glob, json, math, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from utils import (TRAIT_COLUMNS,set_seed,normalize_prompt_id,build_prompt_text_map,
                   build_score_ranges_from_hardcoded,build_global_trait_fallback)
from base_aes import (ARCH,SequentialEvidenceRegressionScorer,make_dataset,forward_batch,
                      compute_losses,evaluate_model,predict_to_dataframe,
                      TrainingReferenceBank,build_reference_bank,attach_prototype_predictions,
                      prototype_auxiliary_losses)
from diagnostics import run_diagnostics,aggregate_diagnostics

HEADS=('evidence_cross_attention','matching_head','pooling_head','regression_head','prototype_projection')

def ints(s):return [int(x.strip()) for x in str(s).split(',') if x.strip()]
def dump(obj,path):
    os.makedirs(os.path.dirname(str(path)),exist_ok=True)
    with open(path,'w') as f:json.dump(obj,f,indent=2,allow_nan=True,default=lambda x:float(x) if isinstance(x,np.generic) else str(x))

def parse_args():
    p=argparse.ArgumentParser(description='V23 30-run crossed LoRA supervised prototype matching')
    for n in ('data_path','split_root','base_root','output_root','prompt_meta_json'):p.add_argument('--'+n,required=True)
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
    p.add_argument('--ce_weight',type=float,default=None)
    p.add_argument('--ordinal_weight',type=float,default=None)
    p.add_argument('--ordinal_margin',type=float,default=None)
    p.add_argument('--proto_ce_weight',type=float,default=None)
    p.add_argument('--proto_rank_weight',type=float,default=None)
    p.add_argument('--prototype_ordinal_margin',type=float,default=None)
    p.add_argument('--prototype_temperature',type=float,default=None)
    p.add_argument('--prototype_reference_batch_size',type=int,default=1)
    p.add_argument('--fusion_weight',type=float,default=None,
                   help='Default 0.0: independent prediction comparisons, no fusion')
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=.1)
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias',choices=['none'],default='none')
    p.add_argument('--run_diagnostics',action='store_true')
    p.add_argument('--diagnostic_shots',default='0,8,64')
    p.add_argument('--diagnostic_max_essays',type=int,default=0,
                   help='0=full fixed test; >0 only for smoke testing with separate output root')
    p.add_argument('--skip_existing',action='store_true')
    return p.parse_args()

def read_tsv(path,args):
    f=pd.read_csv(path,sep=args.sep)
    if args.prompt_col not in f:raise ValueError('Missing prompt column: '+str(path))
    f[args.prompt_col]=f[args.prompt_col].map(normalize_prompt_id)
    if args.trait in f:f[args.trait]=pd.to_numeric(f[args.trait],errors='coerce')
    return f

def checkpoint_path(args,heldout,seed):
    return os.path.join(args.base_root,args.base_checkpoint_template.format(
        base_ckpt_prefix=args.base_ckpt_prefix,heldout_prompt=heldout,seed=seed))

def load_ckpt(bp,heldout,base_seed,args):
    cp=os.path.join(bp,'best_model.pt')
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    if ck.get('model_architecture')!=ARCH:raise ValueError('Not a V23 checkpoint: '+cp)
    if normalize_prompt_id(ck.get('heldout_prompt'))!=heldout:raise ValueError('Heldout mismatch: '+cp)
    if ck.get('trait_cols')!=[args.trait]:raise ValueError('Trait mismatch: '+cp)
    if int(ck.get('seed',-1))!=base_seed:
        if args.strict_seed_match:raise ValueError('Base seed mismatch: '+cp)
        print('WARNING: mismatched base seed',cp,flush=True)
    if ck.get('score_rubric_text_field')!=args.score_rubric_text_field:
        raise ValueError('Rubric input configuration differs from V23 base')
    for key in ('prototype_dim','prototype_hidden','proto_ce_weight','proto_rank_weight','prototype_temperature',
                'ordinal_weight','ordinal_margin','exclude_prompt_id_in_essay_encoder'):
        if key not in ck:raise ValueError('V23 checkpoint missing '+key)
    if not ck['exclude_prompt_id_in_essay_encoder']:raise ValueError('V23 base must omit prompt ID')
    return ck

def data_config(ck,args):
    dc=argparse.Namespace(prompt_col=args.prompt_col,text_col=args.text_col,id_col=args.id_col)
    for key in ('max_length','essay_token_budget','rubric_token_budget','score_rubric_text_field','include_score_number'):
        if key not in ck:raise ValueError('V23 base missing tokenization '+key)
        setattr(dc,key,ck[key])
    dc.exclude_prompt_id_in_essay_encoder=True
    dc.include_source_excerpt=bool(ck.get('include_source_excerpt',False))
    dc.source_excerpt_chars=int(ck.get('source_excerpt_chars',1200))
    return dc

def loss_config(ck,args):
    fields=('regression_weight','ce_weight','ordinal_weight','ordinal_margin','proto_ce_weight',
            'proto_rank_weight','prototype_ordinal_margin','prototype_temperature','fusion_weight')
    defaults={'regression_weight':1.,'ce_weight':.5,'ordinal_weight':.1,'ordinal_margin':.5,
              'proto_ce_weight':.1,'proto_rank_weight':0.,'prototype_ordinal_margin':.5,
              'prototype_temperature':.1,'fusion_weight':0.}
    c={k:float(getattr(args,k) if getattr(args,k) is not None else ck.get(k,defaults[k])) for k in fields}
    if c['regression_weight']<=0 or c['prototype_temperature']<=0 or min(c.values())<0 or c['fusion_weight']>1:
        raise ValueError('Invalid loss/prototype temperature/fusion parameters')
    return c

def create_model(ck,device):
    model=SequentialEvidenceRegressionScorer(
        essay_model_name=ck['essay_model_name'],trait_cols=ck['trait_cols'],
        dropout=float(ck.get('dropout',.1)),cross_attn_heads=int(ck['cross_attn_heads']),
        matching_hidden=int(ck['matching_hidden']),pooling_hidden=int(ck['pooling_hidden']),
        regression_hidden=int(ck['regression_hidden']),
        prototype_hidden=int(ck['prototype_hidden']),prototype_dim=int(ck['prototype_dim']))
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device)

def attach_lora(model,args):
    from peft import LoraConfig,TaskType,get_peft_model
    targets=[t.strip() for t in args.lora_target_modules.split(',') if t.strip()]
    if not targets:raise ValueError('Missing LoRA target modules')
    conf=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,r=args.lora_r,
                    lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
                    target_modules=targets,bias=args.lora_bias)
    model.essay_encoder=get_peft_model(model.essay_encoder,conf)
    return model

def mark_trainable(model,args):
    for p in model.parameters():p.requires_grad=False
    for n,p in model.essay_encoder.named_parameters():
        if 'lora_' in n:p.requires_grad=True
    if not args.freeze_alignment_modules:
        for name in HEADS:
            for p in getattr(model,name).parameters():p.requires_grad=True
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No trainable LoRA parameters')
    if not args.freeze_alignment_modules and not any(p.requires_grad for p in model.prototype_projection.parameters()):
        raise RuntimeError('Prototype projection must be trainable')

def optimizer_for(model,args):
    groups={'lora':[],'cross':[],'heads':[]}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        group=('lora' if name.startswith('essay_encoder.') else
               'cross' if name.startswith('evidence_cross_attention.') else 'heads')
        groups[group].append(p)
    spec=[{'params':groups['lora'],'lr':args.lr,'weight_decay':args.weight_decay}]
    if groups['cross']:spec.append({'params':groups['cross'],'lr':args.cross_attn_lr or args.alignment_lr,'weight_decay':args.weight_decay})
    if groups['heads']:spec.append({'params':groups['heads'],'lr':args.alignment_lr,'weight_decay':args.weight_decay})
    return torch.optim.AdamW(spec)

def move(raw,device):return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in raw.items()}

def evaluate(model,loader,ds,args,ranges,fallback,device,losses,bank,source_transfer=False):
    c=losses
    return evaluate_model(model,loader,ds,[args.trait],ranges,fallback,device,
        args.round_step,args.loss_type,args.huber_delta,c['regression_weight'],c['ce_weight'],
        c['ordinal_weight'],c['ordinal_margin'],bank,c['prototype_temperature'],
        c['proto_ce_weight'],c['proto_rank_weight'],c['prototype_ordinal_margin'],
        source_transfer,c['fusion_weight'])

def predict(model,loader,ds,df,args,ranges,fallback,device,losses,bank,source_transfer=False):
    c=losses
    return predict_to_dataframe(model,loader,ds,df,[args.trait],ranges,fallback,device,
        args.round_step,args.id_col,args.prompt_col,args.text_col,bank,
        c['prototype_temperature'],source_transfer,c['fusion_weight'])

def save_trainable(model):
    state=model.state_dict(); train={n for n,p in model.named_parameters() if p.requires_grad}
    if not train.issubset(state):raise RuntimeError('Trainable parameters missing from model state dict')
    return {k:state[k].detach().cpu().clone() for k in train}

def reload_trainable(model,path,expected_arch):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck.get('model_architecture')!=expected_arch:raise ValueError('Wrong LoRA checkpoint architecture')
    weights=ck['trainable_state_dict']
    model_state=model.state_dict()
    for n,w in weights.items():
        if n not in model_state or tuple(model_state[n].shape)!=tuple(w.shape):
            raise ValueError('Missing or incompatible LoRA tensor: '+n)
    model.load_state_dict(weights,strict=False)
    return ck

def train_one(model,train_loader,ref_loader,train_ds,dev_loader,dev_ds,args,device,
              run_dir,ranges,fallback,c):
    """Each epoch: build train-only detached bank, strict LOO for train queries;
    post-epoch refresh for development. Restore best weights and REBUILD bank.
    """
    mark_trainable(model,args)
    opt=optimizer_for(model,args)
    steps=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    sch=get_linear_schedule_with_warmup(opt,int(args.warmup_ratio*steps),steps)
    amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
    best=-float('inf');best_epoch=0;stale=0;history=[]
    bestfile=os.path.join(run_dir,'best_lora_trainable.pt')
    for epoch in range(1,args.num_epochs+1):
        # IMPORTANT refresh bank BEFORE adaptation epoch with unchanged held-out training K.
        bank=build_reference_bank(model,ref_loader,train_ds,device)
        model.train();opt.zero_grad(set_to_none=True)
        sums=np.zeros(7,dtype=float);n=0
        for step,raw in enumerate(tqdm(train_loader,desc=f'V23 LoRA epoch {epoch}',leave=False),1):
            b=move(raw,device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                out=forward_batch(model,b,device)
                orig,reg,match,ordinal=compute_losses(out,b,device,args.loss_type,args.huber_delta,
                    c['regression_weight'],c['ce_weight'],c['ordinal_weight'],c['ordinal_margin'])
                out=attach_prototype_predictions(out,b,train_ds,bank,device,
                    temperature=c['prototype_temperature'],training=True,source_transfer=False)
                proto,proto_ce,proto_rank,coverage=prototype_auxiliary_losses(out,b,device,
                    c['proto_ce_weight'],c['proto_rank_weight'],c['prototype_ordinal_margin'])
                total=orig+proto
            group_start=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            group_size=min(args.grad_accum_steps,len(train_loader)-group_start)
            scaler.scale(total/group_size).backward()
            if step%args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);sch.step()
            sums+=np.array([total.detach().item(),reg.detach().item(),match.detach().item(),
                            ordinal.detach().item(),proto_ce.detach().item(),proto_rank.detach().item(),coverage]);n+=1
        bank=build_reference_bank(model,ref_loader,train_ds,device)
        dv=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,c,bank)
        qwk=float(dv['regression_qwk']);
        history.append({'epoch':epoch,'train_loss':sums[0]/max(1,n),
            'train_regression_loss':sums[1]/max(1,n),'train_matching_ce':sums[2]/max(1,n),
            'train_matching_ordinal':sums[3]/max(1,n),'train_prototype_ce':sums[4]/max(1,n),
            'train_prototype_rank':sums[5]/max(1,n),'train_prototype_gold_coverage':sums[6]/max(1,n),
            'dev_loss':dv['loss'],'dev_regression_qwk':qwk,'dev_regression_rmse':dv['regression_rmse'],
            'dev_prototype_qwk':dv['prototype_qwk'],'dev_prototype_rmse':dv['prototype_rmse'],
            'dev_prototype_gold_coverage':dv['prototype_gold_coverage']})
        if best_epoch==0 or (np.isfinite(qwk) and qwk>best):
            best=qwk if np.isfinite(qwk) else -float('inf');best_epoch=epoch;stale=0
            torch.save({'model_architecture':ARCH+'_joint_lora','trainable_state_dict':save_trainable(model),
                'best_epoch':epoch,'best_dev_mean_qwk':best,'loss_weights':c,
                'lora_config':{'r':args.lora_r,'alpha':args.lora_alpha,'dropout':args.lora_dropout,
                               'target_modules':args.lora_target_modules},
                'reference_kind':'target_fewshot_training',
                'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad)},bestfile)
        else:stale+=1
        print('V23 epoch={} loss={:.5f} reg={:.5f} CE={:.5f} ordinal={:.5f} protoCE={:.5f} protoRank={:.5f} coverage={:.3f} devQWK={:.5f} devProtoQWK={:.5f}'.format(
            epoch,*list(sums[:6]/max(1,n)),sums[6]/max(1,n),qwk,dv['prototype_qwk']),flush=True)
        if stale>=args.patience:break
    ck=reload_trainable(model,bestfile,ARCH+'_joint_lora')
    # Critically important: best saved weights, NOT last weights, define prototype bank!
    best_bank=build_reference_bank(model,ref_loader,train_ds,device)
    return model,best_bank,history,best_epoch,best,ck['trainable_params']

def schedule_30(split_root,bases,splits,seed,repeat):
    if len(bases)!=5 or len(set(bases))!=5 or set(bases)!=set(splits):
        raise ValueError('30-run protocol needs identical five base/split seeds')
    if seed==repeat:raise ValueError('Repeat adaptation seed must differ')
    for s in splits:
        if not os.path.isdir(os.path.join(split_root,'seed_'+str(s))):
            raise FileNotFoundError('Split missing: seed_'+str(s))
    runs=[]
    for b in bases:
        for s in sorted(splits):
            runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':s,
                         'adaptation_seed':seed,'is_repeat':False,'phase':'crossed_5x5'})
    for b in bases:
        runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':b,
                     'adaptation_seed':repeat,'is_repeat':True,'phase':'diagonal_repeat'})
    for r in runs:
        r['run_name']='run_{:02d}_B{}_S{}_A{}'.format(r['run_id'],r['base_seed'],r['split_seed'],r['adaptation_seed'])
    return runs

def verify(df,args,pid,tag,k=None):
    if df.empty:raise ValueError(tag+' empty')
    if k is not None and len(df)!=k:raise ValueError(f'{tag}: expected {k} rows, got {len(df)}')
    if args.trait not in df or df[args.trait].isna().any():raise ValueError(tag+' missing labels')
    if not (df[args.prompt_col]==pid).all():raise ValueError(tag+' wrong prompt')

def disjoint(train,dev,test,args):
    if all(args.id_col in d for d in (train,dev,test)):
        ids=[set(d[args.id_col].dropna().astype(str)) for d in (train,dev,test)]
        if ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]:
            raise ValueError('Train/dev/test essay ID overlap')

def metric_row(meta,k,pid,met,stage):
    row={**meta,'heldout_prompt':pid,'fewshot_k':k,'stage':stage}
    for name in ('regression','prototype','matching_expected','fused'):
        for metric in ('qwk','rmse','n'):
            row[name+'_'+metric]=met.get(name+'_'+metric,np.nan)
    row['prototype_gold_coverage']=met.get('prototype_gold_coverage',np.nan)
    return row

def main():
    args=parse_args();os.makedirs(args.output_root,exist_ok=True)
    if args.grad_accum_steps<1 or args.prototype_reference_batch_size<1:raise ValueError('Invalid batch/accumulation size')
    shots=sorted(set(ints(args.fewshot_sizes)));diagnostics=set(ints(args.diagnostic_shots))
    if not diagnostics.issubset(set(shots)|{0}):raise ValueError('Request diagnostics only for run K and/or 0')
    all_df=read_tsv(args.data_path,args)
    with open(args.prompt_meta_json) as f:meta=json.load(f)
    meta={normalize_prompt_id(k):v for k,v in meta.get('prompts',meta).items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(all_df,[args.trait]);prompt_map=build_prompt_text_map()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('V23 LoRA:',device,'shots',shots,'diagnostics',diagnostics,flush=True)
    for pid in [normalize_prompt_id(q) for q in args.heldout_prompts.split(',') if q.strip()]:
        root=os.path.join(args.split_root,'heldout_'+pid)
        fixed=read_tsv(os.path.join(root,'test.tsv'),args);verify(fixed,args,pid,'fixed_test')
        runs=schedule_30(root,ints(args.base_seeds),ints(args.seeds),args.seed,args.repeat_adaptation_seed)
        held=os.path.join(args.output_root,'heldout_'+pid);os.makedirs(held,exist_ok=True)
        pd.DataFrame(runs).to_csv(os.path.join(held,'run_schedule_30.csv'),index=False)
        base_zero_done=set()
        for run in runs:
            b,s=run['base_seed'],run['split_seed']
            bp=checkpoint_path(args,pid,b);ck=load_ckpt(bp,pid,b,args)
            dc=data_config(ck,args);c=loss_config(ck,args)
            tok=AutoTokenizer.from_pretrained(bp,use_fast=True)
            def make_ds(df):return make_dataset(df,tok,[args.trait],dc,prompt_map,ranges,fallback,meta)
            test_ds=make_ds(fixed)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                num_workers=args.num_workers,pin_memory=device.type=='cuda')
            run_dir=os.path.join(held,run['run_name']);os.makedirs(run_dir,exist_ok=True)
            zero_dir=os.path.join(held,'diagnostics','zero_base_seed_'+str(b))
            if b not in base_zero_done:
                base_zero_done.add(b);os.makedirs(zero_dir,exist_ok=True)
                print('V23 zero-shot base seed',b,flush=True)
                set_seed(b);model=create_model(ck,device)
                sourcebankfile=os.path.join(bp,'prototype_source_reference.pt')
                if not os.path.isfile(sourcebankfile):
                    raise FileNotFoundError('V23 base checkpoint lacks SOURCE reference: '+sourcebankfile)
                bankstate=torch.load(sourcebankfile,map_location='cpu',weights_only=False)
                if bankstate.get('model_architecture')!=ARCH or int(bankstate.get('seed',-1))!=b:
                    raise ValueError('Incompatible source prototype bank')
                source_bank=TrainingReferenceBank(bankstate['records'],int(ck['prototype_dim']))
                zero_metrics=evaluate(model,test_loader,test_ds,args,ranges,fallback,device,c,source_bank,True)
                dump(zero_metrics,os.path.join(zero_dir,'zero_shot_test_metrics.json'))
                predict(model,test_loader,test_ds,fixed,args,ranges,fallback,device,c,source_bank,True).to_csv(
                    os.path.join(zero_dir,'zero_shot_test_predictions.csv'),index=False)
                if args.run_diagnostics and 0 in diagnostics:
                    zero_meta={**run,'run_id':0,'split_seed':b,'adaptation_seed':0,
                               'run_name':'zero_base_seed_'+str(b),'heldout_prompt':pid,'fewshot_k':0}
                    run_diagnostics(model,test_loader,test_ds,args,device,zero_dir,source_bank,
                                    True,zero_meta,ranges,fallback,c)
                del model,source_bank
                if device.type=='cuda':torch.cuda.empty_cache()
            with open(os.path.join(zero_dir,'zero_shot_test_metrics.json')) as f:zero_met=json.load(f)
            dump(zero_met,os.path.join(run_dir,'zero_shot_test_metrics.json'))
            for k in shots:
                trainpath=os.path.join(root,'seed_'+str(s),'fewshot_'+str(k)+'.tsv')
                devpath=os.path.join(root,'seed_'+str(s),args.dev_file_template.format(k=k))
                if not os.path.isfile(trainpath) or not os.path.isfile(devpath):
                    raise FileNotFoundError('Missing train/dev split: '+trainpath+' | '+devpath)
                kd=os.path.join(run_dir,'k_'+str(k));os.makedirs(kd,exist_ok=True)
                required=[os.path.join(kd,x) for x in ('final_test_metrics.json','final_test_predictions.csv',
                           'best_lora_trainable.pt','prototype_target_reference.pt')]
                if args.run_diagnostics and k in diagnostics:
                    required.append(os.path.join(kd,'diagnostics','diagnostic_summary.json'))
                if args.skip_existing and all(os.path.isfile(x) for x in required):
                    print('SKIP completed',kd,flush=True);continue
                train_df=read_tsv(trainpath,args);dev_df=read_tsv(devpath,args)
                verify(train_df,args,pid,'fewshot training',k);verify(dev_df,args,pid,'development')
                disjoint(train_df,dev_df,fixed,args)
                train_ds,dev_ds=make_ds(train_df),make_ds(dev_df)
                tr_gen=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=tr_gen,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                ref_loader=DataLoader(train_ds,batch_size=args.prototype_reference_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                print(f'V23 run={run["run_id"]:02d}/30 base={b} split={s} adaptation={run["adaptation_seed"]} K={k}',flush=True)
                set_seed(run['adaptation_seed'])
                model=attach_lora(create_model(ck,device),args)
                initial_bank=build_reference_bank(model,ref_loader,train_ds,device)
                before=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,c,initial_bank)
                model,bank,hist,be,bq,ntrain=train_one(model,train_loader,ref_loader,train_ds,
                    dev_loader,dev_ds,args,device,kd,ranges,fallback,c)
                final_dev=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device,c,bank)
                final_test=evaluate(model,test_loader,test_ds,args,ranges,fallback,device,c,bank)
                for name,obj in [('before_dev_metrics',before),('final_dev_metrics',final_dev),
                                 ('final_test_metrics',final_test),('training_history',{'history':hist})]:
                    dump(obj,os.path.join(kd,name+'.json'))
                predict(model,dev_loader,dev_ds,dev_df,args,ranges,fallback,device,c,bank).to_csv(
                    os.path.join(kd,'final_dev_predictions.csv'),index=False)
                predict(model,test_loader,test_ds,fixed,args,ranges,fallback,device,c,bank).to_csv(
                    os.path.join(kd,'final_test_predictions.csv'),index=False)
                torch.save({'model_architecture':ARCH,'best_epoch':be,'reference_kind':'target_fewshot_training',
                            'fewshot_k':k,'split_seed':s,'records':bank.records,
                            'prototype_dim':int(ck['prototype_dim'])},
                            os.path.join(kd,'prototype_target_reference.pt'))
                meta_row={**run,'heldout_prompt':pid,'fewshot_k':k}
                if args.run_diagnostics and k in diagnostics:
                    run_diagnostics(model,test_loader,test_ds,args,device,os.path.join(kd,'diagnostics'),
                                    bank,False,meta_row,ranges,fallback,c)
                dump({**meta_row,'base_checkpoint_path':bp,'train_path':trainpath,'dev_path':devpath,
                     'best_epoch':be,'best_dev_qwk':bq,'trainable_params':ntrain,'loss_weights':c,
                     'test_regression_qwk':final_test['regression_qwk'],
                     'test_prototype_qwk':final_test['prototype_qwk'],
                     'test_regression_rmse':final_test['regression_rmse'],
                     'test_prototype_rmse':final_test['prototype_rmse']},os.path.join(kd,'run_config.json'))
                print('FINAL regression QWK %.5f proto QWK %.5f'%(final_test['regression_qwk'],final_test['prototype_qwk']),flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader,ref_loader,bank,initial_bank
                if device.type=='cuda':torch.cuda.empty_cache()
            del test_ds,test_loader
        # Rebuild the aggregate from disk after resume. Five, not 30, zero-shot rows.
        qwk=[]
        for b in sorted(set(ints(args.base_seeds))):
            path=os.path.join(held,'diagnostics','zero_base_seed_'+str(b),'zero_shot_test_metrics.json')
            if os.path.isfile(path):
                with open(path) as f:met=json.load(f)
                qwk.append(metric_row({'run_id':0,'base_seed':b,'split_seed':b,'adaptation_seed':0,
                                       'run_name':'zero_base_seed_'+str(b)},0,pid,met,'zero_shot'))
        for run in runs:
            for k in shots:
                path=os.path.join(held,run['run_name'],'k_'+str(k),'final_test_metrics.json')
                if os.path.isfile(path):
                    with open(path) as f:met=json.load(f)
                    qwk.append(metric_row(run,k,pid,met,'lora_adapted'))
        frame=pd.DataFrame(qwk)
        d=os.path.join(args.output_root,args.qwk_results_dirname);os.makedirs(d,exist_ok=True)
        frame.to_csv(os.path.join(d,'all_test_qwk_by_repeat.csv'),index=False)
        if len(frame):
            for k in [0]+shots:
                frame[frame.fewshot_k==k].to_csv(os.path.join(d,
                    ('zero_shot' if k==0 else 'lora_k'+str(k))+'_test_qwk_by_repeat.csv'),index=False)
            measurements=[x for x in frame if x.endswith(('_qwk','_rmse')) or x=='prototype_gold_coverage']
            agg=frame.groupby(['heldout_prompt','fewshot_k'])[measurements].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join(str(v) for v in col if v) for col in agg.columns]
            agg.to_csv(os.path.join(d,'test_metrics_aggregate.csv'),index=False)
        if args.run_diagnostics:aggregate_diagnostics(args.output_root)
    print('V23 LoRA finished. All prototypes built from appropriate TRAINING data.',flush=True)

if __name__=='__main__':main()
