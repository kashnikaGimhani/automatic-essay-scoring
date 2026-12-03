#!/usr/bin/env python3
"""V19 LoRA few-shot adaptation: 30 crossed runs; frozen rubric encoder.
Test-only V19 diagnostics at 0/8/64 shot via diagnostics.py. No test-label training.
"""
import os, json, math, argparse, copy, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from utils import (TRAIT_COLUMNS, ensure_dir, save_json, set_seed, normalize_prompt_id,
                   parse_prompt_list, build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback)
from base_aes import (RubricLevelAESDataset, SharedRubricLevelScorer, load_prompt_meta,
                      evaluate_model, predict_to_dataframe, masked_regression_loss_local,
                      count_parameters, get_score_level_rubric_items)
from diagnostics import run_diagnostics, aggregate_diagnostics
ARCH='evidence_only_cross_attention_regression_v1'

def ints(s): return [int(x.strip()) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='V19 evidence-only AES LoRA adaptation + diagnostics')
    for f in ('data_path','split_root','base_root','output_root','prompt_meta_json'):
        p.add_argument('--'+f,required=True)
    p.add_argument('--base_ckpt_prefix',default='base_prompt')
    p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match',action='store_true')
    p.add_argument('--qwk_results_dirname',default='qwk_results_2')
    p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay')
    p.add_argument('--id_col',default='essay_id')
    p.add_argument('--trait',choices=list(TRAIT_COLUMNS),default='organization')
    p.add_argument('--heldout_prompts',default='2')
    p.add_argument('--fewshot_sizes',default='8,64')
    p.add_argument('--base_seeds',default='12,22,32,42,52')
    p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=1001)
    p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
    p.add_argument('--dev_file_template',default='dev_{k}.tsv')
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--eval_batch_size',type=int,default=2)
    p.add_argument('--grad_accum_steps',type=int,default=4)
    p.add_argument('--num_epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--num_workers',type=int,default=2)
    p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--lr',type=float,default=5e-4)
    p.add_argument('--cross_attn_lr',type=float,default=2e-4)
    p.add_argument('--alignment_lr',type=float,default=5e-4)
    p.add_argument('--freeze_alignment_modules',action='store_true')
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse')
    p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=1.)
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--lora_r',type=int,default=8)
    p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=.1)
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias',choices=['none'],default='none')
    p.add_argument('--use_rslora',action='store_true')
    p.add_argument('--use_dora',action='store_true')
    p.add_argument('--run_diagnostics',action='store_true')
    p.add_argument('--diagnostic_shots',default='0,8,64')
    p.add_argument('--diagnostic_max_essays',type=int,default=0)
    p.add_argument('--diagnostic_no_interventions',action='store_true')
    p.add_argument('--skip_existing',action='store_true')
    return p.parse_args()

def read_tsv(path,args):
    x=pd.read_csv(path,sep=args.sep)
    x[args.prompt_col]=x[args.prompt_col].map(normalize_prompt_id)
    if args.trait in x:x[args.trait]=pd.to_numeric(x[args.trait],errors='coerce')
    return x

def base_dir_for(args,heldout,seed):
    return os.path.join(args.base_root,args.base_checkpoint_template.format(
        base_ckpt_prefix=args.base_ckpt_prefix,heldout_prompt=heldout,seed=seed))

def checkpoint_for(directory,heldout,seed,args):
    path=os.path.join(directory,'best_model.pt')
    if not os.path.isfile(path):raise FileNotFoundError(path)
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    if ckpt.get('model_architecture')!=ARCH:
        raise ValueError(f'Not V19 checkpoint {path}; architecture={ckpt.get("model_architecture")}')
    if ckpt.get('trait_cols')!=[args.trait]:raise ValueError('Checkpoint trait mismatch')
    if normalize_prompt_id(ckpt.get('heldout_prompt'))!=heldout:raise ValueError('Checkpoint heldout mismatch')
    if int(ckpt.get('seed',-1))!=seed:
        if args.strict_seed_match:raise ValueError('Checkpoint base seed mismatch')
        print('WARNING: checkpoint seed mismatch',flush=True)
    return ckpt

def instantiate_base(ckpt,device):
    m=SharedRubricLevelScorer(essay_model_name=ckpt['essay_model_name'],rubric_model_name=ckpt['rubric_model_name'],
        dropout=float(ckpt.get('dropout',.1)),cross_attn_heads=int(ckpt.get('cross_attn_heads',8)),
        alignment_hidden=int(ckpt.get('alignment_hidden',512)),pooling_type=ckpt.get('pooling_type','mean'),
        freeze_rubric_encoder=True,trait_cols=ckpt['trait_cols'],
        rubric_lora_r=int(ckpt.get('rubric_lora_r',8)),
        rubric_lora_alpha=int(ckpt.get('rubric_lora_alpha',16)),
        rubric_lora_dropout=float(ckpt.get('rubric_lora_dropout',.1)),
        rubric_lora_target_modules=ckpt.get('rubric_lora_target_modules','query_proj,key_proj,value_proj'))
    m.load_state_dict(ckpt['model_state_dict'],strict=True)
    return m.to(device)

def add_essay_lora(model,args):
    model.essay_encoder=get_peft_model(model.essay_encoder,LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,r=args.lora_r,
        lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
        target_modules=[x.strip() for x in args.lora_target_modules.split(',') if x.strip()],
        bias=args.lora_bias,use_rslora=args.use_rslora,use_dora=args.use_dora))
    return model

def mark_trainable(model,freeze_alignment):
    for p in model.parameters():p.requires_grad=False
    for name,p in model.essay_encoder.named_parameters():
        if 'lora_' in name or 'modules_to_save' in name:p.requires_grad=True
    if not freeze_alignment:
        for mod in (model.rubric_projection,model.cross_attention,model.evidence_norm,
                    model.rubric_pooler,model.matching_mlp,model.regression_mlp):
            if mod is not None:
                for p in mod.parameters():p.requires_grad=True
    # All source-trained rubric LoRA weights are frozen for target adaptation.
    for p in model.rubric_encoder.parameters():p.requires_grad=False
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No essay LoRA parameters are trainable')

def optimizer_for(model,args):
    lo,ca,heads=[],[],[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('essay_encoder.'):lo.append(p)
        elif name.startswith(('cross_attention.','evidence_norm.','rubric_projection.','rubric_pooler.')):ca.append(p)
        else:heads.append(p)
    groups=[]
    for params,lr in ((lo,args.lr),(ca,args.cross_attn_lr),(heads,args.alignment_lr)):
        if params:groups.append({'params':params,'lr':lr,'weight_decay':args.weight_decay})
    return torch.optim.AdamW(groups)

def forward_batch(m,b,device):
    return m(b['input_ids'].to(device),b['attention_mask'].to(device),
             b['score_rubric_input_ids'].to(device),b['score_rubric_attention_mask'].to(device),
             b['candidate_mask'].to(device),b['candidate_values_norm'].to(device),
             sentence_ids=b['sentence_ids'].to(device))

def trainable_state(model):
    sd=model.state_dict()
    return {n:sd[n].detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}

def evaluate(m,loader,ds,args,ranges,fallback,device):
    return evaluate_model(m,loader,ds,[args.trait],ranges,fallback,device,args.round_step,
                          args.loss_type,args.huber_delta,args.regression_weight,0.0)

def predictions(m,loader,ds,df,args,ranges,fallback,device):
    return predict_to_dataframe(m,loader,ds,df,[args.trait],ranges,fallback,device,
                                 args.round_step,args.id_col,args.prompt_col,args.text_col)

def train_one(m,trainloader,devloader,devds,args,ranges,fallback,device,kdir):
    mark_trainable(m,args.freeze_alignment_modules)
    opt=optimizer_for(m,args)
    total=max(1,math.ceil(len(trainloader)/args.grad_accum_steps)*args.num_epochs)
    sched=get_linear_schedule_with_warmup(opt,int(total*args.warmup_ratio),total)
    amp=device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    best=-float('inf');epoch_best=-1;stale=0;history=[]
    saved=os.path.join(kdir,'best_v19_lora_trainable.pt')
    for epoch in range(1,args.num_epochs+1):
        m.train();m.rubric_encoder.eval();opt.zero_grad(set_to_none=True)
        losses=[]
        for i,b in enumerate(tqdm(trainloader,desc=f'V19 epoch {epoch}',leave=False),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                out=forward_batch(m,b,device)
                reg=masked_regression_loss_local(out['preds'],b['labels'].to(device),
                                b['label_mask'].to(device),args.loss_type,args.huber_delta)
                loss=args.regression_weight*reg
            scaler.scale(loss/args.grad_accum_steps).backward()
            if i%args.grad_accum_steps==0 or i==len(trainloader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);sched.step()
            losses.append(float(loss.detach()))
        dev=evaluate(m,devloader,devds,args,ranges,fallback,device)
        q=float(dev['mean_qwk'])
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),
                        'dev_mean_qwk':q,'dev_mean_rmse':dev['mean_rmse'],'dev_loss':dev['loss']})
        print(f'  epoch={epoch} train={np.mean(losses):.5f} dev_qwk={q:.5f} dev_rmse={dev["mean_rmse"]:.5f}',flush=True)
        if epoch_best<0 or (np.isfinite(q) and q>best):
            epoch_best=epoch;best=q if np.isfinite(q) else -float('inf');stale=0
            torch.save({'trainable_state_dict':trainable_state(m),'architecture':ARCH+'_essay_lora',
                        'best_epoch':epoch,'dev_qwk':best,'lora_r':args.lora_r,
                        'lora_alpha':args.lora_alpha,'lora_target_modules':args.lora_target_modules},saved)
        else:stale+=1
        if stale>=args.patience:break
    state=torch.load(saved,map_location='cpu',weights_only=False)['trainable_state_dict']
    missing,unexpected=m.load_state_dict(state,strict=False)
    if unexpected:raise RuntimeError(f'Unexpected adapted params {unexpected[:5]}')
    return m,history,epoch_best,best

def splits_by_seed(root,seeds):
    test=os.path.join(root,'test.tsv')
    if not os.path.isfile(test):raise FileNotFoundError(test)
    res={}
    for s in seeds:
        d=os.path.join(root,f'seed_{s}')
        if not os.path.isdir(d):raise FileNotFoundError(d)
        res[s]={'split_dir':d,'test_path':test}
    return res

def schedule_30(splits,bases,seed,repeat):
    if len(bases)!=5 or len(set(bases))!=5 or set(bases)!=set(splits):
        raise ValueError('30-run design requires five matched unique base/split seeds')
    if seed==repeat:raise ValueError('Repeat adaptation seed must differ')
    result=[];i=1
    for b in bases:
        for s in sorted(splits):
            result.append(dict(run_id=i,base_seed=b,split_seed=s,adaptation_seed=seed,
                is_repeat=False,schedule_phase='crossed_5x5',
                run_name=f'run_{i:02d}_B{b}_S{s}_A{seed}',**splits[s]));i+=1
    for b in bases:
        result.append(dict(run_id=i,base_seed=b,split_seed=b,adaptation_seed=repeat,
            is_repeat=True,schedule_phase='diagonal_repeat',
            run_name=f'run_{i:02d}_B{b}_S{b}_A{repeat}',**splits[b]));i+=1
    return result

def validate_split(df,tag,args,prompt,size=None):
    if size is not None and len(df)!=size:raise ValueError(f'{tag}: expected {size}, got {len(df)}')
    if df.empty or args.trait not in df or df[args.trait].isna().any():raise ValueError(f'{tag}: missing essay/label')
    if not (df[args.prompt_col]==prompt).all():raise ValueError(f'{tag}: wrong prompt')

def check_disjoint(train,dev,test,args):
    if all(args.id_col in d.columns for d in (train,dev,test)):
        sets=[set(d[args.id_col].dropna().astype(str)) for d in (train,dev,test)]
        if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:
            raise ValueError('Fewshot, dev, test must have disjoint essay ids')

def metric_row(stage,metrics,run,k,heldout,trait):
    detail=metrics.get('trait_metrics',{}).get(trait,{})
    return {'stage':stage,'heldout_prompt':heldout,'run_id':run['run_id'],
            'repeat_name':run['run_name'],'base_seed':run['base_seed'],
            'split_seed':run['split_seed'],'adaptation_seed':run['adaptation_seed'],
            'is_repeat':run['is_repeat'],'schedule_phase':run['schedule_phase'],
            'fewshot_k':k,'test_mean_qwk':metrics.get('mean_qwk',np.nan),
            'test_mean_rmse':metrics.get('mean_rmse',np.nan),
            f'test_{trait}_qwk':detail.get('qwk',np.nan),
            f'test_{trait}_rmse':detail.get('rmse',np.nan),f'test_{trait}_n':detail.get('n',0)}

def persist_metrics(rows_zero,rows_adapt,out,args):
    qdir=os.path.join(out,args.qwk_results_dirname);ensure_dir(qdir)
    z=pd.DataFrame(rows_zero).drop_duplicates(['heldout_prompt','base_seed']) if rows_zero else pd.DataFrame()
    a=pd.DataFrame(rows_adapt).drop_duplicates(['heldout_prompt','run_id','fewshot_k']) if rows_adapt else pd.DataFrame()
    z.to_csv(os.path.join(qdir,'zero_shot_test_qwk_by_base_seed.csv'),index=False)
    a.to_csv(os.path.join(qdir,'lora_test_qwk_by_repeat.csv'),index=False)
    for name,df,cols in [('zero_shot_test_mean_qwk_across_repeats.csv',z,['heldout_prompt']),
                         ('lora_test_mean_qwk_across_repeats.csv',a,['heldout_prompt','fewshot_k'])]:
        if len(df):
            s=df.groupby(cols,dropna=False)['test_mean_qwk'].agg(mean_test_mean_qwk='mean',
                 std_test_mean_qwk='std',num_repeats='count').reset_index()
        else:s=pd.DataFrame()
        s.to_csv(os.path.join(qdir,name),index=False)
    pd.concat([z,a],ignore_index=True).to_csv(os.path.join(qdir,'all_test_qwk_by_repeat.csv'),index=False)

def main():
    args=parse_args()
    if args.diagnostic_max_essays<0:raise ValueError('diagnostic_max_essays must be >=0')
    if any(k not in (0,8,64) for k in ints(args.diagnostic_shots)):
        raise ValueError('Diagnostics allowed at 0,8,64 only')
    if not set(ints(args.diagnostic_shots)).issubset(set(ints(args.fewshot_sizes))|{0}):
        raise ValueError('Request 8 and/or 64 in --fewshot_sizes to diagnose them')
    if args.batch_size<1 or args.grad_accum_steps<1:raise ValueError('Invalid batch/accumulation')
    ensure_dir(args.output_root)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    master=read_tsv(args.data_path,args)
    prompts=sorted(master[args.prompt_col].unique().tolist())
    heldouts=parse_prompt_list(args.heldout_prompts,prompts)
    bases,seeds=ints(args.base_seeds),ints(args.seeds)
    ks=sorted(set(ints(args.fewshot_sizes)))
    diagshots=set(ints(args.diagnostic_shots))
    meta=load_prompt_meta(args.prompt_meta_json)
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(master,[args.trait])
    prompt_map=build_prompt_text_map()
    all_zero=[];all_adapt=[];run_summaries=[]
    for heldout in heldouts:
        heldout=normalize_prompt_id(heldout)
        if not get_score_level_rubric_items(meta,heldout,args.trait,args.score_rubric_text_field):
            raise ValueError(f'No rubric levels for heldout {heldout}')
        splitroot=os.path.join(args.split_root,'heldout_'+heldout)
        splits=splits_by_seed(splitroot,seeds)
        schedule=schedule_30(splits,bases,args.seed,args.repeat_adaptation_seed)
        heldout_out=os.path.join(args.output_root,'heldout_'+heldout);ensure_dir(heldout_out)
        pd.DataFrame(schedule).to_csv(os.path.join(heldout_out,'run_schedule_30.csv'),index=False)
        test_df=read_tsv(os.path.join(splitroot,'test.tsv'),args)
        validate_split(test_df,'test',args,heldout)
        # Cache only the base checkpoint & its zero-shot result per distinct base seed.
        for run in schedule:
            rid=run['run_id'];bseed=run['base_seed'];aseed=run['adaptation_seed']
            print(f'V19 heldout={heldout} run={rid:02d}/30 base={bseed} split={run["split_seed"]} adapt={aseed}',flush=True)
            base_dir=base_dir_for(args,heldout,bseed)
            ckpt=checkpoint_for(base_dir,heldout,bseed,args)
            base_train_config=os.path.join(base_dir,'training_config.json')
            config=json.load(open(base_train_config)) if os.path.isfile(base_train_config) else {}
            if config.get('score_rubric_text_field',args.score_rubric_text_field)!=args.score_rubric_text_field:
                raise ValueError('Rubric text field differs from V19 base checkpoint')
            essay_tokenizer=AutoTokenizer.from_pretrained(base_dir,use_fast=True)
            rubric_dir=os.path.join(base_dir,'rubric_tokenizer')
            rubric_tokenizer=AutoTokenizer.from_pretrained(rubric_dir if os.path.isdir(rubric_dir) else ckpt['rubric_model_name'],use_fast=True)
            dkwargs=dict(essay_tokenizer=essay_tokenizer,rubric_tokenizer=rubric_tokenizer,
                trait_cols=[args.trait],prompt_col=args.prompt_col,text_col=args.text_col,
                prompt_text_map=prompt_map,score_ranges=ranges,global_trait_fallback=fallback,
                max_length=int(ckpt.get('max_length',480)),rubric_max_length=int(ckpt.get('rubric_max_length',256)),
                prompt_meta=meta,score_rubric_text_field=args.score_rubric_text_field,
                include_source_excerpt=False,source_excerpt_chars=1200,
                include_prompt_id_in_essay_encoder=bool(config.get('include_prompt_id_in_essay_encoder',True)),
                mil_max_sentences=int(config.get('max_sentences',48)))
            test_ds=RubricLevelAESDataset(test_df,**dkwargs)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                num_workers=args.num_workers,pin_memory=device.type=='cuda')
            run_dir=os.path.join(heldout_out,run['run_name']);ensure_dir(run_dir)
            if not any(z['heldout_prompt']==heldout and z['base_seed']==bseed for z in all_zero):
                baseline=instantiate_base(ckpt,device)
                zero=evaluate(baseline,test_loader,test_ds,args,ranges,fallback,device)
                save_json(zero,os.path.join(heldout_out,f'zero_shot_base_seed_{bseed}_metrics.json'))
                predictions(baseline,test_loader,test_ds,test_df,args,ranges,fallback,device).to_csv(
                    os.path.join(heldout_out,f'zero_shot_base_seed_{bseed}_predictions.csv'),index=False)
                all_zero.append(metric_row('zero_shot',zero,run,0,heldout,args.trait))
                if args.run_diagnostics and 0 in diagshots:
                    run_diagnostics(baseline,test_loader,test_ds,test_df,args,ranges,fallback,device,
                        os.path.join(heldout_out,'diagnostics',f'zero_base_seed_{bseed}'),0,run,
                        skip_interventions=args.diagnostic_no_interventions)
                    aggregate_diagnostics(args.output_root)
                del baseline
                if device.type=='cuda':torch.cuda.empty_cache()
            persist_metrics(all_zero,all_adapt,args.output_root,args)
            for k in ks:
                train_file=os.path.join(run['split_dir'],f'fewshot_{k}.tsv')
                dev_file=os.path.join(run['split_dir'],args.dev_file_template.format(k=k))
                if not os.path.isfile(train_file) or not os.path.isfile(dev_file):
                    raise FileNotFoundError(f'Missing K={k} data {train_file} / {dev_file}')
                kout=os.path.join(run_dir,f'k_{k}');ensure_dir(kout)
                if args.skip_existing and os.path.isfile(os.path.join(kout,'final_test_predictions.csv')):
                    print(f'K={k} already exists; skipping',flush=True);continue
                train_df=read_tsv(train_file,args);dev_df=read_tsv(dev_file,args)
                validate_split(train_df,f'fewshot_{k}',args,heldout,size=k)
                validate_split(dev_df,f'dev_{k}',args,heldout)
                check_disjoint(train_df,dev_df,test_df,args)
                train_ds=RubricLevelAESDataset(train_df,**dkwargs)
                dev_ds=RubricLevelAESDataset(dev_df,**dkwargs)
                gen=torch.Generator().manual_seed(aseed)
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=gen,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                set_seed(aseed)
                model=add_essay_lora(instantiate_base(ckpt,device),args)
                before=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device)
                model,history,be,bq=train_one(model,train_loader,dev_loader,dev_ds,args,ranges,fallback,device,kout)
                dev=evaluate(model,dev_loader,dev_ds,args,ranges,fallback,device)
                final=evaluate(model,test_loader,test_ds,args,ranges,fallback,device)
                save_json({'history':history},os.path.join(kout,'training_history.json'))
                for name,obj in (('zero_shot_dev_metrics.json',before),('final_dev_metrics.json',dev),
                                 ('final_test_metrics.json',final)):
                    save_json(obj,os.path.join(kout,name))
                predictions(model,dev_loader,dev_ds,dev_df,args,ranges,fallback,device).to_csv(
                    os.path.join(kout,'final_dev_predictions.csv'),index=False)
                predictions(model,test_loader,test_ds,test_df,args,ranges,fallback,device).to_csv(
                    os.path.join(kout,'final_test_predictions.csv'),index=False)
                if args.run_diagnostics and k in diagshots:
                    run_diagnostics(model,test_loader,test_ds,test_df,args,ranges,fallback,device,
                        os.path.join(kout,'diagnostics'),k,run,
                        skip_interventions=args.diagnostic_no_interventions)
                    aggregate_diagnostics(args.output_root)
                cfg={'architecture':ARCH+'_essay_lora','heldout_prompt':heldout,'fewshot_k':k,
                     **{a:run[a] for a in ('run_id','run_name','base_seed','split_seed','adaptation_seed','is_repeat','schedule_phase')},
                     'best_epoch':be,'best_dev_qwk':bq,'final_dev_qwk':dev['mean_qwk'],
                     'final_test_qwk':final['mean_qwk'],'final_test_rmse':final['mean_rmse'],
                     'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,'lora_dropout':args.lora_dropout,
                     'freeze_alignment_modules':args.freeze_alignment_modules,
                     'train_path':train_file,'dev_path':dev_file,'test_path':run['test_path']}
                save_json(cfg,os.path.join(kout,'run_config.json'))
                run_summaries.append(cfg)
                all_adapt.append(metric_row('lora_adapted',final,run,k,heldout,args.trait))
                persist_metrics(all_zero,all_adapt,args.output_root,args)
                pd.DataFrame(run_summaries).to_csv(os.path.join(args.output_root,'v19_lora_summary.csv'),index=False)
                print(f'  K={k} QWK={final["mean_qwk"]:.5f} RMSE={final["mean_rmse"]:.5f}',flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader
                gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    if args.run_diagnostics:aggregate_diagnostics(args.output_root)
    print('V19 LoRA adaptation and requested diagnostics completed.',flush=True)

if __name__=='__main__':main()
