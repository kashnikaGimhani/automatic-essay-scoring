#!/usr/bin/env python3
"""Few-shot LoRA adaptation of V15: joint DeBERTa + cross-level attention AES.

Place in the SAME directory as the exact V15 base_aes.py used to create checkpoints.
Strictly verifies its architecture and model configuration. No older rubric encoder,
evidence adapter, MIL, or independent cross-attention encoder is instantiated.

The old 5x5 + 5 repeated seed schedule, fixed held-out test, support/dev splits,
output CSVs and K-shot protocol are retained. Each K starts from the SAME base.
Trainable: DeBERTa LoRA Q/K/V, cross_level, matching_head, matching_correction.
Loss: normalized resolved-score MSE + soft CE + distance ranking (from base).
"""
import argparse
import gc
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
# The diagnostic module is stored beside this adaptor; no parent package import needed.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from diagnostics import run_diagnostics, aggregate_diagnostics

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))

from base_aes import (
    ARCH, RubricLevelAESDataset, SharedRubricLevelScorer, load_prompt_meta,
    evaluate_model, predict_to_dataframe, compute_losses, forward_batch,
    count_parameters,
)
from utils import (
    TRAIT_COLUMNS, ensure_dir, save_json, set_seed, normalize_prompt_id,
    build_prompt_text_map, build_score_ranges_from_hardcoded,
    build_global_trait_fallback, format_metrics_for_print,
)


def comma_ints(s):
    return [int(v.strip()) for v in str(s).split(',') if v.strip()]


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path',required=True)
    p.add_argument('--split_root',required=True)
    p.add_argument('--base_root',required=True)
    p.add_argument('--base_ckpt_prefix',default='base_prompt')
    p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match',action='store_true')
    p.add_argument('--output_root',required=True)
    p.add_argument('--qwk_results_dirname',default='qwk_results')
    p.add_argument('--prompt_meta_json',required=True)
    p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay')
    p.add_argument('--id_col',default='essay_id')
    p.add_argument('--trait',choices=list(TRAIT_COLUMNS),default='organization')
    p.add_argument('--heldout_prompts',default='2',help='Comma-separated target prompt IDs')
    p.add_argument('--fewshot_sizes',default='8,16,32,64')
    p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--base_seeds',default='12,22,32,42,52')
    p.add_argument('--dev_file_template',default='dev_{k}.tsv')
    p.add_argument('--seed',type=int,default=1001)
    p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
    p.add_argument('--num_epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--eval_batch_size',type=int,default=1)
    p.add_argument('--grad_accum_steps',type=int,default=4)
    p.add_argument('--num_workers',type=int,default=1)
    p.add_argument('--max_grad_norm',type=float,default=1.0)
    p.add_argument('--warmup_ratio',type=float,default=0.1)
    p.add_argument('--weight_decay',type=float,default=0.01)
    p.add_argument('--lr',type=float,default=5e-4,help='DeBERTa LoRA learning rate')
    p.add_argument('--cross_attn_lr',type=float,default=2e-4,help='V15 cross_level module LR')
    p.add_argument('--alignment_lr',type=float,default=5e-4,help='V15 matching-head LR')
    p.add_argument('--freeze_alignment_modules',action='store_true',help='LoRA-only ablation')
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse')
    p.add_argument('--huber_delta',type=float,default=1.0)
    p.add_argument('--regression_weight',type=float,default=1.0)
    p.add_argument('--ce_weight',type=float,default=1.0)
    p.add_argument('--ranking_weight',type=float,default=0.25)
    p.add_argument('--ranking_margin',type=float,default=0.5)
    p.add_argument('--round_step',type=float,default=1.0)
    p.add_argument('--lora_r',type=int,default=8)
    p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=0.1)
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias',choices=['none','all','lora_only'],default='none')
    p.add_argument('--use_rslora',action='store_true')
    p.add_argument('--use_dora',action='store_true')
    p.add_argument('--skip_existing',action='store_true',help='Skip completed K runs with run_config.json')
    p.add_argument('--run_ids',default='all',help='all or comma-separated IDs 1-30; useful for smoke tests')
    p.add_argument('--diagnose_shots',default='0,8,64',help='Only run test-time diagnostics at these K values')
    p.add_argument('--diagnose_essays',type=int,default=64,help='Stratified held-out diagnostic subset per checkpoint; 0=all')
    p.add_argument('--diagnose_rubric_essays',type=int,default=16,help='Smaller paired subset for expensive rubric re-encodings')
    p.add_argument('--diagnose_no_plots',action='store_true',help='Write CSV/NPZ only; skip matplotlib plots')
    p.add_argument('--diagnose_off',action='store_true',help='Disable test-time diagnostics')
    return p.parse_args()


def load_json_file(path):
    import json
    with open(path,'r',encoding='utf-8') as f:
        return json.load(f)


def load_checkpoint(path):
    try:
        return torch.load(path,map_location='cpu',weights_only=False)
    except TypeError as exc:
        if 'weights_only' not in str(exc):raise
        return torch.load(path,map_location='cpu')


def base_dir_for(a,heldout,seed):
    rel=a.base_checkpoint_template.format(base_ckpt_prefix=a.base_ckpt_prefix,heldout_prompt=heldout,seed=seed)
    return Path(a.base_root)/rel


def verify_base_rubric_metadata(base_dir, selected_metadata):
    """Require identical rubric/prompt metadata as the trained V15 base."""
    saved=Path(base_dir)/'prompt_meta_used.json'
    if not saved.is_file():
        raise FileNotFoundError(f'Base checkpoint missing prompt_meta_used.json: {saved}')
    if load_json_file(saved)!=selected_metadata:
        raise ValueError(f'Rubric metadata does not match the V15 base checkpoint at {saved}; '
                         'do not adapt with different descriptions or score levels')


def load_base(base_dir,trait,heldout,seed):
    path=Path(base_dir)/'best_model.pt'
    if not path.is_file():raise FileNotFoundError(path)
    ck=load_checkpoint(path)
    if ck.get('model_architecture')!=ARCH:
        raise ValueError(f'Wrong base architecture: {ck.get("model_architecture")!r}; expected {ARCH!r}. Use V15 base_aes.py, not a V13/V14 file.')
    if ck.get('trait_cols')!=[trait]:raise ValueError(f'Checkpoint trait mismatch: {ck.get("trait_cols")}')
    if normalize_prompt_id(ck.get('heldout_prompt'))!=heldout:raise ValueError('Held-out prompt mismatch in checkpoint')
    if int(ck.get('seed',-1))!=int(seed):raise ValueError('Base seed mismatch in checkpoint')
    expected_supervision='soft_target_ce_plus_normalized_distance_pairwise_rank'
    if ck.get('supervision')!=expected_supervision:
        raise ValueError('Base checkpoint does not use V15 soft-target CE and distance ranking')
    # Important: base may use non-default hidden sizes / head counts.
    model=SharedRubricLevelScorer(
        essay_model_name=ck['essay_model_name'],dropout=float(ck.get('dropout',.1)),
        trait_cols=[trait],gradient_checkpointing=False,
        cross_level_heads=int(ck['cross_level_heads']),
        cross_level_ffn_hidden=int(ck['cross_level_ffn_hidden']),
        matching_hidden=int(ck['matching_hidden']),
        position_scale=float(ck['position_scale']),residual_scale=float(ck['residual_scale']))
    model.load_state_dict(ck['model_state_dict'],strict=True)
    tok=AutoTokenizer.from_pretrained(str(base_dir),use_fast=True)
    # Avoid retaining the entire large state dictionary during LoRA application.
    ck={k:v for k,v in ck.items() if k!='model_state_dict'}
    return model,tok,ck


def add_lora(model,args):
    try:
        from peft import LoraConfig,TaskType,get_peft_model
    except ImportError as exc:
        raise ImportError('Install peft in the V15 virtual environment') from exc
    targets=[s.strip() for s in args.lora_target_modules.split(',') if s.strip()]
    config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
        r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
        target_modules=targets,bias=args.lora_bias,use_rslora=args.use_rslora,
        use_dora=args.use_dora)
    # Shared DeBERTa pair encoder; no separate rubric encoder exists.
    model.essay_encoder=get_peft_model(model.essay_encoder,config)
    for param in model.parameters():param.requires_grad_(False)
    for name,param in model.essay_encoder.named_parameters():
        if 'lora_' in name or 'modules_to_save' in name:
            param.requires_grad_(True)
    if not args.freeze_alignment_modules:
        for module in [model.cross_level,model.matching_head,model.matching_correction]:
            for param in module.parameters():param.requires_grad_(True)
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No trainable LoRA parameters: check target_modules')
    return model


def optimizer_for(model,args):
    # Non-overlapping learning rate groups.
    groups=[]
    for module,lr,label in [
        (model.essay_encoder,args.lr,'LoRA'),
        (model.cross_level,args.cross_attn_lr,'Cross-level'),
        (model.matching_head,args.alignment_lr,'Original matching'),
        (model.matching_correction,args.alignment_lr,'Matching correction')]:
        params=[p for p in module.parameters() if p.requires_grad]
        if params:
            groups.append({'params':params,'lr':lr,'weight_decay':args.weight_decay})
            print(f'Optimizer {label}: {sum(p.numel() for p in params):,} params, lr={lr}',flush=True)
    if not groups:raise RuntimeError('No trainable parameters')
    return torch.optim.AdamW(groups)


def trainable_state(model):
    names={n for n,p in model.named_parameters() if p.requires_grad}
    state=model.state_dict()
    return {n:t.detach().cpu().clone() for n,t in state.items() if n in names}


def restore_trainable_state(model,state):
    current=model.state_dict()
    unexpected=set(state)-set(current)
    wrong_shapes=[k for k in state if k in current and tuple(current[k].shape)!=tuple(state[k].shape)]
    if unexpected or wrong_shapes:raise ValueError(f'Invalid adapted state: unexpected={list(unexpected)[:5]}, shape={wrong_shapes[:5]}')
    required={n for n,p in model.named_parameters() if p.requires_grad}
    missing=required-set(state)
    if missing:raise ValueError(f'Missing adapted parameters: {list(missing)[:5]}')
    model.load_state_dict(state,strict=False)


def parse_seed_folder(name):
    if not name.startswith('seed_'):return None
    try:return int(name[5:])
    except ValueError:return None


def schedule_for(a,heldout):
    folder=Path(a.split_root)/f'heldout_{heldout}'
    fixed_test=folder/'test.tsv'
    if not fixed_test.is_file():raise FileNotFoundError(fixed_test)
    base_seeds=comma_ints(a.base_seeds)
    split_seeds=comma_ints(a.seeds)
    if len(base_seeds)!=5 or len(split_seeds)!=5 or set(base_seeds)!=set(split_seeds):
        raise ValueError('30-run protocol requires five matching unique base and split seeds')
    if len(set(base_seeds))!=5:raise ValueError('Duplicate base/split seed')
    if a.seed==a.repeat_adaptation_seed:raise ValueError('Repeat adaptation seed must differ')
    for s in split_seeds:
        if not (folder/f'seed_{s}').is_dir():raise FileNotFoundError(folder/f'seed_{s}')
    schedule=[]
    for b in base_seeds:
        for s in sorted(split_seeds):
            schedule.append((b,s,a.seed,False))
    for b in base_seeds:
        schedule.append((b,b,a.repeat_adaptation_seed,True))
    records=[]
    for rid,(b,s,adapt,repeat) in enumerate(schedule,1):
        records.append({'run_id':rid,'run_name':f'run_{rid:02d}_B{b}_S{s}_A{adapt}',
            'base_seed':b,'split_seed':s,'adaptation_seed':adapt,'is_repeat':repeat,
            'schedule_phase':'diagonal_repeat' if repeat else 'crossed_5x5',
            'split_dir':str(folder/f'seed_{s}'),'test_path':str(fixed_test)})
    return records


def read_split(path,a,heldout,require_labels=True):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    frame=pd.read_csv(path,sep='\t')
    frame[a.prompt_col]=frame[a.prompt_col].map(normalize_prompt_id)
    if (frame[a.prompt_col]!=heldout).any():raise ValueError(f'Non-target-prompt essays found in {path}')
    if a.trait not in frame.columns:raise ValueError(f'Missing {a.trait} column in {path}')
    frame[a.trait]=pd.to_numeric(frame[a.trait],errors='coerce')
    if require_labels and frame[a.trait].isna().any():
        raise ValueError(f'Unlabeled {a.trait} essays in {path}; cannot supervise adaptation')
    if frame.empty:raise ValueError(f'Empty split: {path}')
    return frame


def dataset_for(frame,tokenizer,base_ck,a,metadata,ranges,fallback):
    # Use exactly the base checkpoint's encoder preprocessing, not the old
    # adaptor's max_length=480 or separate rubric tokenizer.
    return RubricLevelAESDataset(
        frame,essay_tokenizer=tokenizer,trait_cols=[a.trait],
        prompt_col=a.prompt_col,text_col=a.text_col,
        prompt_text_map=build_prompt_text_map(),
        score_ranges=ranges,global_trait_fallback=fallback,
        max_length=int(base_ck['max_length']),prompt_meta=metadata,
        essay_token_budget=int(base_ck['essay_token_budget']),
        rubric_token_budget=int(base_ck['rubric_token_budget']),
        score_rubric_text_field=base_ck['score_rubric_text_field'],
        include_score_number=bool(base_ck['include_score_number']))


def eval_kwargs(a):
    return (a.round_step,a.loss_type,a.huber_delta,a.regression_weight,a.ce_weight,
            a.ranking_weight,a.ranking_margin)


def evaluate(model,loader,ds,ranges,fallback,device,a):
    return evaluate_model(model,loader,ds,[a.trait],ranges,fallback,device,*eval_kwargs(a))


def pred_frame(model,loader,ds,frame,ranges,fallback,device,a):
    return predict_to_dataframe(model,loader,ds,frame,[a.trait],ranges,fallback,device,
        a.round_step,a.id_col,a.prompt_col,a.text_col)


def adapt_one(model,train_loader,dev_loader,dev_ds,ranges,fallback,device,a,output,run_meta):
    model=add_lora(model,a).to(device)
    opt=optimizer_for(model,a)
    counts=count_parameters(model)
    steps_per_epoch=math.ceil(len(train_loader)/a.grad_accum_steps)
    steps=max(1,steps_per_epoch*a.num_epochs)
    sched=get_linear_schedule_with_warmup(opt,int(steps*a.warmup_ratio),steps)
    use_amp=device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    best=-float('inf');best_epoch=-1;stale=0;history=[]
    ckfile=output/'best_rubric_level_trainable.pt'
    opt.zero_grad(set_to_none=True)
    for epoch in range(1,a.num_epochs+1):
        model.train()
        totals=[];regs=[];ces=[];ranks=[]
        for step,batch in enumerate(tqdm(train_loader,desc=f'V15 LoRA run {run_meta["run_id"]} epoch {epoch}',leave=False),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):
                out=forward_batch(model,batch,device)
                loss,reg,ce,rank=compute_losses(out,batch,device,a.loss_type,a.huber_delta,
                    a.regression_weight,a.ce_weight,a.ranking_weight,a.ranking_margin)
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at epoch {epoch} step {step}')
            # Correctly normalize the final partial accumulation group.
            # Normalize using the actual group size, including the final
            # accumulation group when it has fewer than grad_accum_steps batches.
            group_start=((step-1)//a.grad_accum_steps)*a.grad_accum_steps
            actual_group=min(a.grad_accum_steps,len(train_loader)-group_start)
            scaler.scale(loss/actual_group).backward()
            totals.append(float(loss.detach()));regs.append(float(reg.detach()))
            ces.append(float(ce.detach()));ranks.append(float(rank.detach()))
            if step%a.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),a.max_grad_norm)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True);sched.step()
        dev=evaluate(model,dev_loader,dev_ds,ranges,fallback,device,a)
        history.append({'epoch':epoch,'train_loss':float(np.mean(totals)),
            'train_reg_loss':float(np.mean(regs)),'train_soft_ce_loss':float(np.mean(ces)),
            'train_distance_rank_loss':float(np.mean(ranks)),
            'dev_mean_qwk':dev['mean_qwk'],'dev_rmse':dev['mean_rmse'],
            'dev_loss':dev['loss'],'dev_soft_ce_loss':dev['ce_loss'],
            'dev_distance_rank_loss':dev['ranking_loss']})
        save_json({'history':history},str(output/'training_history.json'))
        print(f'Epoch {epoch}: {format_metrics_for_print("Support dev",dev)}',flush=True)
        improved=np.isfinite(dev['mean_qwk']) and dev['mean_qwk']>best
        if improved or best_epoch<0:
            best=dev['mean_qwk'];best_epoch=epoch;stale=0
            torch.save({'architecture':ARCH+'_lora','base_architecture':ARCH,
                'trainable_state_dict':trainable_state(model),
                'lora_config':{'r':a.lora_r,'alpha':a.lora_alpha,'dropout':a.lora_dropout,
                    'target_modules':[x.strip() for x in a.lora_target_modules.split(',') if x.strip()],
                    'bias':a.lora_bias,'use_rslora':a.use_rslora,'use_dora':a.use_dora},
                'best_epoch':best_epoch,'best_dev_mean_qwk':best,
                'trait_cols':[a.trait],'param_counts':counts,'run_metadata':run_meta,
                'loss_weights':{'regression':a.regression_weight,'soft_ce':a.ce_weight,
                    'distance_rank':a.ranking_weight,'rank_margin':a.ranking_margin},
                'freeze_alignment_modules':a.freeze_alignment_modules},str(ckfile))
        else:stale+=1
        if stale>=a.patience:break
    state=load_checkpoint(ckfile)
    restore_trainable_state(model,state['trainable_state_dict'])
    return model,history,best_epoch,best,counts


def qwk_row(metrics,run,k,stage,trait):
    return {'stage':stage,'heldout_prompt':run['heldout_prompt'],
        'run_id':run['run_id'],'repeat_name':run['run_name'],
        'base_seed':run['base_seed'],'split_seed':run['split_seed'],
        'adaptation_seed':run['adaptation_seed'],'is_repeat':run['is_repeat'],
        'schedule_phase':run['schedule_phase'],'fewshot_k':k,
        'test_mean_qwk':metrics['mean_qwk'],f'test_{trait}_qwk':metrics['mean_qwk'],
        f'test_{trait}_rmse':metrics['mean_rmse']}


def save_qwk_summary(rows,qwk_dir,trait):
    if not rows:return
    df=pd.DataFrame(rows)
    df.to_csv(qwk_dir/'all_test_qwk_by_repeat.csv',index=False)
    z=df[df.stage=='zero_shot'].copy()
    a=df[df.stage=='lora_adapted'].copy()
    z.to_csv(qwk_dir/'zero_shot_test_qwk_by_repeat.csv',index=False)
    a.to_csv(qwk_dir/'lora_test_qwk_by_repeat.csv',index=False)
    for frame,prefix,group_cols in [(z,'zero_shot',['heldout_prompt']),
                                    (a,'lora',['heldout_prompt','fewshot_k'])]:
        vals=frame.groupby(group_cols)['test_mean_qwk'].agg(['mean',lambda x:x.std(ddof=0),'count']).reset_index()
        vals.columns=group_cols+['mean_test_mean_qwk','std_test_mean_qwk','num_repeats']
        vals.to_csv(qwk_dir/f'{prefix}_test_mean_qwk_across_repeats.csv',index=False)
        trait_rows=frame.drop(columns=['test_mean_qwk']).rename(columns={f'test_{trait}_qwk':'qwk'})
        trait_rows['trait']=trait
        trait_rows.to_csv(qwk_dir/f'{prefix}_test_trait_qwk_by_repeat.csv',index=False)
        trait_agg=vals.rename(columns={'mean_test_mean_qwk':'mean_qwk','std_test_mean_qwk':'std_qwk'})
        trait_agg['trait']=trait
        trait_agg.to_csv(qwk_dir/f'{prefix}_test_mean_trait_qwk_across_repeats.csv',index=False)
    df.drop(columns=['test_mean_qwk']).to_csv(qwk_dir/'all_test_trait_qwk_by_repeat.csv',index=False)


def main():
    a=parse_args()
    if a.grad_accum_steps<1 or a.patience<1 or a.num_epochs<1:raise ValueError('Invalid training configuration')
    if min(a.regression_weight,a.ce_weight,a.ranking_weight,a.ranking_margin)<0:raise ValueError('Negative loss weights/margin')
    diag_shots=set() if a.diagnose_off else set(comma_ints(a.diagnose_shots))
    if any(k<0 for k in diag_shots) or a.diagnose_essays<0 or a.diagnose_rubric_essays<0:
        raise ValueError('Invalid diagnostics settings')
    if not diag_shots.issubset({0,*comma_ints(a.fewshot_sizes)}):
        raise ValueError('--diagnose_shots must be 0 or a requested fewshot size')
    diagnosed_base_seeds=set()
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'V15 LoRA adaptation on {device}: base architecture={ARCH}',flush=True)
    set_seed(a.seed)
    ensure_dir(a.output_root);qwk_dir=Path(a.output_root)/a.qwk_results_dirname;ensure_dir(qwk_dir)
    full=pd.read_csv(a.data_path,sep=a.sep)
    full[a.prompt_col]=full[a.prompt_col].map(normalize_prompt_id)
    if a.trait not in full.columns:raise ValueError(f'Missing trait column {a.trait}')
    full[a.trait]=pd.to_numeric(full[a.trait],errors='coerce')
    fallback=build_global_trait_fallback(full,[a.trait]);ranges=build_score_ranges_from_hardcoded()
    metadata=load_prompt_meta(a.prompt_meta_json)
    selected_ids=None if a.run_ids.lower()=='all' else set(comma_ints(a.run_ids))
    all_summary=[];all_qwk=[]
    for heldout in [normalize_prompt_id(x) for x in a.heldout_prompts.split(',') if x.strip()]:
        schedule=schedule_for(a,heldout)
        heldout_dir=Path(a.output_root)/f'heldout_{heldout}';ensure_dir(heldout_dir)
        pd.DataFrame(schedule).to_csv(heldout_dir/'run_schedule_30.csv',index=False)
        for run in schedule:
            if selected_ids is not None and run['run_id'] not in selected_ids:continue
            run=dict(run,heldout_prompt=heldout)
            base_dir=base_dir_for(a,heldout,run['base_seed'])
            verify_base_rubric_metadata(base_dir,load_json_file(a.prompt_meta_json))
            repeat_out=heldout_dir/run['run_name'];ensure_dir(repeat_out)
            print(f'==== {run["run_name"]} heldout={heldout} ====',flush=True)
            model,tokenizer,ck=load_base(base_dir,a.trait,heldout,run['base_seed'])
            test_df=read_split(run['test_path'],a,heldout)
            test_ds=dataset_for(test_df,tokenizer,ck,a,metadata,ranges,fallback)
            test_loader=DataLoader(test_ds,batch_size=a.eval_batch_size,shuffle=False,
                num_workers=a.num_workers,pin_memory=device.type=='cuda')
            model=model.to(device).eval()
            zero_test=evaluate(model,test_loader,test_ds,ranges,fallback,device,a)
            save_json(zero_test,str(repeat_out/'zero_shot_test_metrics.json'))
            pred_frame(model,test_loader,test_ds,test_df,ranges,fallback,device,a).to_csv(
                repeat_out/'zero_shot_test_predictions.csv',index=False)
            all_qwk.append(qwk_row(zero_test,run,0,'zero_shot',a.trait))
            print(format_metrics_for_print('Fixed-test zero-shot',zero_test),flush=True)
            # The same base checkpoint is reused across five split seeds and the
            # diagonal repeat. Diagnose zero-shot only ONCE per independent base seed.
            base_diag_key=(heldout,run['base_seed'])
            if 0 in diag_shots and base_diag_key not in diagnosed_base_seeds:
                diagdir=heldout_dir/'diagnostics_base_seeds'/f'base_seed_{run["base_seed"]}'/'k_0'
                diag=run_diagnostics(model,test_ds,test_df,tokenizer,ck,a,metadata,ranges,fallback,
                    device,diagdir,run,0,essay_limit=a.diagnose_essays,
                    rubric_limit=a.diagnose_rubric_essays,make_plots=not a.diagnose_no_plots)
                print(f'DIAGNOSIS 0-shot seed={run["base_seed"]}: {diag["main_metrics"]}',flush=True)
                diagnosed_base_seeds.add(base_diag_key)
            del model;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            for k in sorted(set(comma_ints(a.fewshot_sizes))):
                out=repeat_out/f'k_{k}';ensure_dir(out)
                if a.skip_existing and (out/'run_config.json').exists() and (out/'final_test_metrics.json').exists():
                    print('Skipping completed',out,flush=True)
                    old=load_json_file(out/'run_config.json')
                    metrics=load_json_file(out/'final_test_metrics.json')
                    all_summary.append(old)
                    all_qwk.append(qwk_row(metrics,run,k,'lora_adapted',a.trait))
                    if k in diag_shots and not (out/'diagnostics'/'diagnostic_summary.json').exists():
                        # Resumable diagnostic pass on an already completed LoRA run.
                        model,_,_=load_base(base_dir,a.trait,heldout,run['base_seed'])
                        model=add_lora(model,a).to(device)
                        state=load_checkpoint(out/'best_rubric_level_trainable.pt')
                        restore_trainable_state(model,state['trainable_state_dict'])
                        diag=run_diagnostics(model,test_ds,test_df,tokenizer,ck,a,metadata,ranges,fallback,
                            device,out/'diagnostics',run,k,essay_limit=a.diagnose_essays,
                            rubric_limit=a.diagnose_rubric_essays,make_plots=not a.diagnose_no_plots)
                        print(f'DIAGNOSIS (resumed) K={k}: {diag["main_metrics"]}',flush=True)
                        del model;gc.collect()
                        if device.type=='cuda':torch.cuda.empty_cache()
                    continue
                set_seed(run['adaptation_seed'])
                folder=Path(run['split_dir'])
                support=read_split(folder/f'fewshot_{k}.tsv',a,heldout)
                dev=read_split(folder/a.dev_file_template.format(k=k),a,heldout)
                if len(support)!=k:
                    raise ValueError(f'{run["run_name"]} k={k}: expected exactly {k} support essays, got {len(support)}')
                train_ds=dataset_for(support,tokenizer,ck,a,metadata,ranges,fallback)
                dev_ds=dataset_for(dev,tokenizer,ck,a,metadata,ranges,fallback)
                gen=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=a.batch_size,shuffle=True,
                    generator=gen,num_workers=a.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=a.eval_batch_size,shuffle=False,
                    num_workers=a.num_workers,pin_memory=device.type=='cuda')
                # Each K starts fresh, not from the previous adapted K.
                model,_,fresh_ck=load_base(base_dir,a.trait,heldout,run['base_seed'])
                del fresh_ck
                # Before LoRA adaptation, the untouched base dev metrics.
                model=model.to(device).eval()
                zero_dev=evaluate(model,dev_loader,dev_ds,ranges,fallback,device,a)
                save_json(zero_dev,str(out/'zero_shot_dev_metrics.json'))
                model=model.cpu()
                if device.type=='cuda':torch.cuda.empty_cache()
                model,history,best_epoch,best_dev,counts=adapt_one(model,train_loader,dev_loader,
                    dev_ds,ranges,fallback,device,a,out,run)
                final_dev=evaluate(model,dev_loader,dev_ds,ranges,fallback,device,a)
                final_test=evaluate(model,test_loader,test_ds,ranges,fallback,device,a)
                save_json(final_dev,str(out/'final_dev_metrics.json'))
                save_json(final_test,str(out/'final_test_metrics.json'))
                pred_frame(model,dev_loader,dev_ds,dev,ranges,fallback,device,a).to_csv(
                    out/'final_dev_predictions.csv',index=False)
                pred_frame(model,test_loader,test_ds,test_df,ranges,fallback,device,a).to_csv(
                    out/'final_test_predictions.csv',index=False)
                summary={**{key:run[key] for key in ['heldout_prompt','run_id','run_name','base_seed','split_seed','adaptation_seed','is_repeat','schedule_phase']},
                    'fewshot_k':k,'train_n':len(support),'dev_n':len(dev),'test_n':len(test_df),
                    'base_checkpoint_dir':str(base_dir),'train_path':str(folder/f'fewshot_{k}.tsv'),
                    'dev_path':str(folder/a.dev_file_template.format(k=k)),
                    'test_path':run['test_path'],'architecture':ARCH+'_lora',
                    'best_epoch':best_epoch,'best_dev_mean_qwk':best_dev,
                    'zero_shot_dev_mean_qwk':zero_dev['mean_qwk'],
                    'zero_shot_test_mean_qwk':zero_test['mean_qwk'],
                    'final_dev_mean_qwk':final_dev['mean_qwk'],
                    'final_test_mean_qwk':final_test['mean_qwk'],
                    'final_test_mean_rmse':final_test['mean_rmse'],
                    'adapted_minus_zero_shot_test_qwk':final_test['mean_qwk']-zero_test['mean_qwk'],
                    'trainable_params':counts['trainable'],'total_params':counts['total'],
                    'lora_r':a.lora_r,'lora_alpha':a.lora_alpha,'lora_dropout':a.lora_dropout,
                    'lora_target_modules':a.lora_target_modules,
                    'freeze_alignment_modules':a.freeze_alignment_modules,
                    'regression_weight':a.regression_weight,'ce_weight':a.ce_weight,
                    'ranking_weight':a.ranking_weight,'ranking_margin':a.ranking_margin}
                save_json(summary,str(out/'run_config.json'))
                all_summary.append(summary)
                all_qwk.append(qwk_row(final_test,run,k,'lora_adapted',a.trait))
                pd.DataFrame(all_summary).to_csv(Path(a.output_root)/'rubric_level_lora_summary.csv',index=False)
                save_qwk_summary(all_qwk,qwk_dir,a.trait)
                print(format_metrics_for_print(f'Final test K={k}',final_test),flush=True)
                if k in diag_shots:
                    diag=run_diagnostics(model,test_ds,test_df,tokenizer,ck,a,metadata,ranges,fallback,
                        device,out/'diagnostics',run,k,essay_limit=a.diagnose_essays,
                        rubric_limit=a.diagnose_rubric_essays,make_plots=not a.diagnose_no_plots)
                    print(f'DIAGNOSIS K={k}: {diag["main_metrics"]}',flush=True)
                del model,train_loader,dev_loader,train_ds,dev_ds
                gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    save_qwk_summary(all_qwk,qwk_dir,a.trait)
    if diag_shots:
        aggregate_diagnostics(a.output_root)
    print('V15 LoRA adaptation and test-time diagnostics complete.',flush=True)

if __name__=='__main__':
    main()
