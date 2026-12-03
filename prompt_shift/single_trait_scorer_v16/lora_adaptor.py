#!/usr/bin/env python3
"""Few-shot LoRA adaptation for the R3 cross-level regression base_aes.py.

Preserves the legacy fixed-test crossed 30-run design (5 base x 5 split,
plus 5 different-adaptation-seed matched diagonal repeats), and independent
fresh initialization from the corresponding base checkpoint for every K.

R3 architecture: shared DeBERTa pair encoder (essay, original score-level rubric)
-> score-position conditioning -> cross-level MHA + residual FFN
-> masked rubric attention pooling -> global/residual fusion -> regression MLP.
LoRA targets ONLY DeBERTa encoder. Optionally train R3 non-encoder modules.
Loss: normalized resolved-score MSE/Huber, no CE/evidence loss.
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
PARENT_DIR = str(Path(__file__).resolve().parents[1])
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from utils import (TRAIT_COLUMNS, ensure_dir, save_json, set_seed, normalize_prompt_id,
                   parse_prompt_list, build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, format_metrics_for_print)
from diagnose import run_diagnostics
from base_aes import (ARCH, RubricLevelAESDataset, CrossLevelRegressionScorer,
                      load_prompt_meta, get_score_level_rubric_items, evaluate_model,
                      predict_to_dataframe, compute_losses, forward_batch, count_parameters)


def parse_int_list(value):
    return [int(x.strip()) for x in str(value).split(',') if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description='R3 cross-level regression few-shot LoRA adapter')
    p.add_argument('--data_path', required=True)
    p.add_argument('--split_root', required=True)
    p.add_argument('--base_root', required=True)
    p.add_argument('--output_root', required=True)
    p.add_argument('--prompt_meta_json', required=True)
    p.add_argument('--base_ckpt_prefix', default='base_prompt')
    p.add_argument('--base_checkpoint_template', default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match', action='store_true')
    p.add_argument('--qwk_results_dirname', default='qwk_results')
    p.add_argument('--sep', default='\t')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--trait', choices=list(TRAIT_COLUMNS), default='organization')
    p.add_argument('--heldout_prompts', default='all')
    p.add_argument('--fewshot_sizes', default='8,16,32,64,128')
    p.add_argument('--seeds', default='12,22,32,42,52')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--dev_file_template', default='dev_{k}.tsv')
    p.add_argument('--seed', type=int, default=1001, help='Adaptation seed for crossed runs 1-25')
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--source_excerpt_chars', type=int, default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--include_score_number', action='store_true')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--eval_batch_size', type=int, default=8)
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--grad_accum_steps', type=int, default=1)
    p.add_argument('--max_grad_norm', type=float, default=1.0)
    p.add_argument('--warmup_ratio', type=float, default=.1)
    p.add_argument('--weight_decay', type=float, default=.01)
    p.add_argument('--lr', type=float, default=5e-4, help='LoRA LR')
    p.add_argument('--cross_attn_lr', type=float, default=2e-4, help='Cross-level attention/refinement LR')
    p.add_argument('--alignment_lr', type=float, default=5e-4, help='Pooling/fusion/regression LR')
    p.add_argument('--freeze_alignment_modules', action='store_true', help='Train only LoRA; freeze all R3 non-encoder modules')
    p.add_argument('--loss_type', choices=['mse','huber'], default='mse')
    p.add_argument('--huber_delta', type=float, default=1.)
    p.add_argument('--regression_weight', type=float, default=1.)
    p.add_argument('--round_step', type=float, default=1.)
    p.add_argument('--diagnose', action='store_true', help='Run fixed-test R3 diagnostics during the adaptation job')
    p.add_argument('--diagnose_shots', default='0,8,64', help='0 is base model; K values must be in --fewshot_sizes')
    p.add_argument('--diagnose_dirname', default='diagnostics')
    p.add_argument('--diagnose_eval_batch_size', type=int, default=1, help='Diagnosis-only batch size; does not change training/evaluation')
    p.add_argument('--diagnose_rubric_interventions', action='store_true', help='Extra costly DeBERTa rubric-text interventions on subset')
    p.add_argument('--diagnose_rubric_sample_size', type=int, default=64)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias', choices=['none','all','lora_only'], default='none')
    p.add_argument('--use_rslora', action='store_true')
    p.add_argument('--use_dora', action='store_true')
    return p.parse_args()


def resolve_base_dir(args, heldout, seed):
    rel = args.base_checkpoint_template.format(base_ckpt_prefix=args.base_ckpt_prefix,
                                                heldout_prompt=heldout, seed=seed)
    return os.path.join(args.base_root, rel)


def load_checkpoint(base_dir, heldout, base_seed, strict_seed_match):
    ckpt_path = os.path.join(base_dir, 'best_model.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if ckpt.get('model_architecture') != ARCH:
        raise ValueError(f'Incompatible checkpoint: {ckpt.get("model_architecture")} != {ARCH}')
    expected_pid = normalize_prompt_id(heldout)
    if normalize_prompt_id(ckpt.get('heldout_prompt')) != expected_pid:
        raise ValueError(f'Checkpoint heldout prompt mismatch: expected {expected_pid}, found {ckpt.get("heldout_prompt")}')
    if int(ckpt.get('seed', -1)) != int(base_seed):
        msg = f'Base checkpoint seed mismatch: expected {base_seed}, found {ckpt.get("seed")}'
        if strict_seed_match: raise ValueError(msg)
        print('WARNING:', msg, flush=True)
    return ckpt


def instantiate_base_model(ckpt, device):
    model = CrossLevelRegressionScorer(
        essay_model_name=ckpt.get('essay_model_name', 'microsoft/deberta-v3-base'),
        dropout=float(ckpt.get('dropout', .1)),
        trait_cols=ckpt['trait_cols'],
        cross_level_heads=int(ckpt.get('cross_level_heads', 4)),
        cross_level_ffn_hidden=int(ckpt.get('cross_level_ffn_hidden', 256)),
        pooling_hidden=int(ckpt.get('pooling_hidden', 256)),
        regression_hidden=int(ckpt.get('regression_hidden', 256)),
        position_scale=float(ckpt.get('position_scale', .1)),
        residual_scale=float(ckpt.get('residual_scale', .1)),
        pooling_residual_scale=float(ckpt.get('pooling_residual_scale', .1)))
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    return model.to(device)


def add_lora(model, args):
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError('PEFT required; pip install peft') from exc
    targets = [x.strip() for x in args.lora_target_modules.split(',') if x.strip()]
    conf = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=targets, bias=args.lora_bias,
        use_rslora=args.use_rslora, use_dora=args.use_dora)
    model.essay_encoder = get_peft_model(model.essay_encoder, conf)
    return model


def mark_trainable(model, freeze_alignment_modules):
    for p in model.parameters(): p.requires_grad = False
    for n,p in model.essay_encoder.named_parameters():
        if 'lora_' in n or 'modules_to_save' in n :
            p.requires_grad = True
    if not freeze_alignment_modules:
        for module in (model.cross_level, model.pooling_head,
                       model.regression_norm, model.regression_head):
            for p in module.parameters(): p.requires_grad = True
        model.pooling_residual_scale.requires_grad = True
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No LoRA parameters trainable: check target_modules')


def build_optimizer(model, args):
    lora=[]; cross=[]; align=[]; other=[]
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        if 'lora_' in n: lora.append(p)
        elif n.startswith('cross_level.'): cross.append(p)
        elif n.startswith(('pooling_head.','regression_norm.','regression_head.')) or n == 'pooling_residual_scale': align.append(p)
        else: other.append(p)
    groups = []
    for params,lr in ((lora,args.lr),(cross,args.cross_attn_lr),(align,args.alignment_lr),(other,args.lr)):
        if params: groups.append({'params':params,'lr':lr,'weight_decay':args.weight_decay})
    if not groups: raise RuntimeError('No trainable parameters')
    return torch.optim.AdamW(groups)


def trainable_state(model):
    state=model.state_dict()
    names={n for n,p in model.named_parameters() if p.requires_grad}
    # state_dict entries include trainable params + any associated non-param buffers
    return {n:state[n].detach().cpu().clone() for n in names if n in state}


def _seed_dir(name):
    if not name.startswith('seed_'): return None
    try: return int(name.split('seed_',1)[1])
    except ValueError: return None


def discover_splits(root, seeds):
    fixed_test=os.path.join(root,'test.tsv')
    if not os.path.isfile(fixed_test):
        raise FileNotFoundError(f'Expected fixed test.tsv: {fixed_test}')
    by_seed={}
    for name in os.listdir(root):
        seed=_seed_dir(name)
        if seed is not None and seed in seeds and os.path.isdir(os.path.join(root,name)):
            by_seed[seed]={'split_dir':os.path.join(root,name), 'test_path':fixed_test}
    missing=set(seeds)-set(by_seed)
    if missing: raise FileNotFoundError(f'Missing split seed folders under {root}: {sorted(missing)}')
    return by_seed


def crossed_schedule(splits, base_seeds, adaptation_seed, repeat_seed):
    if len(base_seeds)!=5 or len(set(base_seeds))!=5 or set(base_seeds)!=set(splits):
        raise ValueError('30-run protocol requires matching five unique base/split seeds')
    if adaptation_seed==repeat_seed: raise ValueError('Repeat adaptation seed must differ')
    result=[]; rid=1
    for b in base_seeds:
        for s in sorted(splits):
            result.append(dict(run_id=rid,base_seed=b,split_seed=s,adaptation_seed=adaptation_seed,
                is_repeat=False,schedule_phase='crossed_5x5',
                run_name=f'run_{rid:02d}_B{b}_S{s}_A{adaptation_seed}',**splits[s]));rid+=1
    for b in base_seeds:
        result.append(dict(run_id=rid,base_seed=b,split_seed=b,adaptation_seed=repeat_seed,
            is_repeat=True,schedule_phase='diagonal_repeat',
            run_name=f'run_{rid:02d}_B{b}_S{b}_A{repeat_seed}',**splits[b]));rid+=1
    assert len(result)==30
    return result


def validate_frame(df, name, trait, heldout, prompt_col, expected_n=None):
    if expected_n is not None and len(df)!=expected_n:
        raise ValueError(f'{name}: requested {expected_n} shots, found {len(df)} rows')
    if trait not in df.columns: raise ValueError(f'{name}: missing trait column {trait}')
    if not all(df[prompt_col].astype(str).map(normalize_prompt_id)==heldout):
        raise ValueError(f'{name}: non-heldout prompt rows found')
    missing=int(pd.to_numeric(df[trait],errors='coerce').isna().sum())
    if missing: raise ValueError(f'{name}: {missing} missing {trait} scores')


def check_splits_nonoverlap(train_df,dev_df,test_df,id_col):
    if id_col in train_df.columns and id_col in dev_df.columns and id_col in test_df.columns:
        a=set(train_df[id_col].astype(str));b=set(dev_df[id_col].astype(str));c=set(test_df[id_col].astype(str))
        if a&b or a&c or b&c:
            raise ValueError('Fewshot/dev/test essay IDs overlap; data leakage risk')


def train_one(model, train_loader, dev_loader, dev_ds, trait_cols, ranges, fallback, device, args, run_dir):
    mark_trainable(model,args.freeze_alignment_modules)
    optimizer=build_optimizer(model,args)
    params=count_parameters(model)
    steps=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*args.warmup_ratio),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-float('inf');best_epoch=-1;stale=0;history=[]
    best_state_path=os.path.join(run_dir,'best_r3_lora_trainable.pt')
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        total=0.;n=0
        for step,batch in enumerate(tqdm(train_loader,desc=f'R3 LoRA epoch {epoch}',leave=False),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=forward_batch(model,batch,device)
                loss,reg=compute_losses(out,batch,device,args.loss_type,args.huber_delta,args.regression_weight)
            scaler.scale(loss/args.grad_accum_steps).backward()
            if step % args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(optimizer);scaler.update();scheduler.step();optimizer.zero_grad(set_to_none=True)
            total+=float(loss.detach());n+=1
        dev=evaluate_model(model,dev_loader,dev_ds,trait_cols,ranges,fallback,device,
                           args.round_step,args.loss_type,args.huber_delta,args.regression_weight)
        history.append({'epoch':epoch,'train_loss':total/max(n,1),'dev_loss':dev['loss'],
                        'dev_reg_loss':dev['reg_loss'],'dev_mean_qwk':dev['mean_qwk'],'dev_mean_rmse':dev['mean_rmse']})
        qwk=dev['mean_qwk']
        if (np.isfinite(qwk) and qwk>best) or best_epoch==-1:
            best=float(qwk) if np.isfinite(qwk) else -float('inf');best_epoch=epoch;stale=0
            torch.save({'trainable_state_dict':trainable_state(model),
                        'best_epoch':epoch,'best_dev_mean_qwk':best,'architecture':ARCH+'_lora',
                        'param_counts':params},best_state_path)
        else: stale+=1
        if stale>=args.patience:break
    if os.path.isfile(best_state_path):
        state=torch.load(best_state_path,map_location='cpu')['trainable_state_dict']
        missing,extra=model.load_state_dict(state,strict=False)
        if extra:raise ValueError(f'Unexpected adapted keys: {extra[:5]}')
    return model,history,best_epoch,best,params


def build_metrics_row(stage,met,run,k,heldout,trait):
    tm=met.get('trait_metrics',{}).get(trait,{})
    return dict(stage=stage,heldout_prompt=heldout,run_id=run['run_id'],repeat_name=run['run_name'],
                base_seed=run['base_seed'],split_seed=run['split_seed'],adaptation_seed=run['adaptation_seed'],
                is_repeat=run['is_repeat'],schedule_phase=run['schedule_phase'],fewshot_k=k,
                test_mean_qwk=met['mean_qwk'],test_mean_rmse=met['mean_rmse'],
                **{f'test_{trait}_qwk':tm.get('qwk',np.nan),f'test_{trait}_rmse':tm.get('rmse',np.nan),f'test_{trait}_n':tm.get('n',0)})


def read_tsv(path, args):
    df=pd.read_csv(path,sep=args.sep)
    df[args.prompt_col]=df[args.prompt_col].apply(normalize_prompt_id)
    return df


def main():
    args=parse_args()
    if args.regression_weight<=0 or args.grad_accum_steps<1: raise ValueError('Invalid loss weight or accumulation steps')
    if args.lora_bias!='none':
        raise ValueError('Use --lora_bias none for reliable trainable-only checkpoint saves')
    ensure_dir(args.output_root)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full_df=read_tsv(args.data_path,args)
    heldouts=parse_prompt_list(args.heldout_prompts,sorted(full_df[args.prompt_col].unique().tolist()))
    base_seeds=parse_int_list(args.base_seeds)
    split_seeds=parse_int_list(args.seeds)
    ks=sorted(set(parse_int_list(args.fewshot_sizes)))
    diagnose_shots=set(parse_int_list(args.diagnose_shots)) if args.diagnose else set()
    if args.diagnose and not diagnose_shots.issubset({0}|set(ks)):
        raise ValueError(f'Diagnostic shots {sorted(diagnose_shots)} must be 0 or listed in --fewshot_sizes {ks}')
    diagnosis_metrics=[]
    meta=load_prompt_meta(args.prompt_meta_json)
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(full_df,[args.trait])
    prompt_text_map=build_prompt_text_map()
    results=[];zero_rows=[];adapt_rows=[]
    qwk_dir=os.path.join(args.output_root,args.qwk_results_dirname);ensure_dir(qwk_dir)
    for heldout in heldouts:
        heldout=normalize_prompt_id(heldout)
        split_root=os.path.join(args.split_root,f'heldout_{heldout}')
        if not os.path.isdir(split_root):
            print(f'Skipping heldout {heldout}: no split directory',flush=True);continue
        if not get_score_level_rubric_items(meta,heldout,args.trait,args.score_rubric_text_field):
            raise ValueError(f'No rubric for heldout {heldout} trait {args.trait}')
        splits=discover_splits(split_root,split_seeds)
        schedule=crossed_schedule(splits,base_seeds,args.seed,args.repeat_adaptation_seed)
        heldout_dir=os.path.join(args.output_root,f'heldout_{heldout}');ensure_dir(heldout_dir)
        pd.DataFrame(schedule).to_csv(os.path.join(heldout_dir,'run_schedule_30.csv'),index=False)
        # No test-set information is used for gradient updates or early stopping.
        fixed_test=read_tsv(splits[split_seeds[0]]['test_path'],args)
        if args.trait not in fixed_test.columns or not fixed_test[args.trait].notna().any():
            raise ValueError('Fixed test set has no valid target trait scores')
        for run in schedule:
            base_dir=resolve_base_dir(args,heldout,run['base_seed'])
            if not os.path.isfile(os.path.join(base_dir,'best_model.pt')):
                raise FileNotFoundError(f'Missing base checkpoint: {base_dir}')
            ckpt=load_checkpoint(base_dir,heldout,run['base_seed'],args.strict_seed_match)
            if list(ckpt.get('trait_cols',[])) != [args.trait]:
                raise ValueError(f'Checkpoint trait mismatch: {ckpt.get("trait_cols")} != {[args.trait]}')
            # EXACT base configuration for the essay/rubric pair tokenizer.
            tokenizer=AutoTokenizer.from_pretrained(base_dir,use_fast=True)
            config={'essay_tokenizer':tokenizer,'trait_cols':[args.trait],
                'prompt_col':args.prompt_col,'text_col':args.text_col,
                'prompt_text_map':prompt_text_map,'score_ranges':ranges,
                'global_trait_fallback':fallback,'max_length':int(ckpt['max_length']),
                'prompt_meta':meta,'score_rubric_text_field':ckpt.get('score_rubric_text_field',args.score_rubric_text_field),
                'essay_token_budget':int(ckpt.get('essay_token_budget',370)),
                'rubric_token_budget':int(ckpt.get('rubric_token_budget',128)),
                'include_score_number':bool(ckpt.get('include_score_number',False)),
                'include_source_excerpt':args.include_source_excerpt,
                'source_excerpt_chars':args.source_excerpt_chars,
                'include_prompt_id_in_essay_encoder':not args.exclude_prompt_id_in_essay_encoder}
            test_ds=RubricLevelAESDataset(fixed_test,**config)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                                   num_workers=args.num_workers,pin_memory=device.type=='cuda')
            run_dir=os.path.join(heldout_dir,run['run_name']);ensure_dir(run_dir)
            set_seed(run['adaptation_seed'])
            zero_model=instantiate_base_model(ckpt,device)
            # Evaluate unwrapped base model to ensure exact zero-shot equivalence.
            zero_met=evaluate_model(zero_model,test_loader,test_ds,[args.trait],ranges,fallback,device,
                                    args.round_step,args.loss_type,args.huber_delta,args.regression_weight)
            zero_pred=predict_to_dataframe(zero_model,test_loader,test_ds,fixed_test,[args.trait],ranges,fallback,
                                           device,args.round_step,args.id_col,args.prompt_col,args.text_col)
            save_json(zero_met,os.path.join(run_dir,'zero_shot_test_metrics.json'))
            zero_pred.to_csv(os.path.join(run_dir,'zero_shot_test_predictions.csv'),index=False)
            zero_rows.append(build_metrics_row('zero_shot',zero_met,run,0,heldout,args.trait))
            diagnostic_root=os.path.join(heldout_dir,run['run_name'],args.diagnose_dirname)
            zero_reference=os.path.join(diagnostic_root,'k_0','zero_reference_representations.npz')
            diag_loader=(DataLoader(test_ds,batch_size=args.diagnose_eval_batch_size,shuffle=False,
                                   num_workers=0,pin_memory=device.type=='cuda') if args.diagnose else None)
            if 0 in diagnose_shots:
                diagnosis_metrics.extend(run_diagnostics(
                    zero_model,diag_loader,test_ds,fixed_test,ranges,args.trait,args.round_step,
                    os.path.join(diagnostic_root,'k_0'),run,0,save_reference=True,
                    tokenizer=tokenizer,metadata=meta,
                    rubric_interventions=args.diagnose_rubric_interventions,
                    rubric_sample_size=args.diagnose_rubric_sample_size))
                diagnosis_aggregate=os.path.join(args.output_root,args.diagnose_dirname)
                ensure_dir(diagnosis_aggregate)
                pd.DataFrame(diagnosis_metrics).to_csv(
                    os.path.join(diagnosis_aggregate,'condition_metrics_all_runs.csv'),index=False)
            del zero_model
            if device.type=='cuda':torch.cuda.empty_cache()
            for k in ks:
                tr_path=os.path.join(run['split_dir'],f'fewshot_{k}.tsv')
                dv_path=os.path.join(run['split_dir'],args.dev_file_template.format(k=k))
                if not os.path.exists(tr_path) or not os.path.exists(dv_path):
                    print(f'Skipping run {run["run_id"]} k={k}: missing fewshot/dev',flush=True);continue
                train_df=read_tsv(tr_path,args);dev_df=read_tsv(dv_path,args)
                validate_frame(train_df,'fewshot',args.trait,heldout,args.prompt_col,expected_n=k)
                validate_frame(dev_df,'dev',args.trait,heldout,args.prompt_col)
                if not len(dev_df):raise ValueError(f'Empty dev set for k={k}')
                check_splits_nonoverlap(train_df,dev_df,fixed_test,args.id_col)
                train_ds=RubricLevelAESDataset(train_df,**config)
                dev_ds=RubricLevelAESDataset(dev_df,**config)
                generator=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=generator,
                                        num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                                      num_workers=args.num_workers,pin_memory=device.type=='cuda')
                set_seed(run['adaptation_seed'])
                model=add_lora(instantiate_base_model(ckpt,device),args).to(device)
                k_dir=os.path.join(run_dir,f'k_{k}');ensure_dir(k_dir)
                before=evaluate_model(model,dev_loader,dev_ds,[args.trait],ranges,fallback,device,
                                      args.round_step,args.loss_type,args.huber_delta,args.regression_weight)
                model,history,epoch,best_dev,counts=train_one(model,train_loader,dev_loader,dev_ds,
                    [args.trait],ranges,fallback,device,args,k_dir)
                final_dev=evaluate_model(model,dev_loader,dev_ds,[args.trait],ranges,fallback,device,
                                         args.round_step,args.loss_type,args.huber_delta,args.regression_weight)
                final_test=evaluate_model(model,test_loader,test_ds,[args.trait],ranges,fallback,device,
                                          args.round_step,args.loss_type,args.huber_delta,args.regression_weight)
                pred_dev=predict_to_dataframe(model,dev_loader,dev_ds,dev_df,[args.trait],ranges,fallback,
                                              device,args.round_step,args.id_col,args.prompt_col,args.text_col)
                pred_test=predict_to_dataframe(model,test_loader,test_ds,fixed_test,[args.trait],ranges,fallback,
                                               device,args.round_step,args.id_col,args.prompt_col,args.text_col)
                save_json({'history':history},os.path.join(k_dir,'training_history.json'))
                save_json(before,os.path.join(k_dir,'zero_shot_dev_metrics.json'))
                save_json(final_dev,os.path.join(k_dir,'final_dev_metrics.json'))
                save_json(final_test,os.path.join(k_dir,'final_test_metrics.json'))
                pred_dev.to_csv(os.path.join(k_dir,'final_dev_predictions.csv'),index=False)
                pred_test.to_csv(os.path.join(k_dir,'final_test_predictions.csv'),index=False)
                if k in diagnose_shots:
                    diagnosis_metrics.extend(run_diagnostics(
                        model,diag_loader,test_ds,fixed_test,ranges,args.trait,args.round_step,
                        os.path.join(diagnostic_root,f'k_{k}'),run,k,
                        zero_reference=zero_reference if os.path.isfile(zero_reference) else None,
                        tokenizer=tokenizer,metadata=meta,
                        rubric_interventions=args.diagnose_rubric_interventions,
                        rubric_sample_size=args.diagnose_rubric_sample_size))
                    diagnosis_aggregate=os.path.join(args.output_root,args.diagnose_dirname)
                    ensure_dir(diagnosis_aggregate)
                    pd.DataFrame(diagnosis_metrics).to_csv(
                        os.path.join(diagnosis_aggregate,'condition_metrics_all_runs.csv'),index=False)
                    if diagnosis_metrics:
                        pd.DataFrame(diagnosis_metrics).groupby(['shot','condition'],as_index=False).agg(
                            mean_qwk=('qwk','mean'),sd_qwk=('qwk','std'),
                            mean_delta_qwk=('delta_qwk','mean'),sd_delta_qwk=('delta_qwk','std'),
                            mean_rmse=('rmse','mean'),mean_delta_rmse=('delta_rmse','mean'),
                            runs=('run_id','nunique')).to_csv(
                            os.path.join(diagnosis_aggregate,'condition_metrics_by_shot.csv'),index=False)
                cfg=dict(**{z:run[z] for z in ('run_id','base_seed','split_seed','adaptation_seed','is_repeat','schedule_phase','run_name')},
                    heldout_prompt=heldout,fewshot_k=k,architecture=ARCH+'_lora',
                    base_checkpoint_dir=base_dir,train_path=tr_path,dev_path=dv_path,
                    test_path=run['test_path'],best_epoch=epoch,best_dev_mean_qwk=best_dev,
                    zero_shot_dev_mean_qwk=before['mean_qwk'],
                    zero_shot_test_mean_qwk=zero_met['mean_qwk'],
                    final_dev_mean_qwk=final_dev['mean_qwk'],final_test_mean_qwk=final_test['mean_qwk'],
                    trainable_params=counts['trainable'],total_params=counts['total'],
                    freeze_alignment_modules=args.freeze_alignment_modules,
                    lora_r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
                    lora_target_modules=args.lora_target_modules,loss_type=args.loss_type,
                    regression_weight=args.regression_weight)
                save_json(cfg,os.path.join(k_dir,'run_config.json'))
                row={**cfg,'train_n':len(train_df),'dev_n':len(dev_df),'test_n':len(fixed_test),
                     'zero_shot_test_organization_qwk':zero_met['mean_qwk'],
                     'final_test_organization_qwk':final_test['mean_qwk'],
                     'final_test_organization_rmse':final_test['mean_rmse']}
                results.append(row)
                adapt_rows.append(build_metrics_row('lora_adapted',final_test,run,k,heldout,args.trait))
                print(f'Run {run["run_id"]:02d}/30 K={k} | zero={zero_met["mean_qwk"]:.4f} '
                      f'| adapted={final_test["mean_qwk"]:.4f} | best_epoch={epoch}',flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader
                if device.type=='cuda':torch.cuda.empty_cache()
        pd.DataFrame(results).to_csv(os.path.join(args.output_root,'r3_lora_summary.csv'),index=False)
        pd.DataFrame(zero_rows).to_csv(os.path.join(qwk_dir,'zero_shot_test_qwk_by_repeat.csv'),index=False)
        pd.DataFrame(adapt_rows).to_csv(os.path.join(qwk_dir,'lora_test_qwk_by_repeat.csv'),index=False)
    zero=pd.DataFrame(zero_rows);adapt=pd.DataFrame(adapt_rows)
    for name,frame,cols in [('zero_shot_test_mean_qwk_across_repeats.csv',zero,['stage','heldout_prompt']),
                            ('lora_test_mean_qwk_across_repeats.csv',adapt,['stage','heldout_prompt','fewshot_k'])]:
        if len(frame):
            agg=frame.groupby(cols,dropna=False)['test_mean_qwk'].agg(mean_test_mean_qwk='mean',std_test_mean_qwk='std',num_repeats='count').reset_index()
        else: agg=pd.DataFrame()
        agg.to_csv(os.path.join(qwk_dir,name),index=False)
    pd.concat([zero,adapt],ignore_index=True).to_csv(os.path.join(qwk_dir,'all_test_qwk_by_repeat.csv'),index=False)
    print('R3 LoRA crossed adaptation complete.',flush=True)


if __name__=='__main__': main()
