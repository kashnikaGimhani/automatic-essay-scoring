#!/usr/bin/env python3
"""V25 dual-stream matching-relative LoRA adaptation and IN-JOB diagnostics.

One joint DeBERTa, rubric->essay cross-attention, two-stream regression:
raw evidence uses learned pooling; relative evidence uses matching probabilities.
The regression head takes both pooled vectors. Compatible ONLY with supplied V25 base.

30 runs: 25 crossed base x split seeds plus five diagonal adaptation-seed repeats.
Fixed target test set; each K starts fresh from its corresponding source base.
All diagnostics run on fixed TEST data (no diagnostic tuning).
"""
import argparse, copy, glob, json, math, os, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from utils import (TRAIT_COLUMNS, set_seed, normalize_prompt_id, build_prompt_text_map,
                   build_score_ranges_from_hardcoded,build_global_trait_fallback)
from base_aes import (ARCH, SequentialEvidenceRegressionScorer, make_dataset,
                      forward_batch, compute_losses, evaluate_model, predict_to_dataframe)
from diagnostics import run_diagnostics


def ints(s):return [int(x.strip()) for x in str(s).split(',') if x.strip()]
def dump(obj,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,'w') as f:json.dump(obj,f,indent=2,default=lambda v:float(v) if isinstance(v,np.generic) else str(v),allow_nan=True)

def parse_args():
    p=argparse.ArgumentParser(description='V25 matching-relative dual-stream LoRA adaptation + diagnostics')
    for name in ('data_path','split_root','base_root','output_root','prompt_meta_json'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--base_ckpt_prefix',default='base_prompt')
    p.add_argument('--base_checkpoint_template',default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match',action='store_true')
    p.add_argument('--qwk_results_dirname',default='qwk_results_2')
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompts',default='2');p.add_argument('--fewshot_sizes',default='8,64')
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
    p.add_argument('--cross_attn_lr',type=float,default=None,help='Optional cross-attention LR; default alignment_lr')
    p.add_argument('--freeze_alignment_modules',action='store_true')
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse');p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=1.);p.add_argument('--ce_weight',type=float,default=None,
                   help='Default from source base checkpoint, normally 0.3')
    p.add_argument('--ordinal_weight',type=float,default=None,help='Default from source base, 0.1')
    p.add_argument('--ordinal_margin',type=float,default=None,help='Default from V22 source base, 0.5')
    p.add_argument('--diagnostic_source_reference_cap',type=int,default=48,help='Maximum source training essays used as zero-shot prototype reference per base seed')
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=.1)
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias',choices=['none'],default='none')
    p.add_argument('--run_diagnostics',action='store_true',help='Run V25 representation, stream contributions, matching and calibration diagnostics')
    p.add_argument('--diagnostic_shots',default='0,8,64')
    p.add_argument('--diagnostic_max_essays',type=int,default=0,help='0=all fixed-test essays')
    p.add_argument('--skip_existing',action='store_true')
    return p.parse_args()


def read_tsv(path,args):
    df=pd.read_csv(path,sep=args.sep)
    if args.prompt_col not in df:raise ValueError('Missing prompt column in '+path)
    df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
    if args.trait in df:df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    return df


def checkpoint_path(args,heldout,seed):
    sub=args.base_checkpoint_template.format(base_ckpt_prefix=args.base_ckpt_prefix,heldout_prompt=heldout,seed=seed)
    return os.path.join(args.base_root,sub)


def load_ckpt(path,heldout,base_seed,args):
    cp=os.path.join(path,'best_model.pt')
    if not os.path.exists(cp):raise FileNotFoundError(cp)
    ck=torch.load(cp,map_location='cpu')
    for key in ('ordinal_weight','ordinal_margin','exclude_prompt_id_in_essay_encoder'):
        if key not in ck:raise ValueError('V25 base checkpoint missing required field: '+key)
    if ck.get('model_architecture')!=ARCH:
        raise ValueError('Incompatible base model architecture: '+str(ck.get('model_architecture'))+' expected '+ARCH)
    if ck.get('regression_input_streams')!='raw_learned_plus_relative_matching':
        raise ValueError('Base checkpoint does not use matching-weighted relative two-stream regression')
    if normalize_prompt_id(ck.get('heldout_prompt'))!=heldout:raise ValueError('Heldout prompt mismatch '+cp)
    if ck.get('trait_cols')!=[args.trait]:raise ValueError('Base trait mismatch '+cp)
    if int(ck.get('seed',-1))!=base_seed:
        msg='Base seed mismatch for '+cp
        if args.strict_seed_match:raise ValueError(msg)
        print('WARNING',msg,flush=True)
    if ck.get('score_rubric_text_field',args.score_rubric_text_field)!=args.score_rubric_text_field:
        raise ValueError('Rubric text field mismatch from base checkpoint')
    return ck


def data_config(ck,args):
    """Lock tokenization to source-base configuration, not LoRA defaults."""
    obj=argparse.Namespace(**{key:getattr(args,key) for key in ('prompt_col','text_col','id_col')})
    for name in ('max_length','essay_token_budget','rubric_token_budget','score_rubric_text_field','include_score_number'):
        if name not in ck:raise ValueError('Base checkpoint missing tokenization field: '+name)
        setattr(obj,name,ck[name])
    # Restore EXACT base-side input formatting; V22 removes explicit prompt IDs.
    if not bool(ck.get('exclude_prompt_id_in_essay_encoder', False)):
        raise ValueError('V25 base checkpoint unexpectedly includes explicit prompt ID')
    obj.exclude_prompt_id_in_essay_encoder=True
    obj.include_source_excerpt=bool(ck.get('include_source_excerpt',False))
    obj.source_excerpt_chars=int(ck.get('source_excerpt_chars',1200))
    if obj.score_rubric_text_field!=args.score_rubric_text_field:
        raise ValueError('Rubric field differs between base and adaptation')
    return obj


def create_model(ck,device):
    # Strictly load new two-stream V25 model weights and architecture.
    model=SequentialEvidenceRegressionScorer(
        essay_model_name=ck['essay_model_name'],trait_cols=ck['trait_cols'],
        dropout=float(ck.get('dropout',0.1)),cross_attn_heads=int(ck['cross_attn_heads']),
        matching_hidden=int(ck['matching_hidden']),
        pooling_hidden=int(ck['pooling_hidden']),regression_hidden=int(ck['regression_hidden']))
    if model.regression_head[0].in_features != 2 * model.essay_encoder.config.hidden_size:
        raise ValueError('Expected concatenated raw + relative regression input')
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device)


def attach_lora(model,args):
    from peft import LoraConfig,TaskType,get_peft_model
    targets=[x.strip() for x in args.lora_target_modules.split(',') if x.strip()]
    if not targets:raise ValueError('Empty LoRA targets')
    cfg=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
                   r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
                   target_modules=targets,bias=args.lora_bias)
    model.essay_encoder=get_peft_model(model.essay_encoder,cfg)
    return model

HEADS=('evidence_cross_attention','matching_head','pooling_head','regression_head')


def mark_trainable(model,args):
    for p in model.parameters():p.requires_grad=False
    for name,p in model.essay_encoder.named_parameters():
        if 'lora_' in name:p.requires_grad=True
    if not args.freeze_alignment_modules:
        for name in HEADS:
            for p in getattr(model,name).parameters():p.requires_grad=True
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No trainable LoRA encoder parameters')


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


def move(raw,device):return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in raw.items()}

def eval_model(model,loader,ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin):
    return evaluate_model(model,loader,ds,[args.trait],ranges,fallback,device,args.round_step,
                          args.loss_type,args.huber_delta,args.regression_weight,ce,ordinal_weight,ordinal_margin)

def predict(model,loader,ds,df,args,ranges,fallback,device):
    return predict_to_dataframe(model,loader,ds,df,[args.trait],ranges,fallback,device,
                                args.round_step,args.id_col,args.prompt_col,args.text_col)

def save_trainable(model):
    state=model.state_dict();train=set(n for n,p in model.named_parameters() if p.requires_grad)
    if not train.issubset(state):raise RuntimeError('Trainable parameter names missing from state_dict')
    return {k:state[k].detach().cpu().clone() for k in train}

def train_one(model,train_loader,dev_loader,dev_ds,args,device,run_dir,ranges,fallback,ce,ordinal_weight,ordinal_margin):
    mark_trainable(model,args);optimizer=optimizer_for(model,args)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    steps=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(args.warmup_ratio*steps),steps)
    amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
    best=-float('inf');epoch_best=0;stale=0;history=[]
    bestfile=os.path.join(run_dir,'best_lora_trainable.pt')
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        # Keep frozen DeBERTa base stable, while trainable LoRA and head dropout work.
        totals=np.zeros(4,float);n=0
        for step,raw in enumerate(tqdm(train_loader,desc='V25 LoRA epoch '+str(epoch),leave=False),1):
            batch=move(raw,device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                out=forward_batch(model,batch,device)
                loss,reg,match,rank=compute_losses(out,batch,device,args.loss_type,args.huber_delta,args.regression_weight,ce,ordinal_weight,ordinal_margin)
            current_group_start=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            group_size=min(args.grad_accum_steps,len(train_loader)-current_group_start)
            scaler.scale(loss/group_size).backward()
            if step%args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
            totals+=np.array([loss.detach().item(),reg.detach().item(),match.detach().item(),rank.detach().item()]);n+=1
        dv=eval_model(model,dev_loader,dev_ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin)
        qwk=float(dv['mean_qwk']);history.append({'epoch':epoch,'train_loss':totals[0]/max(n,1),
            'train_regression_loss':totals[1]/max(n,1),'train_matching_ce':totals[2]/max(n,1),'train_ordinal_loss':totals[3]/max(n,1),
            'dev_mean_qwk':qwk,'dev_mean_rmse':dv['mean_rmse'],'dev_loss':dv['loss']})
        if epoch_best==0 or (np.isfinite(qwk) and qwk>best):
            best=qwk if np.isfinite(qwk) else -float('inf');epoch_best=epoch;stale=0
            torch.save({'trainable_state_dict':save_trainable(model),'best_epoch':epoch,
                        'best_dev_mean_qwk':best,'trainable_params':trainable,
                        'model_architecture':ARCH+'_joint_lora',
                        'lora_config':{'r':args.lora_r,'alpha':args.lora_alpha,
                                       'dropout':args.lora_dropout,'target_modules':args.lora_target_modules},
                        'loss_weights':{'regression':args.regression_weight,'matching_ce':ce,
                                        'ordinal':ordinal_weight,'ordinal_margin':ordinal_margin}},bestfile)
        else:stale+=1
        print(' epoch={} loss={:.5f} reg={:.5f} CE={:.5f} ordinal={:.5f} dev_qwk={:.5f} dev_rmse={:.5f}'.format(
              epoch,*list(totals/max(n,1)),qwk,dv['mean_rmse']),flush=True)
        if stale>=args.patience:break
    saved=torch.load(bestfile,map_location='cpu')['trainable_state_dict']
    missing,unexpected=model.load_state_dict(saved,strict=False)
    if unexpected:raise ValueError('Unrecognized LoRA checkpoint keys '+str(unexpected[:6]))
    if not saved or any(k not in model.state_dict() for k in saved):
        raise RuntimeError('Checkpoint weights failed validation')
    return model,history,epoch_best,best,trainable


def schedule_30(split_root,bases,splits,adapt_seed,repeat_seed):
    if len(bases)!=5 or len(set(bases))!=5 or set(bases)!=set(splits):
        raise ValueError('30-run design needs five corresponding unique base and split seeds')
    if adapt_seed==repeat_seed:raise ValueError('Repeat adaptation seed must differ')
    for s in splits:
        if not os.path.isdir(os.path.join(split_root,'seed_'+str(s))):
            raise FileNotFoundError('Missing split directory seed_'+str(s))
    runs=[]
    for b in bases:
        for s in sorted(splits):
            runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':s,'adaptation_seed':adapt_seed,
                         'is_repeat':False,'phase':'crossed_5x5'})
    for b in bases:
        runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':b,'adaptation_seed':repeat_seed,
                     'is_repeat':True,'phase':'diagonal_repeat'})
    for r in runs:
        r['run_name']='run_{:02d}_B{}_S{}_A{}'.format(r['run_id'],r['base_seed'],r['split_seed'],r['adaptation_seed'])
    return runs


def sample_source_reference(df,args,heldout,seed):
    """Deterministic, prompt-balanced source-training-only reference (zero-shot)."""
    n=int(args.diagnostic_source_reference_cap)
    if n < 1: raise ValueError('diagnostic_source_reference_cap must be >=1')
    df=df[df[args.trait].notna() & (df[args.prompt_col]!=heldout)].copy()
    # Global deterministic sample across source prompts. Never includes any target essays.
    if len(df)>n:
        rng=np.random.RandomState(seed)
        buckets=[part for _,part in df.groupby(args.prompt_col,sort=True)]
        quota=max(1,n//max(1,len(buckets)))
        selected=pd.concat([part.sample(n=min(len(part),quota),random_state=int(rng.randint(1,2**31-1)))
                            for part in buckets],ignore_index=False)
        if len(selected)<n:
            leftover=df.drop(index=selected.index)
            if len(leftover):
                selected=pd.concat([selected,leftover.sample(n=min(n-len(selected),len(leftover)),
                                               random_state=seed)],axis=0)
        df=selected.iloc[:n].copy()
    return df.reset_index(drop=True)


def verify_split(df,args,prompt,tag,k=None):
    if df.empty:raise ValueError(tag+' empty')
    if k is not None and len(df)!=k:raise ValueError(tag+' expected '+str(k)+' rows, got '+str(len(df)))
    if args.trait not in df or df[args.trait].isna().any():raise ValueError(tag+' missing labels')
    if not (df[args.prompt_col]==prompt).all():raise ValueError(tag+' other prompt present')

def assert_disjoint(train,dev,test,args):
    if all(args.id_col in d for d in (train,dev,test)):
        ids=[set(d[args.id_col].dropna().astype(str)) for d in (train,dev,test)]
        if any(ids[i]&ids[j] for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError('Train/dev/fixed-test essay ID overlap')


def metric_row(r,stage,k,heldout,met,args):
    d=met['trait_metrics'].get(args.trait,{})
    return {**r,'heldout_prompt':heldout,'stage':stage,'fewshot_k':k,
            'test_mean_qwk':met['mean_qwk'],'test_mean_rmse':met['mean_rmse'],
            'test_trait_qwk':d.get('qwk',np.nan),'test_trait_rmse':d.get('rmse',np.nan),'test_n':d.get('n',0)}


def aggregate_csv(directory,pattern,filename,groupcols,metriccols):
    paths=glob.glob(os.path.join(directory,pattern),recursive=True)
    frames=[]
    for path in paths:
        try:
            df=pd.read_csv(path)
            if len(df):frames.append(df)
        except (OSError,pd.errors.EmptyDataError):pass
    if not frames:return
    allrows=pd.concat(frames,ignore_index=True)
    allrows.to_csv(os.path.join(directory,filename+'_all_runs.csv'),index=False)
    cols=[c for c in metriccols if c in allrows.columns]
    groups=[c for c in groupcols if c in allrows.columns]
    if groups and cols:
        result=allrows.groupby(groups,dropna=False)[cols].agg(['mean','std','count']).reset_index()
        result.columns=['_'.join([str(x) for x in col if x]) if isinstance(col,tuple) else col for col in result.columns]
        result.to_csv(os.path.join(directory,filename+'_aggregate.csv'),index=False)


def _repair_aggregation_metadata(frame, path):
    """Repair older diagnostic CSVs whose centroid routines omitted heldout_prompt.

    Only infer information from the known output folder path, never guess a prompt.
    """
    frame = frame.copy()
    normalized = str(path).replace(os.sep, '/')
    prompt_match = re.search(r'(?:^|/)heldout_([^/]+)(?:/|$)', normalized)
    if 'heldout_prompt' not in frame.columns or frame['heldout_prompt'].isna().all():
        if prompt_match is not None:
            frame['heldout_prompt'] = prompt_match.group(1)
    elif prompt_match is not None:
        frame['heldout_prompt'] = frame['heldout_prompt'].fillna(prompt_match.group(1))
    if 'fewshot_k' not in frame.columns or frame['fewshot_k'].isna().all():
        shot_match = re.search(r'(?:^|/)k_(\d+)(?:/|$)', normalized)
        if shot_match is not None:
            frame['fewshot_k'] = int(shot_match.group(1))
        elif '/zero_base_seed_' in normalized:
            frame['fewshot_k'] = 0
    return frame


def aggregate_all(root):
    d=os.path.join(root,'diagnostics_aggregate');os.makedirs(d,exist_ok=True)
    # Gather all completed runs (including resumed runs) and write separate cross-run tables.
    sources={
      'stream_geometry':['gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin',
         'ordinal_pair_accuracy','ordinal_margin_satisfaction','matching_entropy','learned_pool_entropy',
         'matching_vs_learned_pool_cosine','matching_vs_learned_pool_l1',
         'matching_weight_on_gold','learned_weight_on_gold',
         'pooled_raw_norm','pooled_relative_norm','relative_to_raw_norm_ratio','stream_cosine',
         'attention_entropy','attention_top_token','essay_pre_cosine_mean',
         'rubric_pre_cosine_mean','raw_cosine_mean','relative_cosine_mean'],
      'within_essay_level_pairs':['cosine'],
      'candidate_level_features':['matching_logit','matching_prob','learned_weight',
                                   'soft_target','raw_norm','relative_norm'],
      'gold_score_centroids':['within_centroid_cosine'],
      'gold_centroid_pairs':['cosine','euclidean'],
      'prediction_interventions':['qwk','rmse','raw_rmse','mae','bias','exact','within_one'],
      'calibration_by_gold':['mean_raw_prediction','mean_error','mae','within_one'],
      'prototype_alignment_summary':['covered_fraction','exact_on_covered','within_one','gold_wrong_margin']
    }
    for name,cols in sources.items():
        paths=glob.glob(os.path.join(root,'heldout_*','**','diagnostics',name+'.csv'),recursive=True)
        paths+=glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*',name+'.csv'))
        paths=sorted(set(paths));frames=[]
        for path in paths:
            try:
                df=pd.read_csv(path)
                if len(df):
                    frames.append(_repair_aggregation_metadata(df,path))
            except (OSError,pd.errors.EmptyDataError):continue
        if not frames:continue
        allrows=pd.concat(frames,ignore_index=True)
        allrows.to_csv(os.path.join(d,'all_'+name+'.csv'),index=False)
        # Never group on a column not actually present. The original code raised
        # KeyError: 'heldout_prompt' for centroid CSVs from older diagnostics.
        group=[c for c in ('heldout_prompt','fewshot_k') if c in allrows.columns]
        for x in ('condition','feature','mode','ordinal_gap','gold_distance','gold_norm',
                  'gold_a','gold_b','gold_score','candidate_index','level_a','level_b','reference_kind',
                  'level_gap','normalized_score_gap','fixed_level_index','stream'):
            if x in allrows.columns and (x!='candidate_index' or name=='candidate_level_features'):
                group.append(x)
        vals=[c for c in cols if c in allrows.columns and c not in group]
        if not group:
            print('WARNING: skipping ungroupable diagnostic',name,flush=True)
            continue
        if not all(c in allrows.columns for c in ('heldout_prompt','fewshot_k')):
            print('WARNING: incomplete grouping metadata for',name,'grouping by',group,flush=True)
        if vals:
            for col in vals:
                allrows[col]=pd.to_numeric(allrows[col],errors='coerce')
            agg=allrows.groupby(group,dropna=False)[vals].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join([str(q) for q in c if q]) if isinstance(c,tuple) else c for c in agg.columns]
            agg.to_csv(os.path.join(d,'aggregate_'+name+'.csv'),index=False)
    # Per-run averages ensure each run contributes equally regardless of batch composition.
    paths=glob.glob(os.path.join(root,'heldout_*','**','diagnostics','diagnostic_summary.json'),recursive=True)
    paths+=glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*','diagnostic_summary.json'))
    summaries=[]
    for file in sorted(set(paths)):
        try:
            with open(file) as f:summaries.append(json.load(f))
        except (OSError,ValueError):pass
    if summaries:
        frame=pd.DataFrame(summaries)
        id_cols=[c for c in ('heldout_prompt','fewshot_k','base_seed','split_seed','adaptation_seed') if c in frame.columns]
        if id_cols:frame=frame.drop_duplicates(subset=id_cols,keep='last')
        frame.to_csv(os.path.join(d,'diagnostic_run_summary_all.csv'),index=False)
        metrics=[c for c in frame if (c.endswith(('_mean','_qwk','_rmse','_mean_abs_normalized_shift','_covered_accuracy'))) and pd.api.types.is_numeric_dtype(frame[c])]
        keys=[c for c in ('heldout_prompt','fewshot_k') if c in frame.columns]
        if keys and metrics:
            for col in metrics:frame[col]=pd.to_numeric(frame[col],errors='coerce')
            agg=frame.groupby(keys,dropna=False)[metrics].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join([str(q) for q in c if q]) if isinstance(c,tuple) else c for c in agg.columns]
            agg.to_csv(os.path.join(d,'diagnostic_run_summary_aggregate.csv'),index=False)
    manifest={'grouping':'zero-shot five unique base seeds; each requested few-shot K has thirty crossed runs',
              'notice':'Group-level diagnostics are descriptive. Attention concentration is not automatically faithful evidence.',
              'zero_shot_independence':'Do not interpret duplicate zero-shot predictions across 30 repeated splits as independent trials.',
              'files':sorted(os.listdir(d))}
    dump(manifest,os.path.join(d,'README.json'))


def main():
    args=parse_args();os.makedirs(args.output_root,exist_ok=True)
    if args.diagnostic_max_essays<0:raise ValueError('Diagnostic max essays cannot be negative')
    if args.grad_accum_steps<1:raise ValueError('grad_accum_steps must be positive')
    ks=sorted(set(ints(args.fewshot_sizes)))
    bases=ints(args.base_seeds);splits=ints(args.seeds)
    diag_shots=set(ints(args.diagnostic_shots))
    if not diag_shots.issubset({0,8,16,32,64}):raise ValueError('Diagnostics restricted to 0/8/16/32/64 shots')
    if not set(diag_shots).issubset(set(ks)|{0}):raise ValueError('Diagnostic K not in fewshot sizes')
    all_df=read_tsv(args.data_path,args)
    with open(args.prompt_meta_json) as f:rawmeta=json.load(f)
    meta=rawmeta.get('prompts',rawmeta)
    meta={normalize_prompt_id(k):v for k,v in meta.items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(all_df,[args.trait]);prompt_map=build_prompt_text_map()
    dev=device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:',dev,flush=True)
    qwk_dir=os.path.join(args.output_root,args.qwk_results_dirname);os.makedirs(qwk_dir,exist_ok=True)
    for heldout in [normalize_prompt_id(x) for x in args.heldout_prompts.split(',') if x.strip()]:
        splitroot=os.path.join(args.split_root,'heldout_'+heldout)
        fixed=read_tsv(os.path.join(splitroot,'test.tsv'),args)
        verify_split(fixed,args,heldout,'fixed_test')
        runs=schedule_30(splitroot,bases,splits,args.seed,args.repeat_adaptation_seed)
        held_dir=os.path.join(args.output_root,'heldout_'+heldout);os.makedirs(held_dir,exist_ok=True)
        pd.DataFrame(runs).to_csv(os.path.join(held_dir,'run_schedule_30.csv'),index=False)
        zero_cache={}
        for run in runs:
            b=run['base_seed'];s=run['split_seed']
            run_dir=os.path.join(held_dir,run['run_name']);os.makedirs(run_dir,exist_ok=True)
            bp=checkpoint_path(args,heldout,b)
            ck=load_ckpt(bp,heldout,b,args)
            dc=data_config(ck,args)
            tokenizer=AutoTokenizer.from_pretrained(bp,use_fast=True)
            def make_ds(df):return make_dataset(df,tokenizer,[args.trait],dc,prompt_map,ranges,fallback,meta)
            test_ds=make_ds(fixed)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                                   num_workers=args.num_workers,pin_memory=device.type=='cuda')
            ce=float(args.ce_weight if args.ce_weight is not None else ck.get('ce_weight',0.3))
            ordinal_weight=float(args.ordinal_weight if args.ordinal_weight is not None else ck.get('ordinal_weight',0.1))
            ordinal_margin=float(args.ordinal_margin if args.ordinal_margin is not None else ck.get('ordinal_margin',0.5))
            if min(ce,ordinal_weight,ordinal_margin)<0:raise ValueError('CE/ordinal weights and margin must be nonnegative')
            if b not in zero_cache:
                print('Zero-shot base',b,flush=True)
                set_seed(b);model=create_model(ck,device)
                zero=eval_model(model,test_loader,test_ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin)
                zd=os.path.join(held_dir,'diagnostics','zero_base_seed_'+str(b));os.makedirs(zd,exist_ok=True)
                dump(zero,os.path.join(zd,'zero_shot_test_metrics.json'))
                predict(model,test_loader,test_ds,fixed,args,ranges,fallback,device).to_csv(
                    os.path.join(zd,'zero_shot_test_predictions.csv'),index=False)
                if args.run_diagnostics and 0 in diag_shots:
                    zr={**run,'split_seed':b,'adaptation_seed':0,'run_id':0,'run_name':'zero_base_seed_'+str(b)}
                    # Reference uses TRAINING examples from source prompts only; target gold is NEVER used.
                    sourcepath=os.path.join(bp,'..','splits','source_train.tsv')
                    if not os.path.isfile(sourcepath):
                        raise FileNotFoundError('Zero-shot D1/D2 reference requires V22 --save_split_files: '+sourcepath)
                    source_df=read_tsv(sourcepath,args)
                    source_df=sample_source_reference(source_df,args,heldout,b)
                    source_ds=make_ds(source_df)
                    ref_loader=DataLoader(source_ds,batch_size=args.eval_batch_size,shuffle=False,
                                          num_workers=args.num_workers,pin_memory=device.type=='cuda')
                    run_diagnostics(model,test_loader,test_ds,args,device,zd,0,zr,ranges,fallback,
                                    reference_loader=ref_loader,reference_ds=source_ds,
                                    reference_kind='source_training')
                    del source_ds,ref_loader
                zero_cache[b]=zero
                del model
                if device.type=='cuda':torch.cuda.empty_cache()
            dump(zero_cache[b],os.path.join(run_dir,'zero_shot_test_metrics.json'))
            for k in ks:
                trainpath=os.path.join(splitroot,'seed_'+str(s),'fewshot_'+str(k)+'.tsv')
                devpath=os.path.join(splitroot,'seed_'+str(s),args.dev_file_template.format(k=k))
                if not os.path.isfile(trainpath) or not os.path.isfile(devpath):
                    raise FileNotFoundError(
                        'Missing requested few-shot split. Train: '+trainpath+' Dev: '+devpath+
                        '. Check that target_splits_v3 contains all requested K values.')
                kd=os.path.join(run_dir,'k_'+str(k));os.makedirs(kd,exist_ok=True)
                done=os.path.join(kd,'final_test_predictions.csv')
                # A completed prediction CSV alone is insufficient when diagnostic
                # exports are requested: an interrupted job might have produced
                # predictions but not the diagnostic tables.
                diag_done=os.path.join(kd,'diagnostics','diagnostic_summary.json')
                complete=os.path.isfile(done) and os.path.isfile(os.path.join(kd,'final_test_metrics.json'))
                if args.run_diagnostics and k in diag_shots:
                    complete=complete and os.path.isfile(diag_done) and os.path.isfile(os.path.join(kd,'diagnostics','prototype_alignment_summary.csv')) and os.path.isfile(os.path.join(kd,'diagnostics','prediction_interventions.csv')) and os.path.isfile(os.path.join(kd,'diagnostics','stream_geometry.csv'))
                if args.skip_existing and complete:
                    print('Skipping completed',kd,flush=True);continue
                train_df=read_tsv(trainpath,args);dev_df=read_tsv(devpath,args)
                verify_split(train_df,args,heldout,'fewshot_'+str(k),k)
                verify_split(dev_df,args,heldout,'dev_'+str(k))
                assert_disjoint(train_df,dev_df,fixed,args)
                train_ds=make_ds(train_df);dev_ds=make_ds(dev_df)
                trgen=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=trgen,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                print('V25 run={:02d}/30 base={} split={} adapt={} K={}'.format(
                      run['run_id'],b,s,run['adaptation_seed'],k),flush=True)
                set_seed(run['adaptation_seed']);model=attach_lora(create_model(ck,device),args)
                before=eval_model(model,dev_loader,dev_ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin)
                model,hist,best_epoch,best_qwk,trainable=train_one(model,train_loader,dev_loader,dev_ds,args,
                                                                    device,kd,ranges,fallback,ce,ordinal_weight,ordinal_margin)
                finaldev=eval_model(model,dev_loader,dev_ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin)
                finaltest=eval_model(model,test_loader,test_ds,args,ranges,fallback,device,ce,ordinal_weight,ordinal_margin)
                dump({'history':hist},os.path.join(kd,'training_history.json'))
                for name,value in [('zero_shot_dev_metrics',before),('final_dev_metrics',finaldev),
                                    ('final_test_metrics',finaltest)]:dump(value,os.path.join(kd,name+'.json'))
                predict(model,dev_loader,dev_ds,dev_df,args,ranges,fallback,device).to_csv(
                    os.path.join(kd,'final_dev_predictions.csv'),index=False)
                predict(model,test_loader,test_ds,fixed,args,ranges,fallback,device).to_csv(done,index=False)
                if args.run_diagnostics and k in diag_shots:
                    ref_loader=DataLoader(train_ds,batch_size=args.eval_batch_size,shuffle=False,
                                          num_workers=args.num_workers,pin_memory=device.type=='cuda')
                    run_diagnostics(model,test_loader,test_ds,args,device,os.path.join(kd,'diagnostics'),k,run,ranges,fallback,
                                    reference_loader=ref_loader,reference_ds=train_ds,
                                    reference_kind='target_fewshot_training')
                    del ref_loader
                dump({**run,'heldout_prompt':heldout,'fewshot_k':k,
                      'base_checkpoint_path':bp,'train_path':trainpath,'dev_path':devpath,
                      'best_epoch':best_epoch,'best_dev_qwk':best_qwk,'trainable_params':trainable,
                      'ce_weight':ce,'ordinal_weight':ordinal_weight,'ordinal_margin':ordinal_margin,
                      'regression_weight':args.regression_weight,
                      'zero_qwk':zero_cache[b]['mean_qwk'],
                      'test_qwk':finaltest['mean_qwk'],'test_rmse':finaltest['mean_rmse'],
                       'architecture':ARCH,'regression_streams':'learned_raw_plus_matching_relative'},
                      os.path.join(kd,'run_config.json'))
                print('FINAL test QWK {:.5f} RMSE {:.5f}'.format(finaltest['mean_qwk'],finaltest['mean_rmse']),flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader
                if device.type=='cuda':torch.cuda.empty_cache()
            del test_ds,test_loader
        # Rebuild results from filesystem: restart safe, avoids counting duplicated zero-shot five times.
        qwk=[]
        for run in runs:
            zero_file=os.path.join(held_dir,'diagnostics','zero_base_seed_'+str(run['base_seed']),
                                   'zero_shot_test_metrics.json')
            if os.path.isfile(zero_file) and run['base_seed'] not in [r['base_seed'] for r in qwk if r['fewshot_k']==0]:
                with open(zero_file) as f:met=json.load(f)
                qwk.append(metric_row(run,'zero_shot',0,heldout,met,args))
            for k in ks:
                f=os.path.join(held_dir,run['run_name'],'k_'+str(k),'final_test_metrics.json')
                if os.path.isfile(f):
                    with open(f) as file:met=json.load(file)
                    qwk.append(metric_row(run,'lora_adapted',k,heldout,met,args))
        frame=pd.DataFrame(qwk)
        frame.to_csv(os.path.join(qwk_dir,'all_test_qwk_by_repeat.csv'),index=False)
        if len(frame):
            for shot in [0]+ks:
                part=frame[frame.fewshot_k==shot]
                part.to_csv(os.path.join(qwk_dir,('zero_shot' if shot==0 else 'lora_k'+str(shot))+'_test_qwk_by_repeat.csv'),index=False)
            agg=frame.groupby(['heldout_prompt','fewshot_k'])[['test_mean_qwk','test_mean_rmse']].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join([str(v) for v in col if v]) if isinstance(col,tuple) else col for col in agg.columns]
            agg.to_csv(os.path.join(qwk_dir,'test_metrics_aggregate.csv'),index=False)
        if args.run_diagnostics:aggregate_all(args.output_root)
    print('V25 LoRA crossed adaptation + diagnostics complete',flush=True)

if __name__=='__main__':main()
