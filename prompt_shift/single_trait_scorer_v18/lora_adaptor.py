#!/usr/bin/env python3
"""V18 joint-self-attention gold-conditioned prototype few-shot LoRA adaptation.

Run beside the exact V18 base_aes.py provided by the user. Preserves the V17
30-run crossed fixed-test protocol; adapts a FRESH base checkpoint for each K.
Source-trained GOLD-CONDITIONED anchor buffers remain frozen (no test/dev leakage).
One joint DeBERTa encoder receives every (essay, rubric-level) pair, with LoRA.

Diagnostic exports are V18-compatible geometry/matching diagnostics, NOT a
claim that the older V17 D1-D11 diagnostic implementation is compatible.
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
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from utils import (TRAIT_COLUMNS, ensure_dir, save_json, set_seed,
                   normalize_prompt_id, parse_prompt_list, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback)
from diagnostics import run_full_diagnostics, source_rubric_tokens
from base_aes import (ARCH, PrototypeAESDataset, SharedRubricLevelScorer,
                      rubric_items, get_range_for_trait, soft_interpolation,
                      evaluate_model, predict_to_dataframe, prototype_training_loss,
                      forward_batch)


def ints(value):
    return [int(x.strip()) for x in str(value).split(',') if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description='V18 joint-prototype crossed LoRA adaptation')
    for name in ('data_path', 'split_root', 'base_root', 'output_root', 'prompt_meta_json'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--base_ckpt_prefix', default='base_prompt')
    p.add_argument('--base_checkpoint_template', default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match', action='store_true')
    p.add_argument('--qwk_results_dirname', default='qwk_results_2')
    p.add_argument('--sep', default='\t')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--trait', choices=list(TRAIT_COLUMNS), default='organization')
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--fewshot_sizes', default='8,64')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--seeds', default='12,22,32,42,52')
    p.add_argument('--seed', type=int, default=1001)
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--dev_file_template', default='dev_{k}.tsv')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--eval_batch_size', type=int, default=2)
    p.add_argument('--grad_accum_steps', type=int, default=4)
    p.add_argument('--pair_chunk_size', type=int, default=None, help='Default from base checkpoint')
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--warmup_ratio', type=float, default=.1)
    p.add_argument('--max_grad_norm', type=float, default=1.)
    p.add_argument('--weight_decay', type=float, default=.01)
    p.add_argument('--lr', type=float, default=5e-4, help='Joint DeBERTa LoRA learning rate')
    p.add_argument('--cross_attn_lr', type=float, default=2e-4, help='Legacy CLI compatibility; no cross-attention module in v18')
    p.add_argument('--alignment_lr', type=float, default=5e-4)
    p.add_argument('--freeze_alignment_modules', action='store_true', help='Train encoder LoRA only')
    p.add_argument('--loss_type', choices=['mse', 'huber'], default='mse', help='Base v18 loss is MSE; huber is not implemented')
    p.add_argument('--huber_delta', type=float, default=1.)
    p.add_argument('--regression_weight', type=float, default=1.)
    p.add_argument('--match_ce_weight', type=float, default=None, help='Default: base training config')
    p.add_argument('--ordinal_weight', type=float, default=None, help='Default: base training config')
    p.add_argument('--ordinal_margin', type=float, default=None, help='Default: base training config')
    p.add_argument('--attraction_weight', type=float, default=None, help='Default: base training config')
    p.add_argument('--round_step', type=float, default=1.)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias', choices=['none', 'all', 'lora_only'], default='none')
    p.add_argument('--use_rslora', action='store_true')
    p.add_argument('--use_dora', action='store_true')
    p.add_argument('--run_diagnostics', action='store_true', help='Full V18 diagnostics D1-D16 at specified shots')
    p.add_argument('--diagnostic_no_interventions', action='store_true', help='Skip counterfactual extra encoder passes')
    p.add_argument('--diagnostic_shots', default='0,8,64')
    p.add_argument('--diagnostic_max_essays', type=int, default=0)
    p.add_argument('--diagnostic_top_drop_fraction', type=float, default=.2, help='Kept for legacy CLI compatibility')
    p.add_argument('--diagnostic_temperatures', default='0.05,0.2,0.5,1.0')
    p.add_argument('--skip_existing', action='store_true', help='Skip complete K jobs with result CSV')
    return p.parse_args()


def read_tsv(path, args):
    df = pd.read_csv(path, sep=args.sep)
    df[args.prompt_col] = df[args.prompt_col].map(normalize_prompt_id)
    if args.trait in df:
        df[args.trait] = pd.to_numeric(df[args.trait], errors='coerce')
    return df


def base_dir_for(args, heldout, seed):
    rel = args.base_checkpoint_template.format(base_ckpt_prefix=args.base_ckpt_prefix,
                                                heldout_prompt=heldout, seed=seed)
    return os.path.join(args.base_root, rel)


def read_base_checkpoint(directory, heldout, seed, strict):
    file = os.path.join(directory, 'best_model.pt')
    if not os.path.isfile(file):
        raise FileNotFoundError(file)
    ckpt = torch.load(file, map_location='cpu')
    if ckpt.get('model_architecture') != ARCH:
        raise ValueError(f'Expected V18 model architecture {ARCH}, found {ckpt.get("model_architecture")}')
    if normalize_prompt_id(ckpt.get('heldout_prompt')) != heldout:
        raise ValueError(f'Checkpoint heldout mismatch: {file}')
    if ckpt.get('trait_cols') != [ckpt.get('trait_cols', ['organization'])[0]]:
        raise ValueError('Expected single-trait checkpoint')
    if int(ckpt.get('seed', -1)) != seed:
        msg = f'Base seed mismatch for {file}: expected {seed}, got {ckpt.get("seed")}'
        if strict: raise ValueError(msg)
        print('WARNING: ' + msg, flush=True)
    state = ckpt['model_state_dict']
    for key in ('prototype_centroids', 'prototype_ready', 'prototype_counts'):
        if key not in state:
            raise ValueError(f'Base checkpoint missing {key}')
    if not bool(state['prototype_ready'].item()):
        raise ValueError('Base prototype bank not ready')
    return ckpt


def dataset_args_from_ckpt(ckpt, cli):
    """Use EXACT base dataset construction settings to avoid tokenization mismatch."""
    opts = ckpt['dataset_config']
    x = argparse.Namespace(**{k: getattr(cli, k) for k in ('prompt_col', 'text_col', 'id_col')})
    for k in ('max_length', 'essay_token_budget', 'rubric_token_budget',
              'score_rubric_text_field', 'include_score_number',
              'exclude_prompt_id_in_essay_encoder'):
        if k not in opts:
            raise ValueError(f'Base checkpoint missing dataset option {k}')
        setattr(x, k, opts[k])
    if x.score_rubric_text_field != cli.score_rubric_text_field:
        raise ValueError('Rubric text field differs from base training; use base field')
    return x


def instantiate_base(ckpt, device, args):
    conf = dict(ckpt['model_config'])
    if args.pair_chunk_size is not None:
        conf['pair_chunk_size'] = args.pair_chunk_size
    model = SharedRubricLevelScorer(
        essay_model_name=ckpt['essay_model_name'], trait_cols=ckpt['trait_cols'], **conf)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    # The base source-trained bank remains unchanged during target adaptation.
    return model.to(device)


def add_joint_encoder_lora(model, args):
    from peft import LoraConfig, TaskType, get_peft_model
    targets = [s.strip() for s in args.lora_target_modules.split(',') if s.strip()]
    if not targets:
        raise ValueError('LoRA targets empty')
    # Base encoder trained fully; add new adapter on top. Not a rubric-specific encoder.
    config = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,
                        inference_mode=False, r=args.lora_r,
                        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                        target_modules=targets, bias=args.lora_bias,
                        use_rslora=args.use_rslora, use_dora=args.use_dora)
    model.essay_encoder = get_peft_model(model.essay_encoder, config)
    return model


PROJECTION_MODULES = ('pair_projection', 'rubric_modulation',
                      'rubric_prototype_projection', 'anchor_projection')


def mark_trainable(model, freeze_alignment):
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.essay_encoder.named_parameters():
        if 'lora_' in name or 'modules_to_save' in name:
            p.requires_grad = True
    if not freeze_alignment:
        for name in PROJECTION_MODULES:
            for p in getattr(model, name).parameters():
                p.requires_grad = True
    for k in ('prototype_centroids', 'prototype_counts', 'prototype_ready'):
        if k not in dict(model.named_buffers()):
            raise RuntimeError(f'Missing frozen prototype buffer {k}')
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('Joint encoder LoRA has no trainable parameters')


def optimizer_for(model, args):
    lora, heads = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith('essay_encoder.'):
            lora.append(p)
        else:
            heads.append(p)
    return torch.optim.AdamW(
        ([{'params': lora, 'lr': args.lr, 'weight_decay': args.weight_decay}] if lora else []) +
        ([{'params': heads, 'lr': args.alignment_lr, 'weight_decay': args.weight_decay}] if heads else []))


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable, 'frozen': total - trainable}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def loss_settings(args, ckpt):
    config = ckpt['train_config']
    return {'ce': float(args.match_ce_weight if args.match_ce_weight is not None else config['match_ce_weight']),
            'ordinal': float(args.ordinal_weight if args.ordinal_weight is not None else config['ordinal_weight']),
            'margin': float(args.ordinal_margin if args.ordinal_margin is not None else config['ordinal_margin']),
            'attraction': float(args.attraction_weight if args.attraction_weight is not None else config['attraction_weight']),
            'mse': float(args.regression_weight)}


def trainable_state(model):
    sd = model.state_dict()
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    if not set(names).issubset(sd):
        raise RuntimeError('Trainable parameters missing in state_dict')
    return {n: sd[n].detach().cpu().clone() for n in names}


def train_one(model, loader, dev_loader, dev_ds, args, ckpt, run_dir, device):
    mark_trainable(model, args.freeze_alignment_modules)
    optimizer = optimizer_for(model, args)
    counts = parameter_counts(model)
    config = loss_settings(args, ckpt)
    nsteps = max(1, math.ceil(len(loader) / args.grad_accum_steps) * args.num_epochs)
    schedule = get_linear_schedule_with_warmup(optimizer, int(nsteps * args.warmup_ratio), nsteps)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best, best_epoch, stale, hist = -float('inf'), -1, 0, []
    best_file = os.path.join(run_dir, 'best_prototype_lora_trainable.pt')
    for epoch in range(1, args.num_epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {k:0. for k in ('loss','ce','ordinal','mse','attraction')}
        n = 0
        for step, raw in enumerate(tqdm(loader, desc=f'V18 LoRA epoch {epoch}', leave=False), 1):
            batch = move_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = forward_batch(model, batch, device, alignment=True)
                loss, parts = prototype_training_loss(out, batch, device,
                    config['ce'], config['ordinal'], config['mse'],
                    config['margin'], config['attraction'])
            scaler.scale(loss/args.grad_accum_steps).backward()
            if step % args.grad_accum_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True); schedule.step()
            totals['loss'] += float(loss.detach())
            for key in ('ce','ordinal','mse','attraction'):
                totals[key] += float(parts[key].detach())
            n += 1
        dev = evaluate_model(model, dev_loader, dev_ds, args, device)
        qwk = dev['mean_qwk']
        hist.append({'epoch':epoch, **{'train_'+k:v/max(n,1) for k,v in totals.items()},
                     'dev_mean_qwk':qwk, 'dev_mean_rmse':dev['mean_rmse'], 'dev_loss':dev['loss']})
        if best_epoch < 0 or (np.isfinite(qwk) and qwk > best):
            best, best_epoch, stale = float(qwk) if np.isfinite(qwk) else -float('inf'), epoch, 0
            torch.save({'trainable_state_dict':trainable_state(model),
                        'model_architecture':ARCH+'_joint_encoder_lora',
                        'base_seed':ckpt['seed'], 'best_epoch':epoch,
                        'best_dev_mean_qwk':best, 'param_counts':counts,
                        'lora_config':{'r':args.lora_r, 'alpha':args.lora_alpha,
                                       'dropout':args.lora_dropout,
                                       'target_modules':args.lora_target_modules}}, best_file)
        else:
            stale += 1
        print(f' epoch={epoch} train_loss={totals["loss"]/max(n,1):.5f} '
              f'dev_qwk={qwk:.5f} dev_rmse={dev["mean_rmse"]:.5f}', flush=True)
        if stale >= args.patience: break
    if not os.path.exists(best_file):
        raise RuntimeError('No adapted checkpoint saved')
    saved = torch.load(best_file, map_location='cpu')['trainable_state_dict']
    missing, unexpected = model.load_state_dict(saved, strict=False)
    if unexpected:
        raise RuntimeError(f'Unexpected adapted checkpoint keys: {unexpected[:5]}')
    # The missing keys are frozen base model weights and buffers, which remain loaded.
    return model, hist, best_epoch, best, counts


def splits_by_seed(root, seeds):
    test = os.path.join(root, 'test.tsv')
    if not os.path.isfile(test): raise FileNotFoundError(test)
    result = {}
    for s in seeds:
        directory = os.path.join(root, f'seed_{s}')
        if not os.path.isdir(directory): raise FileNotFoundError(directory)
        result[s] = {'split_dir':directory, 'test_path':test}
    return result


def schedule_30(splits, bases, seed, repeat):
    if len(bases)!=5 or len(set(bases))!=5 or set(bases)!=set(splits):
        raise ValueError('The 30-run design requires five matching unique base and split seeds')
    if seed == repeat: raise ValueError('Repeated adaptation seed must differ')
    result = []; i=1
    for b in bases:
        for s in sorted(splits):
            result.append(dict(run_id=i,base_seed=b,split_seed=s,adaptation_seed=seed,
                               is_repeat=False,schedule_phase='crossed_5x5',
                               run_name=f'run_{i:02d}_B{b}_S{s}_A{seed}',**splits[s])); i+=1
    for b in bases:
        result.append(dict(run_id=i,base_seed=b,split_seed=b,adaptation_seed=repeat,
                           is_repeat=True,schedule_phase='diagonal_repeat',
                           run_name=f'run_{i:02d}_B{b}_S{b}_A{repeat}',**splits[b])); i+=1
    return result


def validate_split(df, tag, args, heldout, size=None):
    if size is not None and len(df)!=size: raise ValueError(f'{tag}: expected {size}, got {len(df)}')
    if df.empty: raise ValueError(f'{tag}: empty')
    if args.trait not in df or df[args.trait].isna().any():
        raise ValueError(f'{tag}: missing {args.trait} labels')
    if not (df[args.prompt_col] == heldout).all():
        raise ValueError(f'{tag}: rows from another prompt')


def check_disjoint(train,dev,test,args):
    if all(args.id_col in d.columns for d in (train,dev,test)):
        ids=[set(d[args.id_col].dropna().astype(str)) for d in (train,dev,test)]
        if ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]:
            raise ValueError('Few-shot/dev/test share essay ID(s)')


def metric_row(stage,metrics,run,k,heldout,trait):
    detail=metrics.get('trait_metrics',{}).get(trait,{})
    return {'stage':stage,'heldout_prompt':heldout,'run_id':run['run_id'],
            'repeat_name':run['run_name'],'base_seed':run['base_seed'],
            'split_seed':run['split_seed'],'adaptation_seed':run['adaptation_seed'],
            'is_repeat':run['is_repeat'],'schedule_phase':run['schedule_phase'],
            'fewshot_k':k,'test_mean_qwk':metrics.get('mean_qwk',np.nan),
            'test_mean_rmse':metrics.get('mean_rmse',np.nan),
            f'test_{trait}_qwk':detail.get('qwk',np.nan),
            f'test_{trait}_rmse':detail.get('rmse',np.nan),
            f'test_{trait}_n':detail.get('n',0)}


@torch.no_grad()
def run_diagnostics(model, loader, ds, args, device, path, shot, run):
    """V18-native, evaluation-only geometry diagnostics, not old V17 D1-D11."""
    ensure_dir(path)
    model.eval()
    rows=[]; sims=[]; intra=[]
    seen=0
    temp_choices=[float(x) for x in args.diagnostic_temperatures.split(',') if x.strip()]
    for raw in loader:
        batch=move_batch(raw,device)
        out=forward_batch(model,batch,device,alignment=True)
        z=out['projected_evidence'].float()
        proto=out['prototype_vectors'].float()
        logits=out['level_logits'][:,0].float()
        prob=out['level_weights'][:,0].float()
        cos=out['level_similarity'].float()
        for j,idx in enumerate(raw['idx'].tolist()):
            if args.diagnostic_max_essays and seen>=args.diagnostic_max_essays: break
            if raw['label_mask'][j].item()<=.5: continue
            pid=ds.prompt_ids[idx]; n=len(ds.items[pid])
            target=raw['soft_targets'][j,:n].numpy()
            supported=np.where(target>1e-7)[0]
            unsupported=np.where(target<=1e-7)[0]
            scores=cos[j,:n].cpu().numpy()
            pred=np.argmax(scores)
            strongest_positive=float(max(scores[p] for p in supported))
            strongest_negative=float(max((scores[p] for p in unsupported),default=float('nan')))
            margin=strongest_positive-strongest_negative
            norms=z[j,:n].cpu().numpy(); gram=norms@norms.T
            offdiag=gram[np.triu_indices(n,k=1)]
            level_similarity=float(np.mean(offdiag)) if len(offdiag) else np.nan
            label=float(raw['labels'][j]); predraw=float(out['preds'][j,0]); lo,hi=ds.resolved_ranges[pid]
            record={'row_idx':int(idx),'essay_id':str(ds.df.iloc[idx].get(args.id_col,idx)),
                    'prompt':pid,'gold_resolved':float(lo+label*(hi-lo)),
                    'pred_resolved_raw':float(lo+predraw*(hi-lo)),
                    'winning_rubric_index':int(pred),
                    'winning_rubric_key':float(ds.candidate_raw[pid][pred]),
                    'gold_supported_top1':bool(pred in supported),
                    'gold_competitor_cosine_margin':float(margin),
                    'same_essay_cross_level_mean_cosine':level_similarity,
                    'level_similarities':json.dumps(scores.tolist()),
                    'probabilities':json.dumps(prob[j,:n].cpu().numpy().tolist())}
            for t in temp_choices:
                pp=torch.softmax(logits[j,:n]*model.prototype_temperature/t,dim=-1)
                record[f'expected_score_T{t:g}']=float(lo+(pp*batch['candidate_values_norm'][j,:n]).sum().item()*(hi-lo))
            rows.append(record)
            sims.append(gram)
            intra.append((pid,label,norms[target>1e-7].mean(0)))
            seen+=1
        if args.diagnostic_max_essays and seen>=args.diagnostic_max_essays: break
    pd.DataFrame(rows).to_csv(os.path.join(path,'essay_prototype_geometry.csv'),index=False)
    result={'shot':shot,'run_id':run['run_id'],'base_seed':run['base_seed'],
            'n':len(rows),'gold_supported_top1_accuracy':float(np.mean([r['gold_supported_top1'] for r in rows])) if rows else np.nan,
            'mean_gold_vs_competitor_margin':float(np.nanmean([r['gold_competitor_cosine_margin'] for r in rows])) if rows else np.nan,
            'mean_same_essay_cross_level_cosine':float(np.nanmean([r['same_essay_cross_level_mean_cosine'] for r in rows])) if rows else np.nan}
    save_json(result,os.path.join(path,'diagnostic_summary.json'))
    return result


def main():
    args=parse_args()
    if args.lora_bias!='none':
        raise ValueError('--lora_bias must be none for trainable-only checkpointing')
    if args.loss_type != 'mse':
        raise ValueError('V18 base prototype_training_loss uses MSE; use --loss_type mse')
    if args.batch_size<1 or args.grad_accum_steps<1 or args.num_epochs<1:
        raise ValueError('Invalid batch/epoch configuration')
    if args.diagnostic_max_essays<0: raise ValueError('diagnostic_max_essays must be >= 0')
    ensure_dir(args.output_root)
    qwk_dir=os.path.join(args.output_root,args.qwk_results_dirname)
    ensure_dir(qwk_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    master=read_tsv(args.data_path,args)
    prompts=sorted(master[args.prompt_col].unique().tolist())
    heldouts=parse_prompt_list(args.heldout_prompts,prompts)
    bases,seeds=ints(args.base_seeds),ints(args.seeds)
    ks=sorted(set(ints(args.fewshot_sizes)))
    diagnostic_shots=set(ints(args.diagnostic_shots))
    with open(args.prompt_meta_json) as f: meta=json.load(f)
    meta=meta.get('prompts',meta)
    meta={normalize_prompt_id(k):v for k,v in meta.items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(master,[args.trait])
    prompt_map=build_prompt_text_map()
    summary=[];zeros=[];adapted=[];diags=[];zero_diag_done=set();zero_refs={};args.diagnostic_interventions=not args.diagnostic_no_interventions
    for heldout in heldouts:
        heldout=normalize_prompt_id(heldout)
        if not rubric_items(meta,heldout,args.trait,args.score_rubric_text_field):
            raise ValueError(f'No rubric for heldout P{heldout}')
        splitroot=os.path.join(args.split_root,'heldout_'+heldout)
        splits=splits_by_seed(splitroot,seeds)
        runs=schedule_30(splits,bases,args.seed,args.repeat_adaptation_seed)
        heldout_dir=os.path.join(args.output_root,'heldout_'+heldout)
        ensure_dir(heldout_dir)
        pd.DataFrame(runs).to_csv(os.path.join(heldout_dir,'run_schedule_30.csv'),index=False)
        fixed=read_tsv(os.path.join(splitroot,'test.tsv'),args)
        validate_split(fixed,'fixed_test',args,heldout)
        for run in runs:
            print(f'\nV18 heldout={heldout} run={run["run_id"]:02d}/30 '
                  f'B={run["base_seed"]} S={run["split_seed"]} A={run["adaptation_seed"]}',flush=True)
            base_dir=base_dir_for(args,heldout,run['base_seed'])
            ckpt=read_base_checkpoint(base_dir,heldout,run['base_seed'],args.strict_seed_match)
            if ckpt['trait_cols'] != [args.trait]:
                raise ValueError('Trait mismatch for base checkpoint')
            dataset_args=dataset_args_from_ckpt(ckpt,args)
            tokenizer=AutoTokenizer.from_pretrained(base_dir,use_fast=True)
            def ds_for(data):
                return PrototypeAESDataset(data,tokenizer,args.trait,meta,prompt_map,
                                           ranges,fallback,dataset_args)
            test_ds=ds_for(fixed)
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,
                                   num_workers=args.num_workers,pin_memory=device.type=='cuda')
            run_dir=os.path.join(heldout_dir,run['run_name'])
            ensure_dir(run_dir)
            set_seed(run['adaptation_seed'])
            baseline=instantiate_base(ckpt,device,args)
            zero=evaluate_model(baseline,test_loader,test_ds,args,device)
            zero_preds=predict_to_dataframe(baseline,test_loader,test_ds,args,device)
            save_json(zero,os.path.join(run_dir,'zero_shot_test_metrics.json'))
            zero_preds.to_csv(os.path.join(run_dir,'zero_shot_test_predictions.csv'),index=False)
            zeros.append(metric_row('zero_shot',zero,run,0,heldout,args.trait))
            if args.run_diagnostics and 0 in diagnostic_shots and (heldout,run['base_seed']) not in zero_diag_done:
                alternate=source_rubric_tokens(meta,args.trait,args.score_rubric_text_field,tokenizer,
                    dataset_args.rubric_token_budget,heldout)
                info,ref=run_full_diagnostics(baseline,test_loader,test_ds,args,device,
                    os.path.join(heldout_dir,'diagnostics',f'zero_base_seed_{run["base_seed"]}'),0,run,
                    alternate_rubrics=alternate)
                zero_refs[(heldout,run['base_seed'])]=ref
                diags.append(info);zero_diag_done.add((heldout,run['base_seed']))
                save_json(diags,os.path.join(args.output_root,'diagnostic_run_summaries.json'))
            del baseline
            if device.type=='cuda':torch.cuda.empty_cache()
            for k in ks:
                trainpath=os.path.join(run['split_dir'],f'fewshot_{k}.tsv')
                devpath=os.path.join(run['split_dir'],args.dev_file_template.format(k=k))
                if not (os.path.exists(trainpath) and os.path.exists(devpath)):
                    print(f'SKIP missing train/dev for K={k}: {trainpath}, {devpath}',flush=True)
                    continue
                kout=os.path.join(run_dir,f'k_{k}');ensure_dir(kout)
                if args.skip_existing and os.path.isfile(os.path.join(kout,'final_test_predictions.csv')):
                    print(f'SKIP existing K={k} at {kout}',flush=True)
                    continue
                train_df=read_tsv(trainpath,args);dev_df=read_tsv(devpath,args)
                validate_split(train_df,f'fewshot_{k}',args,heldout,k)
                validate_split(dev_df,f'dev_{k}',args,heldout)
                check_disjoint(train_df,dev_df,fixed,args)
                train_ds,dev_ds=ds_for(train_df),ds_for(dev_df)
                train_gen=torch.Generator().manual_seed(run['adaptation_seed'])
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,
                    generator=train_gen,num_workers=args.num_workers,pin_memory=device.type=='cuda')
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,
                    num_workers=args.num_workers,pin_memory=device.type=='cuda')
                set_seed(run['adaptation_seed'])
                model=add_joint_encoder_lora(instantiate_base(ckpt,device,args),args)
                before_dev=evaluate_model(model,dev_loader,dev_ds,args,device)
                model,hist,best_epoch,best_qwk,counts=train_one(
                    model,train_loader,dev_loader,dev_ds,args,ckpt,kout,device)
                final_dev=evaluate_model(model,dev_loader,dev_ds,args,device)
                final_test=evaluate_model(model,test_loader,test_ds,args,device)
                dev_preds=predict_to_dataframe(model,dev_loader,dev_ds,args,device)
                test_preds=predict_to_dataframe(model,test_loader,test_ds,args,device)
                save_json({'history':hist},os.path.join(kout,'training_history.json'))
                for name,obj in (('zero_shot_dev_metrics.json',before_dev),
                                 ('final_dev_metrics.json',final_dev),
                                 ('final_test_metrics.json',final_test)):
                    save_json(obj,os.path.join(kout,name))
                dev_preds.to_csv(os.path.join(kout,'final_dev_predictions.csv'),index=False)
                test_preds.to_csv(os.path.join(kout,'final_test_predictions.csv'),index=False)
                if args.run_diagnostics and k in diagnostic_shots:
                    alternate=source_rubric_tokens(meta,args.trait,args.score_rubric_text_field,tokenizer,
                        dataset_args.rubric_token_budget,heldout)
                    info,_=run_full_diagnostics(model,test_loader,test_ds,args,device,
                        os.path.join(kout,'diagnostics'),k,run,
                        baseline_reference=zero_refs.get((heldout,run['base_seed'])),
                        alternate_rubrics=alternate)
                    diags.append(info)
                    save_json(diags,os.path.join(args.output_root,'diagnostic_run_summaries.json'))
                cfg={'heldout_prompt':heldout,'fewshot_k':k,
                     **{a:run[a] for a in ('run_id','run_name','base_seed','split_seed',
                        'adaptation_seed','is_repeat','schedule_phase')},
                     'architecture':ARCH+'_joint_encoder_lora','base_checkpoint_dir':base_dir,
                     'train_path':trainpath,'dev_path':devpath,'test_path':run['test_path'],
                     'best_epoch':best_epoch,'best_dev_mean_qwk':best_qwk,
                     'zero_shot_test_mean_qwk':zero['mean_qwk'],
                     'zero_shot_dev_mean_qwk':before_dev['mean_qwk'],
                     'final_dev_mean_qwk':final_dev['mean_qwk'],
                     'final_test_mean_qwk':final_test['mean_qwk'],
                     'final_test_mean_rmse':final_test['mean_rmse'],
                     'trainable_params':counts['trainable'],'total_params':counts['total'],
                     'prototype_bank':'frozen_source_train_gold_conditioned',
                     'freeze_alignment_modules':args.freeze_alignment_modules,
                     **{'loss_'+key:value for key,value in loss_settings(args,ckpt).items()},
                     'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,
                     'lora_dropout':args.lora_dropout,'lora_target_modules':args.lora_target_modules}
                save_json(cfg,os.path.join(kout,'run_config.json'))
                summary.append({**cfg,'train_n':len(train_df),'dev_n':len(dev_df),'test_n':len(fixed)})
                adapted.append(metric_row('lora_adapted',final_test,run,k,heldout,args.trait))
                print(f' run={run["run_id"]:02d} K={k} zero_qwk={zero["mean_qwk"]:.5f} '
                      f'adapted_qwk={final_test["mean_qwk"]:.5f} best_epoch={best_epoch}',flush=True)
                del model,train_ds,dev_ds,train_loader,dev_loader
                if device.type=='cuda':torch.cuda.empty_cache()
            pd.DataFrame(summary).to_csv(os.path.join(args.output_root,'prototype_lora_summary.csv'),index=False)
            pd.DataFrame(zeros).to_csv(os.path.join(qwk_dir,'zero_shot_test_qwk_by_repeat.csv'),index=False)
            pd.DataFrame(adapted).to_csv(os.path.join(qwk_dir,'lora_test_qwk_by_repeat.csv'),index=False)
    zdf,adf=pd.DataFrame(zeros),pd.DataFrame(adapted)
    for name,frame,group in (
        ('zero_shot_test_mean_qwk_across_repeats.csv',zdf,['stage','heldout_prompt']),
        ('lora_test_mean_qwk_across_repeats.csv',adf,['stage','heldout_prompt','fewshot_k'])):
        if len(frame):
            result=frame.groupby(group,dropna=False)['test_mean_qwk'].agg(
                mean_test_mean_qwk='mean',std_test_mean_qwk='std',num_repeats='count').reset_index()
        else:result=pd.DataFrame()
        result.to_csv(os.path.join(qwk_dir,name),index=False)
    pd.concat([zdf,adf],ignore_index=True).to_csv(
        os.path.join(qwk_dir,'all_test_qwk_by_repeat.csv'),index=False)
    if args.run_diagnostics:
        save_json(diags,os.path.join(args.output_root,'diagnostic_run_summaries.json'))
        pd.DataFrame(diags).to_csv(os.path.join(args.output_root,'diagnostic_run_summaries.csv'),index=False)
    print('V18 joint-prototype 30-run LoRA adaptation completed.',flush=True)

if __name__=='__main__':
    main()
