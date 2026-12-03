#!/usr/bin/env python3
"""V17 prototype-only few-shot LoRA adaptation.

Keeps the previous 30-run fixed-test protocol (5 base x 5 split, plus
5 diagonal repeats with a different adaptation seed). Each K starts from its
own fresh matching base checkpoint. No separate regression head is introduced.

The empirical ordinal prototype bank in the base checkpoint stays FROZEN.
It was constructed from source TRAIN essays and is never refreshed using
held-out test or dev labels. The score-conditional projections and attention
modules can adapt alongside essay-encoder LoRA on only the K labelled essays.

Run beside the V17 base_aes.py supplied by the user.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from utils import (TRAIT_COLUMNS, ensure_dir, save_json, set_seed, normalize_prompt_id,
                   parse_prompt_list, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback)
from base_aes import (PrototypeAESDataset, SharedRubricLevelScorer,
                      load_prompt_meta, get_score_level_rubric_items,
                      evaluate_model, predict_to_dataframe, prototype_training_loss,
                      count_parameters)

from diagnose import run_diagnostics

ARCH = 'rubric_conditioned_ordinal_prototype_only_v1'


def ints(s):
    return [int(x.strip()) for x in str(s).split(',') if x.strip()]


def args_parser():
    p = argparse.ArgumentParser(description='V17 prototype-only rubric-matching LoRA adaptation')
    for name in ('data_path','split_root','base_root','output_root','prompt_meta_json'):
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
    p.add_argument('--fewshot_sizes', default='8,16,32,64')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--seeds', default='12,22,32,42,52')
    p.add_argument('--seed', type=int, default=1001)
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--dev_file_template', default='dev_{k}.tsv')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--source_excerpt_chars', type=int, default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--eval_batch_size', type=int, default=8)
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--grad_accum_steps', type=int, default=1)
    p.add_argument('--warmup_ratio', type=float, default=.1)
    p.add_argument('--max_grad_norm', type=float, default=1.)
    p.add_argument('--weight_decay', type=float, default=.01)
    p.add_argument('--lr', type=float, default=5e-4, help='Essay LoRA learning rate')
    p.add_argument('--cross_attn_lr', type=float, default=2e-4)
    p.add_argument('--alignment_lr', type=float, default=5e-4, help='Prototype projections learning rate')
    p.add_argument('--freeze_alignment_modules', action='store_true', help='Train essay LoRA only')
    p.add_argument('--loss_type', choices=['mse','huber'], default='mse')
    p.add_argument('--huber_delta', type=float, default=1.)
    p.add_argument('--regression_weight', type=float, default=1., help='Expected-score MSE weight')
    p.add_argument('--match_ce_weight', type=float, default=None, help='Default: load from base checkpoint')
    p.add_argument('--ordinal_weight', type=float, default=None, help='Default: load from base checkpoint')
    p.add_argument('--ordinal_margin', type=float, default=None, help='Default: load from base checkpoint')
    p.add_argument('--round_step', type=float, default=1.)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias', choices=['none','all','lora_only'], default='none')
    p.add_argument('--use_rslora', action='store_true')
    p.add_argument('--use_dora', action='store_true')
    p.add_argument('--run_diagnostics', action='store_true', help='Run test-only D1-D11 at zero and selected K')
    p.add_argument('--diagnostic_shots', default='0,8,64')
    p.add_argument('--diagnostic_max_essays', type=int, default=0, help='0 means full fixed test')
    p.add_argument('--diagnostic_top_drop_fraction', type=float, default=0.2)
    p.add_argument('--diagnostic_temperatures', default='0.05,0.2,0.5,1.0')
    return p.parse_args()


def read_tsv(path, args):
    df = pd.read_csv(path, sep=args.sep)
    df[args.prompt_col] = df[args.prompt_col].map(normalize_prompt_id)
    return df


def resolve_base_dir(args, heldout, seed):
    rel = args.base_checkpoint_template.format(base_ckpt_prefix=args.base_ckpt_prefix,
                                               heldout_prompt=heldout, seed=seed)
    return os.path.join(args.base_root, rel)


def read_checkpoint(path, heldout, base_seed, strict):
    ckpt = torch.load(os.path.join(path, 'best_model.pt'), map_location='cpu')
    if ckpt.get('model_architecture') != ARCH:
        raise ValueError('Expected V17 prototype-only checkpoint, found ' + str(ckpt.get('model_architecture')))
    if normalize_prompt_id(ckpt.get('heldout_prompt')) != heldout:
        raise ValueError('Wrong held-out prompt in checkpoint: ' + str(path))
    if int(ckpt.get('seed', -1)) != base_seed:
        msg = 'Seed mismatch in checkpoint %s; expected %s, got %s' % (path, base_seed, ckpt.get('seed'))
        if strict:
            raise ValueError(msg)
        print('WARNING:', msg, flush=True)
    if 'prototype_centroids' not in ckpt['model_state_dict']:
        raise ValueError('Checkpoint missing prototype bank')
    if not bool(ckpt['model_state_dict']['prototype_ready'].item()):
        raise ValueError('Prototype bank not ready in base checkpoint')
    return ckpt


def instantiate_base(ckpt, device):
    model = SharedRubricLevelScorer(
        essay_model_name=ckpt.get('essay_model_name', 'microsoft/deberta-v3-base'),
        rubric_model_name=ckpt.get('rubric_model_name', 'microsoft/deberta-v3-base'),
        dropout=float(ckpt.get('dropout', .1)),
        cross_attn_heads=int(ckpt.get('cross_attn_heads', 8)),
        alignment_hidden=int(ckpt.get('alignment_hidden', 512)),
        pooling_type=ckpt.get('pooling_type', 'mean'),
        freeze_rubric_encoder=False,  # required to reconstruct trained rubric LoRA correctly
        mil_guidance_strength=float(ckpt.get('mil_guidance_strength', 1.)),
        trait_cols=list(ckpt['trait_cols']),
        trait_adapter_bottleneck=int(ckpt.get('trait_adapter_bottleneck', 32)),
        trait_mil_hidden=int(ckpt.get('trait_mil_hidden', 64)),
        trait_attention_rank=int(ckpt.get('trait_attention_rank', 16)),
        trait_mil_strength=float(ckpt.get('trait_mil_strength', 2.)),
        trait_level_hidden=int(ckpt.get('trait_level_hidden', 64)),
        trait_regression_hidden=int(ckpt.get('trait_regression_hidden', 64)),
        rubric_lora_r=int(ckpt.get('rubric_lora_r', 0)),
        rubric_lora_alpha=int(ckpt.get('rubric_lora_alpha', 16)),
        rubric_lora_dropout=float(ckpt.get('rubric_lora_dropout', .1)),
        rubric_lora_target_modules=ckpt.get('rubric_lora_target_modules', 'query_proj,key_proj,value_proj'),
        prototype_dim=int(ckpt['prototype_dim']),
        prototype_hidden=int(ckpt['prototype_hidden']),
        prototype_anchors=int(ckpt['prototype_anchors']),
        prototype_alpha=float(ckpt['prototype_alpha']),
        prototype_temperature=float(ckpt['prototype_temperature']))
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.freeze_rubric_encoder = True  # rubric base and rubric LoRA frozen at adaptation
    for prm in model.rubric_encoder.parameters():
        prm.requires_grad = False
    return model.to(device)


def add_essay_lora(model, args):
    from peft import LoraConfig, TaskType, get_peft_model
    targets = [x.strip() for x in args.lora_target_modules.split(',') if x.strip()]
    if not targets:
        raise ValueError('No essay LoRA target modules supplied')
    cfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
                     r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                     target_modules=targets, bias=args.lora_bias,
                     use_rslora=args.use_rslora, use_dora=args.use_dora)
    model.essay_encoder = get_peft_model(model.essay_encoder, cfg)
    return model


CROSS_MODULES = (
    'rubric_projection', 'cross_attention', 'evidence_norm', 'rubric_pooler',
    'mil_sentence_proj', 'mil_query_proj', 'mil_attention_vector',
    'trait_evidence_adapters', 'trait_mil_scorers',
    'trait_query_updates', 'trait_key_updates', 'trait_value_updates')
PROTOTYPE_MODULES = ('evidence_projection', 'rubric_prototype_projection',
                     'essay_prototype_projection')


def mark_trainable(model, freeze_alignment_modules):
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.essay_encoder.named_parameters():
        if 'lora_' in name or 'modules_to_save' in name:
            p.requires_grad = True
    if not freeze_alignment_modules:
        for mod_name in CROSS_MODULES + PROTOTYPE_MODULES:
            module = getattr(model, mod_name, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True
    # Source-trained prototype buffers are deliberately not trainable.
    model.freeze_rubric_encoder = True
    if not any(p.requires_grad for p in model.essay_encoder.parameters()):
        raise RuntimeError('No essay LoRA parameters are trainable')


def optimizer_for(model, args):
    groups = {'lora': [], 'cross': [], 'prototype': []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'lora_' in name or 'modules_to_save' in name:
            groups['lora'].append(p)
        elif name.startswith(tuple(m + '.' for m in PROTOTYPE_MODULES)):
            groups['prototype'].append(p)
        else:
            groups['cross'].append(p)
    specs = [('lora', args.lr), ('cross', args.cross_attn_lr),
             ('prototype', args.alignment_lr)]
    return torch.optim.AdamW([{'params': groups[k], 'lr': lr, 'weight_decay': args.weight_decay}
                              for k, lr in specs if groups[k]])


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def forward_batch(model, batch):
    return model(batch['input_ids'], batch['attention_mask'],
                 batch['score_rubric_input_ids'], batch['score_rubric_attention_mask'],
                 batch['candidate_mask'], batch['candidate_values_norm'],
                 sentence_ids=batch['sentence_ids'],
                 trait_definition_ids=batch['trait_definition_ids'],
                 trait_definition_mask=batch['trait_definition_mask'])


def training_components(out, batch, device, args, ckpt):
    ce = float(args.match_ce_weight if args.match_ce_weight is not None else ckpt.get('ce_weight', .25))
    ordinal = float(args.ordinal_weight if args.ordinal_weight is not None else ckpt.get('ordinal_weight', .1))
    margin = float(args.ordinal_margin if args.ordinal_margin is not None else ckpt.get('ordinal_margin', .2))
    return prototype_training_loss(out, batch, device, ce, ordinal, args.regression_weight, margin)


def trainable_state(model):
    sd = model.state_dict()
    keys = [name for name, p in model.named_parameters() if p.requires_grad]
    # PEFT may have adapter key names different from the standard module keys,
    # but the same wrapped architecture is reinstantiated for loading.
    missing = [name for name in keys if name not in sd]
    if missing:
        raise RuntimeError('Trainable parameters missing from state_dict: ' + str(missing[:5]))
    return {name: sd[name].detach().cpu().clone() for name in keys}


def train_one(model, train_loader, dev_loader, dev_ds, ranges, fallback,
              device, args, ckpt, run_dir):
    mark_trainable(model, args.freeze_alignment_modules)
    optimizer = optimizer_for(model, args)
    param_counts = count_parameters(model)
    steps = max(1, math.ceil(len(train_loader) / args.grad_accum_steps) * args.num_epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best = -float('inf')
    best_epoch = -1
    stale = 0
    history = []
    best_path = os.path.join(run_dir, 'best_prototype_lora_trainable.pt')
    for epoch in range(1, args.num_epochs + 1):
        model.train()
        model.rubric_encoder.eval()
        optimizer.zero_grad(set_to_none=True)
        totals = {'loss': 0., 'ce': 0., 'ordinal': 0., 'mse': 0.}
        n = 0
        for step, raw in enumerate(tqdm(train_loader, desc=f'V17 LoRA epoch {epoch}', leave=False), 1):
            batch = move_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                output = forward_batch(model, batch)
                loss, parts = training_components(output, batch, device, args, ckpt)
            scaler.scale(loss / args.grad_accum_steps).backward()
            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                               args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            totals['loss'] += float(loss.detach().item())
            for name in ('ce', 'ordinal', 'mse'):
                totals[name] += float(parts[name].detach().item())
            n += 1
        dev = evaluate_model(model, dev_loader, dev_ds, [args.trait], ranges, fallback,
                             device, args.round_step, args.loss_type, args.huber_delta,
                             args.regression_weight,
                             float(args.match_ce_weight if args.match_ce_weight is not None
                                   else ckpt.get('ce_weight', .25)))
        history.append({'epoch': epoch, **{'train_' + k: v / max(n, 1) for k, v in totals.items()},
                        'dev_mean_qwk': dev['mean_qwk'], 'dev_mean_rmse': dev['mean_rmse'],
                        'dev_loss': dev['loss'], 'dev_ce_loss': dev['ce_loss']})
        qwk = dev['mean_qwk']
        if best_epoch < 0 or (np.isfinite(qwk) and qwk > best):
            best = float(qwk) if np.isfinite(qwk) else -float('inf')
            best_epoch = epoch
            stale = 0
            torch.save({'trainable_state_dict': trainable_state(model),
                        'best_epoch': epoch, 'best_dev_mean_qwk': best,
                        'model_architecture': ARCH + '_essay_lora',
                        'param_counts': param_counts,
                        'lora_config': {'r': args.lora_r, 'alpha': args.lora_alpha,
                                        'dropout': args.lora_dropout,
                                        'target_modules': args.lora_target_modules}}, best_path)
        else:
            stale += 1
        print(f'  epoch={epoch} train_loss={totals["loss"]/max(n,1):.5f} '
              f'ce={totals["ce"]/max(n,1):.5f} ordinal={totals["ordinal"]/max(n,1):.5f} '
              f'mse={totals["mse"]/max(n,1):.5f} dev_qwk={qwk:.5f}', flush=True)
        if stale >= args.patience:
            break
    if os.path.isfile(best_path):
        part = torch.load(best_path, map_location='cpu')['trainable_state_dict']
        missing, unexpected = model.load_state_dict(part, strict=False)
        if unexpected:
            raise RuntimeError('Unexpected adapted keys: ' + str(unexpected[:10]))
    return model, history, best_epoch, best, param_counts


def splits_by_seed(heldout_split_root, seeds):
    fixed_test = os.path.join(heldout_split_root, 'test.tsv')
    if not os.path.isfile(fixed_test):
        raise FileNotFoundError('Expected shared fixed test: ' + fixed_test)
    found = {}
    for s in seeds:
        path = os.path.join(heldout_split_root, 'seed_' + str(s))
        if not os.path.isdir(path):
            raise FileNotFoundError('Missing split directory ' + path)
        found[s] = {'split_dir': path, 'test_path': fixed_test}
    return found


def schedule_30(splits, bases, seed, repeat):
    if len(bases) != 5 or len(set(bases)) != 5 or set(bases) != set(splits):
        raise ValueError('Need five identical unique base/split seeds for 30-run design')
    if seed == repeat:
        raise ValueError('Repeated adaptation seed must be different')
    runs = []
    run_id = 1
    for b in bases:
        for s in sorted(splits):
            runs.append(dict(run_id=run_id, base_seed=b, split_seed=s, adaptation_seed=seed,
                             is_repeat=False, schedule_phase='crossed_5x5',
                             run_name=f'run_{run_id:02d}_B{b}_S{s}_A{seed}', **splits[s]))
            run_id += 1
    for b in bases:
        runs.append(dict(run_id=run_id, base_seed=b, split_seed=b, adaptation_seed=repeat,
                         is_repeat=True, schedule_phase='diagonal_repeat',
                         run_name=f'run_{run_id:02d}_B{b}_S{b}_A{repeat}', **splits[b]))
        run_id += 1
    return runs


def validate_split(df, tag, args, heldout, expected_n=None):
    if expected_n is not None and len(df) != expected_n:
        raise ValueError(f'{tag}: expected exactly {expected_n} rows, got {len(df)}')
    if len(df) == 0:
        raise ValueError(tag + ' is empty')
    if args.trait not in df.columns or df[args.trait].isna().any():
        raise ValueError(f'{tag} contains missing {args.trait} labels')
    if not (df[args.prompt_col] == heldout).all():
        raise ValueError(tag + ' contains samples from another prompt')


def check_disjoint(train, dev, test, args):
    if all(args.id_col in x.columns for x in (train, dev, test)):
        ids = [set(x[args.id_col].dropna().astype(str)) for x in (train, dev, test)]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError('Few-shot/dev/test overlap by essay ID')


def make_dataset(df, kwargs):
    ds = PrototypeAESDataset(df, **kwargs)
    if len(df) > 0 and not np.all(ds.label_mask[:, 0] > .5):
        raise ValueError('Some essays lack valid rubric/score mapping for the requested trait')
    return ds


def metric_row(stage, metrics, run, k, heldout, trait):
    tm = metrics.get('trait_metrics', {}).get(trait, {})
    return {'stage': stage, 'heldout_prompt': heldout, 'run_id': run['run_id'],
            'repeat_name': run['run_name'], 'base_seed': run['base_seed'],
            'split_seed': run['split_seed'], 'adaptation_seed': run['adaptation_seed'],
            'is_repeat': run['is_repeat'], 'schedule_phase': run['schedule_phase'],
            'fewshot_k': k, 'test_mean_qwk': metrics.get('mean_qwk', np.nan),
            'test_mean_rmse': metrics.get('mean_rmse', np.nan),
            f'test_{trait}_qwk': tm.get('qwk', np.nan),
            f'test_{trait}_rmse': tm.get('rmse', np.nan), f'test_{trait}_n': tm.get('n', 0)}


def evaluate(model, loader, ds, args, ranges, fallback, device, ckpt):
    return evaluate_model(model, loader, ds, [args.trait], ranges, fallback, device,
                          args.round_step, args.loss_type, args.huber_delta,
                          args.regression_weight,
                          float(args.match_ce_weight if args.match_ce_weight is not None
                                else ckpt.get('ce_weight', .25)))


def prediction_df(model, loader, ds, src, args, ranges, fallback, device):
    return predict_to_dataframe(model, loader, ds, src, [args.trait],
                                ranges, fallback, device, args.round_step,
                                args.id_col, args.prompt_col, args.text_col)


def main():
    args = args_parser()
    if args.lora_bias != 'none':
        raise ValueError('Use --lora_bias none for exact trainable-only adapter checkpointing')
    if args.num_epochs < 1 or args.grad_accum_steps < 1 or args.regression_weight < 0:
        raise ValueError('Invalid training settings')
    if args.match_ce_weight is not None and args.match_ce_weight < 0:
        raise ValueError('match_ce_weight cannot be negative')
    if args.ordinal_weight is not None and args.ordinal_weight < 0:
        raise ValueError('ordinal_weight cannot be negative')
    ensure_dir(args.output_root)
    qwk_dir = os.path.join(args.output_root, args.qwk_results_dirname)
    ensure_dir(qwk_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = read_tsv(args.data_path, args)
    prompts = sorted(df[args.prompt_col].unique().tolist())
    heldouts = parse_prompt_list(args.heldout_prompts, prompts)
    bases, seeds = ints(args.base_seeds), ints(args.seeds)
    ks = sorted(set(ints(args.fewshot_sizes)))
    meta = load_prompt_meta(args.prompt_meta_json)
    ranges = build_score_ranges_from_hardcoded()
    fallback = build_global_trait_fallback(df, [args.trait])
    prompt_map = build_prompt_text_map()
    summary, zero_rows, adapted_rows = [], [], []
    diagnostic_summary = []
    diagnostic_shots = set(ints(args.diagnostic_shots))
    if args.run_diagnostics and 0 not in diagnostic_shots:
        print('Warning: zero-shot diagnostics disabled by --diagnostic_shots', flush=True)
    diagnostic_refs = {}
    completed_zero_diagnostics = set()
    for heldout in heldouts:
        heldout = normalize_prompt_id(heldout)
        if not get_score_level_rubric_items(meta, heldout, args.trait, args.score_rubric_text_field):
            raise ValueError(f'Missing {args.trait} rubric for held-out prompt {heldout}')
        split_dir = os.path.join(args.split_root, 'heldout_' + heldout)
        splits = splits_by_seed(split_dir, seeds)
        schedule = schedule_30(splits, bases, args.seed, args.repeat_adaptation_seed)
        heldout_out = os.path.join(args.output_root, 'heldout_' + heldout)
        ensure_dir(heldout_out)
        pd.DataFrame(schedule).to_csv(os.path.join(heldout_out, 'run_schedule_30.csv'), index=False)
        fixed_test = read_tsv(os.path.join(split_dir, 'test.tsv'), args)
        validate_split(fixed_test, 'fixed test', args, heldout)
        for run in schedule:
            print(f'\nV17 heldout={heldout} run={run["run_id"]:02d}/30 '
                  f'B={run["base_seed"]} S={run["split_seed"]} A={run["adaptation_seed"]}', flush=True)
            base_dir = resolve_base_dir(args, heldout, run['base_seed'])
            ckpt = read_checkpoint(base_dir, heldout, run['base_seed'], args.strict_seed_match)
            if ckpt['trait_cols'] != [args.trait]:
                raise ValueError(f'Checkpoint traits {ckpt["trait_cols"]}, expected {[args.trait]}')
            tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True)
            rubric_tok_path = os.path.join(base_dir, 'rubric_tokenizer')
            rubric_tok = AutoTokenizer.from_pretrained(
                rubric_tok_path if os.path.isdir(rubric_tok_path) else ckpt['rubric_model_name'],
                use_fast=True)
            dataset_kwargs = dict(
                essay_tokenizer=tok, rubric_tokenizer=rubric_tok, trait_cols=[args.trait],
                prompt_col=args.prompt_col, text_col=args.text_col, prompt_text_map=prompt_map,
                score_ranges=ranges, global_trait_fallback=fallback,
                max_length=int(ckpt.get('max_length', 480)),
                rubric_max_length=int(ckpt.get('rubric_max_length', 256)),
                prompt_meta=meta,
                score_rubric_text_field=ckpt.get('score_rubric_text_field', args.score_rubric_text_field),
                include_source_excerpt=args.include_source_excerpt,
                source_excerpt_chars=args.source_excerpt_chars,
                include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
                mil_max_sentences=int(ckpt.get('mil_max_sentences', 48)))
            test_ds = make_dataset(fixed_test, dataset_kwargs)
            test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size,
                                     shuffle=False, num_workers=args.num_workers,
                                     pin_memory=device.type == 'cuda')
            run_out = os.path.join(heldout_out, run['run_name'])
            ensure_dir(run_out)
            set_seed(run['adaptation_seed'])
            zero_model = instantiate_base(ckpt, device)
            zero_met = evaluate(zero_model, test_loader, test_ds, args, ranges, fallback, device, ckpt)
            zero_preds = prediction_df(zero_model, test_loader, test_ds, fixed_test,
                                       args, ranges, fallback, device)
            save_json(zero_met, os.path.join(run_out, 'zero_shot_test_metrics.json'))
            zero_preds.to_csv(os.path.join(run_out, 'zero_shot_test_predictions.csv'), index=False)
            zero_rows.append(metric_row('zero_shot', zero_met, run, 0, heldout, args.trait))
            diag_key = (heldout, run['base_seed'])
            if args.run_diagnostics and 0 in diagnostic_shots and diag_key not in completed_zero_diagnostics:
                diag_dir = os.path.join(heldout_out, 'diagnostics', f'zero_base_seed_{run["base_seed"]}')
                info = {a: run[a] for a in ('base_seed', 'split_seed', 'adaptation_seed', 'run_id', 'is_repeat')}
                info['heldout_prompt'] = heldout
                result, reference = run_diagnostics(
                    zero_model, test_loader, test_ds, fixed_test, device, diag_dir,
                    shot=0, run_info=info, rubric_tokenizer=rubric_tok,
                    top_drop_fraction=args.diagnostic_top_drop_fraction,
                    temperatures=tuple(float(x) for x in args.diagnostic_temperatures.split(',') if x.strip()),
                    max_essays=args.diagnostic_max_essays, save_reference=True,
                    round_step=args.round_step)
                diagnostic_refs[diag_key] = reference
                diagnostic_summary.append(result)
                completed_zero_diagnostics.add(diag_key)
            del zero_model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            for k in ks:
                train_path = os.path.join(run['split_dir'], f'fewshot_{k}.tsv')
                dev_path = os.path.join(run['split_dir'], args.dev_file_template.format(k=k))
                if not os.path.isfile(train_path) or not os.path.isfile(dev_path):
                    print(f'Skipping run={run["run_id"]} k={k}: missing train/dev file', flush=True)
                    continue
                train_df, dev_df = read_tsv(train_path, args), read_tsv(dev_path, args)
                validate_split(train_df, f'fewshot_{k}', args, heldout, k)
                validate_split(dev_df, f'dev_{k}', args, heldout)
                check_disjoint(train_df, dev_df, fixed_test, args)
                train_ds = make_dataset(train_df, dataset_kwargs)
                dev_ds = make_dataset(dev_df, dataset_kwargs)
                gen = torch.Generator()
                gen.manual_seed(run['adaptation_seed'])
                train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                          shuffle=True, generator=gen,
                                          num_workers=args.num_workers,
                                          pin_memory=device.type == 'cuda')
                dev_loader = DataLoader(dev_ds, batch_size=args.eval_batch_size,
                                        shuffle=False, num_workers=args.num_workers,
                                        pin_memory=device.type == 'cuda')
                set_seed(run['adaptation_seed'])
                model = add_essay_lora(instantiate_base(ckpt, device), args).to(device)
                k_out = os.path.join(run_out, 'k_' + str(k))
                ensure_dir(k_out)
                before_dev = evaluate(model, dev_loader, dev_ds, args, ranges, fallback, device, ckpt)
                model, history, best_epoch, best_qwk, counts = train_one(
                    model, train_loader, dev_loader, dev_ds, ranges, fallback,
                    device, args, ckpt, k_out)
                final_dev = evaluate(model, dev_loader, dev_ds, args, ranges, fallback, device, ckpt)
                final_test = evaluate(model, test_loader, test_ds, args, ranges, fallback, device, ckpt)
                dev_preds = prediction_df(model, dev_loader, dev_ds, dev_df,
                                          args, ranges, fallback, device)
                test_preds = prediction_df(model, test_loader, test_ds, fixed_test,
                                           args, ranges, fallback, device)
                save_json({'history': history}, os.path.join(k_out, 'training_history.json'))
                for label, obj in [('zero_shot_dev_metrics.json', before_dev),
                                   ('final_dev_metrics.json', final_dev),
                                   ('final_test_metrics.json', final_test)]:
                    save_json(obj, os.path.join(k_out, label))
                dev_preds.to_csv(os.path.join(k_out, 'final_dev_predictions.csv'), index=False)
                test_preds.to_csv(os.path.join(k_out, 'final_test_predictions.csv'), index=False)
                if args.run_diagnostics and k in diagnostic_shots:
                    diag_dir = os.path.join(k_out, 'diagnostics')
                    info = {a: run[a] for a in ('base_seed', 'split_seed', 'adaptation_seed', 'run_id', 'is_repeat')}
                    info['heldout_prompt'] = heldout
                    result, _ = run_diagnostics(
                        model, test_loader, test_ds, fixed_test, device, diag_dir,
                        shot=k, run_info=info, rubric_tokenizer=rubric_tok,
                        baseline_reference=diagnostic_refs.get((heldout, run['base_seed'])),
                        top_drop_fraction=args.diagnostic_top_drop_fraction,
                        temperatures=tuple(float(x) for x in args.diagnostic_temperatures.split(',') if x.strip()),
                        max_essays=args.diagnostic_max_essays, round_step=args.round_step)
                    diagnostic_summary.append(result)
                    save_json(diagnostic_summary, os.path.join(args.output_root, 'diagnostic_run_summaries.json'))
                cfg = {'heldout_prompt': heldout, 'fewshot_k': k,
                       **{a: run[a] for a in ('run_id', 'run_name', 'base_seed', 'split_seed',
                                                'adaptation_seed', 'is_repeat', 'schedule_phase')},
                       'architecture': ARCH + '_essay_lora', 'base_checkpoint_dir': base_dir,
                       'train_path': train_path, 'dev_path': dev_path, 'test_path': run['test_path'],
                       'best_epoch': best_epoch, 'best_dev_mean_qwk': best_qwk,
                       'zero_shot_test_mean_qwk': zero_met['mean_qwk'],
                       'zero_shot_dev_mean_qwk': before_dev['mean_qwk'],
                       'final_dev_mean_qwk': final_dev['mean_qwk'],
                       'final_test_mean_qwk': final_test['mean_qwk'],
                       'final_test_mean_rmse': final_test['mean_rmse'],
                       'trainable_params': counts['trainable'], 'total_params': counts['total'],
                       'prototype_bank': 'frozen_source_train',
                       'freeze_alignment_modules': args.freeze_alignment_modules,
                       'match_ce_weight': args.match_ce_weight if args.match_ce_weight is not None else ckpt.get('ce_weight', .25),
                       'ordinal_weight': args.ordinal_weight if args.ordinal_weight is not None else ckpt.get('ordinal_weight', .1),
                       'ordinal_margin': args.ordinal_margin if args.ordinal_margin is not None else ckpt.get('ordinal_margin', .2),
                       'regression_weight': args.regression_weight,
                       'lora_r': args.lora_r, 'lora_alpha': args.lora_alpha,
                       'lora_dropout': args.lora_dropout,
                       'lora_target_modules': args.lora_target_modules}
                save_json(cfg, os.path.join(k_out, 'run_config.json'))
                summary.append({**cfg, 'train_n': len(train_df), 'dev_n': len(dev_df),
                                'test_n': len(fixed_test)})
                adapted_rows.append(metric_row('lora_adapted', final_test, run, k, heldout, args.trait))
                print(f'run={run["run_id"]:02d} K={k} base_zero_qwk={zero_met["mean_qwk"]:.5f} '
                      f'adapted_test_qwk={final_test["mean_qwk"]:.5f} '
                      f'best_epoch={best_epoch}', flush=True)
                del model, train_ds, dev_ds, train_loader, dev_loader
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            pd.DataFrame(summary).to_csv(os.path.join(args.output_root, 'prototype_lora_summary.csv'), index=False)
            pd.DataFrame(zero_rows).to_csv(os.path.join(qwk_dir, 'zero_shot_test_qwk_by_repeat.csv'), index=False)
            pd.DataFrame(adapted_rows).to_csv(os.path.join(qwk_dir, 'lora_test_qwk_by_repeat.csv'), index=False)
    zero_df, adapt_df = pd.DataFrame(zero_rows), pd.DataFrame(adapted_rows)
    for name, frame, cols in [
        ('zero_shot_test_mean_qwk_across_repeats.csv', zero_df, ['stage', 'heldout_prompt']),
        ('lora_test_mean_qwk_across_repeats.csv', adapt_df, ['stage', 'heldout_prompt', 'fewshot_k'])]:
        if len(frame):
            agg = frame.groupby(cols, dropna=False)['test_mean_qwk'].agg(
                mean_test_mean_qwk='mean', std_test_mean_qwk='std', num_repeats='count').reset_index()
        else:
            agg = pd.DataFrame()
        agg.to_csv(os.path.join(qwk_dir, name), index=False)
    pd.concat([zero_df, adapt_df], ignore_index=True).to_csv(
        os.path.join(qwk_dir, 'all_test_qwk_by_repeat.csv'), index=False)
    if args.run_diagnostics:
        save_json(diagnostic_summary, os.path.join(args.output_root, 'diagnostic_run_summaries.json'))
        from aggregate_diagnostics import aggregate_results
        aggregate_results(args.output_root)
    print('V17 prototype-only crossed LoRA adaptation and requested diagnostics complete.', flush=True)


if __name__ == '__main__':
    main()
