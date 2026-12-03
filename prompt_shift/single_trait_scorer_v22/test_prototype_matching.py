#!/usr/bin/env python3
"""TEST-ONLY V22 rubric-conditioned prototype matching.

For each essay and each score-level rubric k, retrieve the V22 raw cross-attention
representation z_k. Construct prototype mu_k from TRAINING-labelled essays only.
At inference compute cosine(z_k(test), mu_k) for ALL valid rubric levels and
select the maximum without consulting test gold. Test gold is used ONLY for evaluation.

Zero-shot: source training only, transfer normalized source levels to target score
levels. Few-shot: the exact K target TRAINING examples for that split; missing
prototype classes stay missing (no test/dev-based replacement).
No fine-tuning, calibration fitting, or weights modification.

This file is placed beside the supplied V22 base_aes.py and lora_adaptor.py;
expects ../utils.py and the existing V22 checkpoint tree.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from base_aes import ARCH, make_dataset, SequentialEvidenceRegressionScorer
from utils import (build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, normalize_prompt_id,
                   get_range_for_trait, denormalize_score, round_to_step)


def parse_args():
    p = argparse.ArgumentParser(description='V22 test-only candidate-wise rubric-conditioned prototype matching')
    p.add_argument('--data_path', required=True)
    p.add_argument('--prompt_meta_json', required=True)
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--base_root', default='outputs_single_trait_v22')
    p.add_argument('--adaptation_root', default='outputs_single_trait_v22_lora/run_30_crossed')
    p.add_argument('--output_dir', default='outputs_single_trait_v22_proto_test')
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--shots', default='0,8,64')
    p.add_argument('--trait', default='organization')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--split_seeds', default='12,22,32,42,52')
    p.add_argument('--adaptation_seed', type=int, default=1001)
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--run_ids', default='', help='Optional comma-separated run IDs 1..30, for rapid checks')
    p.add_argument('--source_reference_cap', type=int, default=48,
                   help='0=ALL source training essays; default 48 to match prior V22 diagnostic sampling; >0 deterministic sample')
    p.add_argument('--prototype_mode', choices=['raw','relative'], default='raw',
                   help='raw z_k is the stated hypothesis; relative d_k is an optional ablation')
    p.add_argument('--temperature', type=float, default=0.1,
                   help='Fixed, not fitted on target test; only affects softmax expected score')
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--sep', default='\t')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--skip_existing', action='store_true')
    p.add_argument('--fail_on_missing', action='store_true')
    p.add_argument('--max_test_essays', type=int, default=0, help='Debug only; 0=all test essays')
    return p.parse_args()


def integers(text):
    return [int(x.strip()) for x in str(text).split(',') if x.strip()]


def read_tsv(path, args):
    df = pd.read_csv(path, sep=args.sep)
    if args.prompt_col not in df or args.trait not in df:
        raise ValueError('Missing prompt/trait column in '+str(path))
    df[args.prompt_col] = df[args.prompt_col].map(normalize_prompt_id)
    df[args.trait] = pd.to_numeric(df[args.trait], errors='coerce')
    return df


def metadata_json(obj, path):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x), allow_nan=True)


def from_checkpoint(ck, args):
    for k in ('max_length','essay_token_budget','rubric_token_budget','score_rubric_text_field','include_score_number'):
        if k not in ck:
            raise ValueError('Missing base checkpoint input setting '+k)
    if ck.get('model_architecture') != ARCH:
        raise ValueError('Wrong checkpoint architecture: '+str(ck.get('model_architecture')))
    if not ck.get('exclude_prompt_id_in_essay_encoder', False):
        raise ValueError('V22 must exclude prompt IDs')
    return argparse.Namespace(prompt_col=args.prompt_col, text_col=args.text_col, id_col=args.id_col,
        max_length=ck['max_length'], essay_token_budget=ck['essay_token_budget'],
        rubric_token_budget=ck['rubric_token_budget'],
        score_rubric_text_field=ck['score_rubric_text_field'],
        include_score_number=ck['include_score_number'],
        include_source_excerpt=ck.get('include_source_excerpt', False),
        source_excerpt_chars=ck.get('source_excerpt_chars', 1200),
        exclude_prompt_id_in_essay_encoder=True)


def base_path(args, heldout, base_seed):
    return Path(args.base_root)/f'base_prompt{heldout}'/f'seed_{base_seed}'/'best_checkpoint'


def restore_model(ck, path_adapter, args, device):
    model = SequentialEvidenceRegressionScorer(
        essay_model_name=ck['essay_model_name'], trait_cols=ck['trait_cols'],
        dropout=float(ck.get('dropout', .1)), cross_attn_heads=int(ck['cross_attn_heads']),
        matching_hidden=int(ck['matching_hidden']), pooling_hidden=int(ck['pooling_hidden']),
        regression_hidden=int(ck['regression_hidden']))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    if path_adapter is not None:
        if not path_adapter.is_file():
            raise FileNotFoundError(str(path_adapter))
        from peft import LoraConfig, TaskType, get_peft_model
        saved = torch.load(path_adapter, map_location='cpu', weights_only=False)
        if saved.get('model_architecture') != ARCH+'_joint_lora':
            raise ValueError('Not a V22 LoRA checkpoint: '+str(path_adapter))
        conf = saved.get('lora_config', {})
        targets = conf.get('target_modules', args.lora_target_modules)
        if isinstance(targets, str):
            targets = [t.strip() for t in targets.split(',') if t.strip()]
        model.essay_encoder = get_peft_model(model.essay_encoder, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
            r=int(conf.get('r', args.lora_r)),
            lora_alpha=int(conf.get('alpha', args.lora_alpha)),
            lora_dropout=float(conf.get('dropout', args.lora_dropout)),
            target_modules=targets, bias='none'))
        patch = saved.get('trainable_state_dict')
        if not patch:
            raise ValueError('Adapter checkpoint lacks nonempty trainable_state_dict')
        actual = model.state_dict()
        missing_saved = set(patch)-set(actual)
        if missing_saved:
            raise ValueError('Unrecognized LoRA/head tensor keys: '+str(sorted(missing_saved)[:10]))
        for name, weight in patch.items():
            if tuple(actual[name].shape) != tuple(weight.shape):
                raise ValueError(f'Incorrect weight shape for {name}: {weight.shape} vs {actual[name].shape}')
        model.load_state_dict(patch, strict=False)
    model.to(device).eval()
    return model


def ensure_no_overlap(reference, test, args):
    if args.id_col in reference and args.id_col in test:
        a = set(reference[args.id_col].dropna().astype(str))
        b = set(test[args.id_col].dropna().astype(str))
        if a & b:
            raise ValueError('Reference/test essay-ID overlap; no prototype evaluation allowed')


def loaders(df, tok, ckargs, args, meta, ranges, fallback, prompt_map, device):
    dataset = make_dataset(df, tok, [args.trait], ckargs, prompt_map, ranges, fallback, meta)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type=='cuda'))
    return dataset, loader


@torch.no_grad()
def extract(model, loader, ds, args, device):
    """Return per-essay vectors [N,L,H], normalized candidate positions, labels, predictions.
    Only raw score-conditional representations are taken from forward(return_alignment=True).
    The gold label is never passed to the model, only carried along for reference/evaluation.
    """
    accum = []
    model.eval()
    for batch in loader:
        out = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
            candidate_mask=batch['candidate_mask'].to(device),
            candidate_values_norm=batch['candidate_values_norm'].to(device),
            essay_segment_mask=batch['essay_segment_mask'].to(device),
            rubric_segment_mask=batch['rubric_segment_mask'].to(device), return_alignment=True)
        key = 'evidence_level_representations' if args.prototype_mode == 'raw' else 'level_relative_evidence_representations'
        if key not in out:
            raise KeyError('V22 returned no representation '+key)
        vectors = out[key].float().cpu().numpy()
        positions = batch['candidate_values_norm'][:,0,:].numpy()
        mask = batch['candidate_mask'][:,0,:].numpy().astype(bool)
        soft = batch['soft_targets'][:,0,:].numpy()
        labels = batch['labels'][:,0].numpy()
        labelled = batch['label_mask'][:,0].numpy().astype(bool)
        pred = out['preds'][:,0].float().cpu().numpy()
        matching = out['matching_probs'][:,0,:].float().cpu().numpy()
        for j, ix in enumerate(batch['idx'].tolist()):
            accum.append({'row_idx':int(ix),'pid':ds.prompt_ids[ix],
                'vec':vectors[j,mask[j]].astype(np.float32),
                'score_positions':positions[j,mask[j]].astype(np.float32),
                'soft_target':soft[j,mask[j]].astype(np.float32),
                'gold_norm':float(labels[j]),'has_gold':bool(labelled[j]),
                'reg_norm':float(pred[j]),'match_probs':matching[j,mask[j]].astype(np.float32)})
    accum.sort(key=lambda x:x['row_idx'])
    return accum


def interpolating_weights(positions, value):
    """Linear soft assignment to neighboring valid score positions, e.g. P7/P8."""
    a = np.asarray(positions, np.float64)
    if np.any(np.diff(a) < -1e-6):
        raise ValueError('Candidate positions not ordered')
    w = np.zeros(len(a), np.float64)
    if len(a) == 1 or value <= a[0]: w[0] = 1.
    elif value >= a[-1]: w[-1] = 1.
    else:
        upper = int(np.searchsorted(a, value, side='left'))
        lower = upper-1
        if abs(a[upper]-a[lower]) < 1e-12: w[upper] = 1.
        else:
            frac = (value-a[lower])/(a[upper]-a[lower])
            w[lower],w[upper] = 1.-frac, frac
    return w


def per_candidate_reference_vector(entry, position, zero_shot):
    """For source-reference transfer, select/interpolate source rubric level at
    target-normalized candidate position. Target-reference mode uses same index.
    """
    if zero_shot:
        w = interpolating_weights(entry['score_positions'], float(position))
        return (w[:,None] * entry['vec']).sum(axis=0)
    # Exact same-prompt score positions, using candidate at matching position.
    src_pos = entry['score_positions']
    i = int(np.argmin(abs(src_pos-position)))
    if abs(float(src_pos[i])-float(position)) > 1e-5:
        raise ValueError('Target support rubric positions differ from test rubric positions')
    return entry['vec'][i]


def construct_prototypes(ref_entries, target_positions, zero_shot):
    """Gold labels are allowed here: these are reference TRAINING essays only.
    Weighted prototype: mu_k = sum_i weight(gold_i,k) z_k(x_i) / sum_i weight.
    Weights are piecewise-linear based on normalized gold scores and *target*
    candidate positions. Source-reference z_k is mapped by normalized rubric index.
    Missing classes remain absent; never backfill with test or development labels.
    """
    first = next(e for e in ref_entries if e['has_gold'])
    n,h = len(target_positions),first['vec'].shape[-1]
    sums = np.zeros((n,h), dtype=np.float64)
    masses = np.zeros(n, dtype=np.float64)
    essay_counts = np.zeros(n, dtype=int)
    for e in ref_entries:
        if not e['has_gold']: continue
        weights = interpolating_weights(target_positions, e['gold_norm'])
        for k, weight in enumerate(weights):
            if weight <= 1e-9:continue
            rep = per_candidate_reference_vector(e,target_positions[k],zero_shot)
            sums[k] += weight*rep
            masses[k] += weight
            essay_counts[k] += 1
    prototypes = np.zeros_like(sums, dtype=np.float32)
    present = masses>1e-8
    prototypes[present] = (sums[present]/masses[present,None]).astype(np.float32)
    lengths = np.linalg.norm(prototypes,axis=-1)
    present &= lengths>1e-12
    prototypes[present] /= lengths[present,None]
    return prototypes, present, masses, essay_counts


def metric(gold, pred, step=1.0):
    g=np.asarray(gold,dtype=float);p=np.asarray(pred,dtype=float)
    valid=np.isfinite(g)&np.isfinite(p)
    if not valid.any():return {'n':0,'qwk':None,'rmse':None,'mae':None,'within_one':None,'exact':None}
    g=g[valid];p=p[valid]
    return {'n':int(len(g)), 'qwk':float(cohen_kappa_score(g,p,weights='quadratic')) if len(set(g))>1 else None,
        'rmse':float(np.sqrt(np.mean((g-p)**2))), 'mae':float(np.mean(abs(g-p))),
        'within_one':float(np.mean(abs(g-p)<=step+1e-6)), 'exact':float(np.mean(abs(g-p)<1e-6))}


def evaluate_prototypes(test_entries, target_ds, target_df, refs, proto, present, masses, counts,
                        args, ranges, fallback, run_meta):
    """Compute all candidate similarities first. Gold is consulted afterward only for assessment."""
    all_rows=[];level_rows=[];matrix_rows=[]
    target_ref_positions=test_entries[0]['score_positions']
    if not all(np.allclose(target_ref_positions,e['score_positions']) for e in test_entries):
        raise ValueError('A mixed-prompt test set needs separate prototype banks')
    for e in test_entries:
        ix=e['row_idx'];pid=e['pid']
        valid_scores = e['score_positions']
        if not np.allclose(valid_scores,target_ref_positions):raise ValueError('Test score positions differ')
        vectors=F.normalize(torch.from_numpy(e['vec']),p=2,dim=-1).numpy()
        full_sim=vectors@proto.T
        diagonal=np.diag(full_sim).copy()
        diagonal[~present] = -np.inf
        best=int(np.argmax(diagonal)) if present.any() else -1
        probabilities=np.zeros(len(diagonal),np.float64)
        if best>=0:
            vals=diagonal[present]/args.temperature
            logits=vals-np.max(vals)
            probabilities[present]=np.exp(logits)/np.exp(logits).sum()
        reg_norm=e['reg_norm']
        match_norm=float(np.dot(e['match_probs'],valid_scores))
        p_norm=float(valid_scores[best]) if best>=0 else np.nan
        soft_norm=float(np.dot(probabilities,valid_scores)) if best>=0 else np.nan
        range_=get_range_for_trait(ranges,pid,args.trait,fallback)
        lo,hi=float(range_['min']),float(range_['max'])
        raw_gold = float(target_df.iloc[ix][args.trait]) if pd.notna(target_df.iloc[ix][args.trait]) else np.nan
        rounding=lambda n:float(np.clip(round_to_step(float(denormalize_score(n,lo,hi)),args.round_step),lo,hi)) if np.isfinite(n) else np.nan
        true=rounding(e['gold_norm']) if e['has_gold'] else np.nan
        proto_pred=rounding(p_norm)
        prob_pred=rounding(soft_norm)
        reg_pred=rounding(reg_norm)
        match_pred=rounding(match_norm)
        # Non-oracle hypothesis test: candidate closer to its own prototype wins.
        # If gold is between candidates, BOTH bracketing candidates are designated
        # as valid gold-supported levels by soft assignment (no forced hard label).
        correct_weights = interpolating_weights(valid_scores,e['gold_norm']) if e['has_gold'] else np.zeros(len(valid_scores))
        gold_indices=np.flatnonzero(correct_weights>1e-7)
        available_gold=np.array([k for k in gold_indices if present[k]],dtype=int)
        covered=bool(len(available_gold)>0)
        accepted=bool(best in gold_indices) if best>=0 and e['has_gold'] else False
        gold_similarity=float(np.max(diagonal[available_gold])) if covered else np.nan
        competing=[j for j in range(len(diagonal)) if present[j] and j not in gold_indices]
        highest_wrong=float(max(diagonal[competing])) if competing else np.nan
        margin=gold_similarity-highest_wrong if np.isfinite(highest_wrong) and np.isfinite(gold_similarity) else np.nan
        second=np.sort(diagonal[present])[-2] if int(present.sum())>1 else np.nan
        top1_margin=float(diagonal[best]-second) if best>=0 and np.isfinite(second) else np.nan
        row={**run_meta,'essay_row':ix,'essay_id':str(target_df.iloc[ix].get(args.id_col,ix)),
             'gold_score':raw_gold,'score_min':lo,'score_max':hi,
             'available_proto_count':int(present.sum()), 'correct_prototype_present':covered,
             'gold_supported_top1':accepted if covered else np.nan,
             'gold_vs_wrong_sim_margin':margin,'gold_supported_max_cosine':gold_similarity,
             'max_wrong_cosine':highest_wrong,'top1_vs_second_margin':top1_margin,
             'prototype_argmax_index':best,'prototype_argmax_level':float(valid_scores[best]) if best>=0 else np.nan,
             'prototype_argmax_score':proto_pred,'prototype_expected_score':prob_pred,
             'regression_score':reg_pred,'matching_expected_score':match_pred,
             'gold_within_one_prototype':abs(proto_pred-true)<=args.round_step+1e-6 if np.isfinite(true) and np.isfinite(proto_pred) else np.nan,
             'gold_within_one_regression':abs(reg_pred-true)<=args.round_step+1e-6 if np.isfinite(true) else np.nan}
        all_rows.append(row)
        for k,pos in enumerate(valid_scores):
            level_rows.append({**run_meta,'essay_row':ix,'essay_id':row['essay_id'],'gold_score':raw_gold,
                'candidate_index':k,'candidate_normalized_score':float(pos),'candidate_resolved_score':float(denormalize_score(pos,lo,hi)),
                'prototype_present':bool(present[k]), 'training_ref_mass':float(masses[k]),
                'candidate_cosine_to_own_prototype':float(diagonal[k]) if present[k] else np.nan,
                'matching_probability':float(e['match_probs'][k]),'prototype_probability':float(probabilities[k]),
                'gold_support_weight':float(correct_weights[k]),
                'selected_by_prototype':bool(k==best)})
            # Explicitly audit the full [essay conditioned level k] x [prototype class j] matrix.
            for j in range(len(valid_scores)):
                if present[j]:
                    matrix_rows.append({**run_meta,'essay_row':ix,'conditioned_level':k,'prototype_level':j,
                        'cosine':float(full_sim[k,j]),'gold_score':raw_gold})
    per=pd.DataFrame(all_rows);by_level=pd.DataFrame(level_rows);matrix=pd.DataFrame(matrix_rows)
    base={'heldout_prompt':run_meta['heldout_prompt'],'fewshot_k':run_meta['fewshot_k'],
        **{k:run_meta[k] for k in ('run_id','base_seed','split_seed','adaptation_seed','run_name')},
        'reference_kind': 'source_training' if run_meta['fewshot_k']==0 else 'target_fewshot_training',
        'representation':args.prototype_mode,'n_reference_essays':len(refs),'n_test_essays':len(per),
        'n_prototypes':int(present.sum()),'prototype_coverage_of_levels':float(present.mean()),
        'covered_test_fraction':float(per.correct_prototype_present.mean()),
        'top1_gold_supported_accuracy_on_covered':float(per.loc[per.correct_prototype_present,'gold_supported_top1'].mean()) if per.correct_prototype_present.any() else None,
        'top1_gold_supported_accuracy_all_test':float(per.gold_supported_top1.fillna(0).mean()),
        'gold_vs_wrong_similarity_margin_mean':float(per.gold_vs_wrong_sim_margin.mean()),
        'fraction_positive_gold_margin':float((per.gold_vs_wrong_sim_margin>0).sum()/max(1,per.gold_vs_wrong_sim_margin.notna().sum())),
        'prototype_top1_vs_second_margin_mean':float(per.top1_vs_second_margin.mean()),
        'round_step':args.round_step}
    gold=per.gold_score.to_numpy(float)
    for key,col in [('prototype_argmax','prototype_argmax_score'),('prototype_expected','prototype_expected_score'),
                    ('regression','regression_score'),('matching_expected','matching_expected_score')]:
        m=metric(gold,per[col].to_numpy(float),args.round_step)
        base.update({key+'_'+k:v for k,v in m.items()})
    return per,by_level,matrix,base


def run_schedule(args):
    base=integers(args.base_seeds);split=integers(args.split_seeds)
    if len(base)!=5 or set(base)!=set(split) or len(set(base))!=5:
        raise ValueError('30-run protocol expects same five base/split seeds')
    runs=[]
    for b in base:
        for s in sorted(split):
            runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':s,
                         'adaptation_seed':args.adaptation_seed})
    for b in base:
        runs.append({'run_id':len(runs)+1,'base_seed':b,'split_seed':b,
                     'adaptation_seed':args.repeat_adaptation_seed})
    for r in runs:
        r['run_name']='run_{:02d}_B{}_S{}_A{}'.format(r['run_id'],r['base_seed'],r['split_seed'],r['adaptation_seed'])
    selected=integers(args.run_ids)
    if selected:
        if not set(selected).issubset(set(range(1,31))):raise ValueError('run_ids must be 1..30')
        runs=[r for r in runs if r['run_id'] in selected]
    return runs


def main():
    args=parse_args()
    if args.temperature<=0 or args.batch_size<1 or args.source_reference_cap<0:
        raise ValueError('Invalid temperature/batch_size/source_reference_cap')
    os.makedirs(args.output_dir,exist_ok=True)
    shots=sorted(set(integers(args.shots)))
    if any(k not in (0,8,16,32,64,128) for k in shots):raise ValueError('Unexpected shots')
    all_df=read_tsv(args.data_path,args)
    with open(args.prompt_meta_json) as f:meta=json.load(f)
    meta={normalize_prompt_id(k):v for k,v in meta.get('prompts',meta).items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(all_df,[args.trait]);prompt_map=build_prompt_text_map()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('V22 prototype test-only: device=',device,'shots=',shots,flush=True)
    schedule=run_schedule(args)
    failures=[]
    for heldout in [normalize_prompt_id(x) for x in args.heldout_prompts.split(',') if x.strip()]:
        split_root=Path(args.split_root)/f'heldout_{heldout}'
        test_path=split_root/'test.tsv'
        test_df=read_tsv(test_path,args)
        if not (test_df[args.prompt_col]==heldout).all():raise ValueError('Wrong fixed-test prompt')
        if args.max_test_essays>0:test_df=test_df.head(args.max_test_essays).copy()
        zero_seen=set()
        for shot in shots:
            jobs=([dict(run_id=0,base_seed=b,split_seed=b,adaptation_seed=0,run_name=f'zero_base_seed_{b}')
                  for b in integers(args.base_seeds)] if shot==0 else schedule)
            for run in jobs:
                base_seed=run['base_seed'];split_seed=run['split_seed']
                run_meta={**run,'heldout_prompt':heldout,'fewshot_k':shot}
                outdir=Path(args.output_dir)/f'heldout_{heldout}'/('zero_base_seed_'+str(base_seed) if shot==0 else run['run_name'])/f'k_{shot}'
                result_file=outdir/'summary.json'
                if args.skip_existing and result_file.is_file():
                    print('SKIP',result_file,flush=True);continue
                try:
                    bp=base_path(args,heldout,base_seed)
                    cp=bp/'best_model.pt'
                    ck=torch.load(cp,map_location='cpu',weights_only=False)
                    if normalize_prompt_id(ck.get('heldout_prompt'))!=heldout or ck.get('seed')!=base_seed:
                        raise ValueError('Base checkpoint heldout/seed mismatch')
                    if ck.get('trait_cols')!=[args.trait]:raise ValueError('Wrong trait')
                    conf=from_checkpoint(ck,args)
                    tok=AutoTokenizer.from_pretrained(str(bp),use_fast=True)
                    path_adapter=(None if shot==0 else Path(args.adaptation_root)/f'heldout_{heldout}'/run['run_name']/f'k_{shot}'/'best_lora_trainable.pt')
                    if shot==0:
                        refpath=bp.parent/'splits'/'source_train.tsv'
                    else:
                        refpath=split_root/f'seed_{split_seed}'/f'fewshot_{shot}.tsv'
                    ref_df=read_tsv(refpath,args)
                    if shot:
                        if len(ref_df)!=shot:raise ValueError(f'Expected {shot} support essays, found {len(ref_df)}')
                        if not (ref_df[args.prompt_col]==heldout).all():raise ValueError('Support contains wrong prompt')
                    else:
                        ref_df=ref_df[ref_df[args.prompt_col]!=heldout].copy()
                        if args.source_reference_cap>0 and len(ref_df)>args.source_reference_cap:
                            # Explicit truncation gives controlled, reproducible speed option.
                            ref_df=ref_df.sample(n=args.source_reference_cap,random_state=base_seed).reset_index(drop=True)
                    if ref_df[args.trait].isna().any():raise ValueError('Reference contains unlabeled essays')
                    ensure_no_overlap(ref_df,test_df,args)
                    model=restore_model(ck,path_adapter,args,device)
                    ref_ds,ref_loader=loaders(ref_df,tok,conf,args,meta,ranges,fallback,prompt_map,device)
                    test_ds,test_loader=loaders(test_df,tok,conf,args,meta,ranges,fallback,prompt_map,device)
                    ref_entries=extract(model,ref_loader,ref_ds,args,device)
                    test_entries=extract(model,test_loader,test_ds,args,device)
                    # Target test candidates are fixed for this prompt; only their positions are used.
                    target_positions=test_entries[0]['score_positions']
                    proto,present,masses,counts=construct_prototypes(ref_entries,target_positions,shot==0)
                    per,levels,matrix,summary=evaluate_prototypes(test_entries,test_ds,test_df,ref_entries,
                        proto,present,masses,counts,args,ranges,fallback,run_meta)
                    outdir.mkdir(parents=True,exist_ok=True)
                    per.to_csv(outdir/'per_essay.csv',index=False)
                    levels.to_csv(outdir/'per_candidate.csv',index=False)
                    matrix.to_csv(outdir/'cross_condition_similarity.csv',index=False)
                    pd.DataFrame({'candidate_index':np.arange(len(present)),
                        'target_normalized_score':target_positions,'has_prototype':present,
                        'training_reference_mass':masses,'training_essay_count':counts,
                        'prototype_norm_after_normalizing':np.linalg.norm(proto,axis=1)}).to_csv(outdir/'prototype_inventory.csv',index=False)
                    metadata_json(summary,result_file)
                    print('DONE',heldout,run['run_name'],'K',shot,'coverage',round(summary['covered_test_fraction'],3),
                          'top1',summary['top1_gold_supported_accuracy_on_covered'],
                          'QWK',summary['prototype_argmax_qwk'],flush=True)
                    del model,ref_ds,test_ds,ref_loader,test_loader,ref_entries,test_entries
                    if device.type=='cuda':torch.cuda.empty_cache()
                except Exception as ex:
                    failures.append({**run_meta,'exception':repr(ex)})
                    print('ERROR',heldout,shot,run['run_name'],repr(ex),flush=True)
                    traceback.print_exc()
                    if args.fail_on_missing:raise
    paths=list(Path(args.output_dir).glob('heldout_*/**/summary.json'))
    summaries=[]
    for path in paths:
        with open(path) as f:summaries.append(json.load(f))
    if summaries:
        full=pd.DataFrame(summaries)
        full.to_csv(Path(args.output_dir)/'all_runs_summary.csv',index=False)
        stats=[c for c in full if c.endswith(('_qwk','_rmse','_mae','_exact','_within_one')) or c in (
               'top1_gold_supported_accuracy_on_covered','top1_gold_supported_accuracy_all_test',
               'fraction_positive_gold_margin','gold_vs_wrong_similarity_margin_mean','covered_test_fraction','n_prototypes')]
        grouped=full.groupby(['heldout_prompt','fewshot_k'],dropna=False)[stats].agg(['mean','std','count']).reset_index()
        grouped.columns=['_'.join(str(s) for s in c if s) if isinstance(c,tuple) else c for c in grouped.columns]
        grouped.to_csv(Path(args.output_dir)/'grouped_summary.csv',index=False)
    if failures:
        pd.DataFrame(failures).to_csv(Path(args.output_dir)/'failed_jobs.csv',index=False)
        print(f'WARNING: {len(failures)} jobs failed; review failed_jobs.csv',flush=True)
    print('Complete. No training or model updates were performed.',flush=True)


if __name__=='__main__':main()
