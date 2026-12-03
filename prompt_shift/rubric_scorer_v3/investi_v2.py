#!/usr/bin/env python3
"""TEST ONLY: pairwise trait representation cosine similarity for rubric AES.

Uses original base_aes.py / lora_adaptor.py and the saved 30-run LoRA checkpoints.
No training, adaptation, optimizer, or checkpoint writes. Only correct rubric is used.

Outputs essay-level, run-level and across-run tables plus trait-pair matrices.
Rubric/evidence level comparison matches *numeric score-level keys*; if traits
have different levels, only common scores are compared. Final trait-feature
comparisons do not require common score levels.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code_dir', default='rubric_scorer_v3')
    p.add_argument('--data_path', required=True)
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--base_root', default='outputs_rubric_scorer_v3')
    p.add_argument('--adapt_root', default='rubric_v3_r30/run_30_crossed')
    p.add_argument('--output_dir', default='rubric_v3_r30/trait_pair_similarity')
    p.add_argument('--correct_rubric', required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--fewshot_sizes', default='8,16,32,64')
    p.add_argument('--run_ids', default='all')
    p.add_argument('--base_checkpoint_template', default='base_prompt{prompt}/seed_{base_seed}/best_checkpoint')
    p.add_argument('--test_file_template', default='heldout_{prompt}/test.tsv')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--sep', default='\\t')
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--max_length', type=int, default=0)
    p.add_argument('--rubric_max_length', type=int, default=0)
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--source_excerpt_chars', type=int, default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--strict', action='store_true')
    p.add_argument('--min_common_levels', type=int, default=1)
    return p.parse_args()


def parse_ints(s):
    return None if str(s).strip().lower() == 'all' else [int(x) for x in str(s).split(',') if x.strip()]


def load_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def ckpt_load(p):
    # These checkpoint files must come from your trusted training environment.
    return torch.load(p, map_location='cpu', weights_only=False)


def cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a.dot(b) / norm) if norm > 1e-12 else np.nan


def mean(a):
    v = np.asarray(a, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_summary(essay_df):
    group = ['heldout_prompt', 'fewshot_k', 'run_id', 'base_seed', 'split_seed',
             'adaptation_seed', 'trait_1', 'trait_2']
    metrics = ['rubric_cosine_mean_level', 'evidence_cosine_mean_level',
               'rubric_cosine_weighted', 'evidence_cosine_weighted',
               'trait_feature_cosine', 'attention_token_cosine']
    out = []
    for key, g in essay_df.groupby(group, dropna=False, sort=False):
        r = dict(zip(group, key))
        r['n_essay_pairs'] = len(g)
        r['n_with_common_levels'] = int(g['n_common_score_levels'].ge(1).sum())
        for m in metrics:
            vals = pd.to_numeric(g[m], errors='coerce').dropna()
            r[m] = float(vals.mean()) if len(vals) else np.nan
            r[m + '_n'] = len(vals)
        out.append(r)
    return pd.DataFrame(out)


def aggregate_runs(run_df):
    keys = ['heldout_prompt', 'fewshot_k', 'trait_1', 'trait_2']
    metrics = ['rubric_cosine_mean_level', 'evidence_cosine_mean_level',
               'rubric_cosine_weighted', 'evidence_cosine_weighted',
               'trait_feature_cosine', 'attention_token_cosine']
    out = []
    for key, g in run_df.groupby(keys, dropna=False, sort=False):
        r = dict(zip(keys, key))
        r['num_runs'] = int(g.run_id.nunique())
        for m in metrics:
            v = pd.to_numeric(g[m], errors='coerce').dropna()
            r['mean_' + m] = float(v.mean()) if len(v) else np.nan
            r['sd_' + m] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def export_matrices(summary, outdir):
    for (prompt, k), group in summary.groupby(['heldout_prompt', 'fewshot_k']):
        traits = sorted(set(group.trait_1) | set(group.trait_2))
        for col in ['mean_rubric_cosine_mean_level', 'mean_evidence_cosine_mean_level',
                    'mean_evidence_cosine_weighted', 'mean_trait_feature_cosine',
                    'mean_attention_token_cosine']:
            mat = pd.DataFrame(np.nan, index=traits, columns=traits)
            np.fill_diagonal(mat.values, 1.0)
            for _, r in group.iterrows():
                mat.loc[r.trait_1, r.trait_2] = r[col]
                mat.loc[r.trait_2, r.trait_1] = r[col]
            save(mat.rename_axis('trait'), outdir / 'matrices' / f'prompt_{prompt}_k_{k}_{col}.csv')


def main():
    args = parse_args()
    if args.min_common_levels < 1:
        raise ValueError('--min_common_levels must be >= 1')
    src = Path(args.code_dir).resolve()
    sys.path.insert(0, str(src))
    from base_aes import RubricLevelAESDataset, load_prompt_meta, build_essay_prompt_encoder_text
    from lora_adaptor import load_base_model, apply_lora_to_essay_encoder
    from utils import (TRAIT_COLUMNS, build_prompt_text_map, build_score_ranges_from_hardcoded,
                       build_global_trait_fallback, normalize_prompt_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data_path, sep=args.sep.replace('\\t', '\t'))
    df[args.prompt_col] = df[args.prompt_col].map(normalize_prompt_id)
    meta = load_prompt_meta(args.correct_rubric)
    score_ranges = build_score_ranges_from_hardcoded()
    fallback = build_global_trait_fallback(df, TRAIT_COLUMNS)
    prompt_map = build_prompt_text_map()
    selected_runs = parse_ints(args.run_ids)
    ks = parse_ints(args.fewshot_sizes)
    if not ks:
        raise ValueError('Specify comma-separated --fewshot_sizes')

    essay_rows = []
    level_rows = []
    completed = []
    for prompt in [normalize_prompt_id(s.strip()) for s in args.heldout_prompts.split(',') if s.strip()]:
        test_path = Path(args.split_root) / args.test_file_template.format(prompt=prompt)
        test_df = pd.read_csv(test_path, sep='\t').reset_index(drop=True)
        test_df[args.prompt_col] = test_df[args.prompt_col].map(normalize_prompt_id)
        if not (test_df[args.prompt_col] == prompt).all():
            raise ValueError('Test file has essays outside held-out prompt')
        schedule = pd.read_csv(Path(args.adapt_root) / f'heldout_{prompt}' / 'run_schedule_30.csv')
        for run in schedule.to_dict('records'):
            run_id = int(run['run_id'])
            if selected_runs is not None and run_id not in selected_runs:
                continue
            base_seed = int(run['base_seed'])
            base_dir = Path(args.base_root) / args.base_checkpoint_template.format(prompt=prompt, base_seed=base_seed)
            if not (base_dir / 'best_model.pt').is_file():
                raise FileNotFoundError(base_dir / 'best_model.pt')
            base_ck = ckpt_load(base_dir / 'best_model.pt')
            traits = list(base_ck['trait_cols'])
            tokenizer = AutoTokenizer.from_pretrained(str(base_dir), use_fast=True)
            rdir = base_dir / 'rubric_tokenizer'
            rtokenizer = AutoTokenizer.from_pretrained(str(rdir) if rdir.is_dir() else base_ck['rubric_model_name'], use_fast=True)
            dset = RubricLevelAESDataset(
                test_df, essay_tokenizer=tokenizer, rubric_tokenizer=rtokenizer,
                trait_cols=traits, prompt_col=args.prompt_col, text_col=args.text_col,
                prompt_text_map=prompt_map, score_ranges=score_ranges, global_trait_fallback=fallback,
                max_length=args.max_length or int(base_ck.get('max_length', 480)),
                rubric_max_length=args.rubric_max_length or int(base_ck.get('rubric_max_length', 256)),
                prompt_meta=meta, score_rubric_text_field=args.score_rubric_text_field,
                include_source_excerpt=args.include_source_excerpt,
                source_excerpt_chars=args.source_excerpt_chars,
                include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder)
            loader = DataLoader(dset, batch_size=args.batch_size, shuffle=False, num_workers=0)
            levels = {t: {float(score): pos for pos, (score, _) in enumerate(dset.rubric_items[prompt][t])}
                      for t in traits}
            for k in ks:
                adapt_dir = Path(args.adapt_root) / f'heldout_{prompt}' / str(run['run_name']) / f'k_{k}'
                adapted = adapt_dir / 'best_rubric_level_trainable.pt'
                if not adapted.is_file():
                    msg = f'Missing adapted checkpoint: {adapted}'
                    if args.strict:
                        raise FileNotFoundError(msg)
                    print('SKIP', msg, flush=True)
                    continue
                config = load_json(adapt_dir / 'run_config.json')
                saved = ckpt_load(adapted)
                lc = saved.get('lora_config', {})
                lora_cfg = SimpleNamespace(
                    lora_r=int(lc.get('r', config['lora_r'])),
                    lora_alpha=int(lc.get('alpha', config['lora_alpha'])),
                    lora_dropout=float(lc.get('dropout', config['lora_dropout'])),
                    lora_target_modules=','.join(lc.get('target_modules', config['lora_target_modules'])),
                    lora_bias=lc.get('bias', 'none'),
                    use_rslora=bool(lc.get('use_rslora', False)),
                    use_dora=bool(lc.get('use_dora', False)))
                model, loaded_traits, _ = load_base_model(str(base_dir), device)
                if list(loaded_traits) != traits:
                    raise RuntimeError('Trait order mismatch')
                model = apply_lora_to_essay_encoder(model, lora_cfg).to(device)
                state = saved['trainable_state_dict']
                existing = model.state_dict()
                bad_keys = [key for key in state if key not in existing or existing[key].shape != state[key].shape]
                if bad_keys or not any('lora_' in key for key in state):
                    raise RuntimeError(f'Invalid adapted weights: {bad_keys[:8]}')
                model.load_state_dict(state, strict=False)
                model.eval()

                # Capture exact features entering regression and attention probabilities;
                # original model computation is left unchanged.
                record = {}
                def feature_hook(mod, input):
                    record['features'] = input[0].detach()
                hook = model.regression_mlp.register_forward_pre_hook(feature_hook)
                original_forward = model.cross_attention.forward
                def attention_hook(*pos, **kwargs):
                    kw = dict(kwargs)
                    kw.update(need_weights=True, average_attn_weights=False)
                    value, attn = original_forward(*pos, **kw)
                    record['attention'] = attn.detach()
                    return value, attn
                model.cross_attention.forward = attention_hook
                processed = 0
                try:
                    with torch.inference_mode():
                        for batch in loader:
                            record.clear()
                            result = model(
                                input_ids=batch['input_ids'].to(device),
                                attention_mask=batch['attention_mask'].to(device),
                                score_rubric_input_ids=batch['score_rubric_input_ids'].to(device),
                                score_rubric_attention_mask=batch['score_rubric_attention_mask'].to(device),
                                candidate_mask=batch['candidate_mask'].to(device),
                                candidate_values_norm=batch['candidate_values_norm'].to(device),
                                return_alignment=True)
                            rubric = result['rubric_vec'].detach().float().cpu().numpy()
                            evidence = result['evidence_vec'].detach().float().cpu().numpy()
                            weights = result['level_weights'].detach().float().cpu().numpy()
                            features = record['features'].float().cpu().numpy()
                            attn = record['attention'].float().cpu().numpy()
                            n, t_count, c_count, _ = evidence.shape
                            attn = attn.mean(axis=1).reshape(n, t_count, c_count, -1)
                            masks = batch['attention_mask'].numpy().astype(bool)
                            for bi, idx in enumerate(batch['idx'].tolist()):
                                essay = test_df.iloc[int(idx)]
                                essay_id = essay.get(args.id_col, idx)
                                # Exclude prompt and special tokens from attention cosine:
                                # token_type_ids are not reliable for RoBERTa; use sequence_ids
                                # by re-tokenizing only if supported (fast tokenizer).
                                enc = tokenizer(
                                    build_essay_prompt_encoder_text(
                                        meta, prompt, prompt_map,
                                        include_prompt_id=not args.exclude_prompt_id_in_essay_encoder),
                                    str(essay[args.text_col]), truncation=True,
                                    padding='max_length',
                                    max_length=args.max_length or int(base_ck.get('max_length', 480)))
                                if list(enc['input_ids']) != batch['input_ids'][bi].tolist():
                                    raise ValueError('Essay tokenization mismatch')
                                essay_pos = np.array([pos for pos, sid in enumerate(enc.sequence_ids())
                                                      if sid == 1 and masks[bi, pos]], dtype=int)
                                for ti, tj in itertools.combinations(range(len(traits)), 2):
                                    trait_a, trait_b = traits[ti], traits[tj]
                                    # Skip traits without usable rubric; labels are NOT required
                                    # for representation analysis.
                                    scores = sorted(set(levels[trait_a]) & set(levels[trait_b]))
                                    if not levels[trait_a] or not levels[trait_b]:
                                        continue
                                    base_row = dict(
                                        heldout_prompt=prompt, fewshot_k=k, run_id=run_id,
                                        base_seed=base_seed, split_seed=int(run['split_seed']),
                                        adaptation_seed=int(run['adaptation_seed']),
                                        essay_id=essay_id, row_idx=int(idx),
                                        trait_1=trait_a, trait_2=trait_b,
                                        n_common_score_levels=len(scores),
                                        common_score_levels=json.dumps(scores))
                                    rcos = []; ecos = []
                                    for score in scores:
                                        ai, bj = levels[trait_a][score], levels[trait_b][score]
                                        rc = cos(rubric[bi, ti, ai], rubric[bi, tj, bj])
                                        ec = cos(evidence[bi, ti, ai], evidence[bi, tj, bj])
                                        level_rows.append({**base_row, 'score_level':score,
                                                           'rubric_cosine':rc, 'evidence_cosine':ec})
                                        rcos.append(rc); ecos.append(ec)
                                    # Each trait has its own learned level weights; aggregate
                                    # independently, even when score ranges are different.
                                    def weighted(vec, t):
                                        valid = batch['candidate_mask'][bi, t].numpy().astype(bool)
                                        w = weights[bi, t, valid]
                                        return np.sum(vec[bi, t, valid] * w[:, None], axis=0)
                                    ra = weighted(rubric, ti)
                                    rb = weighted(rubric, tj)
                                    ea = weighted(evidence, ti)
                                    eb = weighted(evidence, tj)
                                    def token_profile(t):
                                        if not len(essay_pos):
                                            return None
                                        w = weights[bi, t]
                                        v = batch['candidate_mask'][bi, t].numpy().astype(bool)
                                        profile = (attn[bi, t] * (w * v)[:, None]).sum(axis=0)[essay_pos]
                                        total = profile.sum()
                                        return profile / total if total > 1e-12 else None
                                    pa, pb = token_profile(ti), token_profile(tj)
                                    outrow = {**base_row,
                                        'rubric_cosine_mean_level':mean(rcos) if len(scores)>=args.min_common_levels else np.nan,
                                        'evidence_cosine_mean_level':mean(ecos) if len(scores)>=args.min_common_levels else np.nan,
                                        'rubric_cosine_weighted':cos(ra, rb),
                                        'evidence_cosine_weighted':cos(ea, eb),
                                        'trait_feature_cosine':cos(features[bi, ti], features[bi, tj]),
                                        'attention_token_cosine':cos(pa, pb) if pa is not None and pb is not None else np.nan}
                                    essay_rows.append(outrow)
                            processed += len(batch['idx'])
                finally:
                    hook.remove()
                    model.cross_attention.forward = original_forward
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                completed.append(dict(heldout_prompt=prompt, fewshot_k=k, run_id=run_id,
                                      num_essays=processed, checkpoint=str(adapted)))
                print(f'Complete prompt={prompt} k={k} run={run_id} essays={processed}', flush=True)
                save(pd.DataFrame(essay_rows), outdir/'trait_pair_similarity_by_essay.csv')
                save(pd.DataFrame(level_rows), outdir/'trait_pair_similarity_by_score_level.csv')
                save(pd.DataFrame(completed), outdir/'completed_jobs.csv')

    if not essay_rows:
        raise RuntimeError('No analyses completed. Check adapted checkpoint paths and --run_ids.')
    rd = run_summary(pd.DataFrame(essay_rows))
    save(rd, outdir/'trait_pair_similarity_by_run.csv')
    summary = aggregate_runs(rd)
    save(summary, outdir/'trait_pair_similarity_by_k.csv')
    export_matrices(summary, outdir)
    (outdir/'README.txt').write_text(
        'Pairwise trait similarity (correct rubric only; test-only).\n'
        'by_essay: one row per essay/run/k/trait pair.\n'
        'by_score_level: matched NUMERIC score levels only; different ranges may have no overlap.\n'
        'by_run: essay averages within a run.\n'
        'by_k: MEAN and sample SD across runs (runs weighted equally).\n'
        'matrices: symmetric trait-pair averages for each k.\n'
        'rubric/evidence cosine_mean_level is NaN with no common score levels.\n'
        'weighted rubric/evidence and final feature cosine compare trait-level aggregate features.\n'
        'Attention-token cosine is based on essay-only tokens and averaged heads/weighted levels.\n'
        'High cosine similarity alone does not prove the model ignores trait differences.\n',
        encoding='utf-8')
    print('Finished:', outdir.resolve(), flush=True)

if __name__ == '__main__':
    main()
