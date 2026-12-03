#!/usr/bin/env python3
"""Test already-trained LoRA-adapted AES checkpoints with a WRONG rubric file.

NO training/adaptation is performed. The test essays, labels, base checkpoint,
LoRA checkpoint, architecture and scoring code stay unchanged. Only the rubric
metadata used to build rubric_input_ids is replaced by --wrong_prompt_meta_json.
"""
import os, sys, json, argparse
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--adaptor_dir', default='.', help='Directory containing the SAME lora_adaptor.py used for training')
    p.add_argument('--data_path', required=True)
    p.add_argument('--split_root', required=True)
    p.add_argument('--base_root', required=True)
    p.add_argument('--adapted_root', required=True, help='Original LoRA training output root')
    p.add_argument('--output_root', required=True, help='Separate wrong-rubric result root')
    p.add_argument('--wrong_prompt_meta_json', required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--fewshot_sizes', default='8,16,32,64')
    p.add_argument('--base_checkpoint_template', default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--base_ckpt_prefix', default='base_prompt')
    p.add_argument('--eval_batch_size', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--max_length', type=int, default=480)
    p.add_argument('--rubric_max_length', type=int, default=256)
    p.add_argument('--rubric_model_name', default='roberta-base')
    p.add_argument('--rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--sep', default='\t')
    # Model-factory arguments; checkpoint metadata wins where applicable.
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=0.1)
    p.add_argument('--lora_target_modules', default='query,value,key')
    p.add_argument('--lora_bias', default='none')
    p.add_argument('--use_rslora', action='store_true')
    p.add_argument('--use_dora', action='store_true')
    p.add_argument('--cross_attn_heads', type=int, default=8)
    p.add_argument('--cross_attn_direction', default='auto')
    p.add_argument('--fusion_init', type=float, default=0.1)
    p.add_argument('--pooling_type', default='auto')
    p.add_argument('--head_rubric_attention', action='store_true')
    p.add_argument('--head_attn_heads', type=int, default=8)
    p.add_argument('--dropout_override', type=float, default=-1.0)
    p.add_argument('--unfreeze_rubric_encoder', action='store_true')
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--source_excerpt_chars', type=int, default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--loss_type', default='mse')
    p.add_argument('--huber_delta', type=float, default=1.0)
    return p.parse_args()

ARGS = parse_args()
sys.path.insert(0, str(Path(ARGS.adaptor_dir).resolve()))
import lora_adaptor as la


def ints(s): return [int(x.strip()) for x in str(s).split(',') if x.strip()]


def base_dir(prompt, seed):
    rel = ARGS.base_checkpoint_template.format(base_ckpt_prefix=ARGS.base_ckpt_prefix, heldout_prompt=prompt, seed=seed)
    return os.path.join(ARGS.base_root, rel)


def load_adapted_model(base_ckpt_dir, adapted_ckpt_path, device):
    saved = torch.load(adapted_ckpt_path, map_location='cpu')
    lcfg = saved.get('lora_config', {})
    rcfg = saved.get('rubric_config', {})

    # Use architecture settings saved with the trained checkpoint when present.
    ARGS.lora_r = int(lcfg.get('r', ARGS.lora_r))
    ARGS.lora_alpha = int(lcfg.get('alpha', ARGS.lora_alpha))
    ARGS.lora_dropout = float(lcfg.get('dropout', ARGS.lora_dropout))
    targets = lcfg.get('target_modules', None)
    if targets: ARGS.lora_target_modules = ','.join(targets)
    ARGS.lora_bias = lcfg.get('bias', ARGS.lora_bias)
    ARGS.use_rslora = bool(lcfg.get('use_rslora', ARGS.use_rslora))
    ARGS.use_dora = bool(lcfg.get('use_dora', ARGS.use_dora))
    if rcfg.get('cross_attn_direction'): ARGS.cross_attn_direction = rcfg['cross_attn_direction']
    if rcfg.get('pooling_type'): ARGS.pooling_type = rcfg['pooling_type']
    if 'head_rubric_attention' in rcfg: ARGS.head_rubric_attention = bool(rcfg['head_rubric_attention'])
    if rcfg.get('head_attn_heads'): ARGS.head_attn_heads = int(rcfg['head_attn_heads'])

    target_modules = [x.strip() for x in ARGS.lora_target_modules.split(',') if x.strip()]
    model, trait_cols = la.build_rubric_aware_lora_model(
        base_ckpt_dir=base_ckpt_dir, device=device, args=ARGS,
        trait_cols=la.TRAIT_COLUMNS, lora_target_modules=target_modules)
    la.load_partial_state_dict(model, saved['trainable_state_dict'], device=device)
    model.to(device); model.eval()
    return model, trait_cols


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    full_df = pd.read_csv(ARGS.data_path, sep=ARGS.sep)
    prompt_text_map = la.build_prompt_text_map()
    wrong_meta = la.load_prompt_meta(ARGS.wrong_prompt_meta_json)
    score_ranges = la.build_score_ranges_from_hardcoded()
    global_fallback = la.build_global_trait_fallback(full_df, la.TRAIT_COLUMNS)
    ks = ints(ARGS.fewshot_sizes)
    wide_rows, long_rows = [], []

    for prompt in [str(x) for x in ints(ARGS.heldout_prompts)]:
        schedule_path = os.path.join(ARGS.adapted_root, f'heldout_{prompt}', 'run_schedule_30.csv')
        if not os.path.exists(schedule_path): raise FileNotFoundError(schedule_path)
        schedule = pd.read_csv(schedule_path)

        for _, s in schedule.iterrows():
            run_id = int(s['run_id']); run_name = str(s['run_name'])
            bseed = int(s['base_seed']); sseed = int(s['split_seed']); aseed = int(s['adaptation_seed'])
            bdir = base_dir(prompt, bseed)
            test_path = str(s.get('test_path', ''))
            if not test_path or not os.path.exists(test_path):
                test_path = os.path.join(ARGS.split_root, f'heldout_{prompt}', 'test.tsv')
            test_df = pd.read_csv(test_path, sep='\t')
            test_df[ARGS.prompt_col] = test_df[ARGS.prompt_col].apply(la.normalize_prompt_id)

            for k in ks:
                ckpt = os.path.join(ARGS.adapted_root, f'heldout_{prompt}', run_name, f'k_{k}', 'best_rubric_fusion_traitwise_trainable.pt')
                if not os.path.exists(ckpt):
                    print('SKIP missing:', ckpt); continue
                print(f'\nWRONG RUBRIC TEST | P={prompt} run={run_id:02d} B={bseed} S={sseed} A={aseed} k={k}')
                model, trait_cols = load_adapted_model(bdir, ckpt, device)

                essay_tok = AutoTokenizer.from_pretrained(bdir, use_fast=True)
                rubric_tok = AutoTokenizer.from_pretrained(ARGS.rubric_model_name, use_fast=True)
                ds = la.RubricAwareAESDataset(
                    df=test_df, essay_tokenizer=essay_tok, rubric_tokenizer=rubric_tok,
                    trait_cols=trait_cols, prompt_col=ARGS.prompt_col, text_col=ARGS.text_col,
                    prompt_text_map=prompt_text_map, score_ranges=score_ranges,
                    global_trait_fallback=global_fallback, max_length=ARGS.max_length,
                    rubric_max_length=ARGS.rubric_max_length,
                    prompt_meta=wrong_meta,  # ONLY intentional test-time change
                    rubric_text_field=ARGS.rubric_text_field,
                    include_source_excerpt=ARGS.include_source_excerpt,
                    source_excerpt_chars=ARGS.source_excerpt_chars,
                    include_prompt_id_in_essay_encoder=not ARGS.exclude_prompt_id_in_essay_encoder,
                    score_rubric_text_field=ARGS.score_rubric_text_field)
                dl = DataLoader(ds, batch_size=ARGS.eval_batch_size, shuffle=False,
                                num_workers=ARGS.num_workers, pin_memory=(device.type == 'cuda'))

                metrics = la.evaluate_rubric_model(
                    model=model, dataloader=dl, dataset=ds, trait_cols=trait_cols,
                    score_ranges=score_ranges, global_trait_fallback=global_fallback,
                    device=device, round_step=ARGS.round_step,
                    loss_type=ARGS.loss_type, huber_delta=ARGS.huber_delta)
                preds = la.predict_to_dataframe_rubric(
                    model=model, dataloader=dl, dataset=ds, original_df=test_df,
                    trait_cols=trait_cols, score_ranges=score_ranges,
                    global_trait_fallback=global_fallback, device=device,
                    round_step=ARGS.round_step, id_col=ARGS.id_col,
                    prompt_col=ARGS.prompt_col, text_col=ARGS.text_col)

                out = os.path.join(ARGS.output_root, f'heldout_{prompt}', run_name, f'k_{k}')
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, 'wrong_rubric_test_metrics.json'), 'w') as f:
                    json.dump(metrics, f, indent=2, allow_nan=True)
                preds.to_csv(os.path.join(out, 'wrong_rubric_test_predictions.csv'), index=False)

                row = dict(stage='wrong_rubric_test', heldout_prompt=prompt, run_id=run_id,
                           run_name=run_name, base_seed=bseed, split_seed=sseed,
                           adaptation_seed=aseed, fewshot_k=k,
                           test_mean_qwk=metrics.get('mean_qwk'), test_mean_rmse=metrics.get('mean_rmse'))
                for t in trait_cols:
                    tm = metrics.get('trait_metrics', {}).get(t, {})
                    row[f'test_{t}_qwk'] = tm.get('qwk'); row[f'test_{t}_n'] = tm.get('n', 0)
                    long_rows.append(dict(heldout_prompt=prompt, run_id=run_id, run_name=run_name,
                                          base_seed=bseed, split_seed=sseed, adaptation_seed=aseed,
                                          fewshot_k=k, trait=t, n=tm.get('n',0), qwk=tm.get('qwk'), rmse=tm.get('rmse')))
                wide_rows.append(row)
                print('Mean QWK:', metrics.get('mean_qwk'))
                del model, ds, dl
                if torch.cuda.is_available(): torch.cuda.empty_cache()

    os.makedirs(ARGS.output_root, exist_ok=True)
    wide = pd.DataFrame(wide_rows); long = pd.DataFrame(long_rows)
    wide.to_csv(os.path.join(ARGS.output_root, 'wrong_rubric_test_qwk_wide.csv'), index=False)
    long.to_csv(os.path.join(ARGS.output_root, 'wrong_rubric_test_trait_qwk_long.csv'), index=False)
    if not long.empty:
        summary = long.groupby(['heldout_prompt','fewshot_k','trait'], dropna=False)['qwk'].agg(
            mean_qwk='mean', std_qwk=lambda x: x.std(ddof=0), num_repeats='count').reset_index()
        summary.to_csv(os.path.join(ARGS.output_root, 'wrong_rubric_mean_trait_qwk_across_runs.csv'), index=False)
    print('\nDONE — testing only; no training/adaptation was run.')

if __name__ == '__main__': main()
