#!/usr/bin/env python3
"""
Testing-only wrong-rubric intervention for the rubric-level AES model.

Purpose
-------
Evaluate already-trained LoRA-adapted models on the fixed held-out test set
while replacing ONLY the rubric metadata used to construct test-time rubric
inputs.

There is:
  - NO base training
  - NO few-shot training
  - NO LoRA adaptation
  - NO optimizer / scheduler / backward pass

The script:
  1) Reconstructs the same 30-run crossed schedule used by lora_adaptor.py.
  2) Loads the original trained base checkpoint for each base seed.
  3) Applies the same LoRA structure.
  4) Loads the previously saved adapted trainable weights from each run/k.
  5) Builds the TEST dataset using --wrong_prompt_meta_json.
  6) Evaluates and saves the same final-test style outputs and QWK summaries.

Important
---------
Use a NEW --output_root so the wrong-rubric test results do not overwrite
your original correct-rubric experiment.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import sys
SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
PARENT_DIR = str(Path(__file__).resolve().parents[1])
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from utils import (
    TRAIT_COLUMNS,
    ensure_dir,
    save_json,
    set_seed,
    normalize_prompt_id,
    parse_prompt_list,
    build_prompt_text_map,
    build_score_ranges_from_hardcoded,
    build_global_trait_fallback,
    format_metrics_for_print,
)

from base_aes import (
    RubricLevelAESDataset,
    evaluate_model,
    predict_to_dataframe,
    load_prompt_meta,
)

from lora_adaptor import (
    parse_int_list,
    resolve_template_path,
    check_base_checkpoint_matches_seed,
    load_base_model,
    apply_lora_to_essay_encoder,
    load_partial_state_dict,
    discover_split_runs,
    build_crossed_30_run_schedule,
    build_test_qwk_wide_row,
    build_test_trait_qwk_rows,
    mean_trait_qwk,
    mean_qwk,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Testing-only evaluation of trained rubric-level LoRA models with wrong rubric metadata"
    )

    # Same data/split/base locations used by the original adaptation experiment.
    p.add_argument("--data_path", required=True)
    p.add_argument("--split_root", required=True)
    p.add_argument("--base_root", required=True)
    p.add_argument("--base_ckpt_prefix", default="base_prompt")
    p.add_argument(
        "--base_checkpoint_template",
        default="{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint",
    )
    p.add_argument("--strict_seed_match", action="store_true")

    # Where the ORIGINAL trained LoRA runs are stored.
    # Expected structure:
    #   source_adapted_root/heldout_2/run_XX_B.../k_8/best_rubric_level_trainable.pt
    p.add_argument("--source_adapted_root", required=True)

    # NEW output directory for wrong-rubric testing results.
    p.add_argument("--output_root", required=True)
    p.add_argument("--qwk_results_dirname", default="qwk_results")

    # This is intentionally the WRONG rubric metadata file.
    p.add_argument("--wrong_prompt_meta_json", default=None, help="Legacy single intervention metadata")
    p.add_argument("--correct_prompt_meta_json", default=None, help="Original metadata to preserve prompt descriptions")
    p.add_argument("--switched_trait_json", default=None)
    p.add_argument("--switched_level_json", default=None)
    p.add_argument("--run_ids", default="all", help="Optional comma-separated run IDs for quick testing")

    p.add_argument("--sep", default="\t")
    p.add_argument("--prompt_col", default="essay_set")
    p.add_argument("--text_col", default="essay")
    p.add_argument("--id_col", default="essay_id")

    p.add_argument("--heldout_prompts", default="all")
    p.add_argument("--fewshot_sizes", default="8,16,32,64,128")
    p.add_argument("--seeds", default="12,22,32,42,52", help="Data-split seeds")
    p.add_argument("--base_seeds", default="12,22,32,42,52")
    p.add_argument("--seed", type=int, default=1001, help="Original crossed-run adaptation seed")
    p.add_argument("--repeat_adaptation_seed", type=int, default=2001)

    p.add_argument("--max_length", type=int, default=480)
    p.add_argument("--rubric_max_length", type=int, default=256)
    p.add_argument("--score_rubric_text_field", default="cross_attention_score_texts")
    p.add_argument("--include_source_excerpt", action="store_true")
    p.add_argument("--source_excerpt_chars", type=int, default=1200)
    p.add_argument("--exclude_prompt_id_in_essay_encoder", action="store_true")

    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)

    # Evaluation settings must match the original experiment.
    p.add_argument("--loss_type", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--regression_weight", type=float, default=1.0)
    p.add_argument("--ce_weight", type=float, default=1.0)
    p.add_argument("--round_step", type=float, default=1.0)

    # LoRA architecture MUST match the original trained model.
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--lora_target_modules", default="query,value,key")
    p.add_argument("--lora_bias", choices=["none", "all", "lora_only"], default="none")
    p.add_argument("--use_rslora", action="store_true")
    p.add_argument("--use_dora", action="store_true")

    return p.parse_args()


def load_saved_adapted_weights(model, adapted_ckpt_path: str, device: torch.device):
    """
    Load the trainable LoRA/alignment state saved by lora_adaptor.py.

    This performs NO training. It only restores the already-trained parameters.
    """
    if not os.path.exists(adapted_ckpt_path):
        raise FileNotFoundError(f"Adapted checkpoint not found: {adapted_ckpt_path}")

    state = torch.load(adapted_ckpt_path, map_location=device)
    if "trainable_state_dict" not in state:
        raise KeyError(
            f"{adapted_ckpt_path} does not contain 'trainable_state_dict'. "
            "Expected a checkpoint written by lora_adaptor.py."
        )

    load_partial_state_dict(model, state["trainable_state_dict"], device)
    return state


def main():
    args = parse_args()
    ensure_dir(args.output_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    print("MODE: TEST ONLY — wrong rubric intervention", flush=True)
    print("No training or adaptation will be performed.", flush=True)
    print("Test-only rubric intervention", flush=True)

    # Full data is used only for prompt discovery and score-range fallbacks.
    full_df = pd.read_csv(args.data_path, sep=args.sep)
    full_df[args.prompt_col] = full_df[args.prompt_col].apply(normalize_prompt_id)
    for t in TRAIT_COLUMNS:
        if t in full_df.columns:
            full_df[t] = pd.to_numeric(full_df[t], errors="coerce")

    all_prompts = sorted(full_df[args.prompt_col].astype(str).unique().tolist())
    heldouts = parse_prompt_list(args.heldout_prompts, all_prompts)
    fewshot_sizes = sorted(parse_int_list(args.fewshot_sizes))
    base_seeds = parse_int_list(args.base_seeds)

    prompt_text_map = build_prompt_text_map()

    # CRITICAL INTERVENTION:
    # only the rubric metadata used to construct test-time rubric inputs is changed.
    interventions = {}
    if args.switched_trait_json: interventions["switched_trait"] = args.switched_trait_json
    if args.switched_level_json: interventions["switched_level"] = args.switched_level_json
    if args.wrong_prompt_meta_json: interventions["wrong_rubric"] = args.wrong_prompt_meta_json
    if not interventions:
        raise ValueError("Provide --switched_trait_json and/or --switched_level_json")
    correct_meta = load_prompt_meta(args.correct_prompt_meta_json) if args.correct_prompt_meta_json else None
    allowed_runs = None if args.run_ids == "all" else set(parse_int_list(args.run_ids))

    score_ranges = build_score_ranges_from_hardcoded()
    global_trait_fallback = build_global_trait_fallback(full_df, TRAIT_COLUMNS)

    for condition, path in interventions.items():
        print(f"Intervention {condition}: {path}", flush=True)
        condition_root = os.path.join(args.output_root, condition)
        _run_condition(args, condition, path, condition_root, correct_meta, allowed_runs,
                       device, full_df, heldouts, fewshot_sizes, base_seeds, prompt_text_map,
                       score_ranges, global_trait_fallback)


def _run_condition(args, condition, intervention_path, output_root, correct_meta, allowed_runs,
                   device, full_df, heldouts, fewshot_sizes, base_seeds, prompt_text_map,
                   score_ranges, global_trait_fallback):
    ensure_dir(output_root)
    wrong_prompt_meta = load_prompt_meta(intervention_path)
    if correct_meta is not None:
        # Preserve the original essay prompt context and all non-rubric metadata.
        # Only replace the explicitly selected score-level rubric field.
        import copy
        merged = copy.deepcopy(correct_meta)
        for pid, original in merged.items():
            changed = wrong_prompt_meta.get(pid)
            if changed is None:
                raise ValueError(f"Missing prompt {pid} in {intervention_path}")
            field = args.score_rubric_text_field
            if field not in changed:
                raise ValueError(f"Missing {field} for prompt {pid} in {intervention_path}")
            original[field] = copy.deepcopy(changed[field])
        wrong_prompt_meta = merged
    qwk_dir = os.path.join(output_root, args.qwk_results_dirname)
    ensure_dir(qwk_dir)

    adapt_wide_rows = []
    adapt_trait_rows = []
    summary_rows = []

    for heldout in heldouts:
        split_prompt_dir = os.path.join(args.split_root, f"heldout_{heldout}")
        if not os.path.isdir(split_prompt_dir):
            print(f"Skipping heldout={heldout}: missing {split_prompt_dir}", flush=True)
            continue

        split_runs = discover_split_runs(split_prompt_dir, args.seeds)
        if not split_runs:
            print(f"Skipping heldout={heldout}: no split runs", flush=True)
            continue

        schedule = build_crossed_30_run_schedule(
            split_runs,
            base_seeds,
            args.seed,
            args.repeat_adaptation_seed,
        )

        heldout_out = os.path.join(output_root, f"heldout_{heldout}")
        ensure_dir(heldout_out)

        pd.DataFrame([
            {
                k: r[k]
                for k in [
                    "run_id", "run_name", "base_seed", "split_seed",
                    "adaptation_seed", "is_repeat", "schedule_phase",
                    "split_dir", "test_path",
                ]
            }
            for r in schedule
        ]).to_csv(os.path.join(heldout_out, "run_schedule_30.csv"), index=False)

        for run in schedule:
            if allowed_runs is not None and int(run["run_id"]) not in allowed_runs: continue
            run_id = int(run["run_id"])
            base_seed = int(run["base_seed"])
            split_seed = int(run["split_seed"])
            adaptation_seed = int(run["adaptation_seed"])
            repeat_name = run["run_name"]
            test_path = run["test_path"]

            base_dir = resolve_template_path(
                args.base_root,
                args.base_checkpoint_template,
                heldout,
                base_seed,
                args.base_ckpt_prefix,
            )

            print(
                f"\n=== TEST ONLY | run={run_id:02d}/30 | heldout={heldout} "
                f"| B={base_seed} | S={split_seed} | A={adaptation_seed} ===",
                flush=True,
            )

            if not os.path.isdir(base_dir):
                print(f"Skipping: base dir missing {base_dir}", flush=True)
                continue

            check_base_checkpoint_matches_seed(
                base_dir, heldout, base_seed, args.strict_seed_match
            )

            if not os.path.exists(test_path):
                print(f"Skipping: test missing {test_path}", flush=True)
                continue

            # Tokenizers/config come from the ORIGINAL trained base model.
            base_probe = torch.load(
                os.path.join(base_dir, "best_model.pt"),
                map_location="cpu",
            )
            trait_cols = list(base_probe.get("trait_cols", TRAIT_COLUMNS))
            rubric_model_name = base_probe.get("rubric_model_name", "roberta-base")

            essay_tokenizer = AutoTokenizer.from_pretrained(base_dir, use_fast=True)
            rubric_tok_dir = os.path.join(base_dir, "rubric_tokenizer")
            rubric_tokenizer = AutoTokenizer.from_pretrained(
                rubric_tok_dir if os.path.isdir(rubric_tok_dir) else rubric_model_name,
                use_fast=True,
            )

            # Fixed held-out test set: unchanged.
            test_df = pd.read_csv(test_path, sep="\t")
            test_df[args.prompt_col] = test_df[args.prompt_col].apply(normalize_prompt_id)

            # ONLY rubric metadata is changed here.
            dataset_kwargs = dict(
                essay_tokenizer=essay_tokenizer,
                rubric_tokenizer=rubric_tokenizer,
                trait_cols=trait_cols,
                prompt_col=args.prompt_col,
                text_col=args.text_col,
                prompt_text_map=prompt_text_map,
                score_ranges=score_ranges,
                global_trait_fallback=global_trait_fallback,
                max_length=args.max_length,
                rubric_max_length=args.rubric_max_length,
                prompt_meta=wrong_prompt_meta,
                score_rubric_text_field=args.score_rubric_text_field,
                include_source_excerpt=args.include_source_excerpt,
                source_excerpt_chars=args.source_excerpt_chars,
                include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
                mil_max_sentences=int(base_probe.get("mil_max_sentences", 48)),
            )

            test_ds = RubricLevelAESDataset(test_df, **dataset_kwargs)
            if not any(test_ds.label_mask.flatten()):
                raise ValueError(f"No valid rubric-labelled samples for {condition}, prompt {heldout}")
            test_loader = DataLoader(
                test_ds,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )

            repeat_out = os.path.join(heldout_out, repeat_name)
            ensure_dir(repeat_out)

            for k in fewshot_sizes:
                # Source checkpoint from the ORIGINAL correct-rubric training/adaptation run.
                source_run_dir = os.path.join(
                    args.source_adapted_root,
                    f"heldout_{heldout}",
                    repeat_name,
                    f"k_{k}",
                )
                adapted_ckpt_path = os.path.join(
                    source_run_dir,
                    "best_rubric_level_trainable.pt",
                )

                if not os.path.exists(adapted_ckpt_path):
                    print(
                        f"Skipping k={k}: adapted checkpoint missing {adapted_ckpt_path}",
                        flush=True,
                    )
                    continue

                # Reconstruct model architecture exactly as during adaptation.
                # No optimizer or training is created.
                set_seed(adaptation_seed)
                model, trait_cols_loaded, _ = load_base_model(base_dir, device)
                if list(trait_cols_loaded) != list(trait_cols):
                    raise ValueError("Trait order changed unexpectedly")

                model = apply_lora_to_essay_encoder(model, args).to(device)

                adapted_state = load_saved_adapted_weights(
                    model,
                    adapted_ckpt_path,
                    device,
                )

                # TEST ONLY.
                final_test = evaluate_model(
                    model,
                    test_loader,
                    test_ds,
                    trait_cols,
                    score_ranges,
                    global_trait_fallback,
                    device,
                    args.round_step,
                    args.loss_type,
                    args.huber_delta,
                    args.regression_weight,
                    args.ce_weight,
                )

                test_pred = predict_to_dataframe(
                    model,
                    test_loader,
                    test_ds,
                    test_df,
                    trait_cols,
                    score_ranges,
                    global_trait_fallback,
                    device,
                    args.round_step,
                    args.id_col,
                    args.prompt_col,
                    args.text_col,
                )

                # Preserve the same per-run/k directory layout and main final-test filenames.
                run_dir = os.path.join(repeat_out, f"k_{k}")
                ensure_dir(run_dir)

                save_json(
                    final_test,
                    os.path.join(run_dir, "final_test_metrics.json"),
                )
                test_pred.to_csv(
                    os.path.join(run_dir, "final_test_predictions.csv"),
                    index=False,
                )

                save_json(
                    {
                        "mode": "test_only_wrong_rubric",
                        "heldout_prompt": heldout,
                        "run_id": run_id,
                        "repeat_name": repeat_name,
                        "base_seed": base_seed,
                        "split_seed": split_seed,
                        "adaptation_seed": adaptation_seed,
                        "is_repeat": run["is_repeat"],
                        "schedule_phase": run["schedule_phase"],
                        "fewshot_k": k,
                        "base_checkpoint_dir": base_dir,
                        "source_adapted_checkpoint": adapted_ckpt_path,
                        "test_path": test_path,
                        "wrong_prompt_meta_json": intervention_path,
                        "architecture": "shared_hier_mil_trait_paths_abcd_v2_lora",
                        "training_performed": False,
                        "adaptation_performed": False,
                        "regression_weight": args.regression_weight,
                        "ce_weight": args.ce_weight,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "lora_dropout": args.lora_dropout,
                        "lora_target_modules": [
                            x.strip()
                            for x in args.lora_target_modules.split(",")
                            if x.strip()
                        ],
                        "saved_best_epoch_from_original_adaptation": adapted_state.get("best_epoch"),
                        "saved_best_dev_mean_qwk_from_original_adaptation": adapted_state.get("best_dev_mean_qwk"),
                        "final_test_mean_qwk": final_test.get("mean_qwk"),
                        "final_test_mean_rmse": final_test.get("mean_rmse"),
                    },
                    os.path.join(run_dir, "run_config.json"),
                )

                print(
                    f"Wrong-rubric TEST | run={run_id:02d} | B={base_seed} "
                    f"| S={split_seed} | A={adaptation_seed} | k={k}",
                    flush=True,
                )
                print(
                    format_metrics_for_print("Final test (wrong rubric)", final_test),
                    flush=True,
                )

                # Same QWK reporting structure used by the original adaptor.
                adapt_wide_rows.append(
                    build_test_qwk_wide_row(
                        "lora_adapted",
                        final_test,
                        trait_cols,
                        heldout,
                        adaptation_seed,
                        k,
                        repeat_name,
                        f"lora_k_{k}",
                        base_seed,
                        split_seed,
                        adaptation_seed,
                        run_id,
                        run["is_repeat"],
                        run["schedule_phase"],
                    )
                )

                adapt_trait_rows.extend(
                    build_test_trait_qwk_rows(
                        "lora_adapted",
                        final_test,
                        trait_cols,
                        heldout,
                        adaptation_seed,
                        k,
                        repeat_name,
                        f"lora_k_{k}",
                        base_seed,
                        split_seed,
                        adaptation_seed,
                        run_id,
                        run["is_repeat"],
                        run["schedule_phase"],
                    )
                )

                row = {
                    "heldout_prompt": heldout,
                    "repeat_name": repeat_name,
                    "run_id": run_id,
                    "base_seed": base_seed,
                    "split_seed": split_seed,
                    "adaptation_seed": adaptation_seed,
                    "is_repeat": run["is_repeat"],
                    "schedule_phase": run["schedule_phase"],
                    "fewshot_k": k,
                    "test_n": len(test_df),
                    "final_test_mean_qwk": final_test.get("mean_qwk"),
                    "final_test_mean_rmse": final_test.get("mean_rmse"),
                    "wrong_prompt_meta_json": intervention_path,
                    "source_adapted_checkpoint": adapted_ckpt_path,
                }
                summary_rows.append(row)

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Aggregate outputs: same names for the adapted-test QWK result files
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        os.path.join(output_root, "rubric_level_lora_summary.csv"),
        index=False,
    )

    adapt_wide = pd.DataFrame(adapt_wide_rows)
    adapt_trait = pd.DataFrame(adapt_trait_rows)

    adapt_wide.to_csv(
        os.path.join(qwk_dir, "lora_test_qwk_by_repeat.csv"),
        index=False,
    )
    adapt_trait.to_csv(
        os.path.join(qwk_dir, "lora_test_trait_qwk_by_repeat.csv"),
        index=False,
    )

    mean_trait_qwk(
        adapt_trait,
        ["stage", "heldout_prompt", "fewshot_k"],
    ).to_csv(
        os.path.join(qwk_dir, "lora_test_mean_trait_qwk_across_repeats.csv"),
        index=False,
    )

    mean_qwk(
        adapt_wide,
        ["stage", "heldout_prompt", "fewshot_k"],
    ).to_csv(
        os.path.join(qwk_dir, "lora_test_mean_qwk_across_repeats.csv"),
        index=False,
    )

    # In a test-only intervention there are no zero-shot rows generated.
    # To keep downstream scripts compatible with the original "all_test_*" names,
    # these files contain the wrong-rubric adapted test rows only.
    adapt_wide.to_csv(
        os.path.join(qwk_dir, "all_test_qwk_by_repeat.csv"),
        index=False,
    )
    adapt_trait.to_csv(
        os.path.join(qwk_dir, "all_test_trait_qwk_by_repeat.csv"),
        index=False,
    )

    print(f"\nSaved {condition} TEST-ONLY QWK results to: {qwk_dir}", flush=True)
    print("Done. No training or adaptation was performed.", flush=True)


if __name__ == "__main__":
    main()
