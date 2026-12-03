#!/usr/bin/env python3
"""
Evaluate already-trained BASE and FEW-SHOT-ADAPTED rubric-aware AES checkpoints
under test-time pathway interventions.

NO TRAINING OR ADAPTATION IS PERFORMED.

Conditions:
  full         : original model
  remove_essay : remove direct essay_pooled_rep from fusion
  essay_only   : use only essay_pooled_rep at fusion; also bypass optional
                 rubric-attentive scoring head so rubric is not reintroduced.

Expected project layout follows the original lora_adaptor.py experiment:
  base_root/
    base_prompt1/seed_12/best_checkpoint/best_model.pt

  adapted_root/
    heldout_1/
      run_01_B12_S12_A1001/
        k_8/best_rubric_fusion_traitwise_trainable.pt
        k_16/...
        ...
      run_schedule_30.csv

  split_root/
    heldout_1/test.tsv
    heldout_1/seed_12/...
"""

import os
import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score

# ---------------------------------------------------------------------
# Import the ORIGINAL adaptor code.
# Put this file beside lora_adaptor.py, or provide --adaptor_dir.
# ---------------------------------------------------------------------
import sys


def parse_args():
    p = argparse.ArgumentParser(
        description="Test-time pathway interventions on already-trained AES checkpoints"
    )

    p.add_argument("--adaptor_dir", type=str, default=".",
                   help="Directory containing the ORIGINAL lora_adaptor.py")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--split_root", type=str, required=True)
    p.add_argument("--base_root", type=str, required=True)
    p.add_argument("--adapted_root", type=str, required=True)
    p.add_argument("--output_root", type=str, required=True)
    p.add_argument("--prompt_meta_json", type=str, required=True)

    p.add_argument("--heldout_prompts", type=str, default="1")
    p.add_argument("--fewshot_sizes", type=str, default="8,16,32,64")
    p.add_argument("--base_seeds", type=str, default="12,22,32,42,52")

    p.add_argument(
        "--base_checkpoint_template",
        type=str,
        default="{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint",
    )
    p.add_argument("--base_ckpt_prefix", type=str, default="base_prompt")

    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_length", type=int, default=480)
    p.add_argument("--rubric_max_length", type=int, default=256)
    p.add_argument("--rubric_model_name", type=str, default="roberta-base")
    p.add_argument("--rubric_text_field", type=str,
                   default="cross_attention_score_texts")
    p.add_argument("--score_rubric_text_field", type=str,
                   default="cross_attention_score_texts")
    p.add_argument("--round_step", type=float, default=1.0)

    # These defaults match the supplied original run script.
    # For adapted checkpoints, the checkpoint's own lora_config is used when present.
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--lora_target_modules", type=str, default="query,value,key")
    p.add_argument("--lora_bias", type=str, default="none")
    p.add_argument("--use_rslora", action="store_true")
    p.add_argument("--use_dora", action="store_true")

    # Required by the original model factory. "auto" lets checkpoint metadata win.
    p.add_argument("--cross_attn_heads", type=int, default=8)
    p.add_argument("--cross_attn_direction", type=str, default="auto")
    p.add_argument("--fusion_init", type=float, default=0.1)
    p.add_argument("--pooling_type", type=str, default="auto")
    p.add_argument("--head_rubric_attention", action="store_true")
    p.add_argument("--head_attn_heads", type=int, default=8)
    p.add_argument("--dropout_override", type=float, default=-1.0)
    p.add_argument("--unfreeze_rubric_encoder", action="store_true")

    p.add_argument("--include_source_excerpt", action="store_true")
    p.add_argument("--source_excerpt_chars", type=int, default=1200)
    p.add_argument("--exclude_prompt_id_in_essay_encoder", action="store_true")

    p.add_argument("--prompt_col", type=str, default="essay_set")
    p.add_argument("--text_col", type=str, default="essay")
    p.add_argument("--id_col", type=str, default="essay_id")

    p.add_argument(
        "--conditions",
        type=str,
        default="full,remove_essay,essay_only",
        help="Comma-separated subset of full,remove_essay,essay_only",
    )
    p.add_argument(
        "--models",
        type=str,
        default="base,adapted",
        help="base, adapted, or base,adapted",
    )
    return p.parse_args()


ARGS = parse_args()
sys.path.insert(0, str(Path(ARGS.adaptor_dir).resolve()))

import lora_adaptor as la  # noqa: E402


# ---------------------------------------------------------------------
# Test-time forward intervention
# ---------------------------------------------------------------------
def forward_intervention(
    model,
    input_ids,
    attention_mask,
    rubric_input_ids,
    rubric_attention_mask,
    condition,
):
    """
    Reproduces the ORIGINAL forward path, changing only the fusion input.

    full:
      LN(E + alpha*R + beta*T)

    remove_essay:
      LN(alpha*R + beta*T)

    essay_only:
      LN(E)

    E = essay_pooled_rep
    R = rubric_context
    T = trait_vec
    """
    if condition not in {"full", "remove_essay", "essay_only"}:
        raise ValueError(f"Unknown condition: {condition}")

    essay_out = model.encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    essay_hidden = essay_out.last_hidden_state
    essay_pooled = model.pool_tokens(
        essay_hidden, attention_mask, which="essay"
    )

    bsz, seq_len, hidden = essay_hidden.shape
    num_traits = rubric_input_ids.shape[1]

    if num_traits != model.num_traits:
        raise ValueError(
            f"rubric num_traits={num_traits}, expected={model.num_traits}"
        )

    # Keep rubric encoding/cross-attention exactly as in original model.
    rubric_hidden = model.encode_rubric(
        rubric_input_ids, rubric_attention_mask
    )
    rubric_mask = rubric_attention_mask.reshape(
        bsz * num_traits, rubric_attention_mask.shape[-1]
    ).bool()

    essay_rep = (
        essay_hidden.unsqueeze(1)
        .expand(bsz, num_traits, seq_len, hidden)
        .reshape(bsz * num_traits, seq_len, hidden)
    )
    essay_mask_rep = (
        attention_mask.unsqueeze(1)
        .expand(bsz, num_traits, seq_len)
        .reshape(bsz * num_traits, seq_len)
    )
    essay_pooled_rep = (
        essay_pooled.unsqueeze(1)
        .expand(bsz, num_traits, hidden)
        .reshape(bsz * num_traits, hidden)
    )

    trait_ids = (
        torch.arange(num_traits, device=input_ids.device)
        .unsqueeze(0)
        .expand(bsz, num_traits)
        .reshape(-1)
    )
    trait_vec = model.trait_embeddings(trait_ids)

    if model.cross_attn_direction == "essay_to_rubric":
        query = essay_rep + trait_vec.unsqueeze(1)
        attn_out, _ = model.cross_attention(
            query=query,
            key=rubric_hidden,
            value=rubric_hidden,
            key_padding_mask=~rubric_mask,
            need_weights=False,
        )
        rubric_context = model.pool_tokens(
            attn_out, essay_mask_rep, which="context"
        )

    elif model.cross_attn_direction == "rubric_to_essay":
        query = rubric_hidden + trait_vec.unsqueeze(1)
        attn_out, _ = model.cross_attention(
            query=query,
            key=essay_rep,
            value=essay_rep,
            key_padding_mask=~essay_mask_rep.bool(),
            need_weights=False,
        )
        rubric_context = model.pool_tokens(
            attn_out, rubric_mask, which="context"
        )
    else:
        raise ValueError(
            f"Unsupported cross_attn_direction={model.cross_attn_direction}"
        )

    # -------------------------------------------------------------
    # ONLY experimental change: fusion input at TEST TIME.
    # -------------------------------------------------------------
    if condition == "full":
        fusion_input = (
            essay_pooled_rep
            + model.rubric_fusion_scale * model.fusion_dropout(rubric_context)
            + model.trait_fusion_scale * trait_vec
        )

    elif condition == "remove_essay":
        # Remove direct essay_pooled pathway only.
        # Essay tokens remain K/V or Q in cross-attention exactly as trained.
        fusion_input = (
            model.rubric_fusion_scale * model.fusion_dropout(rubric_context)
            + model.trait_fusion_scale * trait_vec
        )

    else:  # essay_only
        # Remove rubric_context and trait_vec from fusion.
        fusion_input = essay_pooled_rep

    fused = model.fusion_norm(fusion_input)

    if condition == "essay_only" and model.head_rubric_attention:
        # Critical: if the optional rubric-attentive scoring head is active,
        # calling shared_regressor.forward() would inject rubric information
        # again. Use its unchanged scalar MLP directly for a true essay-only test.
        trait_scores = model.shared_regressor.net(fused).reshape(
            bsz, num_traits
        )
    else:
        trait_scores = model.shared_regressor(
            fused,
            rubric_hidden=(
                rubric_hidden if model.head_rubric_attention else None
            ),
            rubric_mask=(
                rubric_mask if model.head_rubric_attention else None
            ),
        ).reshape(bsz, num_traits)

    return trait_scores


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def qwk_safe(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(
            cohen_kappa_score(y_true, y_pred, weights="quadratic")
        )
    except Exception:
        return float("nan")


def evaluate_condition(
    model,
    dataloader,
    dataset,
    trait_cols,
    score_ranges,
    global_trait_fallback,
    device,
    round_step,
    condition,
):
    model.eval()
    all_preds, all_masks, all_indices = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            rubric_input_ids = batch["rubric_input_ids"].to(device)
            rubric_attention_mask = batch["rubric_attention_mask"].to(device)

            preds = forward_intervention(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                rubric_input_ids=rubric_input_ids,
                rubric_attention_mask=rubric_attention_mask,
                condition=condition,
            )

            all_preds.append(preds.detach().cpu().numpy())
            all_masks.append(batch["label_mask"].cpu().numpy())
            all_indices.append(batch["idx"].cpu().numpy())

    preds_norm = np.concatenate(all_preds, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    indices = np.concatenate(all_indices, axis=0)

    order = np.argsort(indices)
    preds_norm = preds_norm[order]
    masks = masks[order]

    trait_metrics = {}
    qwk_values = []

    # Use dataset's original dataframe/raw labels, matching original evaluation.
    df = dataset.df.reset_index(drop=True)

    for j, trait in enumerate(trait_cols):
        gold, pred = [], []

        for i in range(len(df)):
            if masks[i, j] <= 0:
                continue

            pid = la.normalize_prompt_id(df.iloc[i][dataset.prompt_col])
            raw_gold = df.iloc[i][trait]
            if pd.isna(raw_gold):
                continue

            rng = la.get_range_for_trait(
                score_ranges, pid, trait, global_trait_fallback
            )
            mn, mx = rng["min"], rng["max"]

            raw_pred = la.denormalize_score(
                float(preds_norm[i, j]), mn, mx
            )
            raw_pred = min(max(raw_pred, mn), mx)
            raw_pred = la.round_to_step(raw_pred, round_step)
            raw_pred = min(max(raw_pred, mn), mx)

            gold.append(float(raw_gold))
            pred.append(float(raw_pred))

        qwk = qwk_safe(gold, pred) if gold else float("nan")
        trait_metrics[trait] = {
            "qwk": qwk,
            "n": len(gold),
        }
        if not math.isnan(qwk):
            qwk_values.append(qwk)

    return {
        "condition": condition,
        "mean_qwk": (
            float(np.mean(qwk_values)) if qwk_values else float("nan")
        ),
        "trait_metrics": trait_metrics,
    }


# ---------------------------------------------------------------------
# Data/model helpers
# ---------------------------------------------------------------------
def parse_csv_ints(s):
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def parse_csv_strs(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


def base_ckpt_dir(heldout_prompt, seed):
    rel = ARGS.base_checkpoint_template.format(
        base_ckpt_prefix=ARGS.base_ckpt_prefix,
        heldout_prompt=heldout_prompt,
        seed=seed,
    )
    return os.path.join(ARGS.base_root, rel)


def load_test_df(heldout_prompt, schedule_row=None):
    # Prefer the exact path recorded by original 30-run schedule.
    if schedule_row is not None:
        p = str(schedule_row.get("test_path", ""))
        if p and os.path.exists(p):
            return pd.read_csv(p, sep="\t"), p

    p = os.path.join(
        ARGS.split_root, f"heldout_{heldout_prompt}", "test.tsv"
    )
    if not os.path.exists(p):
        raise FileNotFoundError(f"Test file not found: {p}")
    return pd.read_csv(p, sep="\t"), p


def make_test_data(
    test_df,
    base_dir,
    trait_cols,
    prompt_text_map,
    prompt_meta,
    score_ranges,
    global_trait_fallback,
):
    essay_tokenizer = AutoTokenizer.from_pretrained(
        base_dir, use_fast=True
    )
    rubric_tokenizer = AutoTokenizer.from_pretrained(
        ARGS.rubric_model_name, use_fast=True
    )

    ds = la.RubricAwareAESDataset(
        df=test_df,
        essay_tokenizer=essay_tokenizer,
        rubric_tokenizer=rubric_tokenizer,
        trait_cols=trait_cols,
        prompt_col=ARGS.prompt_col,
        text_col=ARGS.text_col,
        prompt_text_map=prompt_text_map,
        score_ranges=score_ranges,
        global_trait_fallback=global_trait_fallback,
        max_length=ARGS.max_length,
        rubric_max_length=ARGS.rubric_max_length,
        prompt_meta=prompt_meta,
        rubric_text_field=ARGS.rubric_text_field,
        include_source_excerpt=ARGS.include_source_excerpt,
        source_excerpt_chars=ARGS.source_excerpt_chars,
        include_prompt_id_in_essay_encoder=(
            not ARGS.exclude_prompt_id_in_essay_encoder
        ),
        score_rubric_text_field=ARGS.score_rubric_text_field,
    )

    dl = DataLoader(
        ds,
        batch_size=ARGS.eval_batch_size,
        shuffle=False,
        num_workers=ARGS.num_workers,
        pin_memory=True,
    )
    return ds, dl


def load_base_model(base_dir, device):
    model, trait_cols, _ = la.load_rubric_fusion_base_checkpoint(
        base_ckpt_dir=base_dir,
        device=device,
        args=ARGS,
        trait_cols=la.TRAIT_COLUMNS,
    )
    model.eval()
    return model, trait_cols


def load_adapted_model(base_dir, adapted_ckpt_path, device):
    """
    Rebuild model from base checkpoint + LoRA, then load the ALREADY-SAVED
    trainable state from few-shot adaptation. No optimization occurs.
    """
    saved = torch.load(adapted_ckpt_path, map_location="cpu")

    lcfg = saved.get("lora_config", {})

    # Temporarily use the exact LoRA config stored with this adapted checkpoint.
    old = {
        "lora_r": ARGS.lora_r,
        "lora_alpha": ARGS.lora_alpha,
        "lora_dropout": ARGS.lora_dropout,
        "lora_target_modules": ARGS.lora_target_modules,
        "lora_bias": ARGS.lora_bias,
        "use_rslora": ARGS.use_rslora,
        "use_dora": ARGS.use_dora,
    }

    ARGS.lora_r = int(lcfg.get("r", ARGS.lora_r))
    ARGS.lora_alpha = int(lcfg.get("alpha", ARGS.lora_alpha))
    ARGS.lora_dropout = float(
        lcfg.get("dropout", ARGS.lora_dropout)
    )
    targets = lcfg.get("target_modules", None)
    if targets:
        ARGS.lora_target_modules = ",".join(targets)
    ARGS.lora_bias = lcfg.get("bias", ARGS.lora_bias)
    ARGS.use_rslora = bool(
        lcfg.get("use_rslora", ARGS.use_rslora)
    )
    ARGS.use_dora = bool(
        lcfg.get("use_dora", ARGS.use_dora)
    )

    target_modules = [
        x.strip()
        for x in ARGS.lora_target_modules.split(",")
        if x.strip()
    ]

    model, trait_cols = la.build_rubric_aware_lora_model(
        base_ckpt_dir=base_dir,
        device=device,
        args=ARGS,
        trait_cols=la.TRAIT_COLUMNS,
        lora_target_modules=target_modules,
    )

    la.load_partial_state_dict(
        model,
        saved["trainable_state_dict"],
        device=device,
    )
    model.to(device)
    model.eval()

    # Restore CLI values for next checkpoint.
    for k, v in old.items():
        setattr(ARGS, k, v)

    return model, trait_cols


def save_result_json(result, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")
    print("TEST ONLY: no training, no LoRA adaptation, no optimizer.")

    conditions = parse_csv_strs(ARGS.conditions)
    allowed = {"full", "remove_essay", "essay_only"}
    bad = set(conditions) - allowed
    if bad:
        raise ValueError(f"Invalid conditions: {sorted(bad)}")

    model_types = set(parse_csv_strs(ARGS.models))
    if not model_types.issubset({"base", "adapted"}):
        raise ValueError("--models must contain only base and/or adapted")

    heldout_prompts = [
        la.normalize_prompt_id(x)
        for x in parse_csv_strs(ARGS.heldout_prompts)
    ]
    base_seeds = parse_csv_ints(ARGS.base_seeds)
    fewshot_sizes = parse_csv_ints(ARGS.fewshot_sizes)

    os.makedirs(ARGS.output_root, exist_ok=True)

    full_df = pd.read_csv(ARGS.data_path, sep="\t")
    full_df[ARGS.prompt_col] = full_df[ARGS.prompt_col].apply(
        la.normalize_prompt_id
    )
    prompt_text_map = la.build_prompt_text_map()
    prompt_meta = la.load_prompt_meta(ARGS.prompt_meta_json)
    score_ranges = la.build_score_ranges_from_hardcoded()
    global_trait_fallback = la.build_global_trait_fallback(
        full_df, la.TRAIT_COLUMNS
    )

    summary_rows = []

    for heldout in heldout_prompts:
        print(f"\n{'='*80}")
        print(f"HELDOUT PROMPT {heldout}")
        print(f"{'='*80}")

        schedule_path = os.path.join(
            ARGS.adapted_root,
            f"heldout_{heldout}",
            "run_schedule_30.csv",
        )

        schedule = None
        if os.path.exists(schedule_path):
            schedule = pd.read_csv(schedule_path)
            print(f"Loaded original run schedule: {schedule_path}")
        elif "adapted" in model_types:
            raise FileNotFoundError(
                "Adapted evaluation needs the original run schedule so each "
                f"adapted checkpoint is paired with the correct base seed: {schedule_path}"
            )

        # -------------------------------------------------------------
        # A. BASE checkpoints: evaluate each trained base seed once.
        # -------------------------------------------------------------
        if "base" in model_types:
            test_df, test_path = load_test_df(heldout)
            test_df[ARGS.prompt_col] = test_df[ARGS.prompt_col].apply(
                la.normalize_prompt_id
            )

            for seed in base_seeds:
                bdir = base_ckpt_dir(heldout, seed)
                if not os.path.exists(
                    os.path.join(bdir, "best_model.pt")
                ):
                    print(f"SKIP base seed {seed}: {bdir}")
                    continue

                print(f"\nBASE | prompt={heldout} | seed={seed}")
                model, trait_cols = load_base_model(bdir, device)

                ds, dl = make_test_data(
                    test_df=test_df,
                    base_dir=bdir,
                    trait_cols=trait_cols,
                    prompt_text_map=prompt_text_map,
                    prompt_meta=prompt_meta,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                )

                for condition in conditions:
                    result = evaluate_condition(
                        model=model,
                        dataloader=dl,
                        dataset=ds,
                        trait_cols=trait_cols,
                        score_ranges=score_ranges,
                        global_trait_fallback=global_trait_fallback,
                        device=device,
                        round_step=ARGS.round_step,
                        condition=condition,
                    )

                    print(
                        f"  {condition:14s} mean QWK = "
                        f"{result['mean_qwk']:.6f}"
                    )

                    out_json = os.path.join(
                        ARGS.output_root,
                        "base",
                        f"heldout_{heldout}",
                        f"seed_{seed}",
                        f"{condition}_metrics.json",
                    )
                    save_result_json(result, out_json)

                    row = {
                        "model_stage": "base",
                        "heldout_prompt": heldout,
                        "base_seed": seed,
                        "run_id": np.nan,
                        "run_name": "",
                        "split_seed": np.nan,
                        "adaptation_seed": np.nan,
                        "fewshot_k": 0,
                        "condition": condition,
                        "mean_qwk": result["mean_qwk"],
                        "checkpoint": os.path.join(
                            bdir, "best_model.pt"
                        ),
                        "test_path": test_path,
                    }
                    for trait, m in result["trait_metrics"].items():
                        row[f"{trait}_qwk"] = m["qwk"]
                    summary_rows.append(row)

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # -------------------------------------------------------------
        # B. ADAPTED checkpoints: directly load every saved checkpoint.
        # -------------------------------------------------------------
        if "adapted" in model_types:
            for _, sr in schedule.iterrows():
                run_id = int(sr["run_id"])
                run_name = str(sr["run_name"])
                bseed = int(sr["base_seed"])
                split_seed = int(sr["split_seed"])
                adaptation_seed = int(sr["adaptation_seed"])

                bdir = base_ckpt_dir(heldout, bseed)
                test_df, test_path = load_test_df(heldout, sr)
                test_df[ARGS.prompt_col] = test_df[
                    ARGS.prompt_col
                ].apply(la.normalize_prompt_id)

                for k in fewshot_sizes:
                    run_dir = os.path.join(
                        ARGS.adapted_root,
                        f"heldout_{heldout}",
                        run_name,
                        f"k_{k}",
                    )
                    adapted_ckpt = os.path.join(
                        run_dir,
                        "best_rubric_fusion_traitwise_trainable.pt",
                    )

                    if not os.path.exists(adapted_ckpt):
                        print(
                            f"SKIP adapted run={run_id:02d} k={k}: "
                            f"{adapted_ckpt}"
                        )
                        continue

                    print(
                        f"\nADAPTED | run={run_id:02d} | "
                        f"B={bseed} S={split_seed} A={adaptation_seed} "
                        f"| k={k}"
                    )

                    model, trait_cols = load_adapted_model(
                        base_dir=bdir,
                        adapted_ckpt_path=adapted_ckpt,
                        device=device,
                    )

                    ds, dl = make_test_data(
                        test_df=test_df,
                        base_dir=bdir,
                        trait_cols=trait_cols,
                        prompt_text_map=prompt_text_map,
                        prompt_meta=prompt_meta,
                        score_ranges=score_ranges,
                        global_trait_fallback=global_trait_fallback,
                    )

                    for condition in conditions:
                        result = evaluate_condition(
                            model=model,
                            dataloader=dl,
                            dataset=ds,
                            trait_cols=trait_cols,
                            score_ranges=score_ranges,
                            global_trait_fallback=global_trait_fallback,
                            device=device,
                            round_step=ARGS.round_step,
                            condition=condition,
                        )

                        print(
                            f"  {condition:14s} mean QWK = "
                            f"{result['mean_qwk']:.6f}"
                        )

                        out_json = os.path.join(
                            ARGS.output_root,
                            "adapted",
                            f"heldout_{heldout}",
                            run_name,
                            f"k_{k}",
                            f"{condition}_metrics.json",
                        )
                        save_result_json(result, out_json)

                        row = {
                            "model_stage": "adapted",
                            "heldout_prompt": heldout,
                            "base_seed": bseed,
                            "run_id": run_id,
                            "run_name": run_name,
                            "split_seed": split_seed,
                            "adaptation_seed": adaptation_seed,
                            "fewshot_k": k,
                            "condition": condition,
                            "mean_qwk": result["mean_qwk"],
                            "checkpoint": adapted_ckpt,
                            "test_path": test_path,
                        }
                        for trait, m in result[
                            "trait_metrics"
                        ].items():
                            row[f"{trait}_qwk"] = m["qwk"]
                        summary_rows.append(row)

                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # Save all raw results.
    # -------------------------------------------------------------
    summary = pd.DataFrame(summary_rows)
    raw_path = os.path.join(
        ARGS.output_root, "pathway_intervention_results.csv"
    )
    summary.to_csv(raw_path, index=False)

    # Long trait-wise file convenient for later statistics.
    trait_rows = []
    for _, r in summary.iterrows():
        for trait in la.TRAIT_COLUMNS:
            col = f"{trait}_qwk"
            if col in summary.columns and pd.notna(r.get(col)):
                trait_rows.append({
                    "model_stage": r["model_stage"],
                    "heldout_prompt": r["heldout_prompt"],
                    "run_id": r["run_id"],
                    "base_seed": r["base_seed"],
                    "split_seed": r["split_seed"],
                    "adaptation_seed": r["adaptation_seed"],
                    "fewshot_k": r["fewshot_k"],
                    "condition": r["condition"],
                    "trait": trait,
                    "qwk": r[col],
                })

    trait_df = pd.DataFrame(trait_rows)
    trait_path = os.path.join(
        ARGS.output_root,
        "pathway_intervention_trait_qwk.csv",
    )
    trait_df.to_csv(trait_path, index=False)

    # Mean ± SD summary.
    if len(trait_df):
        agg = (
            trait_df.groupby(
                ["model_stage", "heldout_prompt",
                 "fewshot_k", "condition", "trait"],
                dropna=False,
            )["qwk"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        agg_path = os.path.join(
            ARGS.output_root,
            "pathway_intervention_trait_qwk_mean_sd.csv",
        )
        agg.to_csv(agg_path, index=False)
    else:
        agg_path = ""

    print("\nDONE — no model was trained or adapted.")
    print(f"Raw results:      {raw_path}")
    print(f"Trait QWK:        {trait_path}")
    if agg_path:
        print(f"Trait Mean/SD:    {agg_path}")


if __name__ == "__main__":
    main()
