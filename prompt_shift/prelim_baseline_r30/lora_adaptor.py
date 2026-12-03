import os
import math
import argparse
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import sys
from pathlib import Path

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
    parse_int_list,
    build_prompt_text_map,
    build_score_ranges_from_hardcoded,
    build_global_trait_fallback,
    AESDataset,
    masked_regression_loss,
    evaluate,
    format_metrics_for_print,
    load_base_checkpoint_into_model,
    apply_lora_to_encoder,
    mark_only_lora_and_head_trainable,
    count_parameters,
    amp_context,
    get_range_for_trait,
    denormalize_score,
    round_to_step,
)


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA adaptation on reusable few-shot target splits")

    parser.add_argument("--data_path", type=str, required=True, help="Full original dataset; used for fallback ranges")
    parser.add_argument("--split_root", type=str, required=True, help="Root dir created by create_target_fewshot_splits.py")
    parser.add_argument("--base_root", type=str, required=True, help="Root containing base checkpoints")
    parser.add_argument("--output_root", type=str, required=True)

    parser.add_argument("--sep", type=str, default="\t")
    parser.add_argument("--prompt_col", type=str, default="essay_set")
    parser.add_argument("--text_col", type=str, default="essay")
    parser.add_argument("--id_col", type=str, default="essay_id")

    parser.add_argument("--heldout_prompts", type=str, default="all")
    parser.add_argument("--fewshot_sizes", type=str, default="8,16,32,64,128")

    parser.add_argument("--max_length", type=int, default=480)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dropout_override", type=float, default=-1.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)

    parser.add_argument("--loss_type", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument("--round_step", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=1001,
        help="Adaptation-training seed used for runs 1-25.",
    )
    parser.add_argument(
        "--repeat_adaptation_seed",
        type=int,
        default=2001,
        help="Different adaptation-training seed used for repeated runs 26-30.",
    )
    parser.add_argument(
        "--base_seeds",
        type=str,
        default="12,22,32,42,52",
        help="Comma-separated seeds of the five already-trained base models.",
    )
    parser.add_argument(
        "--split_seeds",
        type=str,
        default="12,22,32,42,52",
        help="Comma-separated seeds of the five existing few-shot split folders.",
    )
    parser.add_argument(
        "--base_checkpoint_template",
        type=str,
        default="base_prompt{heldout_prompt}/seed_{seed}/best_checkpoint",
        help=(
            "Path under --base_root for the seed-matched base checkpoint. "
            "Available placeholders: {heldout_prompt}, {seed}. "
            "Default matches outputs/base_prompt2/seed_12/best_checkpoint when --base_root outputs."
        ),
    )
    parser.add_argument(
        "--split_seed_dir_template",
        type=str,
        default="seed_{seed}",
        help="Seed-specific split folder under heldout_<prompt>. Default: seed_<seed>.",
    )
    parser.add_argument(
        "--test_filename",
        type=str,
        default="test.tsv",
        help="Fixed target test file stored once under heldout_<prompt>. Default: test.tsv.",
    )
    parser.add_argument(
        "--strict_seed_match",
        action="store_true",
        help="Raise an error if the base checkpoint metadata seed differs from the selected base-model seed.",
    )
    parser.add_argument(
        "--qwk_results_dirname",
        type=str,
        default="qwk_results",
        help=(
            "Folder created directly under --output_root for QWK-only test result CSVs. "
            "This keeps copy-friendly QWK reports separate from model checkpoints."
        ),
    )

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lora_target_modules", type=str, default="query,value")
    parser.add_argument("--lora_bias", type=str, default="none", choices=["none", "all", "lora_only"])
    parser.add_argument("--use_rslora", action="store_true", help="Enable rank-stabilized LoRA")
    parser.add_argument("--use_dora", action="store_true", help="Enable DoRA")

    return parser.parse_args()


def build_prompt_text_map_with_prompt_id(prompt_ids):
    """Build essay-side prompt texts that explicitly include the prompt ID.

    This keeps the LoRA adaptor essay encoder input format consistent with the
    updated base script: "Prompt ID: <id>. <prompt description>".
    """
    base_prompt_text_map = build_prompt_text_map()
    prompt_text_map = {}

    # First convert all hardcoded prompt texts, so saved/known prompt IDs keep
    # the same prompt-description content with prompt ID prepended.
    for pid, text in base_prompt_text_map.items():
        norm_pid = normalize_prompt_id(pid)
        text = str(text).strip() if text is not None else f"Prompt {norm_pid}."
        if text.startswith("Prompt ID:"):
            prompt_text_map[norm_pid] = text
        else:
            prompt_text_map[norm_pid] = f"Prompt ID: {norm_pid}. {text}"

    # Ensure every prompt found in the current dataset has a safe fallback.
    for pid in prompt_ids:
        norm_pid = normalize_prompt_id(pid)
        if norm_pid not in prompt_text_map:
            prompt_text_map[norm_pid] = f"Prompt ID: {norm_pid}. Prompt {norm_pid}."

    return prompt_text_map


def predict_to_dataframe(
    model,
    dataloader,
    dataset,
    original_df,
    trait_cols,
    score_ranges,
    global_trait_fallback,
    device,
    round_step,
    id_col,
    prompt_col,
    text_col,
):
    model.eval()

    all_preds = []
    all_labels = []
    all_masks = []
    all_indices = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()
            label_mask = batch["label_mask"].cpu().numpy()
            idxs = batch["idx"].cpu().numpy()

            preds = model(input_ids=input_ids, attention_mask=attention_mask)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels)
            all_masks.append(label_mask)
            all_indices.append(idxs)

    if not all_preds:
        base_cols = ["row_idx"]
        if id_col in original_df.columns:
            base_cols.append(id_col)
        base_cols.extend([prompt_col, text_col])
        return pd.DataFrame(columns=base_cols)

    preds_norm = np.concatenate(all_preds, axis=0)
    labels_norm = np.concatenate(all_labels, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    indices = np.concatenate(all_indices, axis=0)

    order = np.argsort(indices)
    preds_norm = preds_norm[order]
    labels_norm = labels_norm[order]
    masks = masks[order]
    indices = indices[order]

    rows = []
    df_reset = original_df.reset_index(drop=True)

    for row_pos, ds_idx in enumerate(indices):
        ds_idx = int(ds_idx)
        src_row = df_reset.iloc[ds_idx]
        prompt_id = dataset.prompt_ids[ds_idx]

        row = {
            "row_idx": ds_idx,
            prompt_col: prompt_id,
            text_col: src_row[text_col] if text_col in df_reset.columns else "",
        }
        if id_col in df_reset.columns:
            row[id_col] = src_row[id_col]

        for j, trait in enumerate(trait_cols):
            if masks[row_pos, j] < 0.5:
                row[f"target_{trait}"] = np.nan
                row[f"pred_{trait}"] = np.nan
                continue

            rng = get_range_for_trait(score_ranges, prompt_id, trait, global_trait_fallback)
            mn, mx = rng["min"], rng["max"]

            gold_raw = denormalize_score(labels_norm[row_pos, j], mn, mx)
            pred_raw = denormalize_score(preds_norm[row_pos, j], mn, mx)

            gold_rounded = round_to_step(gold_raw, round_step)
            pred_rounded = round_to_step(pred_raw, round_step)

            row[f"target_{trait}"] = float(np.clip(gold_rounded, mn, mx))
            row[f"pred_{trait}"] = float(np.clip(pred_rounded, mn, mx))

        rows.append(row)

    pred_df = pd.DataFrame(rows)

    base_cols = ["row_idx"]
    if id_col in pred_df.columns:
        base_cols.append(id_col)
    for col in [prompt_col, text_col]:
        if col in pred_df.columns and col not in base_cols:
            base_cols.append(col)

    trait_cols_ordered = []
    for trait in trait_cols:
        t_col = f"target_{trait}"
        p_col = f"pred_{trait}"
        if t_col in pred_df.columns:
            trait_cols_ordered.append(t_col)
        if p_col in pred_df.columns:
            trait_cols_ordered.append(p_col)

    remaining = [c for c in pred_df.columns if c not in base_cols and c not in trait_cols_ordered]
    return pred_df[base_cols + trait_cols_ordered + remaining]



def flatten_trait_metrics(prefix, trait_metrics, trait_cols):
    row = {}
    for trait in trait_cols:
        tm = trait_metrics.get(trait, {})
        row[f"{prefix}_{trait}_n"] = tm.get("n", 0)
        row[f"{prefix}_{trait}_qwk"] = tm.get("qwk", float("nan"))
        row[f"{prefix}_{trait}_rmse"] = tm.get("rmse", float("nan"))
    return row



def build_mean_trait_qwk_across_repeats(df, trait_cols, score_column_prefix="test"):
    if df.empty:
        return pd.DataFrame(columns=["heldout_prompt", "fewshot_k", "trait", "mean_qwk", "std_qwk", "num_repeats"])

    rows = []
    grouped = df.groupby(["heldout_prompt", "fewshot_k"], dropna=False)
    for (heldout_prompt, fewshot_k), g in grouped:
        for trait in trait_cols:
            col = f"{score_column_prefix}_{trait}_qwk"
            if col not in g.columns:
                continue
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            rows.append(
                {
                    "heldout_prompt": heldout_prompt,
                    "fewshot_k": fewshot_k,
                    "trait": trait,
                    "mean_qwk": float(vals.mean()) if len(vals) else float("nan"),
                    "std_qwk": float(vals.std(ddof=0)) if len(vals) else float("nan"),
                    "num_repeats": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)





def build_test_qwk_wide_row(
    stage,
    metrics,
    trait_cols,
    heldout_prompt,
    seed,
    fewshot_k=None,
    repeat_name=None,
    model_label=None,
):
    """Create one wide QWK-only row from a test metrics dict."""
    row = {
        "stage": stage,
        "model_label": model_label if model_label is not None else stage,
        "heldout_prompt": heldout_prompt,
        "seed": int(seed) if seed is not None else None,
        "repeat_name": repeat_name if repeat_name is not None else (f"seed_{seed}" if seed is not None else None),
        "fewshot_k": fewshot_k,
        "test_mean_qwk": metrics.get("mean_qwk", float("nan")),
    }
    for trait in trait_cols:
        tm = metrics.get("trait_metrics", {}).get(trait, {})
        row[f"test_{trait}_n"] = tm.get("n", 0)
        row[f"test_{trait}_qwk"] = tm.get("qwk", float("nan"))
    return row


def build_test_trait_qwk_rows(
    stage,
    metrics,
    trait_cols,
    heldout_prompt,
    seed,
    fewshot_k=None,
    repeat_name=None,
    model_label=None,
):
    """Create long-format trait-wise QWK rows from a test metrics dict."""
    rows = []
    for trait in trait_cols:
        tm = metrics.get("trait_metrics", {}).get(trait, {})
        rows.append(
            {
                "stage": stage,
                "model_label": model_label if model_label is not None else stage,
                "heldout_prompt": heldout_prompt,
                "seed": int(seed) if seed is not None else None,
                "repeat_name": repeat_name if repeat_name is not None else (f"seed_{seed}" if seed is not None else None),
                "fewshot_k": fewshot_k,
                "trait": trait,
                "n": tm.get("n", 0),
                "qwk": tm.get("qwk", float("nan")),
            }
        )
    return rows


def build_mean_trait_qwk_from_long(df, group_cols):
    """Average trait-wise QWK across repeats from long-format rows."""
    out_cols = list(group_cols) + ["trait", "mean_qwk", "std_qwk", "num_repeats"]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    rows = []
    for key, g in df.groupby(list(group_cols) + ["trait"], dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        vals = pd.to_numeric(g["qwk"], errors="coerce").dropna()
        row = {col: key[i] for i, col in enumerate(list(group_cols) + ["trait"])}
        row.update(
            {
                "mean_qwk": float(vals.mean()) if len(vals) else float("nan"),
                "std_qwk": float(vals.std(ddof=0)) if len(vals) else float("nan"),
                "num_repeats": int(len(vals)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=out_cols)


def build_mean_qwk_from_wide(df, group_cols):
    """Average test mean QWK across repeats from wide-format rows."""
    out_cols = list(group_cols) + ["mean_test_mean_qwk", "std_test_mean_qwk", "num_repeats"]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    rows = []
    for key, g in df.groupby(list(group_cols), dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        vals = pd.to_numeric(g["test_mean_qwk"], errors="coerce").dropna()
        row = {col: key[i] for i, col in enumerate(group_cols)}
        row.update(
            {
                "mean_test_mean_qwk": float(vals.mean()) if len(vals) else float("nan"),
                "std_test_mean_qwk": float(vals.std(ddof=0)) if len(vals) else float("nan"),
                "num_repeats": int(len(vals)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=out_cols)


def save_csv_and_manifest(df, path, manifest):
    """Save a DataFrame and append basic file information to the manifest."""
    df.to_csv(path, index=False)
    manifest.append(
        {
            "file": os.path.basename(path),
            "path": path,
            "rows": int(len(df)),
            "columns": list(df.columns),
        }
    )

def train_one_run(
    model,
    train_loader,
    dev_loader,
    dev_dataset,
    trait_cols,
    score_ranges,
    global_trait_fallback,
    device,
    args,
    run_dir,
):
    mark_only_lora_and_head_trainable(model)
    param_counts = count_parameters(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_update_steps = max(1, math.ceil(len(train_loader) / args.grad_accum_steps) * args.num_epochs)
    warmup_steps = int(total_update_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    amp_enabled, autocast_device, autocast_dtype = amp_context(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_dev_qwk = -1e9
    best_epoch = -1
    early_stop_counter = 0
    best_ckpt_path = os.path.join(run_dir, "best_lora_model.pt")
    history = []

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        num_steps = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.num_epochs}", leave=False)

        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            label_mask = batch["label_mask"].to(device)

            with torch.autocast(device_type=autocast_device, dtype=autocast_dtype, enabled=amp_enabled):
                preds = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = masked_regression_loss(
                    preds=preds,
                    targets=labels,
                    mask=label_mask,
                    loss_type=args.loss_type,
                    huber_delta=args.huber_delta,
                )
                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            running_loss += loss.item() * args.grad_accum_steps
            num_steps += 1
            progress.set_postfix(loss=f"{running_loss / max(num_steps, 1):.4f}")

        train_loss = running_loss / max(num_steps, 1)
        dev_metrics = evaluate(
            model=model,
            dataloader=dev_loader,
            dataset=dev_dataset,
            trait_cols=trait_cols,
            score_ranges=score_ranges,
            global_trait_fallback=global_trait_fallback,
            device=device,
            round_step=args.round_step,
            loss_type=args.loss_type,
            huber_delta=args.huber_delta,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_mean_qwk": dev_metrics["mean_qwk"],
            "dev_mean_rmse": dev_metrics["mean_rmse"],
        })

        dev_qwk = dev_metrics["mean_qwk"]
        improved = not math.isnan(dev_qwk) and dev_qwk > best_dev_qwk

        if improved:
            best_dev_qwk = dev_qwk
            best_epoch = epoch
            early_stop_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_dev_mean_qwk": best_dev_qwk,
                    "trait_cols": trait_cols,
                    "param_counts": param_counts,
                    "lora_config": {
                        "r": args.lora_r,
                        "alpha": args.lora_alpha,
                        "dropout": args.lora_dropout,
                        "target_modules": [x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
                        "bias": args.lora_bias,
                        "use_rslora": args.use_rslora,
                        "use_dora": args.use_dora,
                    },
                },
                best_ckpt_path,
            )
        else:
            early_stop_counter += 1

        if early_stop_counter >= args.patience:
            break

    if os.path.exists(best_ckpt_path):
        best_state = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_state["model_state_dict"], strict=True)

    return model, history, best_epoch, best_dev_qwk, param_counts




def build_30_run_plan(base_seeds, split_seeds, adaptation_seed, repeat_adaptation_seed):
    """Build 25 crossed base/split runs plus 5 diagonal repeats.

    Runs 1-25 use every base_seed x split_seed combination once with
    adaptation_seed. Runs 26-30 repeat the five diagonal combinations
    (B12,S12), ..., using repeat_adaptation_seed.
    """
    if len(base_seeds) != 5 or len(split_seeds) != 5:
        raise ValueError(
            "This 30-run design requires exactly 5 base seeds and 5 split seeds "
            f"(got {len(base_seeds)} base seeds and {len(split_seeds)} split seeds)."
        )

    if list(base_seeds) != list(split_seeds):
        raise ValueError(
            "For runs 26-30, the requested repeated pairs are diagonal matched pairs. "
            "Therefore --base_seeds and --split_seeds must contain the same five seeds "
            "in the same order."
        )

    run_plan = []
    run_id = 1

    # Runs 1-25: complete 5 x 5 crossing.
    for base_seed in base_seeds:
        for split_seed in split_seeds:
            run_plan.append(
                {
                    "run_id": run_id,
                    "base_seed": int(base_seed),
                    "split_seed": int(split_seed),
                    "adaptation_seed": int(adaptation_seed),
                    "is_repeat": False,
                }
            )
            run_id += 1

    # Runs 26-30: repeat the five matched diagonal pairs with a new
    # adaptation-training seed.
    for base_seed, split_seed in zip(base_seeds, split_seeds):
        run_plan.append(
            {
                "run_id": run_id,
                "base_seed": int(base_seed),
                "split_seed": int(split_seed),
                "adaptation_seed": int(repeat_adaptation_seed),
                "is_repeat": True,
            }
        )
        run_id += 1

    return run_plan


def resolve_template_path(root: str, template: str, heldout_prompt: str, seed: int) -> str:
    """Resolve a path template under a root directory."""
    rel_path = template.format(heldout_prompt=heldout_prompt, seed=seed)
    return os.path.join(root, rel_path)


def read_training_config(base_ckpt_dir: str) -> dict:
    """Read base checkpoint training_config.json when available."""
    config_path = os.path.join(base_ckpt_dir, "training_config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_base_checkpoint_matches_seed(base_ckpt_dir: str, heldout_prompt: str, base_seed: int, strict: bool) -> None:
    """Warn or fail when checkpoint metadata does not match the selected base seed/prompt."""
    cfg = read_training_config(base_ckpt_dir)
    if not cfg:
        return

    messages = []
    recorded_seed = cfg.get("seed")
    recorded_prompt = cfg.get("heldout_prompt")

    if recorded_seed is not None and int(recorded_seed) != int(base_seed):
        messages.append(f"expected base seed {base_seed}, checkpoint seed is {recorded_seed}")

    if recorded_prompt is not None and normalize_prompt_id(recorded_prompt) != normalize_prompt_id(heldout_prompt):
        messages.append(f"expected heldout prompt {heldout_prompt}, checkpoint prompt is {recorded_prompt}")

    if messages:
        msg = f"Base checkpoint metadata mismatch at {base_ckpt_dir}: " + "; ".join(messages)
        if strict:
            raise ValueError(msg)
        print("WARNING:", msg, flush=True)


def main():
    args = parse_args()
    ensure_dir(args.output_root)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    full_df = pd.read_csv(args.data_path, sep=args.sep)
    full_df[args.prompt_col] = full_df[args.prompt_col].apply(normalize_prompt_id)
    for trait in TRAIT_COLUMNS:
        if trait in full_df.columns:
            full_df[trait] = pd.to_numeric(full_df[trait], errors="coerce")

    all_prompts = sorted(full_df[args.prompt_col].astype(str).unique().tolist())
    heldout_prompts = parse_prompt_list(args.heldout_prompts, all_prompts)
    fewshot_sizes = sorted(parse_int_list(args.fewshot_sizes))
    base_seeds = parse_int_list(args.base_seeds)
    split_seeds = parse_int_list(args.split_seeds)
    run_plan = build_30_run_plan(
        base_seeds=base_seeds,
        split_seeds=split_seeds,
        adaptation_seed=args.seed,
        repeat_adaptation_seed=args.repeat_adaptation_seed,
    )
    lora_target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]

    print(f"Held-out prompts        : {heldout_prompts}", flush=True)
    print(f"Few-shot sizes          : {fewshot_sizes}", flush=True)
    print(f"Base seeds              : {base_seeds}", flush=True)
    print(f"Split seeds             : {split_seeds}", flush=True)
    print(f"Runs 1-25 adapt seed    : {args.seed}", flush=True)
    print(f"Runs 26-30 adapt seed   : {args.repeat_adaptation_seed}", flush=True)
    print(f"Base template           : {args.base_checkpoint_template}", flush=True)
    print(f"Split seed dir template : {args.split_seed_dir_template}", flush=True)
    print("30-run schedule:", flush=True)
    for run_cfg in run_plan:
        print(
            f"  run_{run_cfg['run_id']:02d}: "
            f"B{run_cfg['base_seed']} S{run_cfg['split_seed']} "
            f"A{run_cfg['adaptation_seed']}"
            f"{' [repeat]' if run_cfg['is_repeat'] else ''}",
            flush=True,
        )

    prompt_text_map = build_prompt_text_map_with_prompt_id(all_prompts)
    score_ranges = build_score_ranges_from_hardcoded()
    global_trait_fallback = build_global_trait_fallback(full_df, TRAIT_COLUMNS)

    summary_rows = []
    repeat_test_rows = []

    # QWK-only test result collections. These are saved together under
    # <output_root>/<qwk_results_dirname>/ for easy copying.
    qwk_results_dir = os.path.join(args.output_root, args.qwk_results_dirname)
    ensure_dir(qwk_results_dir)
    qwk_manifest = []
    zero_shot_qwk_rows = []
    zero_shot_trait_qwk_rows = []
    lora_test_qwk_rows = []
    lora_test_trait_qwk_rows = []

    for heldout_prompt in heldout_prompts:
        split_prompt_dir = os.path.join(args.split_root, f"heldout_{heldout_prompt}")
        test_path = os.path.join(split_prompt_dir, args.test_filename)

        if not os.path.isdir(split_prompt_dir):
            print(f"Skipping heldout={heldout_prompt}: split dir not found -> {split_prompt_dir}", flush=True)
            continue
        if not os.path.exists(test_path):
            print(f"Skipping heldout={heldout_prompt}: fixed test file not found -> {test_path}", flush=True)
            continue

        test_df = pd.read_csv(test_path, sep="\t")

        # --------------------------------------------------------------
        # Zero-shot evaluation remains one evaluation per BASE model.
        # Crossing/repeating split seeds does not create a new zero-shot model,
        # so evaluating it 30 times would only duplicate identical predictions.
        # --------------------------------------------------------------
        zero_shot_root = os.path.join(args.output_root, f"heldout_{heldout_prompt}", "zero_shot")
        ensure_dir(zero_shot_root)

        for base_seed in base_seeds:
            base_seed = int(base_seed)
            base_ckpt_dir = resolve_template_path(
                root=args.base_root,
                template=args.base_checkpoint_template,
                heldout_prompt=heldout_prompt,
                seed=base_seed,
            )

            if not os.path.isdir(base_ckpt_dir):
                print(
                    f"Skipping zero-shot | heldout={heldout_prompt} | base_seed={base_seed}: "
                    f"checkpoint not found -> {base_ckpt_dir}",
                    flush=True,
                )
                continue

            check_base_checkpoint_matches_seed(
                base_ckpt_dir=base_ckpt_dir,
                heldout_prompt=heldout_prompt,
                base_seed=base_seed,
                strict=args.strict_seed_match,
            )

            tokenizer = AutoTokenizer.from_pretrained(base_ckpt_dir, use_fast=True)
            test_dataset = AESDataset(
                df=test_df,
                tokenizer=tokenizer,
                trait_cols=TRAIT_COLUMNS,
                prompt_col=args.prompt_col,
                text_col=args.text_col,
                prompt_text_map=prompt_text_map,
                score_ranges=score_ranges,
                global_trait_fallback=global_trait_fallback,
                max_length=args.max_length,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )

            zero_out_dir = os.path.join(zero_shot_root, f"base_seed_{base_seed}")
            ensure_dir(zero_out_dir)

            set_seed(base_seed)
            zero_model, zero_trait_cols, _ = load_base_checkpoint_into_model(
                base_ckpt_dir=base_ckpt_dir,
                device=device,
                dropout_override=args.dropout_override,
            )
            zero_model.to(device)
            zero_shot_test = evaluate(
                model=zero_model,
                dataloader=test_loader,
                dataset=test_dataset,
                trait_cols=zero_trait_cols,
                score_ranges=score_ranges,
                global_trait_fallback=global_trait_fallback,
                device=device,
                round_step=args.round_step,
                loss_type=args.loss_type,
                huber_delta=args.huber_delta,
            )
            save_json(zero_shot_test, os.path.join(zero_out_dir, "zero_shot_test_metrics.json"))

            zero_wide_row = build_test_qwk_wide_row(
                stage="zero_shot",
                metrics=zero_shot_test,
                trait_cols=zero_trait_cols,
                heldout_prompt=heldout_prompt,
                seed=base_seed,
                fewshot_k=0,
                repeat_name=f"base_seed_{base_seed}",
                model_label="base_zero_shot",
            )
            zero_wide_row.update(
                {
                    "base_seed": base_seed,
                    "split_seed": None,
                    "adaptation_seed": None,
                    "run_id": None,
                    "is_repeat": False,
                }
            )
            zero_shot_qwk_rows.append(zero_wide_row)

            zero_long_rows = build_test_trait_qwk_rows(
                stage="zero_shot",
                metrics=zero_shot_test,
                trait_cols=zero_trait_cols,
                heldout_prompt=heldout_prompt,
                seed=base_seed,
                fewshot_k=0,
                repeat_name=f"base_seed_{base_seed}",
                model_label="base_zero_shot",
            )
            for row in zero_long_rows:
                row.update(
                    {
                        "base_seed": base_seed,
                        "split_seed": None,
                        "adaptation_seed": None,
                        "run_id": None,
                        "is_repeat": False,
                    }
                )
            zero_shot_trait_qwk_rows.extend(zero_long_rows)

            print(
                format_metrics_for_print(
                    f"Zero-shot test | heldout={heldout_prompt} | base_seed={base_seed}",
                    zero_shot_test,
                ),
                flush=True,
            )
            del zero_model, test_loader, test_dataset
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --------------------------------------------------------------
        # 30 LoRA few-shot configurations:
        #   runs 1-25 = complete base_seed x split_seed crossing
        #   runs 26-30 = diagonal repeats with a different adaptation seed
        # --------------------------------------------------------------
        for run_cfg in run_plan:
            run_id = int(run_cfg["run_id"])
            base_seed = int(run_cfg["base_seed"])
            split_seed = int(run_cfg["split_seed"])
            adaptation_seed = int(run_cfg["adaptation_seed"])
            is_repeat = bool(run_cfg["is_repeat"])
            run_name = f"run_{run_id:02d}_B{base_seed}_S{split_seed}_A{adaptation_seed}"

            split_seed_dir = resolve_template_path(
                root=split_prompt_dir,
                template=args.split_seed_dir_template,
                heldout_prompt=heldout_prompt,
                seed=split_seed,
            )
            base_ckpt_dir = resolve_template_path(
                root=args.base_root,
                template=args.base_checkpoint_template,
                heldout_prompt=heldout_prompt,
                seed=base_seed,
            )

            if not os.path.isdir(split_seed_dir):
                print(
                    f"Skipping heldout={heldout_prompt} | {run_name}: "
                    f"split seed dir not found -> {split_seed_dir}",
                    flush=True,
                )
                continue
            if not os.path.isdir(base_ckpt_dir):
                print(
                    f"Skipping heldout={heldout_prompt} | {run_name}: "
                    f"base checkpoint dir not found -> {base_ckpt_dir}",
                    flush=True,
                )
                continue

            check_base_checkpoint_matches_seed(
                base_ckpt_dir=base_ckpt_dir,
                heldout_prompt=heldout_prompt,
                base_seed=base_seed,
                strict=args.strict_seed_match,
            )

            print("\n" + "=" * 100, flush=True)
            print(
                f"LoRA adaptation | heldout={heldout_prompt} | run={run_id:02d} | "
                f"base_seed={base_seed} | split_seed={split_seed} | "
                f"adaptation_seed={adaptation_seed} | repeat={is_repeat}",
                flush=True,
            )
            print(f"Using base checkpoint: {base_ckpt_dir}", flush=True)
            print(f"Using split folder   : {split_seed_dir}", flush=True)
            print(f"Using fixed test file: {test_path}", flush=True)
            print("=" * 100, flush=True)

            tokenizer = AutoTokenizer.from_pretrained(base_ckpt_dir, use_fast=True)

            test_dataset = AESDataset(
                df=test_df,
                tokenizer=tokenizer,
                trait_cols=TRAIT_COLUMNS,
                prompt_col=args.prompt_col,
                text_col=args.text_col,
                prompt_text_map=prompt_text_map,
                score_ranges=score_ranges,
                global_trait_fallback=global_trait_fallback,
                max_length=args.max_length,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )

            run_out_dir = os.path.join(
                args.output_root,
                f"heldout_{heldout_prompt}",
                run_name,
            )
            ensure_dir(run_out_dir)

            for k in fewshot_sizes:
                train_path = os.path.join(split_seed_dir, f"fewshot_{k}.tsv")
                dev_path = os.path.join(split_seed_dir, f"dev_{k}.tsv")

                if not os.path.exists(train_path):
                    print(
                        f"Skipping heldout={heldout_prompt} | {run_name} | k={k}: "
                        f"train split not found -> {train_path}",
                        flush=True,
                    )
                    continue
                if not os.path.exists(dev_path):
                    print(
                        f"Skipping heldout={heldout_prompt} | {run_name} | k={k}: "
                        f"dev split not found -> {dev_path}",
                        flush=True,
                    )
                    continue

                # Only the adaptation-training seed controls LoRA initialization,
                # shuffled training order, dropout, and other adaptation RNG.
                set_seed(adaptation_seed)
                train_generator = torch.Generator()
                train_generator.manual_seed(adaptation_seed)

                train_df = pd.read_csv(train_path, sep="\t")
                dev_df = pd.read_csv(dev_path, sep="\t")

                if len(train_df) == 0:
                    print(f"Skipping heldout={heldout_prompt} | {run_name} | k={k}: empty train split", flush=True)
                    continue
                if len(dev_df) == 0:
                    print(f"Skipping heldout={heldout_prompt} | {run_name} | k={k}: empty dev split", flush=True)
                    continue

                train_dataset = AESDataset(
                    df=train_df,
                    tokenizer=tokenizer,
                    trait_cols=TRAIT_COLUMNS,
                    prompt_col=args.prompt_col,
                    text_col=args.text_col,
                    prompt_text_map=prompt_text_map,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    max_length=args.max_length,
                )
                dev_dataset = AESDataset(
                    df=dev_df,
                    tokenizer=tokenizer,
                    trait_cols=TRAIT_COLUMNS,
                    prompt_col=args.prompt_col,
                    text_col=args.text_col,
                    prompt_text_map=prompt_text_map,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    max_length=args.max_length,
                )

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    generator=train_generator,
                    num_workers=args.num_workers,
                    pin_memory=True,
                )
                dev_loader = DataLoader(
                    dev_dataset,
                    batch_size=args.eval_batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=True,
                )

                # MODEL ARCHITECTURE / LoRA APPLICATION: unchanged.
                model, trait_cols, _ = load_base_checkpoint_into_model(
                    base_ckpt_dir=base_ckpt_dir,
                    device=device,
                    dropout_override=args.dropout_override,
                )
                model = apply_lora_to_encoder(
                    model=model,
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    target_modules=lora_target_modules,
                    bias=args.lora_bias,
                    use_rslora=args.use_rslora,
                    use_dora=args.use_dora,
                )
                model.to(device)

                run_dir = os.path.join(run_out_dir, f"k_{k}")
                ensure_dir(run_dir)

                model, history, best_epoch, best_dev_qwk, param_counts = train_one_run(
                    model=model,
                    train_loader=train_loader,
                    dev_loader=dev_loader,
                    dev_dataset=dev_dataset,
                    trait_cols=trait_cols,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    device=device,
                    args=args,
                    run_dir=run_dir,
                )

                final_dev = evaluate(
                    model=model,
                    dataloader=dev_loader,
                    dataset=dev_dataset,
                    trait_cols=trait_cols,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    device=device,
                    round_step=args.round_step,
                    loss_type=args.loss_type,
                    huber_delta=args.huber_delta,
                )
                final_test = evaluate(
                    model=model,
                    dataloader=test_loader,
                    dataset=test_dataset,
                    trait_cols=trait_cols,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    device=device,
                    round_step=args.round_step,
                    loss_type=args.loss_type,
                    huber_delta=args.huber_delta,
                )

                final_dev_predictions = predict_to_dataframe(
                    model=model,
                    dataloader=dev_loader,
                    dataset=dev_dataset,
                    original_df=dev_df,
                    trait_cols=trait_cols,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    device=device,
                    round_step=args.round_step,
                    id_col=args.id_col,
                    prompt_col=args.prompt_col,
                    text_col=args.text_col,
                )
                final_test_predictions = predict_to_dataframe(
                    model=model,
                    dataloader=test_loader,
                    dataset=test_dataset,
                    original_df=test_df,
                    trait_cols=trait_cols,
                    score_ranges=score_ranges,
                    global_trait_fallback=global_trait_fallback,
                    device=device,
                    round_step=args.round_step,
                    id_col=args.id_col,
                    prompt_col=args.prompt_col,
                    text_col=args.text_col,
                )

                save_json({"history": history}, os.path.join(run_dir, "training_history.json"))
                save_json(final_dev, os.path.join(run_dir, "final_dev_metrics.json"))
                save_json(final_test, os.path.join(run_dir, "final_test_metrics.json"))
                final_dev_predictions.to_csv(os.path.join(run_dir, "final_dev_predictions.csv"), index=False)
                final_test_predictions.to_csv(os.path.join(run_dir, "final_test_predictions.csv"), index=False)
                save_json(
                    {
                        "run_id": run_id,
                        "run_name": run_name,
                        "heldout_prompt": heldout_prompt,
                        "base_seed": base_seed,
                        "split_seed": split_seed,
                        "adaptation_seed": adaptation_seed,
                        "is_repeat": is_repeat,
                        "fewshot_k": k,
                        "best_epoch": best_epoch,
                        "best_dev_mean_qwk": best_dev_qwk,
                        "base_checkpoint_dir": base_ckpt_dir,
                        "split_seed_dir": split_seed_dir,
                        "train_path": train_path,
                        "dev_path": dev_path,
                        "test_path": test_path,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "lora_dropout": args.lora_dropout,
                        "lora_target_modules": lora_target_modules,
                        "lora_bias": args.lora_bias,
                        "essay_prompt_includes_prompt_id": True,
                        "param_counts": param_counts,
                        "train_n": len(train_df),
                        "dev_n": len(dev_df),
                        "test_n": len(test_df),
                        "use_dora": args.use_dora,
                        "use_rslora": args.use_rslora,
                    },
                    os.path.join(run_dir, "run_config.json"),
                )

                print(
                    f"\nLoRA | heldout={heldout_prompt} | run={run_id:02d} | "
                    f"B={base_seed} | S={split_seed} | A={adaptation_seed} | k={k}",
                    flush=True,
                )
                print(f"Trainable params: {param_counts['trainable']:,} / {param_counts['total']:,}", flush=True)
                print(format_metrics_for_print("Final dev", final_dev), flush=True)
                print(format_metrics_for_print("Final test", final_test), flush=True)

                base_row = {
                    "run_id": run_id,
                    "run_name": run_name,
                    "heldout_prompt": heldout_prompt,
                    "base_seed": base_seed,
                    "split_seed": split_seed,
                    "adaptation_seed": adaptation_seed,
                    "is_repeat": is_repeat,
                    "fewshot_k": k,
                    "train_n": len(train_df),
                    "dev_n": len(dev_df),
                    "test_n": len(test_df),
                    "best_epoch": best_epoch,
                    "best_dev_mean_qwk": best_dev_qwk,
                    "final_dev_mean_qwk": final_dev["mean_qwk"],
                    "final_dev_mean_rmse": final_dev["mean_rmse"],
                    "final_test_mean_qwk": final_test["mean_qwk"],
                    "final_test_mean_rmse": final_test["mean_rmse"],
                    "trainable_params": param_counts["trainable"],
                    "total_params": param_counts["total"],
                    "base_checkpoint_dir": base_ckpt_dir,
                    "split_seed_dir": split_seed_dir,
                }
                base_row.update(flatten_trait_metrics("dev", final_dev["trait_metrics"], trait_cols))
                base_row.update(flatten_trait_metrics("test", final_test["trait_metrics"], trait_cols))

                summary_rows.append(base_row)
                repeat_test_rows.append(base_row.copy())

                qwk_wide_row = build_test_qwk_wide_row(
                    stage="lora_adapted",
                    metrics=final_test,
                    trait_cols=trait_cols,
                    heldout_prompt=heldout_prompt,
                    seed=adaptation_seed,
                    fewshot_k=k,
                    repeat_name=run_name,
                    model_label=f"lora_k_{k}",
                )
                qwk_wide_row.update(
                    {
                        "run_id": run_id,
                        "base_seed": base_seed,
                        "split_seed": split_seed,
                        "adaptation_seed": adaptation_seed,
                        "is_repeat": is_repeat,
                    }
                )
                lora_test_qwk_rows.append(qwk_wide_row)

                qwk_long_rows = build_test_trait_qwk_rows(
                    stage="lora_adapted",
                    metrics=final_test,
                    trait_cols=trait_cols,
                    heldout_prompt=heldout_prompt,
                    seed=adaptation_seed,
                    fewshot_k=k,
                    repeat_name=run_name,
                    model_label=f"lora_k_{k}",
                )
                for row in qwk_long_rows:
                    row.update(
                        {
                            "run_id": run_id,
                            "base_seed": base_seed,
                            "split_seed": split_seed,
                            "adaptation_seed": adaptation_seed,
                            "is_repeat": is_repeat,
                        }
                    )
                lora_test_trait_qwk_rows.extend(qwk_long_rows)

                # Release the per-k adapted model before loading the next one.
                del model, train_loader, dev_loader, train_dataset, dev_dataset
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del test_loader, test_dataset
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(args.output_root, "lora_summary.csv"), index=False)

    if repeat_test_rows:
        repeat_test_df = pd.DataFrame(repeat_test_rows)
        repeat_test_df.to_csv(os.path.join(args.output_root, "lora_repeat_test_results.csv"), index=False)

        # Backward-compatible copy of the adapted-model trait QWK average.
        mean_trait_qwk_df = build_mean_trait_qwk_across_repeats(
            repeat_test_df,
            trait_cols=TRAIT_COLUMNS,
            score_column_prefix="test",
        )
        mean_trait_qwk_df.to_csv(
            os.path.join(args.output_root, "lora_mean_trait_qwk_across_repeats.csv"),
            index=False,
        )

    # ------------------------------------------------------------------
    # QWK-only root-folder reports. These contain only test QWK summaries
    # so they can be copied without model checkpoints or prediction files.
    # ------------------------------------------------------------------
    zero_wide_df = pd.DataFrame(zero_shot_qwk_rows)
    zero_trait_df = pd.DataFrame(zero_shot_trait_qwk_rows)
    lora_wide_df = pd.DataFrame(lora_test_qwk_rows)
    lora_trait_df = pd.DataFrame(lora_test_trait_qwk_rows)

    all_wide_df = pd.concat([zero_wide_df, lora_wide_df], ignore_index=True, sort=False)
    all_trait_df = pd.concat([zero_trait_df, lora_trait_df], ignore_index=True, sort=False)

    save_csv_and_manifest(
        zero_wide_df,
        os.path.join(qwk_results_dir, "zero_shot_test_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        zero_trait_df,
        os.path.join(qwk_results_dir, "zero_shot_test_trait_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        build_mean_trait_qwk_from_long(zero_trait_df, group_cols=["stage", "heldout_prompt"]),
        os.path.join(qwk_results_dir, "zero_shot_test_mean_trait_qwk_across_repeats.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        build_mean_qwk_from_wide(zero_wide_df, group_cols=["stage", "heldout_prompt"]),
        os.path.join(qwk_results_dir, "zero_shot_test_mean_qwk_across_repeats.csv"),
        qwk_manifest,
    )

    save_csv_and_manifest(
        lora_wide_df,
        os.path.join(qwk_results_dir, "lora_test_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        lora_trait_df,
        os.path.join(qwk_results_dir, "lora_test_trait_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        build_mean_trait_qwk_from_long(lora_trait_df, group_cols=["stage", "heldout_prompt", "fewshot_k"]),
        os.path.join(qwk_results_dir, "lora_test_mean_trait_qwk_across_repeats.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        build_mean_qwk_from_wide(lora_wide_df, group_cols=["stage", "heldout_prompt", "fewshot_k"]),
        os.path.join(qwk_results_dir, "lora_test_mean_qwk_across_repeats.csv"),
        qwk_manifest,
    )

    save_csv_and_manifest(
        all_wide_df,
        os.path.join(qwk_results_dir, "all_test_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        all_trait_df,
        os.path.join(qwk_results_dir, "all_test_trait_qwk_by_repeat.csv"),
        qwk_manifest,
    )
    save_csv_and_manifest(
        build_mean_trait_qwk_from_long(all_trait_df, group_cols=["stage", "heldout_prompt", "fewshot_k"]),
        os.path.join(qwk_results_dir, "all_test_mean_trait_qwk_across_repeats.csv"),
        qwk_manifest,
    )

    save_json({"qwk_result_files": qwk_manifest}, os.path.join(qwk_results_dir, "qwk_files_manifest.json"))
    print(f"\nSaved QWK-only test result files to: {qwk_results_dir}", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
