import os
import math
import argparse
import copy

import pandas as pd
from tqdm.auto import tqdm

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import sys
from pathlib import Path

PARENT_DIR = str(Path(__file__).resolve().parents[1])
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from utils import (
    MODEL_NAME,
    TRAIT_COLUMNS,
    set_seed,
    ensure_dir,
    save_json,
    normalize_prompt_id,
    build_prompt_text_map,
    build_score_ranges_from_hardcoded,
    build_global_trait_fallback,
    split_source_by_prompt,
    AESDataset,
    MultiTraitAESModel,
    masked_regression_loss,
    evaluate,
    format_metrics_for_print,
)


print("Libraries imported successfully.", flush=True)


def parse_int_list(value: str):
    """Parse a comma-separated list of integers, e.g. '12,22,32'."""
    if value is None or str(value).strip() == "":
        return []
    seeds = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        seeds.append(int(part))
    return seeds


def resolve_seed_output_dir(output_dir: str, heldout_prompt: str, seed: int, seed_subdir_template: str) -> str:
    """
    Resolve the output directory for one seed.

    If --output_dir contains {seed} and/or {heldout_prompt}, it is treated as a full template.
    Otherwise, the script saves under: output_dir/seed_<seed>.
    """
    has_placeholder = ("{seed}" in output_dir) or ("{heldout_prompt}" in output_dir)
    if has_placeholder:
        return output_dir.format(heldout_prompt=heldout_prompt, seed=seed)

    seed_subdir = seed_subdir_template.format(heldout_prompt=heldout_prompt, seed=seed)
    return os.path.join(output_dir, seed_subdir)


def build_prompt_text_map_with_prompt_id(prompt_ids):
    """Build essay-side prompt texts with an explicit prompt ID prefix.

    AESDataset uses this map as the first text sequence paired with the essay.
    This keeps the same model architecture and only changes the text content
    passed to the existing essay encoder input.
    """
    base_prompt_text_map = build_prompt_text_map()
    prompt_text_map = {}

    for raw_pid, raw_text in base_prompt_text_map.items():
        pid = normalize_prompt_id(raw_pid)
        prompt_text = str(raw_text).strip()
        if prompt_text:
            prompt_text_map[pid] = f"Prompt ID: {pid}. {prompt_text}"
        else:
            prompt_text_map[pid] = f"Prompt ID: {pid}."

    # Make sure every prompt found in the dataset has an explicit prompt-ID text,
    # even if it is not present in the hardcoded prompt text map.
    for raw_pid in prompt_ids:
        pid = normalize_prompt_id(raw_pid)
        if pid not in prompt_text_map:
            prompt_text_map[pid] = f"Prompt ID: {pid}. Prompt {pid}."

    return prompt_text_map


def parse_args():
    parser = argparse.ArgumentParser(description="Base training for prompt-shift AES across multiple seeds (training only; no zero-shot target eval)")

    parser.add_argument("--data_path", type=str, required=True, help="Path to TSV/CSV data file")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help=(
            "Root directory to save outputs. By default, each seed is saved under "
            "<output_dir>/seed_<seed>. You may also use placeholders such as "
            "outputs_base_prelim/base/heldout_{heldout_prompt}/seed_{seed}."
        ),
    )
    parser.add_argument("--sep", type=str, default="\t", help="File separator, default is tab")

    parser.add_argument("--heldout_prompt", type=str, required=True, help="Prompt ID to hold out")
    parser.add_argument("--prompt_col", type=str, default="essay_set")
    parser.add_argument("--text_col", type=str, default="essay")
    parser.add_argument("--id_col", type=str, default="essay_id")

    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42, help="Single-seed fallback if --seeds is empty")
    parser.add_argument(
        "--seeds",
        type=str,
        default="12,22,32,42,52",
        help="Comma-separated base seeds to train sequentially, e.g. '12,22,32,42,52'.",
    )
    parser.add_argument(
        "--seed_subdir_template",
        type=str,
        default="seed_{seed}",
        help="Subfolder name used when --output_dir has no {seed} placeholder.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip a seed if its best_checkpoint/best_model.pt already exists.",
    )

    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument("--loss_type", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument(
        "--round_step",
        type=float,
        default=1.0,
        help="Step for rounding scores during QWK eval, e.g. 1.0 or 0.5",
    )

    parser.add_argument("--save_split_files", action="store_true")
    return parser.parse_args()


def make_grad_scaler(amp_enabled: bool):
    """Compatible GradScaler creation across PyTorch versions."""
    try:
        return torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except TypeError:
        return torch.amp.GradScaler(enabled=amp_enabled)


def save_checkpoint(
    output_dir: str,
    model: torch.nn.Module,
    tokenizer,
    args,
    trait_cols,
    score_ranges,
    prompt_text_map,
    train_metrics,
    dev_metrics,
):
    ensure_dir(output_dir)

    ckpt = {
        "model_state_dict": model.state_dict(),
        "model_name": MODEL_NAME,
        "trait_cols": trait_cols,
        "dropout": args.dropout,
        "max_length": args.max_length,
        "loss_type": args.loss_type,
        "huber_delta": args.huber_delta,
        "heldout_prompt": args.heldout_prompt,
        "seed": args.seed,
    }
    torch.save(ckpt, os.path.join(output_dir, "best_model.pt"))

    tokenizer.save_pretrained(output_dir)
    model.encoder.config.save_pretrained(output_dir)

    save_json(score_ranges, os.path.join(output_dir, "score_ranges.json"))
    save_json(prompt_text_map, os.path.join(output_dir, "prompt_texts.json"))
    save_json(
        {
            "model_name": MODEL_NAME,
            "heldout_prompt": args.heldout_prompt,
            "trait_cols": trait_cols,
            "prompt_col": args.prompt_col,
            "text_col": args.text_col,
            "id_col": args.id_col,
            "max_length": args.max_length,
            "loss_type": args.loss_type,
            "huber_delta": args.huber_delta,
            "round_step": args.round_step,
            "dev_ratio": args.dev_ratio,
            "seed": args.seed,
            "output_dir": args.output_dir,
            "essay_prompt_includes_prompt_id": True,
        },
        os.path.join(output_dir, "training_config.json"),
    )

    save_json(train_metrics, os.path.join(output_dir, "last_train_metrics.json"))
    save_json(dev_metrics, os.path.join(output_dir, "best_dev_metrics.json"))


def run_one_seed(args, seed: int):
    run_args = copy.copy(args)
    run_args.seed = int(seed)

    heldout_prompt = normalize_prompt_id(run_args.heldout_prompt)
    run_args.heldout_prompt = heldout_prompt
    run_args.output_dir = resolve_seed_output_dir(
        output_dir=args.output_dir,
        heldout_prompt=heldout_prompt,
        seed=run_args.seed,
        seed_subdir_template=args.seed_subdir_template,
    )

    best_ckpt_path = os.path.join(run_args.output_dir, "best_checkpoint", "best_model.pt")
    if args.skip_existing and os.path.exists(best_ckpt_path):
        print(f"\nSkipping seed {run_args.seed}: existing checkpoint found at {best_ckpt_path}", flush=True)
        return {
            "seed": run_args.seed,
            "heldout_prompt": heldout_prompt,
            "output_dir": run_args.output_dir,
            "status": "skipped_existing",
        }

    print("\n" + "=" * 90, flush=True)
    print(f"Starting base training | heldout_prompt={heldout_prompt} | seed={run_args.seed}", flush=True)
    print(f"Output directory: {run_args.output_dir}", flush=True)
    print("=" * 90 + "\n", flush=True)

    ensure_dir(run_args.output_dir)
    set_seed(run_args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    df = pd.read_csv(run_args.data_path, sep=run_args.sep)
    df[run_args.prompt_col] = df[run_args.prompt_col].apply(normalize_prompt_id)

    trait_cols = TRAIT_COLUMNS
    print("Trait columns:", trait_cols, flush=True)

    for trait in trait_cols:
        if trait in df.columns:
            print(f"Converting trait column '{trait}' to numeric.")
            df[trait] = pd.to_numeric(df[trait], errors="coerce")

    all_prompts = sorted(df[run_args.prompt_col].astype(str).unique().tolist())

    if heldout_prompt not in all_prompts:
        raise ValueError(f"Held-out prompt {heldout_prompt} not found in dataset. Found: {all_prompts}")

    source_df = df[df[run_args.prompt_col] != heldout_prompt].copy().reset_index(drop=True)
    # Held-out target rows are counted for logging only. No zero-shot target evaluation is run.
    target_df = df[df[run_args.prompt_col] == heldout_prompt].copy().reset_index(drop=True)

    train_df, dev_df = split_source_by_prompt(
        df_source=source_df,
        prompt_col=run_args.prompt_col,
        dev_ratio=run_args.dev_ratio,
        seed=run_args.seed,
    )

    print(f"All prompts      : {all_prompts}", flush=True)
    print(f"Held-out prompt  : {heldout_prompt}", flush=True)
    print(f"Seed             : {run_args.seed}", flush=True)
    print(f"Source train size: {len(train_df)}", flush=True)
    print(f"Source dev size  : {len(dev_df)}", flush=True)
    print(f"Held-out size    : {len(target_df)}", flush=True)

    prompt_text_map = build_prompt_text_map_with_prompt_id(all_prompts)
    print("Essay encoder prompt text includes explicit Prompt ID prefix.", flush=True)
    score_ranges = build_score_ranges_from_hardcoded()
    global_trait_fallback = build_global_trait_fallback(df, trait_cols)

    if run_args.save_split_files:
        split_dir = os.path.join(run_args.output_dir, "splits")
        ensure_dir(split_dir)
        train_df.to_csv(os.path.join(split_dir, "source_train.tsv"), sep="\t", index=False)
        dev_df.to_csv(os.path.join(split_dir, "source_dev.tsv"), sep="\t", index=False)
        target_df.to_csv(os.path.join(split_dir, f"heldout_prompt_{heldout_prompt}.tsv"), sep="\t", index=False)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    train_dataset = AESDataset(
        df=train_df,
        tokenizer=tokenizer,
        trait_cols=trait_cols,
        prompt_col=run_args.prompt_col,
        text_col=run_args.text_col,
        prompt_text_map=prompt_text_map,
        score_ranges=score_ranges,
        global_trait_fallback=global_trait_fallback,
        max_length=run_args.max_length,
    )
    dev_dataset = AESDataset(
        df=dev_df,
        tokenizer=tokenizer,
        trait_cols=trait_cols,
        prompt_col=run_args.prompt_col,
        text_col=run_args.text_col,
        prompt_text_map=prompt_text_map,
        score_ranges=score_ranges,
        global_trait_fallback=global_trait_fallback,
        max_length=run_args.max_length,
    )
    train_generator = torch.Generator()
    train_generator.manual_seed(run_args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=run_args.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=run_args.num_workers,
        pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=run_args.eval_batch_size,
        shuffle=False,
        num_workers=run_args.num_workers,
        pin_memory=True,
    )
    model = MultiTraitAESModel(
        dropout=run_args.dropout,
        num_traits=len(trait_cols),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=run_args.lr,
        weight_decay=run_args.weight_decay,
    )

    total_update_steps = math.ceil(len(train_loader) / run_args.grad_accum_steps) * run_args.num_epochs
    warmup_steps = int(total_update_steps * run_args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    amp_enabled = torch.cuda.is_available()
    autocast_device = "cuda" if amp_enabled else "cpu"
    autocast_dtype = torch.float16 if amp_enabled else torch.bfloat16
    scaler = make_grad_scaler(amp_enabled)

    best_dev_qwk = -1e9
    best_epoch = -1
    early_stop_counter = 0
    last_train_metrics = {}

    for epoch in range(1, run_args.num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        num_steps = 0
        progress = tqdm(train_loader, desc=f"Seed {run_args.seed} | Epoch {epoch}/{run_args.num_epochs}", leave=True)

        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            label_mask = batch["label_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device) if "token_type_ids" in batch else None

            with torch.autocast(device_type=autocast_device, dtype=autocast_dtype, enabled=amp_enabled):
                preds = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                loss = masked_regression_loss(
                    preds=preds,
                    targets=labels,
                    mask=label_mask,
                    loss_type=run_args.loss_type,
                    huber_delta=run_args.huber_delta,
                )
                loss = loss / run_args.grad_accum_steps

            scaler.scale(loss).backward()

            if step % run_args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), run_args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            running_loss += loss.item() * run_args.grad_accum_steps
            num_steps += 1
            progress.set_postfix(loss=f"{running_loss / max(num_steps, 1):.4f}")

        train_loss = running_loss / max(num_steps, 1)
        last_train_metrics = {"loss": train_loss}

        dev_metrics = evaluate(
            model=model,
            dataloader=dev_loader,
            dataset=dev_dataset,
            trait_cols=trait_cols,
            score_ranges=score_ranges,
            global_trait_fallback=global_trait_fallback,
            device=device,
            round_step=run_args.round_step,
            loss_type=run_args.loss_type,
            huber_delta=run_args.huber_delta,
        )

        print()
        print(f"Seed {run_args.seed} | Epoch {epoch} finished")
        print(f"Train loss: {train_loss:.6f}")
        print(format_metrics_for_print("Source Dev", dev_metrics))
        print()

        dev_qwk = dev_metrics["mean_qwk"]
        improved = not math.isnan(dev_qwk) and dev_qwk > best_dev_qwk

        if improved:
            best_dev_qwk = dev_qwk
            best_epoch = epoch
            early_stop_counter = 0

            best_dir = os.path.join(run_args.output_dir, "best_checkpoint")
            save_checkpoint(
                output_dir=best_dir,
                model=model,
                tokenizer=tokenizer,
                args=run_args,
                trait_cols=trait_cols,
                score_ranges=score_ranges,
                prompt_text_map=prompt_text_map,
                train_metrics=last_train_metrics,
                dev_metrics=dev_metrics,
            )
            print(f"Saved new best checkpoint to: {best_dir}")
        else:
            early_stop_counter += 1
            print(f"No improvement. Early stop counter: {early_stop_counter}/{run_args.patience}")

        if early_stop_counter >= run_args.patience:
            print("Early stopping triggered.")
            break

    print(f"Best epoch: {best_epoch}")
    print(f"Best source-dev mean QWK: {best_dev_qwk:.6f}")

    best_ckpt_path = os.path.join(run_args.output_dir, "best_checkpoint", "best_model.pt")
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)

    final_dev_metrics = evaluate(
        model=model,
        dataloader=dev_loader,
        dataset=dev_dataset,
        trait_cols=trait_cols,
        score_ranges=score_ranges,
        global_trait_fallback=global_trait_fallback,
        device=device,
        round_step=run_args.round_step,
        loss_type=run_args.loss_type,
        huber_delta=run_args.huber_delta,
    )

    save_json(final_dev_metrics, os.path.join(run_args.output_dir, "final_source_dev_metrics.json"))
    print(format_metrics_for_print("Final Source Dev", final_dev_metrics))

    run_summary = {
        "status": "completed",
        "seed": run_args.seed,
        "heldout_prompt": heldout_prompt,
        "output_dir": run_args.output_dir,
        "best_epoch": best_epoch,
        "best_source_dev_mean_qwk": best_dev_qwk,
        "final_source_dev_mean_qwk": final_dev_metrics.get("mean_qwk"),
        "final_source_dev_mean_rmse": final_dev_metrics.get("mean_rmse"),
    }
    save_json(run_summary, os.path.join(run_args.output_dir, "run_summary.json"))

    # Release GPU memory before the next seed.
    del model, optimizer, scheduler, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return run_summary


def main():
    args = parse_args()
    seeds = parse_int_list(args.seeds)
    if not seeds:
        seeds = [args.seed]

    print(f"Seeds to train sequentially: {seeds}", flush=True)

    summary_rows = []
    for seed in seeds:
        summary_rows.append(run_one_seed(args, seed))

    # Save a combined summary when output_dir is a normal root directory.
    if ("{seed}" not in args.output_dir) and ("{heldout_prompt}" not in args.output_dir):
        ensure_dir(args.output_dir)
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(os.path.join(args.output_dir, "base_multi_seed_summary.csv"), index=False)
        save_json(summary_rows, os.path.join(args.output_dir, "base_multi_seed_summary.json"))
        print(f"\nSaved multi-seed summary to: {os.path.join(args.output_dir, 'base_multi_seed_summary.csv')}")

    print("\nDone.")


if __name__ == "__main__":
    main()
