#!/usr/bin/env python3
"""
Few-shot LoRA adaptation for base_rubric_level_scorer.py.

This script preserves the previous adaptation experiment protocol:
  - fixed held-out test.tsv under heldout_<prompt>/
  - five seed_* few-shot/dev split folders
  - five base seeds x five split seeds = runs 1-25
  - five matched diagonal repeats with a different adaptation seed = runs 26-30
  - few-shot sizes selected by --fewshot_sizes

Architecture is unchanged from the new base scorer:
  shared essay encoder + shared score-level rubric encoder + shared cross-attention
  + shared alignment MLP + one softmax per trait.

There is NO essay-only regression head. During adaptation, LoRA is applied only to the
essay encoder; the rubric encoder remains frozen. By default, the shared cross-attention
and alignment modules are also allowed to adapt, matching the user's previous pattern of
adapting LoRA + rubric-fusion/scoring modules.
"""

import os
import math
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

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
    SharedRubricLevelScorer,
    load_prompt_meta,
    evaluate_model,
    predict_to_dataframe,
    masked_regression_loss_local,
    masked_level_ce_loss,
    count_parameters,
)


# -----------------------------------------------------------------------------
# Arguments
# -----------------------------------------------------------------------------

def parse_int_list(value: str) -> List[int]:
    if value is None or str(value).strip() == "":
        return []
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description="Few-shot LoRA adaptation for rubric-level shared AES scorer")
    p.add_argument("--data_path", required=True)
    p.add_argument("--split_root", required=True)
    p.add_argument("--base_root", required=True)
    p.add_argument("--base_ckpt_prefix", default="base_prompt")
    p.add_argument(
        "--base_checkpoint_template",
        default="{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint",
    )
    p.add_argument("--strict_seed_match", action="store_true")
    p.add_argument("--output_root", required=True)
    p.add_argument("--qwk_results_dirname", default="qwk_results")
    p.add_argument("--prompt_meta_json", required=True)

    p.add_argument("--sep", default="\t")
    p.add_argument("--prompt_col", default="essay_set")
    p.add_argument("--text_col", default="essay")
    p.add_argument("--id_col", default="essay_id")

    p.add_argument("--trait", choices=list(TRAIT_COLUMNS), default="organization")
    p.add_argument("--heldout_prompts", default="all")
    p.add_argument("--fewshot_sizes", default="8,16,32,64,128")
    p.add_argument("--seeds", default="12,22,32,42,52", help="Data-split seeds")
    p.add_argument("--base_seeds", default="12,22,32,42,52")
    p.add_argument("--dev_file_template", default="dev_{k}.tsv")
    p.add_argument("--seed", type=int, default=1001, help="Adaptation seed for crossed runs 1-25")
    p.add_argument("--repeat_adaptation_seed", type=int, default=2001)

    p.add_argument("--similarity_investigation", action="store_true", help="Run test-only trait-pair similarity after each k-shot adaptation")
    p.add_argument("--similarity_output_dirname", default="similarity_results")
    p.add_argument("--mil_max_sentences", type=int, default=48)
    p.add_argument("--max_length", type=int, default=480)
    p.add_argument("--rubric_max_length", type=int, default=256)
    p.add_argument("--score_rubric_text_field", default="cross_attention_score_texts")
    p.add_argument("--include_source_excerpt", action="store_true")
    p.add_argument("--source_excerpt_chars", type=int, default=1200)
    p.add_argument("--exclude_prompt_id_in_essay_encoder", action="store_true")

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)

    p.add_argument("--lr", type=float, default=5e-4, help="LoRA learning rate")
    p.add_argument("--cross_attn_lr", type=float, default=2e-4)
    p.add_argument("--alignment_lr", type=float, default=5e-4)
    p.add_argument("--freeze_alignment_modules", action="store_true", help="Legacy option: LoRA-only adaptation")
    p.add_argument("--experiment", choices=["E0", "E1", "E2", "E3", "E123"], default="E123",
                   help="E0 original; E1 lower LR; E2 restricted modules; E3 base prediction preservation; E123 combined")
    p.add_argument("--preserve_weight", type=float, default=0.1,
                   help="MSE weight for frozen base predictions (E3/E123); on normalized predictions")

    p.add_argument("--loss_type", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--regression_weight", type=float, default=1.0)
    p.add_argument("--ce_weight", type=float, default=0.2, help="Score-level contrastive loss weight")
    p.add_argument("--round_step", type=float, default=1.0)

    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--lora_target_modules", default="query_proj,key_proj,value_proj")
    p.add_argument("--lora_bias", choices=["none", "all", "lora_only"], default="none")
    p.add_argument("--use_rslora", action="store_true")
    p.add_argument("--use_dora", action="store_true")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Base checkpoint loading + LoRA
# -----------------------------------------------------------------------------

def resolve_template_path(root: str, template: str, heldout_prompt: str, seed: int, base_ckpt_prefix: str) -> str:
    rel = template.format(
        base_ckpt_prefix=base_ckpt_prefix,
        heldout_prompt=heldout_prompt,
        seed=seed,
    )
    return os.path.join(root, rel)


def read_training_config(base_ckpt_dir: str) -> Dict[str, Any]:
    p = os.path.join(base_ckpt_dir, "training_config.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def check_base_checkpoint_matches_seed(base_ckpt_dir: str, heldout_prompt: str, seed: int, strict: bool):
    cfg = read_training_config(base_ckpt_dir)
    if not cfg:
        return
    problems = []
    if cfg.get("seed") is not None and int(cfg["seed"]) != int(seed):
        problems.append(f"expected seed {seed}, checkpoint seed={cfg['seed']}")
    if cfg.get("heldout_prompt") is not None and normalize_prompt_id(cfg["heldout_prompt"]) != normalize_prompt_id(heldout_prompt):
        problems.append(f"expected heldout {heldout_prompt}, checkpoint heldout={cfg['heldout_prompt']}")
    if problems:
        msg = f"Checkpoint mismatch at {base_ckpt_dir}: " + "; ".join(problems)
        if strict: raise ValueError(msg)
        print("WARNING:", msg, flush=True)


def load_base_model(base_ckpt_dir: str, device: torch.device):
    ckpt_path = os.path.join(base_ckpt_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if ckpt.get("model_architecture") != "sentence_evidence_sbert_contrastive_v2_rubric_lora":
        raise ValueError(
            "This adaptor expects a base checkpoint from base_rubric_level_scorer.py; "
            f"found architecture={ckpt.get('model_architecture')}"
        )

    model = SharedRubricLevelScorer(
        essay_model_name=ckpt.get("essay_model_name", "microsoft/deberta-v3-base"),
        rubric_model_name=ckpt.get("rubric_model_name", "microsoft/deberta-v3-base"),
        dropout=float(ckpt.get("dropout", 0.1)),
        cross_attn_heads=int(ckpt.get("cross_attn_heads", 8)),
        alignment_hidden=int(ckpt.get("alignment_hidden", 512)),
        pooling_type=ckpt.get("pooling_type", "mean"),
        freeze_rubric_encoder=True,
        mil_guidance_strength=float(ckpt.get("mil_guidance_strength", 1.0)),
        trait_cols=list(ckpt.get("trait_cols", TRAIT_COLUMNS)),
        trait_adapter_bottleneck=int(ckpt.get("trait_adapter_bottleneck", 32)),
        trait_mil_hidden=int(ckpt.get("trait_mil_hidden", 64)),
        trait_attention_rank=int(ckpt.get("trait_attention_rank", 16)),
        trait_mil_strength=float(ckpt.get("trait_mil_strength", 2.0)),
        trait_level_hidden=int(ckpt.get("trait_level_hidden", 64)),
        trait_regression_hidden=int(ckpt.get("trait_regression_hidden", 64)),
        rubric_lora_r=int(ckpt.get("rubric_lora_r", 0)),
        rubric_lora_alpha=int(ckpt.get("rubric_lora_alpha", 16)),
        rubric_lora_dropout=float(ckpt.get("rubric_lora_dropout", 0.1)),
        rubric_lora_target_modules=ckpt.get("rubric_lora_target_modules", "query,key,value"),
        contrastive_temperature=float(ckpt.get("contrastive_temperature", 0.2)),
    )
    expected_traits = ["organization", "content"]

    checkpoint_traits = list(ckpt.get("trait_cols", []))

    if len(checkpoint_traits) != 1 or checkpoint_traits[0] not in expected_traits:
        raise ValueError(
            f"Expected a single-trait model for organization or content; "
            f"got {checkpoint_traits}"
        )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    return model, list(ckpt.get("trait_cols", TRAIT_COLUMNS)), ckpt


def apply_lora_to_essay_encoder(model: SharedRubricLevelScorer, args):
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError("PEFT is required. Install with: pip install peft") from exc

    targets = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias=args.lora_bias,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
    )
    model.essay_encoder = get_peft_model(model.essay_encoder, cfg)
    return model


def configure_experiment(args):
    """Independent ablations: E2 and E3 retain original LRs; E123 combines changes."""
    if args.experiment in ("E1", "E123"):
        args.lr = 1e-4
        args.cross_attn_lr = 2e-5
        args.alignment_lr = 5e-5
    if args.experiment in ("E3", "E123") and args.preserve_weight < 0:
        raise ValueError("--preserve_weight must be non-negative")
    print(f"Experiment={args.experiment} LRs: lora={args.lr:g}, projection={args.cross_attn_lr:g}, "
          f"regression={args.alignment_lr:g}; preservation={args.preserve_weight if args.experiment in ('E3','E123') else 0}", flush=True)


def mark_trainable(model: SharedRubricLevelScorer, freeze_alignment_modules: bool, restricted: bool = False):
    for p in model.parameters(): p.requires_grad = False

    # LoRA parameters only inside the essay encoder.
    for name, p in model.essay_encoder.named_parameters():
        if "lora_" in name or "modules_to_save" in name:
            p.requires_grad = True

    if not freeze_alignment_modules:
        if restricted:
            # E2: retain source-trained rubric matching, MIL and large regression MLP.
            modules = [model.trait_regression_heads]
        else:
            modules = [model.essay_projection, model.rubric_projection, model.regression_mlp,
                       model.mil_sentence_proj, model.mil_query_proj, model.mil_attention_vector,
                       model.trait_evidence_adapters, model.trait_mil_scorers,
                       model.trait_regression_heads]
        for module in modules:
            if module is None: continue
            for p in module.parameters(): p.requires_grad = True

    # Rubric encoder intentionally frozen during few-shot adaptation.
    for p in model.rubric_encoder.parameters(): p.requires_grad = False
    model.freeze_rubric_encoder = True


def build_optimizer(model: SharedRubricLevelScorer, args):
    lora, cross, align, other = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if "lora_" in name: lora.append(p)
        elif name.startswith(("essay_projection.", "rubric_projection.", "mil_", "trait_evidence_adapters.", "trait_mil_scorers.")): cross.append(p)
        elif name.startswith(("regression_mlp.", "trait_regression_heads.")): align.append(p)
        else: other.append(p)
    groups = []
    if lora: groups.append({"params": lora, "lr": args.lr, "weight_decay": args.weight_decay})
    if cross: groups.append({"params": cross, "lr": args.cross_attn_lr, "weight_decay": args.weight_decay})
    if align: groups.append({"params": align, "lr": args.alignment_lr, "weight_decay": args.weight_decay})
    if other: groups.append({"params": other, "lr": args.lr, "weight_decay": args.weight_decay})
    if not groups: raise RuntimeError("No trainable parameters found")
    return torch.optim.AdamW(groups)


def trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    names = {n for n,p in model.named_parameters() if p.requires_grad}
    state = model.state_dict()
    return {k: v.detach().cpu().clone() for k,v in state.items() if k in names}


def load_partial_state_dict(model: nn.Module, state: Dict[str, torch.Tensor], device: torch.device):
    state = {k: v.to(device) for k,v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"Warning: unexpected keys loading adapted state: {unexpected[:20]}", flush=True)
    return missing, unexpected


# -----------------------------------------------------------------------------
# Split discovery / exact 30-run schedule from previous protocol
# -----------------------------------------------------------------------------

def _parse_seed_dir_name(name: str) -> Optional[int]:
    if not name.startswith("seed_"): return None
    try: return int(name.split("seed_",1)[1])
    except Exception: return None


def _seed_filter_from_args(seeds_arg: str) -> Optional[set]:
    if seeds_arg is None or str(seeds_arg).strip().lower() == "all": return None
    return set(parse_int_list(seeds_arg))


def discover_split_runs(split_prompt_dir: str, seeds_arg: str) -> List[Dict[str, Any]]:
    runs = []
    fixed_test = os.path.join(split_prompt_dir, "test.tsv")
    filt = _seed_filter_from_args(seeds_arg)
    seed_entries = []
    if os.path.exists(fixed_test):
        for d in os.listdir(split_prompt_dir):
            full = os.path.join(split_prompt_dir, d)
            if not os.path.isdir(full): continue
            seed = _parse_seed_dir_name(d)
            if seed is None: continue
            if filt is not None and seed not in filt: continue
            seed_entries.append((seed,d,full))
    if seed_entries:
        for seed,name,full in sorted(seed_entries):
            runs.append({"split_dir": full, "run_name": name, "run_seed": int(seed), "test_path": fixed_test, "split_format": "fixed_test_seed_dirs"})
        return runs

    # Legacy compatibility, though 30-run crossing requires seed_* directories.
    for d in sorted(os.listdir(split_prompt_dir)):
        full = os.path.join(split_prompt_dir,d)
        if d.startswith("repeat_") and os.path.isdir(full):
            runs.append({"split_dir": full, "run_name": d, "run_seed": None, "test_path": os.path.join(full,"test.tsv"), "split_format": "legacy_repeat_dirs"})
    return runs


def build_crossed_30_run_schedule(split_runs, base_seeds, primary_adaptation_seed, repeat_adaptation_seed):
    if len(base_seeds) != 5:
        raise ValueError(f"30-run design requires exactly five base seeds, got {base_seeds}")
    if int(primary_adaptation_seed) == int(repeat_adaptation_seed):
        raise ValueError("repeat_adaptation_seed must differ from seed")

    by_seed = {}
    for r in split_runs:
        s = r.get("run_seed")
        if s is None:
            raise ValueError("30-run design requires fixed-test seed_* split folders")
        s = int(s)
        if s in by_seed: raise ValueError(f"Duplicate split seed {s}")
        by_seed[s] = r
    split_seeds = list(by_seed.keys())
    if len(split_seeds) != 5:
        raise ValueError(f"30-run design requires exactly five split seeds, got {split_seeds}")
    if set(map(int, base_seeds)) != set(split_seeds):
        raise ValueError(f"Base and split seeds must match: base={base_seeds}, split={split_seeds}")

    out, run_id = [], 1
    for b in base_seeds:
        for s in split_seeds:
            r = by_seed[int(s)]
            out.append({**r, "run_id": run_id, "base_seed": int(b), "split_seed": int(s), "adaptation_seed": int(primary_adaptation_seed), "is_repeat": False, "schedule_phase": "crossed_5x5", "run_name": f"run_{run_id:02d}_B{b}_S{s}_A{primary_adaptation_seed}"})
            run_id += 1
    for s in base_seeds:
        r = by_seed[int(s)]
        out.append({**r, "run_id": run_id, "base_seed": int(s), "split_seed": int(s), "adaptation_seed": int(repeat_adaptation_seed), "is_repeat": True, "schedule_phase": "diagonal_repeat", "run_name": f"run_{run_id:02d}_B{s}_S{s}_A{repeat_adaptation_seed}"})
        run_id += 1
    if len(out) != 30: raise RuntimeError(f"Expected 30 runs, got {len(out)}")
    return out


# -----------------------------------------------------------------------------
# Training one adaptation
# -----------------------------------------------------------------------------

def collect_base_predictions(model, train_loader, device):
    """Cache pre-adaptation predictions in dataset index order; no second GPU model needed.

    LoRA has just been initialized (zero update), so eval predictions equal the
    original source-trained base model. Labels are never used for teacher targets.
    """
    model.eval()
    cache = torch.empty((len(train_loader.dataset), len(model.trait_cols)), dtype=torch.float32)
    seen = torch.zeros(len(train_loader.dataset), dtype=torch.bool)
    with torch.no_grad():
        for batch in train_loader:
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                        batch["score_rubric_input_ids"].to(device),
                        batch["score_rubric_attention_mask"].to(device),
                        batch["candidate_mask"].to(device), batch["candidate_values_norm"].to(device),
                        sentence_ids=batch["sentence_ids"].to(device),
                        trait_definition_ids=batch["trait_definition_ids"].to(device),
                        trait_definition_mask=batch["trait_definition_mask"].to(device))
            idx = batch["idx"].long()
            cache[idx] = out["preds"].detach().float().cpu()
            seen[idx] = True
    if not seen.all():
        raise RuntimeError("Not all few-shot essays have preservation targets")
    return cache


def train_one_run(model, train_loader, dev_loader, dev_ds, trait_cols, score_ranges, global_trait_fallback, device, args, run_dir):
    # Teacher collected before any optimizer steps, in eval mode with dropout disabled.
    use_preservation = args.experiment in ("E3", "E123") and args.preserve_weight > 0
    teacher_preds = collect_base_predictions(model, train_loader, device) if use_preservation else None
    mark_trainable(model, args.freeze_alignment_modules, restricted=args.experiment in ("E2", "E123"))
    optimizer = build_optimizer(model, args)
    counts = count_parameters(model)
    total_steps = max(1, math.ceil(len(train_loader)/args.grad_accum_steps) * args.num_epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*args.warmup_ratio), total_steps)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_qwk, best_epoch, no_improve = -1e9, -1, 0
    best_path = os.path.join(run_dir, "best_rubric_level_trainable.pt")
    history = []

    for epoch in range(1, args.num_epochs+1):
        model.train(); model.rubric_encoder.eval(); optimizer.zero_grad(set_to_none=True)
        tot = reg_tot = ce_tot = preserve_tot = 0.0; steps = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.num_epochs}", leave=False)
        for step,batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            rids = batch["score_rubric_input_ids"].to(device)
            rmask = batch["score_rubric_attention_mask"].to(device)
            cmask = batch["candidate_mask"].to(device)
            cvals = batch["candidate_values_norm"].to(device)
            cls = batch["score_class_labels"].to(device)
            labels = batch["labels"].to(device)
            lmask = batch["label_mask"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(input_ids, attention_mask, rids, rmask, cmask, cvals,
                            sentence_ids=batch["sentence_ids"].to(device),
                            trait_definition_ids=batch["trait_definition_ids"].to(device),
                            trait_definition_mask=batch["trait_definition_mask"].to(device))
                reg = masked_regression_loss_local(out["preds"], labels, lmask, args.loss_type, args.huber_delta)
                ce = masked_level_ce_loss(out["level_logits"], cls, lmask, cmask)
                preserve = reg.new_zeros(())
                if teacher_preds is not None:
                    base_targets = teacher_preds[batch["idx"].long()].to(device)
                    valid = lmask > 0.5
                    if valid.any():
                        preserve = torch.nn.functional.mse_loss(out["preds"][valid].float(),
                                                              base_targets[valid].float())
                loss = args.regression_weight*reg + args.ce_weight*ce + args.preserve_weight*preserve
                scaled = loss / args.grad_accum_steps
            scaler.scale(scaled).backward()
            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()
            tot += float(loss.detach().item()); reg_tot += float(reg.detach().item()); ce_tot += float(ce.detach().item()); preserve_tot += float(preserve.detach().item()); steps += 1
            progress.set_postfix(loss=f"{tot/steps:.4f}", reg=f"{reg_tot/steps:.4f}", ce=f"{ce_tot/steps:.4f}")

        dev = evaluate_model(model, dev_loader, dev_ds, trait_cols, score_ranges, global_trait_fallback, device, args.round_step, args.loss_type, args.huber_delta, args.regression_weight, args.ce_weight)
        history.append({"epoch": epoch, "train_loss": tot/max(steps,1), "train_reg_loss": reg_tot/max(steps,1), "train_ce_loss": ce_tot/max(steps,1), "train_preserve_loss": preserve_tot/max(steps,1), "dev_loss": dev["loss"], "dev_reg_loss": dev["reg_loss"], "dev_ce_loss": dev["ce_loss"], "dev_mean_qwk": dev["mean_qwk"], "dev_mean_rmse": dev["mean_rmse"]})

        qwk = dev["mean_qwk"]
        if not math.isnan(qwk) and qwk > best_qwk:
            best_qwk, best_epoch, no_improve = qwk, epoch, 0
            torch.save({
                "trainable_state_dict": trainable_state_dict(model),
                "best_epoch": best_epoch,
                "best_dev_mean_qwk": best_qwk,
                "trait_cols": trait_cols,
                "param_counts": counts,
                "experiment": args.experiment,
                "preserve_weight": args.preserve_weight if use_preservation else 0.0,
                "architecture": "sentence_evidence_sbert_contrastive_v2_rubric_lora_adapt",
                "lora_config": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": [x.strip() for x in args.lora_target_modules.split(",") if x.strip()], "bias": args.lora_bias, "use_rslora": args.use_rslora, "use_dora": args.use_dora},
            }, best_path)
        else:
            no_improve += 1
        if no_improve >= args.patience: break

    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device)
        load_partial_state_dict(model, state["trainable_state_dict"], device)
    return model, history, best_epoch, best_qwk, counts


# -----------------------------------------------------------------------------
# Reporting helpers
# -----------------------------------------------------------------------------

def flatten_trait_metrics(prefix, trait_metrics, trait_cols):
    row = {}
    for trait in trait_cols:
        tm = trait_metrics.get(trait,{})
        row[f"{prefix}_{trait}_n"] = tm.get("n",0)
        row[f"{prefix}_{trait}_qwk"] = tm.get("qwk",float("nan"))
        row[f"{prefix}_{trait}_rmse"] = tm.get("rmse",float("nan"))
    return row


def build_test_qwk_wide_row(stage, metrics, trait_cols, heldout_prompt, seed, fewshot_k, repeat_name, model_label, base_seed, split_seed, adaptation_seed, run_id, is_repeat, schedule_phase):
    row = {"stage":stage,"model_label":model_label,"heldout_prompt":heldout_prompt,"seed":seed,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"run_id":run_id,"is_repeat":is_repeat,"schedule_phase":schedule_phase,"repeat_name":repeat_name,"fewshot_k":fewshot_k,"test_mean_qwk":metrics.get("mean_qwk",float("nan"))}
    for t in trait_cols:
        tm = metrics.get("trait_metrics",{}).get(t,{})
        row[f"test_{t}_n"] = tm.get("n",0); row[f"test_{t}_qwk"] = tm.get("qwk",float("nan"))
    return row


def build_test_trait_qwk_rows(stage, metrics, trait_cols, heldout_prompt, seed, fewshot_k, repeat_name, model_label, base_seed, split_seed, adaptation_seed, run_id, is_repeat, schedule_phase):
    rows=[]
    for t in trait_cols:
        tm=metrics.get("trait_metrics",{}).get(t,{})
        rows.append({"stage":stage,"model_label":model_label,"heldout_prompt":heldout_prompt,"seed":seed,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"run_id":run_id,"is_repeat":is_repeat,"schedule_phase":schedule_phase,"repeat_name":repeat_name,"fewshot_k":fewshot_k,"trait":t,"n":tm.get("n",0),"qwk":tm.get("qwk",float("nan"))})
    return rows


def mean_trait_qwk(df, group_cols):
    if df.empty: return pd.DataFrame()
    rows=[]
    for key,g in df.groupby(list(group_cols)+["trait"],dropna=False):
        if not isinstance(key,tuple): key=(key,)
        vals=pd.to_numeric(g["qwk"],errors="coerce").dropna()
        row={col:key[i] for i,col in enumerate(list(group_cols)+["trait"])}
        row.update({"mean_qwk":float(vals.mean()) if len(vals) else float("nan"),"std_qwk":float(vals.std(ddof=0)) if len(vals) else float("nan"),"num_repeats":int(len(vals))})
        rows.append(row)
    return pd.DataFrame(rows)


def mean_qwk(df, group_cols):
    if df.empty: return pd.DataFrame()
    rows=[]
    for key,g in df.groupby(list(group_cols),dropna=False):
        if not isinstance(key,tuple): key=(key,)
        vals=pd.to_numeric(g["test_mean_qwk"],errors="coerce").dropna()
        row={col:key[i] for i,col in enumerate(group_cols)}
        row.update({"mean_test_mean_qwk":float(vals.mean()) if len(vals) else float("nan"),"std_test_mean_qwk":float(vals.std(ddof=0)) if len(vals) else float("nan"),"num_repeats":int(len(vals))})
        rows.append(row)
    return pd.DataFrame(rows)



# -----------------------------------------------------------------------------
# Post-adaptation TEST-ONLY trait-pair representation similarity diagnostics.
# No model updates or changes to the scoring pass occur in this investigation.
# -----------------------------------------------------------------------------

def _sim_cos(a, b):
    a=np.asarray(a,dtype=np.float64).reshape(-1)
    b=np.asarray(b,dtype=np.float64).reshape(-1)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denom) if denom>1e-12 else float('nan')


def _sim_avg(a):
    v=np.asarray(a,dtype=float); v=v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float('nan')


def _sim_metrics():
    return ['rubric_cosine_mean_level','evidence_cosine_mean_level',
            'rubric_cosine_weighted','evidence_cosine_weighted',
            'trait_feature_cosine','attention_sentence_cosine',
            'mil_attention_cosine','mil_evidence_cosine','selected_sentence_jaccard']


def _sim_export_summaries(outdir):
    outdir=Path(outdir)
    essay_path=outdir/'trait_pair_similarity_by_essay.csv'
    if not essay_path.exists(): return
    edf=pd.read_csv(essay_path)
    if edf.empty: return
    grp=['heldout_prompt','fewshot_k','run_id','base_seed','split_seed',
         'adaptation_seed','trait_1','trait_2']
    cols=_sim_metrics()
    rd=edf.groupby(grp,dropna=False,as_index=False)[cols].mean()
    counts=edf.groupby(grp,dropna=False).size().reset_index(name='n_essay_pairs')
    rd=rd.merge(counts,on=grp,how='left')
    rd.to_csv(outdir/'trait_pair_similarity_by_run.csv',index=False)
    keys=['heldout_prompt','fewshot_k','trait_1','trait_2']
    agg=rd.groupby(keys,dropna=False)[cols].agg(['mean','std'])
    agg.columns=[('mean_' if st=='mean' else 'sd_')+m for m,st in agg.columns]
    summary=agg.reset_index()
    summary=summary.merge(rd.groupby(keys,dropna=False)['run_id'].nunique().reset_index(name='num_runs'),on=keys)
    summary.to_csv(outdir/'trait_pair_similarity_by_k.csv',index=False)
    matrix_dir=outdir/'matrices';matrix_dir.mkdir(parents=True,exist_ok=True)
    for (prompt,k), g in summary.groupby(['heldout_prompt','fewshot_k']):
        traits=sorted(set(g.trait_1)|set(g.trait_2))
        for metric in cols:
            metric_col='mean_'+metric
            mat=pd.DataFrame(np.nan,index=traits,columns=traits)
            np.fill_diagonal(mat.values,1.0)
            for _,r in g.iterrows():
                mat.loc[r.trait_1,r.trait_2]=r[metric_col]
                mat.loc[r.trait_2,r.trait_1]=r[metric_col]
            mat.rename_axis('trait').to_csv(matrix_dir/f'prompt_{prompt}_k_{k}_{metric_col}.csv')


def _run_test_similarity(model, test_loader, test_ds, test_df, traits, device, context, output_dir):
    """Record comparison of traits for each heldout test essay, no training.

    Capture actual score-level attention and the 4H features before regression.
    Attention is aggregated over levels, mapped back to ORIGINAL sentence IDs,
    and renormalized. Handles both hard Top-K and soft sentence variants.
    """
    import itertools
    target=Path(output_dir); target.mkdir(parents=True,exist_ok=True)
    model.eval()
    rows=[]; level_rows=[]; records={}
    def regression_hook(module, inputs):
        records['features']=inputs[0].detach()
    handle=model.regression_mlp.register_forward_pre_hook(regression_hook)
    original_forward=model.cross_attention.forward
    def capture_attention(*a,**kw):
        kw=dict(kw)
        kw['need_weights']=True
        kw['average_attn_weights']=False
        val,att=original_forward(*a,**kw)
        records['attention']=att.detach()
        return val,att
    model.cross_attention.forward=capture_attention
    try:
        with torch.inference_mode():
            for batch in test_loader:
                records.clear()
                tensor=lambda n:batch[n].to(device)
                result=model(tensor('input_ids'),tensor('attention_mask'),
                             tensor('score_rubric_input_ids'),tensor('score_rubric_attention_mask'),
                             tensor('candidate_mask'),tensor('candidate_values_norm'),
                             sentence_ids=tensor('sentence_ids'),
                             trait_definition_ids=tensor('trait_definition_ids'),
                             trait_definition_mask=tensor('trait_definition_mask'),
                             return_alignment=True)
                rv=result['rubric_vec'].detach().float().cpu().numpy()
                ev=result['evidence_vec'].detach().float().cpu().numpy()
                mil=result['mil_sentence_weights'].detach().float().cpu().numpy()
                sentence=result['mil_trait_sentence_vec'].detach().float().cpu().numpy()
                present=result['mil_sentence_present'].detach().cpu().numpy().astype(bool)
                lw=result['level_weights'].detach().float().cpu().numpy()
                features=records['features'].detach().float().cpu().numpy()
                raw_att=records['attention'].detach().float().cpu().numpy()
                bsz,tcount,ccount,_=rv.shape
                n_sent=mil.shape[-1]
                if 'mil_selected_indices' in result:
                    # Hard: the MHA batch dimension is B*T, queries C, keys Top-K.
                    att=raw_att.mean(axis=1).reshape(bsz,tcount,ccount,-1)
                    chosen=result['mil_selected_indices'].detach().cpu().numpy()
                    chosen_mask=result['mil_selected_mask'].detach().cpu().numpy().astype(bool)
                    full_att=np.zeros((bsz,tcount,ccount,n_sent),dtype=np.float64)
                    for bi in range(bsz):
                        for ti in range(tcount):
                            for j, idx in enumerate(chosen[bi,ti]):
                                if chosen_mask[bi,ti,j]:
                                    full_att[bi,ti,:,idx]+=att[bi,ti,:,j]
                else:
                    # Lightweight: MHA batch dimension is B*T, queries C, keys sentences.
                    full_att=raw_att.mean(axis=1).reshape(bsz,tcount,ccount,-1)
                    chosen=None
                for bi, idx in enumerate(batch['idx'].tolist()):
                    doc=test_df.iloc[int(idx)]
                    prompt=str(context['heldout_prompt'])
                    level_maps={t:{float(v):ii for ii,(v,_) in enumerate(test_ds.rubric_items[prompt][t])}
                                for t in traits}
                    masks=batch['candidate_mask'][bi].numpy().astype(bool)
                    def weighted(x,t):
                        w=lw[bi,t,masks[t]]
                        return (x[bi,t,masks[t]]*w[:,None]).sum(axis=0)
                    def profile(t):
                        p=np.sum(full_att[bi,t]*lw[bi,t,:,None]*masks[t,:,None],axis=0)
                        p=p*present[bi]
                        return p/max(float(p.sum()),1e-12)
                    for ti,tj in itertools.combinations(range(tcount),2):
                        t1,t2=traits[ti],traits[tj]
                        if not level_maps[t1] or not level_maps[t2]:continue
                        levels=sorted(set(level_maps[t1])&set(level_maps[t2]))
                        metadata={**context,'essay_id':doc.get(context['id_col'],idx),
                                  'row_idx':int(idx),'trait_1':t1,'trait_2':t2,
                                  'n_common_score_levels':len(levels),
                                  'common_score_levels':json.dumps(levels)}
                        rcos=[];ecos=[]
                        for level in levels:
                            c1,c2=level_maps[t1][level],level_maps[t2][level]
                            r=_sim_cos(rv[bi,ti,c1],rv[bi,tj,c2])
                            e=_sim_cos(ev[bi,ti,c1],ev[bi,tj,c2])
                            rcos.append(r);ecos.append(e)
                            level_rows.append({**metadata,'score_level':level,
                                               'rubric_cosine':r,'evidence_cosine':e})
                        m1=mil[bi,ti]*present[bi];m2=mil[bi,tj]*present[bi]
                        e1=np.sum(sentence[bi,ti]*m1[:,None],axis=0)
                        e2=np.sum(sentence[bi,tj]*m2[:,None],axis=0)
                        if chosen is not None:
                            s1=set(chosen[bi,ti][chosen_mask[bi,ti]].tolist())
                            s2=set(chosen[bi,tj][chosen_mask[bi,tj]].tolist())
                            overlap=len(s1&s2)/len(s1|s2) if s1|s2 else np.nan
                        else:
                            # Soft MIL has no exact selected set; define selected as the
                            # highest-ranked 25% of present sentences per trait.
                            valid_sent=np.flatnonzero(present[bi])
                            top_n=max(1,int(np.ceil(0.25*len(valid_sent))))
                            s1=set(valid_sent[np.argsort(-m1[valid_sent])[:top_n]].tolist())
                            s2=set(valid_sent[np.argsort(-m2[valid_sent])[:top_n]].tolist())
                            overlap=len(s1&s2)/len(s1|s2) if s1|s2 else np.nan
                        rows.append({**metadata,
                            'rubric_cosine_mean_level':_sim_avg(rcos),
                            'evidence_cosine_mean_level':_sim_avg(ecos),
                            'rubric_cosine_weighted':_sim_cos(weighted(rv,ti),weighted(rv,tj)),
                            'evidence_cosine_weighted':_sim_cos(weighted(ev,ti),weighted(ev,tj)),
                            'trait_feature_cosine':_sim_cos(features[bi,ti],features[bi,tj]),
                            'attention_sentence_cosine':_sim_cos(profile(ti),profile(tj)),
                            'mil_attention_cosine':_sim_cos(m1,m2),
                            'mil_evidence_cosine':_sim_cos(e1,e2),
                            'selected_sentence_jaccard':overlap})
    finally:
        handle.remove()
        model.cross_attention.forward=original_forward
    for r in rows+level_rows:r.pop('id_col',None)
    pd.DataFrame(rows).to_csv(target/'trait_pair_similarity_by_essay.csv',index=False)
    pd.DataFrame(level_rows).to_csv(target/'trait_pair_similarity_by_score_level.csv',index=False)
    return rows,level_rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = parse_args()
    configure_experiment(args)
    if args.similarity_investigation:
        print("WARNING: trait-pair similarity is undefined for a single trait; disabling.", flush=True)
        args.similarity_investigation = False
    ensure_dir(args.output_root)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    print("Architecture: hierarchical MIL-guided score-level attention + LoRA adaptation", flush=True)

    full_df = pd.read_csv(args.data_path, sep=args.sep)
    full_df[args.prompt_col] = full_df[args.prompt_col].apply(normalize_prompt_id)
    for t in TRAIT_COLUMNS:
        if t in full_df.columns: full_df[t] = pd.to_numeric(full_df[t], errors="coerce")
    all_prompts = sorted(full_df[args.prompt_col].astype(str).unique().tolist())
    heldouts = parse_prompt_list(args.heldout_prompts, all_prompts)
    fewshot_sizes = sorted(parse_int_list(args.fewshot_sizes))
    base_seeds = parse_int_list(args.base_seeds)

    prompt_text_map = build_prompt_text_map()
    prompt_meta = load_prompt_meta(args.prompt_meta_json)
    score_ranges = build_score_ranges_from_hardcoded()
    global_trait_fallback = build_global_trait_fallback(full_df, [args.trait])

    qwk_dir = os.path.join(args.output_root, args.qwk_results_dirname); ensure_dir(qwk_dir)
    zero_wide_rows=[]; zero_trait_rows=[]; adapt_wide_rows=[]; adapt_trait_rows=[]; summary_rows=[]
    sim_output=Path(args.output_root)/args.similarity_output_dirname
    sim_all_essay=[];sim_all_levels=[]

    for heldout in heldouts:
        split_prompt_dir = os.path.join(args.split_root, f"heldout_{heldout}")
        if not os.path.isdir(split_prompt_dir):
            print(f"Skipping heldout={heldout}: missing {split_prompt_dir}", flush=True); continue
        split_runs = discover_split_runs(split_prompt_dir, args.seeds)
        if not split_runs:
            print(f"Skipping heldout={heldout}: no split runs", flush=True); continue
        schedule = build_crossed_30_run_schedule(split_runs, base_seeds, args.seed, args.repeat_adaptation_seed)
        heldout_out = os.path.join(args.output_root, f"heldout_{heldout}"); ensure_dir(heldout_out)
        pd.DataFrame([{k:r[k] for k in ["run_id","run_name","base_seed","split_seed","adaptation_seed","is_repeat","schedule_phase","split_dir","test_path"]} for r in schedule]).to_csv(os.path.join(heldout_out,"run_schedule_30.csv"),index=False)

        for run in schedule:
            run_id=int(run["run_id"]); base_seed=int(run["base_seed"]); split_seed=int(run["split_seed"]); adaptation_seed=int(run["adaptation_seed"])
            repeat_name=run["run_name"]; split_dir=run["split_dir"]; test_path=run["test_path"]
            base_dir = resolve_template_path(args.base_root,args.base_checkpoint_template,heldout,base_seed,args.base_ckpt_prefix)
            print(f"\n=== run={run_id:02d}/30 | heldout={heldout} | B={base_seed} | S={split_seed} | A={adaptation_seed} ===", flush=True)
            if not os.path.isdir(base_dir): print(f"Skipping: base dir missing {base_dir}",flush=True); continue
            check_base_checkpoint_matches_seed(base_dir,heldout,base_seed,args.strict_seed_match)
            if not os.path.exists(test_path): print(f"Skipping: test missing {test_path}",flush=True); continue

            base_probe=torch.load(os.path.join(base_dir,"best_model.pt"),map_location="cpu")
            trait_cols=list(base_probe.get("trait_cols",TRAIT_COLUMNS))
            if trait_cols != [args.trait]:
                raise ValueError(f"Checkpoint traits {trait_cols} != requested [{args.trait}]")
            rubric_model_name=base_probe.get("rubric_model_name","microsoft/deberta-v3-base")
            essay_tokenizer=AutoTokenizer.from_pretrained(base_dir,use_fast=True)
            rubric_tok_dir=os.path.join(base_dir,"rubric_tokenizer")
            rubric_tokenizer=AutoTokenizer.from_pretrained(rubric_tok_dir if os.path.isdir(rubric_tok_dir) else rubric_model_name,use_fast=True)

            test_df=pd.read_csv(test_path,sep="\t"); test_df[args.prompt_col]=test_df[args.prompt_col].apply(normalize_prompt_id)
            dataset_kwargs=dict(
                essay_tokenizer=essay_tokenizer,rubric_tokenizer=rubric_tokenizer,trait_cols=trait_cols,
                prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompt_text_map,
                score_ranges=score_ranges,global_trait_fallback=global_trait_fallback,max_length=args.max_length,
                rubric_max_length=args.rubric_max_length,prompt_meta=prompt_meta,score_rubric_text_field=args.score_rubric_text_field,
                include_source_excerpt=args.include_source_excerpt,source_excerpt_chars=args.source_excerpt_chars,
                include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
                mil_max_sentences=int(base_probe.get("mil_max_sentences", args.mil_max_sentences)),
            )
            test_ds=RubricLevelAESDataset(test_df,**dataset_kwargs)
            if test_ds.label_mask.sum() == 0:
                raise ValueError(f"Heldout={heldout}: fixed test has no usable organization scores/rubric")
            test_loader=DataLoader(test_ds,batch_size=args.eval_batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=True)
            repeat_out=os.path.join(heldout_out,repeat_name); ensure_dir(repeat_out)

            # Zero-shot: LoRA starts as a no-op, so this is the exact loaded base scorer.
            set_seed(adaptation_seed)
            zero_model, zero_traits, _ = load_base_model(base_dir,device)
            zero_model=apply_lora_to_essay_encoder(zero_model,args).to(device)
            zero_test=evaluate_model(zero_model,test_loader,test_ds,zero_traits,score_ranges,global_trait_fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight)
            zero_pred=predict_to_dataframe(zero_model,test_loader,test_ds,test_df,zero_traits,score_ranges,global_trait_fallback,device,args.round_step,args.id_col,args.prompt_col,args.text_col)
            save_json(zero_test,os.path.join(repeat_out,"zero_shot_test_metrics.json")); zero_pred.to_csv(os.path.join(repeat_out,"zero_shot_test_predictions.csv"),index=False)
            zero_wide_rows.append(build_test_qwk_wide_row("zero_shot",zero_test,zero_traits,heldout,adaptation_seed,0,repeat_name,"base_zero_shot",base_seed,split_seed,adaptation_seed,run_id,run["is_repeat"],run["schedule_phase"]))
            zero_trait_rows.extend(build_test_trait_qwk_rows("zero_shot",zero_test,zero_traits,heldout,adaptation_seed,0,repeat_name,"base_zero_shot",base_seed,split_seed,adaptation_seed,run_id,run["is_repeat"],run["schedule_phase"]))
            print(format_metrics_for_print("Zero-shot fixed test",zero_test),flush=True)
            del zero_model
            if torch.cuda.is_available(): torch.cuda.empty_cache()

            for k in fewshot_sizes:
                set_seed(adaptation_seed)
                g=torch.Generator(); g.manual_seed(adaptation_seed)
                train_path=os.path.join(split_dir,f"fewshot_{k}.tsv")
                dev_path=os.path.join(split_dir,args.dev_file_template.format(k=k))
                if not os.path.exists(train_path) or not os.path.exists(dev_path):
                    print(f"Skipping k={k}: missing train/dev",flush=True); continue
                train_df=pd.read_csv(train_path,sep="\t"); dev_df=pd.read_csv(dev_path,sep="\t")
                train_df[args.prompt_col]=train_df[args.prompt_col].apply(normalize_prompt_id); dev_df[args.prompt_col]=dev_df[args.prompt_col].apply(normalize_prompt_id)
                # Do not invent replacement few-shot samples: keep the supplied split IDs.
                for tag, frame in [("fewshot", train_df), ("dev", dev_df)]:
                    if args.trait not in frame.columns:
                        raise ValueError(f"Missing organization column in {tag} split for k={k}")
                    invalid = int(pd.to_numeric(frame[args.trait], errors="coerce").isna().sum())
                    if invalid:
                        raise ValueError(f"{tag} k={k} contains {invalid} rows without organization labels; "
                                         "regenerate trait-stratified few-shot/dev splits to keep k exact")
                if len(train_df)==0 or len(dev_df)==0: print(f"Skipping k={k}: empty split",flush=True); continue

                train_ds=RubricLevelAESDataset(train_df,**dataset_kwargs); dev_ds=RubricLevelAESDataset(dev_df,**dataset_kwargs)
                if train_ds.label_mask.sum() != len(train_ds) or dev_ds.label_mask.sum() != len(dev_ds):
                    raise ValueError(f"k={k}: one or more organization labels have no matching rubric; "
                                     "check prompt metadata and split labels")
                train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=g,num_workers=args.num_workers,pin_memory=True)
                dev_loader=DataLoader(dev_ds,batch_size=args.eval_batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=True)

                model, trait_cols_loaded, _ = load_base_model(base_dir,device)
                if list(trait_cols_loaded)!=list(trait_cols): raise ValueError("Trait order changed unexpectedly")
                model=apply_lora_to_essay_encoder(model,args).to(device)
                run_dir=os.path.join(repeat_out,f"k_{k}"); ensure_dir(run_dir)

                zero_dev=evaluate_model(model,dev_loader,dev_ds,trait_cols,score_ranges,global_trait_fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight)
                model,history,best_epoch,best_dev_qwk,counts=train_one_run(model,train_loader,dev_loader,dev_ds,trait_cols,score_ranges,global_trait_fallback,device,args,run_dir)
                final_dev=evaluate_model(model,dev_loader,dev_ds,trait_cols,score_ranges,global_trait_fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight)
                final_test=evaluate_model(model,test_loader,test_ds,trait_cols,score_ranges,global_trait_fallback,device,args.round_step,args.loss_type,args.huber_delta,args.regression_weight,args.ce_weight)
                dev_pred=predict_to_dataframe(model,dev_loader,dev_ds,dev_df,trait_cols,score_ranges,global_trait_fallback,device,args.round_step,args.id_col,args.prompt_col,args.text_col)
                test_pred=predict_to_dataframe(model,test_loader,test_ds,test_df,trait_cols,score_ranges,global_trait_fallback,device,args.round_step,args.id_col,args.prompt_col,args.text_col)

                save_json({"history":history},os.path.join(run_dir,"training_history.json")); save_json(zero_dev,os.path.join(run_dir,"zero_shot_dev_metrics.json")); save_json(final_dev,os.path.join(run_dir,"final_dev_metrics.json")); save_json(final_test,os.path.join(run_dir,"final_test_metrics.json"))
                dev_pred.to_csv(os.path.join(run_dir,"final_dev_predictions.csv"),index=False); test_pred.to_csv(os.path.join(run_dir,"final_test_predictions.csv"),index=False)
                if args.similarity_investigation:
                    meta=dict(heldout_prompt=str(heldout),fewshot_k=int(k),run_id=int(run_id),
                              base_seed=int(base_seed),split_seed=int(split_seed),
                              adaptation_seed=int(adaptation_seed),id_col=args.id_col)
                    local=sim_output/f"heldout_{heldout}"/repeat_name/f"k_{k}"
                    er,lr=_run_test_similarity(model,test_loader,test_ds,test_df,
                                                trait_cols,device,meta,local)
                    sim_all_essay.extend(er);sim_all_levels.extend(lr)
                    sim_output.mkdir(parents=True,exist_ok=True)
                    # Incremental checkpointing avoids rerunning completed investigations.
                    pd.DataFrame(er).to_csv(sim_output/'trait_pair_similarity_by_essay.csv',
                                            mode='a',header=not (sim_output/'trait_pair_similarity_by_essay.csv').exists(),index=False)
                    if lr:
                        pd.DataFrame(lr).to_csv(sim_output/'trait_pair_similarity_by_score_level.csv',
                                                mode='a',header=not (sim_output/'trait_pair_similarity_by_score_level.csv').exists(),index=False)
                    print(f"Similarity investigation complete: prompt={heldout} run={run_id} k={k} essays={len(test_df)}",flush=True)

                save_json({
                    "heldout_prompt":heldout,"run_id":run_id,"repeat_name":repeat_name,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"is_repeat":run["is_repeat"],"schedule_phase":run["schedule_phase"],"fewshot_k":k,
                    "base_checkpoint_dir":base_dir,"train_path":train_path,"dev_path":dev_path,"test_path":test_path,"best_epoch":best_epoch,"best_dev_mean_qwk":best_dev_qwk,
                    "architecture":"sentence_evidence_sbert_contrastive_v2_rubric_lora_adapt","regression_weight":args.regression_weight,"ce_weight":args.ce_weight,
                    "lora_r":args.lora_r,"lora_alpha":args.lora_alpha,"lora_dropout":args.lora_dropout,"lora_target_modules":[x.strip() for x in args.lora_target_modules.split(",") if x.strip()],
                    "freeze_alignment_modules":args.freeze_alignment_modules,"experiment":args.experiment,
                    "preserve_weight":args.preserve_weight if args.experiment in ("E3","E123") else 0.0,
                    "adapt_lora_lr":args.lr,"adapt_projection_lr":args.cross_attn_lr,"adapt_regression_lr":args.alignment_lr,
                    "trainable_params":counts["trainable"],"total_params":counts["total"],
                    "zero_shot_dev_mean_qwk":zero_dev["mean_qwk"],"zero_shot_test_mean_qwk":zero_test["mean_qwk"],"final_dev_mean_qwk":final_dev["mean_qwk"],"final_test_mean_qwk":final_test["mean_qwk"],
                    "adapted_minus_zero_shot_dev_qwk":final_dev["mean_qwk"]-zero_dev["mean_qwk"],"adapted_minus_zero_shot_test_qwk":final_test["mean_qwk"]-zero_test["mean_qwk"],
                },os.path.join(run_dir,"run_config.json"))

                print(f"\nRubricLevel-LoRA | run={run_id:02d} | B={base_seed} | S={split_seed} | A={adaptation_seed} | k={k}",flush=True)
                print(f"Trainable params: {counts['trainable']:,} / {counts['total']:,}",flush=True)
                print(format_metrics_for_print("Zero-shot dev",zero_dev),flush=True); print(format_metrics_for_print("Final dev",final_dev),flush=True); print(format_metrics_for_print("Final test",final_test),flush=True)

                row={"heldout_prompt":heldout,"repeat_name":repeat_name,"run_id":run_id,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"is_repeat":run["is_repeat"],"schedule_phase":run["schedule_phase"],"fewshot_k":k,"train_n":len(train_df),"dev_n":len(dev_df),"test_n":len(test_df),"best_epoch":best_epoch,"best_dev_mean_qwk":best_dev_qwk,"zero_shot_dev_mean_qwk":zero_dev["mean_qwk"],"zero_shot_test_mean_qwk":zero_test["mean_qwk"],"final_dev_mean_qwk":final_dev["mean_qwk"],"final_test_mean_qwk":final_test["mean_qwk"],"adapted_minus_zero_shot_dev_qwk":final_dev["mean_qwk"]-zero_dev["mean_qwk"],"adapted_minus_zero_shot_test_qwk":final_test["mean_qwk"]-zero_test["mean_qwk"],"trainable_params":counts["trainable"],"total_params":counts["total"]}
                row.update(flatten_trait_metrics("zero_shot_test",zero_test["trait_metrics"],trait_cols)); row.update(flatten_trait_metrics("test",final_test["trait_metrics"],trait_cols)); summary_rows.append(row)
                adapt_wide_rows.append(build_test_qwk_wide_row("lora_adapted",final_test,trait_cols,heldout,adaptation_seed,k,repeat_name,f"lora_k_{k}",base_seed,split_seed,adaptation_seed,run_id,run["is_repeat"],run["schedule_phase"]))
                adapt_trait_rows.extend(build_test_trait_qwk_rows("lora_adapted",final_test,trait_cols,heldout,adaptation_seed,k,repeat_name,f"lora_k_{k}",base_seed,split_seed,adaptation_seed,run_id,run["is_repeat"],run["schedule_phase"]))
                del model,train_loader,dev_loader,train_ds,dev_ds
                if torch.cuda.is_available(): torch.cuda.empty_cache()

    summary_df=pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(args.output_root,"rubric_level_lora_summary.csv"),index=False)
    zero_wide=pd.DataFrame(zero_wide_rows); zero_trait=pd.DataFrame(zero_trait_rows); adapt_wide=pd.DataFrame(adapt_wide_rows); adapt_trait=pd.DataFrame(adapt_trait_rows)
    zero_wide.to_csv(os.path.join(qwk_dir,"zero_shot_test_qwk_by_repeat.csv"),index=False)
    zero_trait.to_csv(os.path.join(qwk_dir,"zero_shot_test_trait_qwk_by_repeat.csv"),index=False)
    adapt_wide.to_csv(os.path.join(qwk_dir,"lora_test_qwk_by_repeat.csv"),index=False)
    adapt_trait.to_csv(os.path.join(qwk_dir,"lora_test_trait_qwk_by_repeat.csv"),index=False)
    mean_trait_qwk(zero_trait,["stage","heldout_prompt"]).to_csv(os.path.join(qwk_dir,"zero_shot_test_mean_trait_qwk_across_repeats.csv"),index=False)
    mean_qwk(zero_wide,["stage","heldout_prompt"]).to_csv(os.path.join(qwk_dir,"zero_shot_test_mean_qwk_across_repeats.csv"),index=False)
    mean_trait_qwk(adapt_trait,["stage","heldout_prompt","fewshot_k"]).to_csv(os.path.join(qwk_dir,"lora_test_mean_trait_qwk_across_repeats.csv"),index=False)
    mean_qwk(adapt_wide,["stage","heldout_prompt","fewshot_k"]).to_csv(os.path.join(qwk_dir,"lora_test_mean_qwk_across_repeats.csv"),index=False)
    pd.concat([zero_wide,adapt_wide],ignore_index=True,sort=False).to_csv(os.path.join(qwk_dir,"all_test_qwk_by_repeat.csv"),index=False)
    pd.concat([zero_trait,adapt_trait],ignore_index=True,sort=False).to_csv(os.path.join(qwk_dir,"all_test_trait_qwk_by_repeat.csv"),index=False)
    print(f"\nSaved QWK-only results to: {qwk_dir}",flush=True)
    if args.similarity_investigation:
        _sim_export_summaries(sim_output)
        print(f"Similarity results: {sim_output}",flush=True)
    print("Done.",flush=True)


if __name__ == "__main__":
    main()
