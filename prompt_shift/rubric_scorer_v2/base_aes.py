#!/usr/bin/env python3
"""
Base training for a rubric-only, shared multi-trait AES scorer.

Core architecture
-----------------
For every essay and every available trait:
  1) Encode the essay once with a shared essay encoder.
  2) Encode each score-level rubric description with one shared rubric encoder.
  3) Use the pooled rubric-level representation as a query over essay tokens.
  4) Build an explicit rubric/essay pair representation:
       [rubric ; evidence ; rubric*evidence ; |rubric-evidence|]
  5) Apply ONE shared alignment MLP to every trait and every score level.
  6) Softmax only across the valid score levels of that trait.
  7) Predict the normalized trait score as the expected value of that distribution.

There is intentionally NO essay-only regression head and NO trait-specific scorer.
The only route from essay to score is through score-level rubric alignment.

Training objective:
    total_loss = regression_weight * MSE/Huber(expected_score, gold_score)
               + ce_weight * CE(score_level_logits, gold_score_level)
               + semantic_negative_weight * margin_ranking(correct_rubric, corrupted_rubric)

Semantic negative construction:
  - positive: correct trait + gold score-level rubric
  - negative: keep the SAME target trait and SAME score-level header, but replace
    the criterion text with another trait's criterion at the corresponding level.
  - when possible, choose a source trait whose gold score is far from the target
    level, reducing contradictory negatives.
This specifically forces the matcher to use rubric criterion semantics rather than
only trait/score-level markers.

The data split / seed protocol mirrors the user's previous base script:
  - hold out one prompt
  - split remaining source prompts with split_source_by_prompt(..., seed)
  - train the requested base seeds sequentially
  - save seed_<seed>/best_checkpoint/best_model.pt
"""

import os
import math
import copy
import json
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score, mean_squared_error

import sys
PARENT_DIR = str(Path(__file__).resolve().parents[1])
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from utils import (
    MODEL_NAME,
    TRAIT_COLUMNS,
    set_seed,
    ensure_dir,
    save_json,
    load_json,
    normalize_prompt_id,
    build_prompt_text_map,
    build_score_ranges_from_hardcoded,
    build_global_trait_fallback,
    split_source_by_prompt,
    format_metrics_for_print,
    get_range_for_trait,
    normalize_score,
    denormalize_score,
    round_to_step,
    masked_mean_pool,
)


# -----------------------------------------------------------------------------
# Arguments
# -----------------------------------------------------------------------------

def parse_int_list(value: str) -> List[int]:
    if value is None or str(value).strip() == "":
        return []
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def resolve_seed_output_dir(output_dir: str, heldout_prompt: str, seed: int, seed_subdir_template: str) -> str:
    if "{seed}" in output_dir or "{heldout_prompt}" in output_dir:
        return output_dir.format(heldout_prompt=heldout_prompt, seed=seed)
    return os.path.join(output_dir, seed_subdir_template.format(heldout_prompt=heldout_prompt, seed=seed))


def parse_args():
    p = argparse.ArgumentParser(description="Rubric-level shared multi-trait AES base training")
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--prompt_meta_json", required=True)
    p.add_argument("--sep", default="\t")

    p.add_argument("--heldout_prompt", required=True)
    p.add_argument("--prompt_col", default="essay_set")
    p.add_argument("--text_col", default="essay")
    p.add_argument("--id_col", default="essay_id")

    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default="12,22,32,42,52")
    p.add_argument("--seed_subdir_template", default="seed_{seed}")
    p.add_argument("--skip_existing", action="store_true")

    p.add_argument("--essay_model_name", default=MODEL_NAME)
    p.add_argument("--rubric_model_name", default="roberta-base")
    p.add_argument("--max_length", type=int, default=480)
    p.add_argument("--rubric_max_length", type=int, default=256)
    p.add_argument("--score_rubric_text_field", default="cross_attention_score_texts")
    p.add_argument("--include_source_excerpt", action="store_true")
    p.add_argument("--source_excerpt_chars", type=int, default=1200)
    p.add_argument("--exclude_prompt_id_in_essay_encoder", action="store_true")

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.1)

    p.add_argument("--lr", type=float, default=2e-5, help="Essay encoder LR")
    p.add_argument("--rubric_lr", type=float, default=1e-5, help="Rubric encoder LR when unfrozen")
    p.add_argument("--cross_attn_lr", type=float, default=1e-4)
    p.add_argument("--alignment_lr", type=float, default=1e-4)

    p.add_argument("--cross_attn_heads", type=int, default=8)
    p.add_argument("--alignment_hidden", type=int, default=512)
    p.add_argument("--pooling_type", choices=["mean", "attention"], default="mean")
    p.add_argument("--freeze_essay_encoder", action="store_true")
    p.add_argument("--unfreeze_rubric_encoder", action="store_true")

    p.add_argument("--loss_type", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--regression_weight", type=float, default=1.0)
    p.add_argument("--ce_weight", type=float, default=1.0)
    p.add_argument(
        "--semantic_negative_weight",
        type=float,
        default=0.1,
        help="Weight for the semantic wrong-rubric margin-ranking loss. Set 0 to disable.",
    )
    p.add_argument(
        "--semantic_negative_margin",
        type=float,
        default=0.2,
        help="Required margin between correct-rubric and corrupted-rubric alignment logits.",
    )
    p.add_argument(
        "--negative_seed",
        type=int,
        default=31415,
        help="Fixed seed used to choose among equally suitable wrong-trait rubric negatives.",
    )
    p.add_argument("--round_step", type=float, default=1.0)

    p.add_argument("--save_split_files", action="store_true")
    p.add_argument("--run_zero_shot_eval", action="store_true")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Metadata helpers
# -----------------------------------------------------------------------------

def load_prompt_meta(path: str) -> Dict[str, Any]:
    meta = load_json(path)
    if "prompts" in meta:
        return {normalize_prompt_id(k): v for k, v in meta["prompts"].items()}
    return {normalize_prompt_id(k): v for k, v in meta.items()}


def normalize_trait_name_for_text(trait: str) -> str:
    return trait.replace("_", " ")


def build_essay_prompt_encoder_text(
    prompt_meta: Dict[str, Any],
    prompt_id: str,
    prompt_text_map: Dict[str, str],
    include_prompt_id: bool = True,
) -> str:
    pmeta = prompt_meta.get(prompt_id, {})
    description = pmeta.get("description") or prompt_text_map.get(prompt_id, f"Prompt {prompt_id}")
    parts = []
    if include_prompt_id:
        parts.append(f"Prompt ID: {prompt_id}.")
    parts.append(f"Prompt description: {description}")
    return " ".join(parts)


def _safe_sort_score_items(score_texts: Dict[str, Any]) -> List[Tuple[str, Any]]:
    def _key(kv):
        try:
            return (0, float(kv[0]))
        except Exception:
            return (1, str(kv[0]))
    return sorted(score_texts.items(), key=_key)


def get_score_level_rubric_items(
    prompt_meta: Dict[str, Any],
    prompt_id: str,
    trait: str,
    score_rubric_text_field: str,
    include_source_excerpt: bool = False,
    source_excerpt_chars: int = 1200,
) -> List[Tuple[float, str]]:
    """Return [(raw_score_value, rubric_text), ...] for one prompt-trait."""
    pmeta = prompt_meta.get(prompt_id, {})
    trait_text = normalize_trait_name_for_text(trait)

    score_texts = {}
    field = pmeta.get(score_rubric_text_field, {})
    if isinstance(field, dict):
        value = field.get(trait, {})
        if isinstance(value, dict):
            score_texts = value

    # Backward-compatible fallbacks used by the previous scripts.
    if not score_texts and isinstance(pmeta.get("cross_attention_score_texts"), dict):
        value = pmeta["cross_attention_score_texts"].get(trait, {})
        if isinstance(value, dict):
            score_texts = value
    if not score_texts and isinstance(pmeta.get("trait_score_level_directions"), dict):
        value = pmeta["trait_score_level_directions"].get(trait, {})
        if isinstance(value, dict):
            score_texts = value

    items: List[Tuple[float, str]] = []
    for score, text in _safe_sort_score_items(score_texts):
        try:
            score_value = float(score)
        except Exception:
            continue

        txt = str(text).strip()
        if not txt:
            continue
        # Keep the score/trait identity explicit in the text given to the shared rubric encoder.
        if "score=" not in txt.lower() and f"score {score}" not in txt.lower():
            txt = f"Trait: {trait_text}. Score level: {score}. Criteria: {txt}"

        source = pmeta.get("source_material", {})
        if include_source_excerpt and isinstance(source, dict) and source.get("available"):
            source_title = source.get("title", "")
            source_text = source.get("text", "") or source.get("encoder_text", "")
            if source_text:
                txt += f" Source title: {source_title}. Source excerpt: {source_text[:max(0, source_excerpt_chars)]}"
        items.append((score_value, txt))
    return items



def extract_criteria_body(rubric_text: str) -> str:
    """Remove explicit trait/score metadata when reusing a criterion as a negative.

    The negative rubric is rebuilt with the TARGET trait and TARGET score-level
    header, so the only intentionally changed signal is the criterion semantics.
    """
    text = str(rubric_text).strip()
    lower = text.lower()

    # Metadata generated by earlier rubric files often uses direction=...
    marker = "direction="
    pos = lower.find(marker)
    if pos >= 0:
        return text[pos + len(marker):].strip()

    # Text generated by this script normally uses Criteria: ...
    marker = "criteria:"
    pos = lower.find(marker)
    if pos >= 0:
        return text[pos + len(marker):].strip()

    return text


def map_candidate_index_by_position(target_index: int, target_count: int, source_count: int) -> int:
    """Map a target level to the corresponding ordinal position in another trait."""
    if source_count <= 1 or target_count <= 1:
        return 0
    position = float(target_index) / float(target_count - 1)
    return int(np.clip(round(position * (source_count - 1)), 0, source_count - 1))


def build_corrupted_same_level_rubric_text(
    target_trait: str,
    target_score: float,
    source_rubric_text: str,
) -> str:
    """Build a semantic negative with target identity but wrong-trait criteria.

    Example:
      positive: Trait=organization, level=4, organization criteria
      negative: Trait=organization, level=4, CONVENTIONS criteria

    Because trait and score-level markers are held constant, the ranking loss
    cannot be solved simply by reading the trait/level header.
    """
    target_trait_text = normalize_trait_name_for_text(target_trait)
    criteria = extract_criteria_body(source_rubric_text)
    return f"Trait: {target_trait_text}. Score level: {target_score:g}. Criteria: {criteria}"


def score_to_candidate_index(raw_score: float, raw_min: float, raw_max: float, candidate_scores: List[float]) -> int:
    if not candidate_scores:
        return -100
    scores = np.asarray(candidate_scores, dtype=np.float32)
    raw_score = float(raw_score)

    direct = np.where(np.isclose(scores, raw_score, atol=1e-4))[0]
    if len(direct):
        return int(direct[0])

    # If metadata uses a different numeric level range, compare in normalized space.
    if raw_max > raw_min and float(scores.max()) > float(scores.min()):
        raw_norm = (raw_score - raw_min) / (raw_max - raw_min)
        cand_norm = (scores - scores.min()) / (scores.max() - scores.min())
        return int(np.argmin(np.abs(cand_norm - raw_norm)))
    return int(np.argmin(np.abs(scores - raw_score)))


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class RubricLevelAESDataset(Dataset):
    """Returns essay tensors plus score-level rubric candidates for every trait.

    Shapes per item:
      input_ids:                    [S]
      attention_mask:               [S]
      score_rubric_input_ids:       [T, C, R]
      score_rubric_attention_mask:  [T, C, R]
      candidate_mask:               [T, C]
      candidate_values_norm:        [T, C]
      score_class_labels:           [T]
      labels:                       [T] normalized to [0,1]
      label_mask:                   [T]
    """

    def __init__(
        self,
        df: pd.DataFrame,
        essay_tokenizer,
        rubric_tokenizer,
        trait_cols: List[str],
        prompt_col: str,
        text_col: str,
        prompt_text_map: Dict[str, str],
        score_ranges: Dict[str, Dict[str, Dict[str, float]]],
        global_trait_fallback: Dict[str, Dict[str, float]],
        max_length: int,
        rubric_max_length: int,
        prompt_meta: Dict[str, Any],
        score_rubric_text_field: str,
        include_source_excerpt: bool,
        source_excerpt_chars: int,
        include_prompt_id_in_essay_encoder: bool = True,
        negative_seed: int = 31415,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.trait_cols = list(trait_cols)
        self.prompt_col = prompt_col
        self.text_col = text_col
        self.score_ranges = score_ranges
        self.global_trait_fallback = global_trait_fallback
        self.negative_seed = int(negative_seed)
        self.rubric_pad_token_id = int(rubric_tokenizer.pad_token_id if rubric_tokenizer.pad_token_id is not None else 0)
        self.prompt_ids = [normalize_prompt_id(x) for x in self.df[prompt_col].tolist()]

        prompt_texts = [
            build_essay_prompt_encoder_text(
                prompt_meta, pid, prompt_text_map, include_prompt_id_in_essay_encoder
            ) for pid in self.prompt_ids
        ]
        essay_texts = self.df[text_col].fillna("").astype(str).tolist()
        enc = essay_tokenizer(
            prompt_texts,
            essay_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.token_type_ids = enc.get("token_type_ids")

        unique_prompts = sorted(set(self.prompt_ids))
        self.rubric_items: Dict[str, Dict[str, List[Tuple[float, str]]]] = {}
        max_candidates = 1
        for pid in unique_prompts:
            self.rubric_items[pid] = {}
            for trait in self.trait_cols:
                items = get_score_level_rubric_items(
                    prompt_meta=prompt_meta,
                    prompt_id=pid,
                    trait=trait,
                    score_rubric_text_field=score_rubric_text_field,
                    include_source_excerpt=include_source_excerpt,
                    source_excerpt_chars=source_excerpt_chars,
                )
                self.rubric_items[pid][trait] = items
                max_candidates = max(max_candidates, len(items))
        self.max_candidates = int(max_candidates)

        # Labels. label_mask is additionally gated by rubric availability so a rubric-only
        # scorer never silently falls back to essay-only prediction.
        n, t = len(self.df), len(self.trait_cols)
        self.labels_norm = np.zeros((n, t), dtype=np.float32)
        self.label_mask = np.zeros((n, t), dtype=np.float32)
        self.score_class_labels = np.full((n, t), -100, dtype=np.int64)

        missing_rubric_counts: Dict[str, int] = {trait: 0 for trait in self.trait_cols}
        for i in range(n):
            pid = self.prompt_ids[i]
            for j, trait in enumerate(self.trait_cols):
                if trait not in self.df.columns:
                    continue
                val = pd.to_numeric(pd.Series([self.df.at[i, trait]]), errors="coerce").iloc[0]
                if pd.isna(val):
                    continue
                items = self.rubric_items.get(pid, {}).get(trait, [])
                if not items:
                    missing_rubric_counts[trait] += 1
                    continue

                val = float(val)
                rng = get_range_for_trait(score_ranges, pid, trait, global_trait_fallback)
                mn, mx = float(rng["min"]), float(rng["max"])
                self.labels_norm[i, j] = normalize_score(val, mn, mx)
                self.label_mask[i, j] = 1.0
                self.score_class_labels[i, j] = score_to_candidate_index(
                    raw_score=val,
                    raw_min=mn,
                    raw_max=mx,
                    candidate_scores=[float(s) for s, _ in items],
                )

        skipped = {k: v for k, v in missing_rubric_counts.items() if v > 0}
        if skipped:
            print(
                "Rubric-only masking: labelled rows with no score-level rubric were excluded: "
                + json.dumps(skipped, sort_keys=True),
                flush=True,
            )

        # Prompt-level tokenized rubric bank.
        self.prompt_rubric_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        for pid in unique_prompts:
            texts: List[str] = []
            candidate_mask = torch.zeros(len(self.trait_cols), self.max_candidates, dtype=torch.float32)
            candidate_values_raw = torch.zeros(len(self.trait_cols), self.max_candidates, dtype=torch.float32)
            candidate_values_norm = torch.zeros(len(self.trait_cols), self.max_candidates, dtype=torch.float32)

            for j, trait in enumerate(self.trait_cols):
                items = self.rubric_items[pid][trait]
                # Candidate values are converted to ordinal positions in [0,1] using
                # the rubric candidate range itself. This is important when metadata
                # levels use e.g. 1..6 while the dataset trait range is e.g. 0..3.
                cand_scores = [float(score) for score, _ in items]
                cand_min = min(cand_scores) if cand_scores else 0.0
                cand_max = max(cand_scores) if cand_scores else 1.0
                for c in range(self.max_candidates):
                    if c < len(items):
                        score_value, text = items[c]
                        texts.append(text)
                        candidate_mask[j, c] = 1.0
                        candidate_values_raw[j, c] = float(score_value)
                        if cand_max > cand_min:
                            candidate_values_norm[j, c] = float((float(score_value) - cand_min) / (cand_max - cand_min))
                        else:
                            candidate_values_norm[j, c] = 0.0
                    else:
                        texts.append("")

            renc = rubric_tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=rubric_max_length,
                return_tensors="pt",
            )
            self.prompt_rubric_cache[pid] = {
                "input_ids": renc["input_ids"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
                "attention_mask": renc["attention_mask"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
                "candidate_mask": candidate_mask,
                "candidate_values_raw": candidate_values_raw,
                "candidate_values_norm": candidate_values_norm,
            }

        # Semantic-negative bank. For every target trait/level, cache a corrupted
        # rubric for every other available trait. The target trait and target
        # score-level header stay unchanged; only the criterion body is borrowed
        # from the wrong trait at the corresponding ordinal level.
        self.semantic_negative_cache: Dict[str, Dict[Tuple[int, int, int], Dict[str, torch.Tensor]]] = {}
        for pid in unique_prompts:
            combo_keys: List[Tuple[int, int, int]] = []
            combo_texts: List[str] = []
            for target_j, target_trait in enumerate(self.trait_cols):
                target_items = self.rubric_items[pid][target_trait]
                for target_c, (target_score, _) in enumerate(target_items):
                    for wrong_j, wrong_trait in enumerate(self.trait_cols):
                        if wrong_j == target_j:
                            continue
                        source_items = self.rubric_items[pid][wrong_trait]
                        if not source_items:
                            continue
                        source_c = map_candidate_index_by_position(
                            target_index=target_c,
                            target_count=len(target_items),
                            source_count=len(source_items),
                        )
                        _, source_text = source_items[source_c]
                        combo_keys.append((target_j, target_c, wrong_j))
                        combo_texts.append(
                            build_corrupted_same_level_rubric_text(
                                target_trait=target_trait,
                                target_score=float(target_score),
                                source_rubric_text=source_text,
                            )
                        )

            cache_for_prompt: Dict[Tuple[int, int, int], Dict[str, torch.Tensor]] = {}
            if combo_texts:
                nenc = rubric_tokenizer(
                    combo_texts,
                    truncation=True,
                    padding="max_length",
                    max_length=rubric_max_length,
                    return_tensors="pt",
                )
                for n, key in enumerate(combo_keys):
                    cache_for_prompt[key] = {
                        "input_ids": nenc["input_ids"][n],
                        "attention_mask": nenc["attention_mask"][n],
                    }
            self.semantic_negative_cache[pid] = cache_for_prompt

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        pid = self.prompt_ids[idx]
        cached = self.prompt_rubric_cache[pid]

        num_traits = len(self.trait_cols)
        rubric_len = cached["input_ids"].shape[-1]
        neg_ids = torch.full(
            (num_traits, rubric_len),
            fill_value=self.rubric_pad_token_id,
            dtype=torch.long,
        )
        neg_attention = torch.zeros((num_traits, rubric_len), dtype=torch.long)
        # Keep invalid placeholder sequences numerically safe for the rubric encoder.
        # They are ignored by semantic_negative_mask, but one attended pad token
        # avoids an all-zero attention mask inside the transformer.
        if rubric_len > 0:
            neg_attention[:, 0] = 1
        neg_valid = torch.zeros(num_traits, dtype=torch.float32)
        neg_source_trait = torch.full((num_traits,), -1, dtype=torch.long)

        for target_j in range(num_traits):
            target_c = int(self.score_class_labels[idx, target_j])
            if self.label_mask[idx, target_j] < 0.5 or target_c < 0:
                continue

            # Candidate wrong traits must have score-level rubric text for this prompt.
            wrong_traits = [
                wrong_j
                for wrong_j, wrong_trait in enumerate(self.trait_cols)
                if wrong_j != target_j and len(self.rubric_items[pid][wrong_trait]) > 0
            ]
            if not wrong_traits:
                continue

            # Prefer a wrong trait whose TRUE score is far from the target score.
            # Then the borrowed same-level criterion is less likely to accidentally
            # be correct for this essay. Ties are broken reproducibly.
            target_norm = float(self.labels_norm[idx, target_j])
            scored = []
            for wrong_j in wrong_traits:
                if self.label_mask[idx, wrong_j] > 0.5:
                    distance = abs(float(self.labels_norm[idx, wrong_j]) - target_norm)
                else:
                    distance = -1.0
                scored.append((distance, wrong_j))

            best_distance = max(x[0] for x in scored)
            best_wrong = sorted([x[1] for x in scored if abs(x[0] - best_distance) < 1e-12])
            choice_pos = (self.negative_seed + int(idx) + 17 * target_j + 31 * target_c) % len(best_wrong)
            wrong_j = int(best_wrong[choice_pos])

            key = (target_j, target_c, wrong_j)
            neg_item = self.semantic_negative_cache.get(pid, {}).get(key)
            if neg_item is None:
                continue
            neg_ids[target_j] = neg_item["input_ids"]
            neg_attention[target_j] = neg_item["attention_mask"]
            neg_valid[target_j] = 1.0
            neg_source_trait[target_j] = wrong_j

        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "score_rubric_input_ids": cached["input_ids"],
            "score_rubric_attention_mask": cached["attention_mask"],
            "candidate_mask": cached["candidate_mask"],
            "candidate_values_raw": cached["candidate_values_raw"],
            "candidate_values_norm": cached["candidate_values_norm"],
            "score_class_labels": torch.tensor(self.score_class_labels[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels_norm[idx], dtype=torch.float32),
            "label_mask": torch.tensor(self.label_mask[idx], dtype=torch.float32),
            "semantic_negative_input_ids": neg_ids,
            "semantic_negative_attention_mask": neg_attention,
            "semantic_negative_mask": neg_valid,
            "semantic_negative_source_trait": neg_source_trait,
            "idx": torch.tensor(idx, dtype=torch.long),
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class MaskedAttentionPooling(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.scorer = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.scorer(hidden_states).squeeze(-1)
        mask = attention_mask.bool()
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(~mask, 0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)


class SharedRubricLevelScorer(nn.Module):
    """One shared essay encoder + one shared rubric encoder + one shared matcher.

    No essay-only score head exists.
    """

    def __init__(
        self,
        essay_model_name: str,
        rubric_model_name: str,
        dropout: float = 0.1,
        cross_attn_heads: int = 8,
        alignment_hidden: int = 512,
        pooling_type: str = "mean",
        freeze_rubric_encoder: bool = True,
    ):
        super().__init__()
        self.essay_encoder = AutoModel.from_pretrained(essay_model_name)
        self.rubric_encoder = AutoModel.from_pretrained(rubric_model_name)
        self.freeze_rubric_encoder = freeze_rubric_encoder
        self.pooling_type = pooling_type

        hidden = self.essay_encoder.config.hidden_size
        rubric_hidden = self.rubric_encoder.config.hidden_size
        self.hidden_size = hidden

        if hidden % cross_attn_heads != 0:
            raise ValueError(f"hidden_size={hidden} must be divisible by cross_attn_heads={cross_attn_heads}")

        self.rubric_projection = nn.Identity() if rubric_hidden == hidden else nn.Linear(rubric_hidden, hidden)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=cross_attn_heads,
            dropout=dropout,
            batch_first=True,
        )
        if pooling_type == "attention":
            self.rubric_pooler = MaskedAttentionPooling(hidden, dropout)
        elif pooling_type == "mean":
            self.rubric_pooler = None
        else:
            raise ValueError(f"Unsupported pooling_type={pooling_type}")

        self.evidence_norm = nn.LayerNorm(hidden)
        self.alignment_mlp = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, alignment_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(alignment_hidden, 1),
        )

        if freeze_rubric_encoder:
            for p in self.rubric_encoder.parameters():
                p.requires_grad = False

    def pool_rubric(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == "attention":
            return self.rubric_pooler(hidden, mask)
        return masked_mean_pool(hidden, mask)

    def encode_rubric_queries(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode arbitrary rubric query tensors [..., R] -> [..., H].

        Repeated rubric texts inside a batch are deduplicated before the rubric
        encoder, which is useful because essays from the same prompt reuse rubrics.
        """
        leading_shape = ids.shape[:-1]
        rlen = ids.shape[-1]
        flat_ids = ids.reshape(-1, rlen)
        flat_mask = mask.reshape(-1, rlen)

        combined = torch.cat([flat_ids, flat_mask], dim=1)
        unique_combined, inverse = torch.unique(combined, dim=0, return_inverse=True)
        unique_ids = unique_combined[:, :rlen]
        unique_mask = unique_combined[:, rlen:]

        if self.freeze_rubric_encoder:
            self.rubric_encoder.eval()
            with torch.no_grad():
                out = self.rubric_encoder(input_ids=unique_ids, attention_mask=unique_mask)
                hidden = out.last_hidden_state
        else:
            out = self.rubric_encoder(input_ids=unique_ids, attention_mask=unique_mask)
            hidden = out.last_hidden_state

        hidden = self.rubric_projection(hidden)
        pooled_unique = self.pool_rubric(hidden, unique_mask)
        pooled = pooled_unique[inverse]
        return pooled.reshape(*leading_shape, self.hidden_size)

    def encode_score_rubrics(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.encode_rubric_queries(ids, mask)

    def alignment_logits_from_vectors(
        self,
        rubric_vec: torch.Tensor,
        essay_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score any collection of rubric vectors against the essay.

        rubric_vec: [B, ..., H]
        returns logits [B, ...] and evidence [B, ..., H].
        """
        bsz = rubric_vec.shape[0]
        query_shape = rubric_vec.shape[1:-1]
        hidden = rubric_vec.shape[-1]
        queries = rubric_vec.reshape(bsz, -1, hidden)

        evidence, _ = self.cross_attention(
            query=queries,
            key=essay_hidden,
            value=essay_hidden,
            key_padding_mask=~attention_mask.bool(),
            need_weights=False,
        )
        evidence = self.evidence_norm(evidence)

        flat_rubric = queries.reshape(-1, hidden)
        flat_evidence = evidence.reshape(-1, hidden)
        pair = torch.cat(
            [
                flat_rubric,
                flat_evidence,
                flat_rubric * flat_evidence,
                torch.abs(flat_rubric - flat_evidence),
            ],
            dim=-1,
        )
        logits = self.alignment_mlp(pair).squeeze(-1).reshape(bsz, *query_shape)
        return logits, evidence.reshape(bsz, *query_shape, hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        score_rubric_input_ids: torch.Tensor,
        score_rubric_attention_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        candidate_values_norm: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        return_alignment: bool = False,
        semantic_negative_input_ids: Optional[torch.Tensor] = None,
        semantic_negative_attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        essay_out = self.essay_encoder(input_ids=input_ids, attention_mask=attention_mask)
        essay_hidden = essay_out.last_hidden_state  # [B,S,H]

        rubric_vec = self.encode_score_rubrics(score_rubric_input_ids, score_rubric_attention_mask)
        logits, evidence = self.alignment_logits_from_vectors(rubric_vec, essay_hidden, attention_mask)

        candidate_mask = candidate_mask.to(dtype=logits.dtype)
        masked_logits = logits.float().masked_fill(candidate_mask < 0.5, -1e9)
        probs = torch.softmax(masked_logits, dim=-1)
        probs = probs * candidate_mask.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        values = candidate_values_norm.float()
        preds = (probs * values).sum(dim=-1)  # [B,T], normalized expected score

        out = {"preds": preds, "logits": logits, "probs": probs}

        if semantic_negative_input_ids is not None and semantic_negative_attention_mask is not None:
            # One corrupted same-level rubric query per trait: [B,T,R] -> [B,T,H].
            neg_vec = self.encode_rubric_queries(
                semantic_negative_input_ids,
                semantic_negative_attention_mask,
            )
            neg_logits, neg_evidence = self.alignment_logits_from_vectors(
                neg_vec,
                essay_hidden,
                attention_mask,
            )
            out["semantic_negative_logits"] = neg_logits
            if return_alignment:
                out["semantic_negative_rubric_vec"] = neg_vec
                out["semantic_negative_evidence_vec"] = neg_evidence

        if return_alignment:
            out["rubric_vec"] = rubric_vec
            out["evidence_vec"] = evidence
        return out


# -----------------------------------------------------------------------------
# Loss / metrics
# -----------------------------------------------------------------------------

def masked_regression_loss_local(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    valid = mask > 0.5
    if valid.sum().item() == 0:
        return preds.sum() * 0.0
    p, y = preds[valid], targets[valid]
    if loss_type == "huber":
        return F.huber_loss(p, y, delta=huber_delta)
    return F.mse_loss(p, y)


def masked_level_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    logits = logits.float().masked_fill(candidate_mask < 0.5, -1e9)
    valid = (label_mask > 0.5) & (targets >= 0)
    if valid.sum().item() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], targets[valid].long())



def masked_semantic_margin_loss(
    positive_logits: torch.Tensor,
    semantic_negative_logits: torch.Tensor,
    score_class_labels: torch.Tensor,
    label_mask: torch.Tensor,
    semantic_negative_mask: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Require correct semantic rubric alignment to exceed corrupted rubric alignment.

    For each valid essay-trait pair:
        max(0, margin - positive_gold_logit + corrupted_same_level_logit)
    """
    safe_targets = score_class_labels.clamp(min=0).long()
    positive_gold = positive_logits.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    valid = (
        (label_mask > 0.5)
        & (score_class_labels >= 0)
        & (semantic_negative_mask > 0.5)
    )
    if valid.sum().item() == 0:
        return positive_logits.sum() * 0.0
    return F.relu(
        float(margin) - positive_gold[valid].float() + semantic_negative_logits[valid].float()
    ).mean()


def quadratic_weighted_kappa_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    except Exception:
        return float("nan")


def evaluate_model(
    model: nn.Module,
    dataloader,
    dataset: RubricLevelAESDataset,
    trait_cols: List[str],
    score_ranges,
    global_trait_fallback,
    device: torch.device,
    round_step: float,
    loss_type: str,
    huber_delta: float,
    regression_weight: float,
    ce_weight: float,
) -> Dict[str, Any]:
    model.eval()
    all_preds, all_labels, all_masks, all_indices = [], [], [], []
    total_loss = total_reg = total_ce = 0.0
    steps = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            rids = batch["score_rubric_input_ids"].to(device)
            rmask = batch["score_rubric_attention_mask"].to(device)
            cmask = batch["candidate_mask"].to(device)
            cvals = batch["candidate_values_norm"].to(device)
            cls = batch["score_class_labels"].to(device)
            labels = batch["labels"].to(device)
            lmask = batch["label_mask"].to(device)

            out = model(input_ids, attention_mask, rids, rmask, cmask, cvals)
            reg = masked_regression_loss_local(out["preds"], labels, lmask, loss_type, huber_delta)
            ce = masked_level_ce_loss(out["logits"], cls, lmask, cmask)
            loss = regression_weight * reg + ce_weight * ce

            total_loss += float(loss.item())
            total_reg += float(reg.item())
            total_ce += float(ce.item())
            steps += 1
            all_preds.append(out["preds"].cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_masks.append(lmask.cpu().numpy())
            all_indices.append(batch["idx"].cpu().numpy())

    if not all_preds:
        return {"loss": float("nan"), "reg_loss": float("nan"), "ce_loss": float("nan"), "mean_qwk": float("nan"), "mean_rmse": float("nan"), "trait_metrics": {}}

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    masks = np.concatenate(all_masks)
    indices = np.concatenate(all_indices)
    order = np.argsort(indices)
    preds, labels, masks, indices = preds[order], labels[order], masks[order], indices[order]

    trait_gold = {t: [] for t in trait_cols}
    trait_pred = {t: [] for t in trait_cols}
    for row_pos, ds_idx in enumerate(indices):
        pid = dataset.prompt_ids[int(ds_idx)]
        for j, trait in enumerate(trait_cols):
            if masks[row_pos, j] < 0.5:
                continue
            rng = get_range_for_trait(score_ranges, pid, trait, global_trait_fallback)
            mn, mx = float(rng["min"]), float(rng["max"])
            gold = float(np.clip(round_to_step(denormalize_score(labels[row_pos, j], mn, mx), round_step), mn, mx))
            pred = float(np.clip(round_to_step(denormalize_score(preds[row_pos, j], mn, mx), round_step), mn, mx))
            trait_gold[trait].append(gold)
            trait_pred[trait].append(pred)

    trait_metrics, qwks, rmses = {}, [], []
    for trait in trait_cols:
        y_true = np.asarray(trait_gold[trait], dtype=np.float32)
        y_pred = np.asarray(trait_pred[trait], dtype=np.float32)
        if len(y_true) == 0:
            trait_metrics[trait] = {"n": 0, "qwk": float("nan"), "rmse": float("nan")}
            continue
        qwk = quadratic_weighted_kappa_safe(y_true, y_pred)
        rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
        if not math.isnan(qwk): qwks.append(qwk)
        if not math.isnan(rmse): rmses.append(rmse)
        trait_metrics[trait] = {"n": int(len(y_true)), "qwk": qwk, "rmse": rmse}

    return {
        "loss": total_loss / max(steps, 1),
        "reg_loss": total_reg / max(steps, 1),
        "ce_loss": total_ce / max(steps, 1),
        "mean_qwk": float(np.mean(qwks)) if qwks else float("nan"),
        "mean_rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "trait_metrics": trait_metrics,
    }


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
    all_preds, all_probs, all_masks, all_indices = [], [], [], []
    with torch.no_grad():
        for batch in dataloader:
            out = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["score_rubric_input_ids"].to(device),
                batch["score_rubric_attention_mask"].to(device),
                batch["candidate_mask"].to(device),
                batch["candidate_values_norm"].to(device),
            )
            all_preds.append(out["preds"].cpu().numpy())
            all_probs.append(out["probs"].cpu().numpy())
            all_masks.append(batch["label_mask"].cpu().numpy())
            all_indices.append(batch["idx"].cpu().numpy())
    if not all_preds:
        return pd.DataFrame()

    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    masks = np.concatenate(all_masks)
    indices = np.concatenate(all_indices)
    order = np.argsort(indices)
    preds, probs, masks, indices = preds[order], probs[order], masks[order], indices[order]

    src = original_df.reset_index(drop=True)
    rows = []
    for row_pos, ds_idx in enumerate(indices):
        ds_idx = int(ds_idx)
        pid = dataset.prompt_ids[ds_idx]
        row = {"row_idx": ds_idx, prompt_col: pid}
        if id_col in src.columns: row[id_col] = src.iloc[ds_idx][id_col]
        if text_col in src.columns: row[text_col] = src.iloc[ds_idx][text_col]
        for j, trait in enumerate(trait_cols):
            if masks[row_pos, j] < 0.5:
                row[f"target_{trait}"] = np.nan
                row[f"pred_{trait}"] = np.nan
                row[f"raw_pred_{trait}"] = np.nan
                row[f"level_probs_{trait}"] = ""
                continue
            rng = get_range_for_trait(score_ranges, pid, trait, global_trait_fallback)
            mn, mx = float(rng["min"]), float(rng["max"])
            gold_val = pd.to_numeric(pd.Series([src.iloc[ds_idx].get(trait, np.nan)]), errors="coerce").iloc[0]
            raw_pred = float(denormalize_score(preds[row_pos, j], mn, mx))
            row[f"target_{trait}"] = float(gold_val) if not pd.isna(gold_val) else np.nan
            row[f"raw_pred_{trait}"] = raw_pred
            row[f"pred_{trait}"] = float(np.clip(round_to_step(raw_pred, round_step), mn, mx))
            valid_probs = probs[row_pos, j][dataset.prompt_rubric_cache[pid]["candidate_mask"][j].numpy() > 0.5]
            row[f"level_probs_{trait}"] = json.dumps([float(x) for x in valid_probs])
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Optimizer / checkpoint
# -----------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}


def build_optimizer(model: SharedRubricLevelScorer, args):
    if args.freeze_essay_encoder:
        for p in model.essay_encoder.parameters(): p.requires_grad = False
    if not args.unfreeze_rubric_encoder:
        for p in model.rubric_encoder.parameters(): p.requires_grad = False

    essay, rubric, cross, align, other = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("essay_encoder."): essay.append(p)
        elif name.startswith("rubric_encoder."): rubric.append(p)
        elif name.startswith("cross_attention.") or name.startswith("evidence_norm.") or name.startswith("rubric_projection.") or name.startswith("rubric_pooler."): cross.append(p)
        elif name.startswith("alignment_mlp."): align.append(p)
        else: other.append(p)

    groups = []
    if essay: groups.append({"params": essay, "lr": args.lr, "weight_decay": args.weight_decay})
    if rubric: groups.append({"params": rubric, "lr": args.rubric_lr, "weight_decay": args.weight_decay})
    if cross: groups.append({"params": cross, "lr": args.cross_attn_lr, "weight_decay": args.weight_decay})
    if align: groups.append({"params": align, "lr": args.alignment_lr, "weight_decay": args.weight_decay})
    if other: groups.append({"params": other, "lr": args.alignment_lr, "weight_decay": args.weight_decay})
    if not groups: raise RuntimeError("No trainable parameters found")
    return torch.optim.AdamW(groups)


def save_checkpoint(
    output_dir: str,
    model: SharedRubricLevelScorer,
    essay_tokenizer,
    rubric_tokenizer,
    args,
    trait_cols,
    score_ranges,
    prompt_text_map,
    train_metrics,
    dev_metrics,
    param_counts,
):
    ensure_dir(output_dir)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "model_architecture": "shared_score_level_rubric_only_scorer_v2_semantic_negative",
        "essay_model_name": args.essay_model_name,
        "rubric_model_name": args.rubric_model_name,
        "trait_cols": list(trait_cols),
        "dropout": args.dropout,
        "cross_attn_heads": args.cross_attn_heads,
        "alignment_hidden": args.alignment_hidden,
        "pooling_type": args.pooling_type,
        "freeze_rubric_encoder": not args.unfreeze_rubric_encoder,
        "score_rubric_text_field": args.score_rubric_text_field,
        "max_length": args.max_length,
        "rubric_max_length": args.rubric_max_length,
        "loss_type": args.loss_type,
        "huber_delta": args.huber_delta,
        "regression_weight": args.regression_weight,
        "ce_weight": args.ce_weight,
        "semantic_negative_weight": args.semantic_negative_weight,
        "semantic_negative_margin": args.semantic_negative_margin,
        "negative_seed": args.negative_seed,
        "heldout_prompt": args.heldout_prompt,
        "seed": args.seed,
        "param_counts": param_counts,
    }
    torch.save(ckpt, os.path.join(output_dir, "best_model.pt"))
    essay_tokenizer.save_pretrained(output_dir)
    model.essay_encoder.config.save_pretrained(output_dir)
    rubric_tok_dir = os.path.join(output_dir, "rubric_tokenizer")
    ensure_dir(rubric_tok_dir)
    rubric_tokenizer.save_pretrained(rubric_tok_dir)
    save_json(score_ranges, os.path.join(output_dir, "score_ranges.json"))
    save_json(prompt_text_map, os.path.join(output_dir, "prompt_texts.json"))
    save_json({
        "model_architecture": ckpt["model_architecture"],
        "essay_model_name": args.essay_model_name,
        "rubric_model_name": args.rubric_model_name,
        "heldout_prompt": args.heldout_prompt,
        "trait_cols": list(trait_cols),
        "prompt_col": args.prompt_col,
        "text_col": args.text_col,
        "id_col": args.id_col,
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
        "max_length": args.max_length,
        "rubric_max_length": args.rubric_max_length,
        "score_rubric_text_field": args.score_rubric_text_field,
        "include_prompt_id_in_essay_encoder": not args.exclude_prompt_id_in_essay_encoder,
        "cross_attn_heads": args.cross_attn_heads,
        "alignment_hidden": args.alignment_hidden,
        "pooling_type": args.pooling_type,
        "loss_type": args.loss_type,
        "regression_weight": args.regression_weight,
        "ce_weight": args.ce_weight,
        "semantic_negative_weight": args.semantic_negative_weight,
        "semantic_negative_margin": args.semantic_negative_margin,
        "negative_seed": args.negative_seed,
        "lr": args.lr,
        "cross_attn_lr": args.cross_attn_lr,
        "alignment_lr": args.alignment_lr,
        "rubric_lr": args.rubric_lr,
        "param_counts": param_counts,
    }, os.path.join(output_dir, "training_config.json"))
    try:
        shutil.copyfile(args.prompt_meta_json, os.path.join(output_dir, "prompt_meta_used.json"))
    except Exception as exc:
        print(f"Warning: could not copy prompt metadata: {exc}", flush=True)
    save_json(train_metrics, os.path.join(output_dir, "last_train_metrics.json"))
    save_json(dev_metrics, os.path.join(output_dir, "best_dev_metrics.json"))


# -----------------------------------------------------------------------------
# One seed
# -----------------------------------------------------------------------------

def run_one_seed(args):
    ensure_dir(args.output_dir)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}", flush=True)
    print("Architecture: rubric-only score-level shared matcher (no essay-only head)", flush=True)
    print(f"Essay encoder: {args.essay_model_name}", flush=True)
    print(f"Rubric encoder: {args.rubric_model_name}", flush=True)
    print(
        f"Semantic negative training: weight={args.semantic_negative_weight}, "
        f"margin={args.semantic_negative_margin}, seed={args.negative_seed}",
        flush=True,
    )

    df = pd.read_csv(args.data_path, sep=args.sep)
    df[args.prompt_col] = df[args.prompt_col].apply(normalize_prompt_id)
    trait_cols = list(TRAIT_COLUMNS)
    for trait in trait_cols:
        if trait in df.columns:
            df[trait] = pd.to_numeric(df[trait], errors="coerce")

    heldout = normalize_prompt_id(args.heldout_prompt)
    args.heldout_prompt = heldout
    all_prompts = sorted(df[args.prompt_col].astype(str).unique().tolist())
    if heldout not in all_prompts:
        raise ValueError(f"Held-out prompt {heldout} not found; found={all_prompts}")

    source_df = df[df[args.prompt_col] != heldout].copy().reset_index(drop=True)
    target_df = df[df[args.prompt_col] == heldout].copy().reset_index(drop=True)
    train_df, dev_df = split_source_by_prompt(source_df, args.prompt_col, args.dev_ratio, args.seed)

    print(f"All prompts: {all_prompts}", flush=True)
    print(f"Held-out prompt: {heldout}", flush=True)
    print(f"Source train size: {len(train_df)}", flush=True)
    print(f"Source dev size: {len(dev_df)}", flush=True)
    print(f"Held-out size: {len(target_df)}", flush=True)

    if args.save_split_files:
        split_dir = os.path.join(args.output_dir, "splits")
        ensure_dir(split_dir)
        train_df.to_csv(os.path.join(split_dir, "source_train.tsv"), sep="\t", index=False)
        dev_df.to_csv(os.path.join(split_dir, "source_dev.tsv"), sep="\t", index=False)
        target_df.to_csv(os.path.join(split_dir, f"heldout_prompt_{heldout}.tsv"), sep="\t", index=False)

    prompt_text_map = build_prompt_text_map()
    prompt_meta = load_prompt_meta(args.prompt_meta_json)
    score_ranges = build_score_ranges_from_hardcoded()
    global_trait_fallback = build_global_trait_fallback(df, trait_cols)

    essay_tokenizer = AutoTokenizer.from_pretrained(args.essay_model_name, use_fast=True)
    rubric_tokenizer = AutoTokenizer.from_pretrained(args.rubric_model_name, use_fast=True)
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
        prompt_meta=prompt_meta,
        score_rubric_text_field=args.score_rubric_text_field,
        include_source_excerpt=args.include_source_excerpt,
        source_excerpt_chars=args.source_excerpt_chars,
        include_prompt_id_in_essay_encoder=not args.exclude_prompt_id_in_essay_encoder,
        negative_seed=args.negative_seed,
    )

    train_ds = RubricLevelAESDataset(train_df, **dataset_kwargs)
    dev_ds = RubricLevelAESDataset(dev_df, **dataset_kwargs)
    target_ds = RubricLevelAESDataset(target_df, **dataset_kwargs)

    g = torch.Generator(); g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=args.num_workers, pin_memory=True)
    dev_loader = DataLoader(dev_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    target_loader = DataLoader(target_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = SharedRubricLevelScorer(
        essay_model_name=args.essay_model_name,
        rubric_model_name=args.rubric_model_name,
        dropout=args.dropout,
        cross_attn_heads=args.cross_attn_heads,
        alignment_hidden=args.alignment_hidden,
        pooling_type=args.pooling_type,
        freeze_rubric_encoder=not args.unfreeze_rubric_encoder,
    ).to(device)
    optimizer = build_optimizer(model, args)
    counts = count_parameters(model)
    print(f"Trainable params: {counts['trainable']:,} / {counts['total']:,}", flush=True)

    total_steps = max(1, math.ceil(len(train_loader) / args.grad_accum_steps) * args.num_epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_qwk, best_epoch, no_improve = -1e9, -1, 0
    history = []
    last_train_metrics = {}

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        if not args.unfreeze_rubric_encoder: model.rubric_encoder.eval()
        optimizer.zero_grad(set_to_none=True)
        run_total = run_reg = run_ce = run_neg = 0.0
        steps = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.num_epochs}", leave=True)

        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            rids = batch["score_rubric_input_ids"].to(device)
            rmask = batch["score_rubric_attention_mask"].to(device)
            cmask = batch["candidate_mask"].to(device)
            cvals = batch["candidate_values_norm"].to(device)
            cls = batch["score_class_labels"].to(device)
            labels = batch["labels"].to(device)
            lmask = batch["label_mask"].to(device)
            neg_ids = batch["semantic_negative_input_ids"].to(device)
            neg_attention = batch["semantic_negative_attention_mask"].to(device)
            neg_valid = batch["semantic_negative_mask"].to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(
                    input_ids, attention_mask, rids, rmask, cmask, cvals,
                    semantic_negative_input_ids=neg_ids,
                    semantic_negative_attention_mask=neg_attention,
                )
                reg = masked_regression_loss_local(out["preds"], labels, lmask, args.loss_type, args.huber_delta)
                ce = masked_level_ce_loss(out["logits"], cls, lmask, cmask)
                neg = masked_semantic_margin_loss(
                    positive_logits=out["logits"],
                    semantic_negative_logits=out["semantic_negative_logits"],
                    score_class_labels=cls,
                    label_mask=lmask,
                    semantic_negative_mask=neg_valid,
                    margin=args.semantic_negative_margin,
                )
                loss = (
                    args.regression_weight * reg
                    + args.ce_weight * ce
                    + args.semantic_negative_weight * neg
                )
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()

            run_total += float(loss.detach().item())
            run_reg += float(reg.detach().item())
            run_ce += float(ce.detach().item())
            run_neg += float(neg.detach().item())
            steps += 1
            progress.set_postfix(
                loss=f"{run_total/steps:.4f}",
                reg=f"{run_reg/steps:.4f}",
                ce=f"{run_ce/steps:.4f}",
                neg=f"{run_neg/steps:.4f}",
            )

        last_train_metrics = {
            "loss": run_total/max(steps,1),
            "reg_loss": run_reg/max(steps,1),
            "ce_loss": run_ce/max(steps,1),
            "semantic_negative_loss": run_neg/max(steps,1),
        }
        dev_metrics = evaluate_model(
            model, dev_loader, dev_ds, trait_cols, score_ranges, global_trait_fallback, device,
            args.round_step, args.loss_type, args.huber_delta, args.regression_weight, args.ce_weight
        )
        history.append({"epoch": epoch, **{f"train_{k}": v for k,v in last_train_metrics.items()}, "dev_loss": dev_metrics["loss"], "dev_reg_loss": dev_metrics["reg_loss"], "dev_ce_loss": dev_metrics["ce_loss"], "dev_mean_qwk": dev_metrics["mean_qwk"], "dev_mean_rmse": dev_metrics["mean_rmse"]})
        save_json({"history": history}, os.path.join(args.output_dir, "training_history.json"))

        print(f"\nEpoch {epoch} finished", flush=True)
        print(format_metrics_for_print("Source Dev", dev_metrics), flush=True)

        qwk = dev_metrics["mean_qwk"]
        improved = not math.isnan(qwk) and qwk > best_qwk
        if improved:
            best_qwk, best_epoch, no_improve = qwk, epoch, 0
            save_checkpoint(
                os.path.join(args.output_dir, "best_checkpoint"), model, essay_tokenizer, rubric_tokenizer,
                args, trait_cols, score_ranges, prompt_text_map, last_train_metrics, dev_metrics, count_parameters(model)
            )
            print("Saved new best checkpoint.", flush=True)
        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{args.patience}", flush=True)
        if no_improve >= args.patience:
            print("Early stopping triggered.", flush=True)
            break

    best_path = os.path.join(args.output_dir, "best_checkpoint", "best_model.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    final_dev = evaluate_model(model, dev_loader, dev_ds, trait_cols, score_ranges, global_trait_fallback, device, args.round_step, args.loss_type, args.huber_delta, args.regression_weight, args.ce_weight)
    save_json(final_dev, os.path.join(args.output_dir, "final_source_dev_metrics.json"))
    print(format_metrics_for_print("Final Source Dev", final_dev), flush=True)

    if args.run_zero_shot_eval and len(target_ds):
        zero = evaluate_model(model, target_loader, target_ds, trait_cols, score_ranges, global_trait_fallback, device, args.round_step, args.loss_type, args.huber_delta, args.regression_weight, args.ce_weight)
        save_json(zero, os.path.join(args.output_dir, f"zero_shot_heldout_{heldout}_metrics.json"))
        pred_df = predict_to_dataframe(model, target_loader, target_ds, target_df, trait_cols, score_ranges, global_trait_fallback, device, args.round_step, args.id_col, args.prompt_col, args.text_col)
        pred_df.to_csv(os.path.join(args.output_dir, f"zero_shot_heldout_{heldout}_predictions.csv"), index=False)
        print(format_metrics_for_print(f"Zero-shot Held-out Prompt {heldout}", zero), flush=True)

    summary = {
        "status": "completed", "seed": int(args.seed), "heldout_prompt": heldout,
        "output_dir": args.output_dir, "best_epoch": best_epoch,
        "best_source_dev_mean_qwk": best_qwk,
        "final_source_dev_mean_qwk": final_dev.get("mean_qwk"),
        "final_source_dev_mean_rmse": final_dev.get("mean_rmse"),
    }
    save_json(summary, os.path.join(args.output_dir, "run_summary.json"))
    del model, optimizer, scheduler, scaler
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return summary


def main():
    args = parse_args()
    heldout = normalize_prompt_id(args.heldout_prompt)
    seeds = parse_int_list(args.seeds) or [args.seed]
    print(f"Seeds to train sequentially: {seeds}", flush=True)
    rows = []
    for seed in seeds:
        run_args = copy.copy(args)
        run_args.seed = int(seed)
        run_args.heldout_prompt = heldout
        run_args.output_dir = resolve_seed_output_dir(args.output_dir, heldout, run_args.seed, args.seed_subdir_template)
        best_path = os.path.join(run_args.output_dir, "best_checkpoint", "best_model.pt")
        if args.skip_existing and os.path.exists(best_path):
            print(f"Skipping seed {seed}: {best_path}", flush=True)
            rows.append({"status": "skipped_existing", "seed": seed, "heldout_prompt": heldout, "output_dir": run_args.output_dir})
            continue
        print("\n" + "="*90, flush=True)
        print(f"Base training | heldout={heldout} | seed={seed}", flush=True)
        print(f"Output: {run_args.output_dir}", flush=True)
        print("="*90, flush=True)
        rows.append(run_one_seed(run_args))

    if "{seed}" not in args.output_dir and "{heldout_prompt}" not in args.output_dir:
        ensure_dir(args.output_dir)
        pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "base_multi_seed_summary.csv"), index=False)
        save_json(rows, os.path.join(args.output_dir, "base_multi_seed_summary.json"))
    print("\nAll base seed runs done.", flush=True)


if __name__ == "__main__":
    main()
