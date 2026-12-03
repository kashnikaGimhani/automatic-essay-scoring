#!/usr/bin/env python3
"""
Base training for a rubric-only, shared multi-trait AES scorer.

Core architecture
-----------------
For every essay and every available trait:
  1) Encode the essay once with a shared essay encoder.
  2) Encode each score-level rubric description with one shared rubric encoder.
  3) Use rubric-level representations as queries over trait-conditioned MIL sentence evidence.
  4) Build an explicit rubric/essay pair representation:
       [rubric ; evidence ; rubric*evidence ; |rubric-evidence|]
  5) Apply ONE shared alignment MLP to every trait and every score level.
  6) Softmax only across the valid score levels of that trait.
  7) Predict the normalized trait score as the expected value of that distribution.

There is intentionally NO essay-only prediction path. Trait-specific modules are lightweight residuals on a shared scoring backbone.
The only route from essay to score is through score-level rubric/evidence matching followed by shared regression.

Training objective:
    total_loss = regression_weight * MSE/Huber(predicted_score, gold_score)

The data split / seed protocol mirrors the user's previous base script:
  - hold out one prompt
  - split remaining source prompts with split_source_by_prompt(..., seed)
  - train the requested base seeds sequentially
  - save seed_<seed>/best_checkpoint/best_model.pt
"""

import os
import math
import re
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
    p.add_argument("--mil_max_sentences", type=int, default=48)
    p.add_argument("--trait_adapter_bottleneck", type=int, default=32)
    p.add_argument("--trait_mil_hidden", type=int, default=64)
    p.add_argument("--trait_attention_rank", type=int, default=8)
    p.add_argument("--trait_regression_hidden", type=int, default=64)
    p.add_argument("--stage2_trait_rank", type=int, default=8, help="Independent Stage-2 criterion attention Q/K/V residual rank")
    p.add_argument("--stage3_trait_rank", type=int, default=8, help="Independent Stage-3 criterion alignment Q/K residual rank")
    p.add_argument("--stage3_trait_bottleneck", type=int, default=32, help="Independent Stage-3 criterion context bottleneck")
    p.add_argument("--mil_guidance_strength", type=float, default=1.0, help="Nonnegative strength of log MIL sentence weights added to score-level cross-attention logits; 0 means unguided sentence attention")
    p.add_argument("--pooling_type", choices=["mean", "attention"], default="mean")
    p.add_argument("--freeze_essay_encoder", action="store_true")
    p.add_argument("--unfreeze_rubric_encoder", action="store_true")

    p.add_argument("--loss_type", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--regression_weight", type=float, default=1.0)
    p.add_argument("--ce_weight", type=float, default=0.1, help="Auxiliary gold score-level alignment cross-entropy weight")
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


def get_criterion_items(prompt_meta, prompt_id, trait):
    """Read authored criterion definitions without inventing essay-level labels."""
    trait_spec = prompt_meta.get(prompt_id, {}).get("criterion_rubrics", {}).get(trait, {})
    if not isinstance(trait_spec, dict):
        return []
    items = []
    for key, value in trait_spec.items():
        definition = value.get("definition", "") if isinstance(value, dict) else str(value)
        if definition and str(definition).strip():
            items.append((str(key), str(definition).strip()))
    return items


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



# Stage-1 trait queries use definitions, not score-level descriptions.
# These descriptions are deliberately prompt-independent.
DEFAULT_TRAIT_DEFINITIONS = {
  "content": "Evaluates the clarity, relevance, focus, and development of ideas in a written response, including the use of appropriate details, examples, explanations, arguments, or source-based evidence to support the main ideas and fulfil the writing purpose.",
  "organization": "Evaluates how ideas, events, and supporting details are structured, sequenced, and connected throughout a written response, including paragraph arrangement, logical progression, transitions, introductions, and conclusions.",
  "word_choice": "Evaluates the selection and use of vocabulary to communicate meaning, including word precision, appropriateness, variety, naturalness, vividness, and effectiveness in relation to the writing purpose and intended audience.",
  "sentence_fluency": "Evaluates the flow, rhythm, clarity, and readability of sentences, including variation in sentence length, structure, and beginnings, as well as the smoothness and effectiveness of sentence construction.",
  "conventions": "Evaluates the writer's control of standard written language conventions, including grammar, spelling, punctuation, capitalization, and usage, and how errors in these areas affect readability and understanding.",
  "prompt_adherence": "Evaluates how accurately and consistently a written response addresses the assigned question or task, demonstrates understanding of the prompt and any provided source material, and maintains relevance without unnecessary deviation from the requested topic.",
  "language": "Evaluates the writer's overall control and effective use of language, including grammatical accuracy, spelling, vocabulary range, appropriate word usage, and variety and correctness of sentence structures.",
  "narrativity": "Evaluates how clearly, coherently, and engagingly a response communicates ideas or events, including continuity, logical connections, effective transitions, smooth progression, and the reader's ability to follow the response.",
  "style": "Evaluates the effectiveness of language use in supporting the writer's purpose and audience, including word choice, sentence variety, clarity of expression, and the overall appropriateness and impact of the writing.",
  "voice": "Evaluates the presence and effectiveness of the writer's individual expression, including personal involvement, sincerity, commitment to the topic, audience awareness, and the ability to engage the reader.",
  "overall": "Evaluates the overall effectiveness and quality of a written response by considering the combined contribution of relevant content, task fulfilment, organization, language use, sentence fluency, writing style, and control of conventions, according to the requirements of the writing task."
}

def token_sentence_indices(tokenizer_encoding, essay_text: str, sample_idx: int, max_sentences: int) -> torch.Tensor:
    """Assign essay-segment tokens to sentences; prompt tokens and special tokens get -1.

    Fast tokenizer offsets are relative to the second sequence (essay).
    A sentence is split after .!? or newlines; very long essays merge later
    sentences into the final configured bin.
    """
    text = str(essay_text)
    starts = [0]
    for match in re.finditer(r"[.!?]+(?:[\"'\)\]]*)\s+|\n+", text):
        if match.end() < len(text):
            starts.append(match.end())
    starts = sorted(set(starts))
    offsets = tokenizer_encoding.encodings[sample_idx].offsets
    seq_ids = tokenizer_encoding.encodings[sample_idx].sequence_ids
    from bisect import bisect_right
    result = torch.full((len(offsets),), -1, dtype=torch.long)
    for i, ((start, end), seq_id) in enumerate(zip(offsets, seq_ids)):
        if seq_id == 1 and end > start:
            result[i] = min(max_sentences - 1, bisect_right(starts, start) - 1)
    return result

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
        mil_max_sentences: int = 48,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.trait_cols = list(trait_cols)
        self.prompt_col = prompt_col
        self.text_col = text_col
        self.score_ranges = score_ranges
        self.global_trait_fallback = global_trait_fallback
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
            return_offsets_mapping=True,
        )
        self.sentence_ids = torch.stack([
            token_sentence_indices(enc, text, i, max_sentences=mil_max_sentences)
            for i, text in enumerate(essay_texts)
        ])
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
        self.criterion_items = {}
        self.max_criteria = 1
        for pid in unique_prompts:
            self.criterion_items[pid] = {}
            for trait in self.trait_cols:
                items = get_criterion_items(prompt_meta, pid, trait)
                self.criterion_items[pid][trait] = items
                if self.rubric_items[pid][trait] and not items:
                    raise ValueError(f"Missing criterion_rubrics for prompt={pid}, trait={trait}; use the new metadata JSON")
                self.max_criteria = max(self.max_criteria, len(items))

        definition_texts = [DEFAULT_TRAIT_DEFINITIONS.get(t, f"{normalize_trait_name_for_text(t)}: quality of this writing trait.") for t in self.trait_cols]
        def_enc = rubric_tokenizer(definition_texts, truncation=True, padding="max_length", max_length=rubric_max_length, return_tensors="pt")
        self.trait_definition_ids = def_enc["input_ids"]
        self.trait_definition_mask = def_enc["attention_mask"]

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
            criterion_texts = []
            criterion_valid = torch.zeros(len(self.trait_cols), self.max_criteria, dtype=torch.float32)
            for j, trait in enumerate(self.trait_cols):
                items = self.criterion_items[pid][trait]
                for k in range(self.max_criteria):
                    if k < len(items):
                        criterion_texts.append(items[k][1])
                        criterion_valid[j, k] = 1.0
                    else:
                        criterion_texts.append("")
            criterion_enc = rubric_tokenizer(
                criterion_texts, truncation=True, padding="max_length",
                max_length=rubric_max_length, return_tensors="pt",
            )
            self.prompt_rubric_cache[pid] = {
                "input_ids": renc["input_ids"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
                "attention_mask": renc["attention_mask"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
                "criterion_input_ids": criterion_enc["input_ids"].reshape(len(self.trait_cols), self.max_criteria, rubric_max_length),
                "criterion_attention_mask": criterion_enc["attention_mask"].reshape(len(self.trait_cols), self.max_criteria, rubric_max_length),
                "criterion_mask": criterion_valid,
                "candidate_mask": candidate_mask,
                "candidate_values_raw": candidate_values_raw,
                "candidate_values_norm": candidate_values_norm,
            }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        pid = self.prompt_ids[idx]
        cached = self.prompt_rubric_cache[pid]
        item = {
            "input_ids": self.input_ids[idx],
            "sentence_ids": self.sentence_ids[idx],
            "trait_definition_ids": self.trait_definition_ids,
            "trait_definition_mask": self.trait_definition_mask,
            "attention_mask": self.attention_mask[idx],
            "score_rubric_input_ids": cached["input_ids"],
            "score_rubric_attention_mask": cached["attention_mask"],
            "criterion_input_ids": cached["criterion_input_ids"],
            "criterion_attention_mask": cached["criterion_attention_mask"],
            "criterion_mask": cached["criterion_mask"],
            "candidate_mask": cached["candidate_mask"],
            "candidate_values_raw": cached["candidate_values_raw"],
            "candidate_values_norm": cached["candidate_values_norm"],
            "score_class_labels": torch.tensor(self.score_class_labels[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels_norm[idx], dtype=torch.float32),
            "label_mask": torch.tensor(self.label_mask[idx], dtype=torch.float32),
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


class ResidualBottleneck(nn.Module):
    """Trait-specific evidence representation, initialized to identity."""
    def __init__(self, hidden, bottleneck):
        super().__init__()
        self.down = nn.Linear(hidden, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(x)))


class LowRankUpdate(nn.Module):
    """LoRA-style additive projection, independent for each known trait."""
    def __init__(self, hidden, rank):
        super().__init__()
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scaling = 1.0 / max(rank, 1)

    def forward(self, x):
        return self.up(self.down(x)) * self.scaling


class TraitMILResidual(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, intermediate),
                                 nn.Tanh(), nn.Linear(intermediate, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TraitRegressionResidual(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, intermediate),
                                 nn.GELU(), nn.Linear(intermediate, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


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
        mil_guidance_strength: float = 1.0,
        trait_cols: Optional[List[str]] = None,
        trait_adapter_bottleneck: int = 32,
        trait_mil_hidden: int = 64,
        trait_attention_rank: int = 8,
        trait_regression_hidden: int = 64,
        stage2_trait_rank: int = 8,
        stage3_trait_rank: int = 8,
        stage3_trait_bottleneck: int = 32,
    ):
        super().__init__()
        self.essay_encoder = AutoModel.from_pretrained(essay_model_name)
        self.rubric_encoder = AutoModel.from_pretrained(rubric_model_name)
        self.freeze_rubric_encoder = freeze_rubric_encoder
        self.pooling_type = pooling_type
        self.mil_guidance_strength = float(mil_guidance_strength)
        if self.mil_guidance_strength < 0: raise ValueError("mil_guidance_strength must be >= 0")
        self.cross_attn_heads = int(cross_attn_heads)
        self.trait_cols = list(trait_cols if trait_cols is not None else TRAIT_COLUMNS)
        if len(self.trait_cols) != len(set(self.trait_cols)):
            raise ValueError("trait_cols contains duplicate trait names")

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
        # Stage 2: independent criterion queries over Stage-1 MIL-guided sentences.
        self.criterion_cross_attention = nn.MultiheadAttention(
            hidden, cross_attn_heads, dropout=dropout, batch_first=True
        )
        self.criterion_evidence_norm = nn.LayerNorm(hidden)
        # Stage 3: quality-level queries select relevant criterion evidence.
        self.level_criterion_query = nn.Linear(hidden, hidden, bias=False)
        self.level_criterion_key = nn.Linear(hidden, hidden, bias=False)
        self.criterion_context_gate = nn.Parameter(torch.tensor(0.0))
        self.level_criterion_norm = nn.LayerNorm(hidden)
        if pooling_type == "attention":
            self.rubric_pooler = MaskedAttentionPooling(hidden, dropout)
        elif pooling_type == "mean":
            self.rubric_pooler = None
        else:
            raise ValueError(f"Unsupported pooling_type={pooling_type}")

        self.evidence_norm = nn.LayerNorm(hidden)
        # Shared trait-conditioned MIL scorer (no trait-specific prediction heads).
        self.mil_sentence_proj = nn.Linear(hidden, hidden)
        self.mil_query_proj = nn.Linear(hidden, hidden)
        self.mil_attention_vector = nn.Linear(hidden, 1, bias=False)
        # Modules are keyed by the trait name rather than by trait-column position.
        self.trait_evidence_adapters = nn.ModuleDict({
            t: ResidualBottleneck(hidden, trait_adapter_bottleneck) for t in self.trait_cols})
        self.trait_mil_scorers = nn.ModuleDict({
            t: TraitMILResidual(hidden, trait_mil_hidden) for t in self.trait_cols})
        self.trait_query_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, trait_attention_rank) for t in self.trait_cols})
        self.trait_key_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, trait_attention_rank) for t in self.trait_cols})
        self.trait_value_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, trait_attention_rank) for t in self.trait_cols})
        self.trait_regression_heads = nn.ModuleDict({
            t: TraitRegressionResidual(hidden, trait_regression_hidden) for t in self.trait_cols})
        # Independent Stage-2 low-rank trait paths; NOT tied to score-level Q/K/V.
        self.stage2_trait_query_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, stage2_trait_rank) for t in self.trait_cols})
        self.stage2_trait_key_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, stage2_trait_rank) for t in self.trait_cols})
        self.stage2_trait_value_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, stage2_trait_rank) for t in self.trait_cols})
        # Stage-3 criterion-to-level matching has independent trait-specific paths.
        self.stage3_trait_query_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, stage3_trait_rank) for t in self.trait_cols})
        self.stage3_trait_key_updates = nn.ModuleDict({
            t: LowRankUpdate(hidden, stage3_trait_rank) for t in self.trait_cols})
        self.stage3_trait_context_adapters = nn.ModuleDict({
            t: ResidualBottleneck(hidden, stage3_trait_bottleneck) for t in self.trait_cols})
        # Prediction head: aggregate score-level matching features, then regress one score per trait.
        # The representation/feature-learning pathway above is unchanged.
        self.level_attention = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, alignment_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(alignment_hidden, 1),
        )
        self.regression_mlp = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, alignment_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(alignment_hidden, 1),
            nn.Sigmoid(),
        )

        if freeze_rubric_encoder:
            for p in self.rubric_encoder.parameters():
                p.requires_grad = False

    def pool_rubric(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling_type == "attention":
            return self.rubric_pooler(hidden, mask)
        return masked_mean_pool(hidden, mask)

    def encode_score_rubrics(
        self,
        ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode [B,T,C,R] -> pooled [B,T,C,H].

        Repeated rubric texts inside a batch are deduplicated before the frozen
        rubric encoder, which saves substantial compute when essays share a prompt.
        """
        bsz, num_traits, num_candidates, rlen = ids.shape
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
        return pooled.reshape(bsz, num_traits, num_candidates, self.hidden_size)

    def trait_mil_evidence(self, essay_hidden, sentence_ids, trait_definitions, trait_names=None):
        """Return sentence representations [B,N,H], presence [B,N], MIL weights [B,T,N].

        Only tokens in the actual essay (sentence_ids >= 0) enter the sentence
        representation. Prompt and special tokens are excluded. No pooled evidence
        is used as the key/value sequence: score-level attention needs N > 1 slots.
        """
        bsz, _, hidden = essay_hidden.shape
        valid = sentence_ids >= 0
        safe_ids = sentence_ids.clamp(min=0)
        ns = max(1, int(safe_ids.max().item()) + 1)
        sums = essay_hidden.new_zeros((bsz, ns, hidden))
        sums.scatter_add_(1, safe_ids.unsqueeze(-1).expand(-1, -1, hidden),
                          essay_hidden * valid.unsqueeze(-1).to(essay_hidden.dtype))
        counts = essay_hidden.new_zeros((bsz, ns))
        counts.scatter_add_(1, safe_ids, valid.to(essay_hidden.dtype))
        sentences = sums / counts.clamp(min=1).unsqueeze(-1)
        present = counts > 0
        # Empty essays get one zero-valued slot to prevent softmax(NaN).
        empty = ~present.any(dim=1)
        if empty.any():
            present[empty, 0] = True
        trait_names = list(self.trait_cols if trait_names is None else trait_names)
        if trait_definitions.shape[1] != len(trait_names):
            raise ValueError("trait_names must match the number of provided trait definitions")
        # Shared MIL backbone with independent lightweight trait-specific offsets.
        shared_queries = self.mil_query_proj(trait_definitions)
        per_trait_logits = []
        for j, trait in enumerate(trait_names):
            adapted = (self.trait_evidence_adapters[trait](sentences)
                       if trait in self.trait_evidence_adapters else sentences)
            features = torch.tanh(self.mil_sentence_proj(adapted) + shared_queries[:, j, None, :])
            score = self.mil_attention_vector(features).squeeze(-1)
            if trait in self.trait_mil_scorers:
                score = score + self.trait_mil_scorers[trait](adapted)
            per_trait_logits.append(score)
        logits = torch.stack(per_trait_logits, dim=1) # [B,T,N]
        logits = logits.masked_fill(~present.unsqueeze(1), -1e4)
        weights = torch.softmax(logits.float(), dim=-1)
        weights = weights * present.unsqueeze(1).float()
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        return sentences, present, weights

    def hierarchical_score_attention(self, rubric_vec, sentences, present, mil_weights, trait_names=None):
        """Single shared attention layer over B*T, with trait-specific low-rank Q/K/V inputs.

        The core MultiheadAttention parameters stay shared; only the additive
        rank-r Q/K/V input transformations differ by trait. No independent
        full-sized attention layers or essay-only bypass are introduced.
        """
        bsz, nt, nc, hidden = rubric_vec.shape
        ns = sentences.shape[1]
        trait_names = list(self.trait_cols if trait_names is None else trait_names)
        if nt != len(trait_names):
            raise ValueError("trait_names must match the score-level rubric tensor")
        query_parts, key_parts, value_parts = [], [], []
        for j, trait in enumerate(trait_names):
            q = rubric_vec[:, j] # [B,C,H]
            # For a previously unseen trait, all three updates are zero.
            query_parts.append(q + self.trait_query_updates[trait](q) if trait in self.trait_query_updates else q)
            key_parts.append(sentences + self.trait_key_updates[trait](sentences) if trait in self.trait_key_updates else sentences)
            value_parts.append(sentences + self.trait_value_updates[trait](sentences) if trait in self.trait_value_updates else sentences)
        queries = torch.stack(query_parts, dim=1).reshape(bsz * nt, nc, hidden)
        keys = torch.stack(key_parts, dim=1).reshape(bsz * nt, ns, hidden)
        values = torch.stack(value_parts, dim=1).reshape(bsz * nt, ns, hidden)
        prior = self.mil_guidance_strength * torch.log(mil_weights.clamp_min(1e-8))
        prior = prior.masked_fill(~present[:, None, :], -1e4)
        bias = prior[:, :, None, :].expand(-1, -1, nc, -1)
        bias = bias.reshape(bsz * nt, nc, ns).repeat_interleave(self.cross_attn_heads, dim=0)
        evidence, _ = self.cross_attention(
            query=queries, key=keys, value=values,
            attn_mask=bias.to(queries.dtype), need_weights=False,
        )
        return self.evidence_norm(evidence).reshape(bsz, nt, nc, hidden)

    def criterion_evidence_attention(self, criteria, sentences, present, mil_weights, trait_names):
        """[B,T,K,H] criterion evidence, using Stage-1 MIL soft sentence priors."""
        bsz, nt, nk, hidden = criteria.shape
        ns = sentences.size(1)
        q_parts, k_parts, v_parts = [], [], []
        for j, trait in enumerate(trait_names):
            q = criteria[:, j]
            q_parts.append(q + self.stage2_trait_query_updates[trait](q) if trait in self.stage2_trait_query_updates else q)
            k_parts.append(sentences + self.stage2_trait_key_updates[trait](sentences) if trait in self.stage2_trait_key_updates else sentences)
            v_parts.append(sentences + self.stage2_trait_value_updates[trait](sentences) if trait in self.stage2_trait_value_updates else sentences)
        queries = torch.stack(q_parts, 1).reshape(bsz*nt, nk, hidden)
        keys = torch.stack(k_parts, 1).reshape(bsz*nt, ns, hidden)
        values = torch.stack(v_parts, 1).reshape(bsz*nt, ns, hidden)
        prior = self.mil_guidance_strength * torch.log(mil_weights.clamp_min(1e-8))
        prior = prior.masked_fill(~present[:, None, :], -1e4)
        bias = prior[:, :, None, :].expand(-1, -1, nk, -1)
        bias = bias.reshape(bsz*nt, nk, ns).repeat_interleave(self.cross_attn_heads, 0)
        evidence, _ = self.criterion_cross_attention(
            query=queries, key=keys, value=values,
            attn_mask=bias.to(queries.dtype), need_weights=False
        )
        return self.criterion_evidence_norm(evidence).reshape(bsz, nt, nk, hidden)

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
        sentence_ids: Optional[torch.Tensor] = None,
        trait_definition_ids: Optional[torch.Tensor] = None,
        trait_definition_mask: Optional[torch.Tensor] = None,
        trait_names: Optional[List[str]] = None,
        criterion_input_ids: Optional[torch.Tensor] = None,
        criterion_attention_mask: Optional[torch.Tensor] = None,
        criterion_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        essay_out = self.essay_encoder(input_ids=input_ids, attention_mask=attention_mask)
        essay_hidden = essay_out.last_hidden_state  # [B,S,H]
        bsz, seq_len, hidden = essay_hidden.shape

        rubric_vec = self.encode_score_rubrics(score_rubric_input_ids, score_rubric_attention_mask)
        # [B,T,C,H]
        _, num_traits, num_candidates, _ = rubric_vec.shape

        if sentence_ids is None or trait_definition_ids is None or trait_definition_mask is None:
            raise ValueError("Hierarchical MIL requires sentence_ids and trait-definition tokens")
        # Reuse the same rubric encoder for generic trait definitions.
        definitions = self.encode_score_rubrics(
            trait_definition_ids.unsqueeze(2), trait_definition_mask.unsqueeze(2)
        ).squeeze(2)  # [B,T,H]
        active_traits = list(self.trait_cols if trait_names is None else trait_names)
        if len(active_traits) != num_traits:
            raise ValueError("Number of trait_names does not match rubric candidate tensor")
        sentences, sentence_present, mil_weights = self.trait_mil_evidence(
            essay_hidden, sentence_ids, definitions, active_traits
        )
        # Stage 2 MUST use Stage 1 sentence evidence; no direct attention to
        # the original essay token matrix and no parallel evidence blending.
        evidence = self.hierarchical_score_attention(
            rubric_vec, sentences, sentence_present, mil_weights, active_traits
        )

        if criterion_input_ids is None or criterion_attention_mask is None or criterion_mask is None:
            raise ValueError("criterion_input_ids / criterion_attention_mask / criterion_mask required")
        criterion_vec = self.encode_score_rubrics(criterion_input_ids, criterion_attention_mask)
        criterion_evidence = self.criterion_evidence_attention(
            criterion_vec, sentences, sentence_present, mil_weights, active_traits
        )
        # Score-level queries attend across the criterion-specific evidence slots.
        # Stage-3 trait-specific residuals operate on the level and criterion queries
        # independently of Stage-1 score attention and Stage-2 evidence extraction.
        cq_base = self.level_criterion_query(rubric_vec)
        ck_base = self.level_criterion_key(criterion_vec)
        cq = torch.stack([
            cq_base[:, j] + self.stage3_trait_query_updates[t](cq_base[:, j])
            if t in self.stage3_trait_query_updates else cq_base[:, j]
            for j, t in enumerate(active_traits)
        ], dim=1)
        ck = torch.stack([
            ck_base[:, j] + self.stage3_trait_key_updates[t](ck_base[:, j])
            if t in self.stage3_trait_key_updates else ck_base[:, j]
            for j, t in enumerate(active_traits)
        ], dim=1)
        criterion_logits = torch.einsum("btch,btkh->btck", cq, ck) / math.sqrt(hidden)
        valid_criteria = criterion_mask.bool()
        criterion_logits = criterion_logits.float().masked_fill(~valid_criteria[:, :, None, :], -1e9)
        criterion_weights = torch.softmax(criterion_logits, dim=-1)
        criterion_weights = criterion_weights * valid_criteria[:, :, None, :]
        criterion_weights = criterion_weights / criterion_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        criterion_context = torch.einsum("btck,btkh->btch", criterion_weights.to(criterion_evidence.dtype), criterion_evidence)
        criterion_context = torch.stack([
            self.stage3_trait_context_adapters[t](criterion_context[:, j])
            if t in self.stage3_trait_context_adapters else criterion_context[:, j]
            for j, t in enumerate(active_traits)
        ], dim=1)
        # Every score-level pair now incorporates criterion-specific evidence.
        # The existing sentence-level attention remains available for diagnostics.
        evidence = self.level_criterion_norm(
            evidence + torch.sigmoid(self.criterion_context_gate) * criterion_context
        )

        flat_rubric = rubric_vec.reshape(bsz * num_traits * num_candidates, hidden)
        flat_evidence = evidence.reshape(bsz * num_traits * num_candidates, hidden)
        pair = torch.cat(
            [flat_rubric, flat_evidence, flat_rubric * flat_evidence, torch.abs(flat_rubric - flat_evidence)],
            dim=-1,
        )
        pair = pair.reshape(bsz, num_traits, num_candidates, hidden * 4)

        # Learned score-level aggregation. This preserves the score-level matching features
        # but replaces score-level classification/expected-value prediction with regression.
        level_logits = self.level_attention(pair.reshape(-1, hidden * 4)).squeeze(-1)
        level_logits = level_logits.reshape(bsz, num_traits, num_candidates)
        candidate_mask = candidate_mask.to(dtype=level_logits.dtype)
        masked_level_logits = level_logits.float().masked_fill(candidate_mask < 0.5, -1e9)
        level_weights = torch.softmax(masked_level_logits, dim=-1)
        level_weights = level_weights * candidate_mask.float()
        level_weights = level_weights / level_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        trait_features = (level_weights.unsqueeze(-1) * pair.float()).sum(dim=2)  # [B,T,4H]
        shared_pred = self.regression_mlp(trait_features).squeeze(-1)  # [B,T]
        # Keep the original shared regression as the fallback. Each trained trait
        # contributes a small residual in *logit* space; final output stays [0,1].
        residual = torch.stack([
            self.trait_regression_heads[t](trait_features[:, j])
            if t in self.trait_regression_heads else shared_pred[:, j] * 0.0
            for j, t in enumerate(active_traits)
        ], dim=1)
        preds = torch.sigmoid(torch.logit(shared_pred.clamp(1e-6, 1-1e-6)) + residual)

        out = {"preds": preds, "level_logits": level_logits,
               "level_weights": level_weights, "mil_sentence_weights": mil_weights,
               "criterion_weights": criterion_weights}
        if return_alignment:
            out["criterion_vec"] = criterion_vec
            out["criterion_evidence_vec"] = criterion_evidence
            out["rubric_vec"] = rubric_vec
            out["evidence_vec"] = evidence
            out["mil_sentence_vec"] = sentences
            out["mil_sentence_present"] = sentence_present
            out["mil_evidence_vec"] = torch.einsum("btn,bnh->bth", mil_weights.to(sentences.dtype), sentences)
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

            out = model(input_ids, attention_mask, rids, rmask, cmask, cvals,
                         sentence_ids=batch["sentence_ids"].to(device),
                         trait_definition_ids=batch["trait_definition_ids"].to(device),
                         trait_definition_mask=batch["trait_definition_mask"].to(device),
                         criterion_input_ids=batch["criterion_input_ids"].to(device),
                         criterion_attention_mask=batch["criterion_attention_mask"].to(device),
                         criterion_mask=batch["criterion_mask"].to(device))
            reg = masked_regression_loss_local(out["preds"], labels, lmask, loss_type, huber_delta)
            ce = masked_level_ce_loss(out["level_logits"], cls, lmask, cmask)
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
                sentence_ids=batch["sentence_ids"].to(device),
                trait_definition_ids=batch["trait_definition_ids"].to(device),
                trait_definition_mask=batch["trait_definition_mask"].to(device),
                criterion_input_ids=batch["criterion_input_ids"].to(device),
                criterion_attention_mask=batch["criterion_attention_mask"].to(device),
                criterion_mask=batch["criterion_mask"].to(device),
            )
            all_preds.append(out["preds"].cpu().numpy())
            all_probs.append(out["level_weights"].cpu().numpy())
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
                row[f"level_weights_{trait}"] = ""
                continue
            rng = get_range_for_trait(score_ranges, pid, trait, global_trait_fallback)
            mn, mx = float(rng["min"]), float(rng["max"])
            gold_val = pd.to_numeric(pd.Series([src.iloc[ds_idx].get(trait, np.nan)]), errors="coerce").iloc[0]
            raw_pred = float(denormalize_score(preds[row_pos, j], mn, mx))
            row[f"target_{trait}"] = float(gold_val) if not pd.isna(gold_val) else np.nan
            row[f"raw_pred_{trait}"] = raw_pred
            row[f"pred_{trait}"] = float(np.clip(round_to_step(raw_pred, round_step), mn, mx))
            valid_probs = probs[row_pos, j][dataset.prompt_rubric_cache[pid]["candidate_mask"][j].numpy() > 0.5]
            row[f"level_weights_{trait}"] = json.dumps([float(x) for x in valid_probs])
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
        elif name.startswith(("cross_attention.", "criterion_cross_attention.", "criterion_evidence_norm.", "evidence_norm.", "rubric_projection.", "rubric_pooler.", "mil_", "trait_evidence_adapters.", "trait_mil_scorers.", "trait_query_updates.", "trait_key_updates.", "trait_value_updates.", "stage2_trait_query_updates.", "stage2_trait_key_updates.", "stage2_trait_value_updates.")): cross.append(p)
        elif name.startswith(("level_attention.", "regression_mlp.", "trait_regression_heads.", "level_criterion_query.", "level_criterion_key.", "criterion_context_gate", "level_criterion_norm.", "stage3_trait_query_updates.", "stage3_trait_key_updates.", "stage3_trait_context_adapters.")): align.append(p)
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
        "model_architecture": "shared_hier_mil_criterion_trait_residuals_v3",
        "mil_guidance_strength": args.mil_guidance_strength,
        "mil_max_sentences": args.mil_max_sentences,
        "trait_adapter_bottleneck": args.trait_adapter_bottleneck,
        "trait_mil_hidden": args.trait_mil_hidden,
        "trait_attention_rank": args.trait_attention_rank,
        "trait_regression_hidden": args.trait_regression_hidden,
        "stage2_trait_rank": args.stage2_trait_rank,
        "stage3_trait_rank": args.stage3_trait_rank,
        "stage3_trait_bottleneck": args.stage3_trait_bottleneck,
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
        "mil_guidance_strength": args.mil_guidance_strength,
        "mil_max_sentences": args.mil_max_sentences,
        "trait_adapter_bottleneck": args.trait_adapter_bottleneck,
        "trait_mil_hidden": args.trait_mil_hidden,
        "trait_attention_rank": args.trait_attention_rank,
        "trait_regression_hidden": args.trait_regression_hidden,
        "stage2_trait_rank": args.stage2_trait_rank,
        "stage3_trait_rank": args.stage3_trait_rank,
        "stage3_trait_bottleneck": args.stage3_trait_bottleneck,
        "loss_type": args.loss_type,
        "regression_weight": args.regression_weight,
        "ce_weight": args.ce_weight,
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
    print("Architecture: trait MIL -> criterion evidence -> level-criterion matching -> regression + level CE", flush=True)
    print(f"Essay encoder: {args.essay_model_name}", flush=True)
    print(f"Rubric encoder: {args.rubric_model_name}", flush=True)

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
    if not any(p.get("criterion_rubrics") for p in prompt_meta.values()):
        raise ValueError("Metadata lacks criterion_rubrics. Use asap_prompt_meta_criterion_rubrics.json")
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
        mil_max_sentences=args.mil_max_sentences,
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
        mil_guidance_strength=args.mil_guidance_strength,
        trait_cols=trait_cols,
        trait_adapter_bottleneck=args.trait_adapter_bottleneck,
        trait_mil_hidden=args.trait_mil_hidden,
        trait_attention_rank=args.trait_attention_rank,
        trait_regression_hidden=args.trait_regression_hidden,
        stage2_trait_rank=args.stage2_trait_rank,
        stage3_trait_rank=args.stage3_trait_rank,
        stage3_trait_bottleneck=args.stage3_trait_bottleneck,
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
        run_total = run_reg = run_ce = 0.0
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

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(input_ids, attention_mask, rids, rmask, cmask, cvals,
                         sentence_ids=batch["sentence_ids"].to(device),
                         trait_definition_ids=batch["trait_definition_ids"].to(device),
                         trait_definition_mask=batch["trait_definition_mask"].to(device),
                         criterion_input_ids=batch["criterion_input_ids"].to(device),
                         criterion_attention_mask=batch["criterion_attention_mask"].to(device),
                         criterion_mask=batch["criterion_mask"].to(device))
                reg = masked_regression_loss_local(out["preds"], labels, lmask, args.loss_type, args.huber_delta)
                ce = masked_level_ce_loss(out["level_logits"], cls, lmask, cmask)
                loss = args.regression_weight * reg + args.ce_weight * ce
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()

            run_total += float(loss.detach().item()); run_reg += float(reg.detach().item()); run_ce += float(ce.detach().item()); steps += 1
            progress.set_postfix(loss=f"{run_total/steps:.4f}", reg=f"{run_reg/steps:.4f}", ce=f"{run_ce/steps:.4f}")

        last_train_metrics = {"loss": run_total/max(steps,1), "reg_loss": run_reg/max(steps,1), "ce_loss": run_ce/max(steps,1)}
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
