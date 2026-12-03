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

    p.add_argument("--trait", choices=list(TRAIT_COLUMNS), default="organization")
    p.add_argument("--heldout_prompt", required=True)
    p.add_argument("--prompt_col", default="essay_set")
    p.add_argument("--text_col", default="essay")
    p.add_argument("--id_col", default="essay_id")

    p.add_argument("--dev_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default="12,22,32,42,52")
    p.add_argument("--seed_subdir_template", default="seed_{seed}")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--reuse_existing_checkpoint", action="store_true", help="Reuse an already saved best checkpoint and complete evaluation/export without retraining that seed")

    p.add_argument("--essay_model_name", default="microsoft/deberta-v3-base")
    p.add_argument("--rubric_model_name", default="sentence-transformers/all-MiniLM-L6-v2")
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
    p.add_argument("--trait_attention_rank", type=int, default=16)
    p.add_argument("--trait_mil_strength", type=float, default=2.0, help="Scale applied to trait-specific MIL residual logits")
    p.add_argument("--trait_level_hidden", type=int, default=64, help="Hidden width of the trait-specific score-level aggregation residual")
    p.add_argument("--trait_regression_hidden", type=int, default=64)
    p.add_argument("--mil_guidance_strength", type=float, default=1.0, help="Nonnegative strength of log MIL sentence weights added to score-level cross-attention logits; 0 means unguided sentence attention")
    p.add_argument("--pooling_type", choices=["mean", "attention"], default="mean")
    p.add_argument("--freeze_essay_encoder", action="store_true")
    p.add_argument("--unfreeze_rubric_encoder", action="store_true", help="Enable rubric LoRA training during base training; pretrained rubric backbone stays frozen")
    p.add_argument("--rubric_lora_r", type=int, default=0)
    p.add_argument("--rubric_lora_alpha", type=int, default=16)
    p.add_argument("--rubric_lora_dropout", type=float, default=0.1)
    p.add_argument("--rubric_lora_target_modules", default="query,key,value")

    p.add_argument("--loss_type", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--contrastive_temperature", type=float, default=0.2)
    p.add_argument("--regression_weight", type=float, default=1.0)
    p.add_argument("--ce_weight", type=float, default=0.2, help="Weight of score-level contrastive (InfoNCE/CE) loss")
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
            self.prompt_rubric_cache[pid] = {
                "input_ids": renc["input_ids"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
                "attention_mask": renc["attention_mask"].reshape(len(self.trait_cols), self.max_candidates, rubric_max_length),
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


class TraitLevelResidual(nn.Module):
    """Small per-trait correction to shared score-level logits; initially zero."""
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(4 * hidden),
                                 nn.Linear(4 * hidden, intermediate),
                                 nn.GELU(), nn.Linear(intermediate, 1))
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
    """Sentence-evidence / sentence-transformer-rubric matching AES scorer.

    Candidate level logits are computed exclusively from rubric/evidence similarities.
    No essay-only prediction pathway. The MLP operates on rubric-evidence pairs.
    """
    def __init__(self, essay_model_name: str, rubric_model_name: str,
                 dropout: float = 0.1, cross_attn_heads: int = 8,
                 alignment_hidden: int = 512, pooling_type: str = "mean",
                 freeze_rubric_encoder: bool = True, mil_guidance_strength: float = 1.0,
                 trait_cols=None, trait_adapter_bottleneck: int = 32,
                 trait_mil_hidden: int = 64, trait_attention_rank: int = 16,
                 trait_mil_strength: float = 2.0, trait_level_hidden: int = 64,
                 trait_regression_hidden: int = 64, rubric_lora_r: int = 0,
                 rubric_lora_alpha: int = 16, rubric_lora_dropout: float = 0.1,
                 rubric_lora_target_modules: str = "query,key,value",
                 contrastive_temperature: float = 0.2):
        super().__init__()
        if contrastive_temperature <= 0:
            raise ValueError("contrastive_temperature must be > 0")
        self.essay_encoder = AutoModel.from_pretrained(essay_model_name)
        self.rubric_encoder = AutoModel.from_pretrained(rubric_model_name)
        rubric_hidden = self.rubric_encoder.config.hidden_size
        self.rubric_lora_r = int(rubric_lora_r)
        self.freeze_rubric_encoder = bool(freeze_rubric_encoder)
        if not self.freeze_rubric_encoder and self.rubric_lora_r <= 0:
            raise ValueError("Trainable rubric encoder requires --rubric_lora_r > 0; full fine-tuning is disabled.")
        for param in self.rubric_encoder.parameters():
            param.requires_grad_(False)
        if self.rubric_lora_r > 0:
            from peft import LoraConfig, get_peft_model
            targets = [t.strip() for t in rubric_lora_target_modules.split(",") if t.strip()]
            if not targets:
                raise ValueError("Rubric LoRA target modules cannot be empty")
            self.rubric_encoder = get_peft_model(
                self.rubric_encoder,
                LoraConfig(r=self.rubric_lora_r, lora_alpha=int(rubric_lora_alpha),
                           lora_dropout=float(rubric_lora_dropout),
                           target_modules=targets, bias="none"),
            )
            for name, param in self.rubric_encoder.named_parameters():
                param.requires_grad_(not self.freeze_rubric_encoder and "lora_" in name)
        self.trait_cols = list(trait_cols if trait_cols is not None else TRAIT_COLUMNS)
        self.pooling_type = "mean"
        self.mil_guidance_strength = float(mil_guidance_strength)
        self.trait_mil_strength = float(trait_mil_strength)
        self.contrastive_temperature = float(contrastive_temperature)
        hidden = self.essay_encoder.config.hidden_size
        self.hidden_size = hidden
        self.essay_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden))
        self.rubric_projection = nn.Sequential(nn.LayerNorm(rubric_hidden), nn.Linear(rubric_hidden, hidden))
        # Trait-conditioned sentence weighting is learned on source prompts.
        self.mil_sentence_proj = nn.Linear(hidden, hidden)
        self.mil_query_proj = nn.Linear(hidden, hidden)
        self.mil_attention_vector = nn.Linear(hidden, 1, bias=False)
        self.trait_evidence_adapters = nn.ModuleDict({
            t: ResidualBottleneck(hidden, trait_adapter_bottleneck) for t in self.trait_cols})
        self.trait_mil_scorers = nn.ModuleDict({
            t: TraitMILResidual(hidden, trait_mil_hidden) for t in self.trait_cols})
        # Level pair regression is shared, and has no essay-only bypass.
        self.regression_mlp = nn.Sequential(
            nn.LayerNorm(hidden * 4), nn.Dropout(dropout),
            nn.Linear(hidden * 4, alignment_hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(alignment_hidden, 1), nn.Sigmoid())
        self.trait_regression_heads = nn.ModuleDict({
            t: TraitRegressionResidual(hidden, trait_regression_hidden) for t in self.trait_cols})

    def encode_score_rubrics(self, ids, mask):
        """Encode [B,T,C,R] -> [B,T,C,H]; deduplicate repeated rubrics."""
        bsz, nt, nc, rlen = ids.shape
        merged = torch.cat([ids.reshape(-1,rlen), mask.reshape(-1,rlen)], dim=-1)
        unique, inverse = torch.unique(merged, dim=0, return_inverse=True)
        uids, umask = unique[:, :rlen], unique[:, rlen:]
        # During base training gradients MUST reach rubric LoRA. During adaptation
        # the trained LoRA is retained and active, but its parameters stay frozen.
        if self.freeze_rubric_encoder:
            self.rubric_encoder.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_rubric_encoder):
            hidden = self.rubric_encoder(input_ids=uids, attention_mask=umask).last_hidden_state
            pooled = masked_mean_pool(hidden, umask)
        projected = self.rubric_projection(pooled)
        return projected[inverse].reshape(bsz, nt, nc, -1)

    def trait_mil_evidence(self, essay_hidden, sentence_ids, trait_definitions, trait_names=None):
        bsz, _, hidden = essay_hidden.shape
        valid = sentence_ids >= 0
        safe_ids = sentence_ids.clamp(min=0)
        ns = max(1, int(safe_ids.max().item()) + 1)
        sums = essay_hidden.new_zeros((bsz, ns, hidden))
        sums.scatter_add_(1, safe_ids.unsqueeze(-1).expand(-1,-1,hidden),
                          essay_hidden * valid.unsqueeze(-1).to(essay_hidden.dtype))
        counts = essay_hidden.new_zeros((bsz,ns))
        counts.scatter_add_(1, safe_ids, valid.to(essay_hidden.dtype))
        sentences = sums / counts.clamp(min=1).unsqueeze(-1)
        present = counts > 0
        empty = ~present.any(1)
        if empty.any():
            present[empty,0] = True
        names = list(self.trait_cols if trait_names is None else trait_names)
        queries = self.mil_query_proj(trait_definitions)
        logits, adapted_parts = [], []
        for j, trait in enumerate(names):
            adapted = self.trait_evidence_adapters[trait](sentences)
            adapted_parts.append(adapted)
            x = torch.tanh(self.mil_sentence_proj(adapted) + queries[:,j,None,:])
            scores = self.mil_attention_vector(x).squeeze(-1)
            scores = scores + self.trait_mil_strength*self.trait_mil_scorers[trait](adapted)
            logits.append(scores)
        logits = torch.stack(logits, dim=1).float().masked_fill(~present[:,None,:],-1e4)
        weights = torch.softmax(logits, dim=-1)
        return sentences, present, weights, torch.stack(adapted_parts,dim=1)

    def forward(self, input_ids, attention_mask, score_rubric_input_ids,
                score_rubric_attention_mask, candidate_mask, candidate_values_norm,
                token_type_ids=None, return_alignment=False, sentence_ids=None,
                trait_definition_ids=None, trait_definition_mask=None, trait_names=None):
        if sentence_ids is None or trait_definition_ids is None or trait_definition_mask is None:
            raise ValueError("Sentence IDs and trait definitions are required")
        essay_hidden = self.essay_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        rubric_vec = self.encode_score_rubrics(score_rubric_input_ids,score_rubric_attention_mask)
        definitions = self.encode_score_rubrics(trait_definition_ids.unsqueeze(2),
                                                trait_definition_mask.unsqueeze(2)).squeeze(2)
        names = list(self.trait_cols if trait_names is None else trait_names)
        sentences, present, mil_weights, adapted_sentences = self.trait_mil_evidence(
            essay_hidden, sentence_ids, definitions, names)
        evidence = self.essay_projection(adapted_sentences)
        # Similarity matrix [batch, trait, score-level, sentence].
        norm_e = F.normalize(evidence.float(),dim=-1,eps=1e-6)
        norm_r = F.normalize(rubric_vec.float(),dim=-1,eps=1e-6)
        sims = torch.einsum("btch,btnh->btcn",norm_r,norm_e)
        # MIL prior + score-level-specific soft evidence matching.
        prior = mil_weights.clamp_min(1e-8).log().unsqueeze(2) * self.mil_guidance_strength
        token_logits = sims/self.contrastive_temperature + prior
        token_logits = token_logits.masked_fill(~present[:,None,None,:],-1e4)
        evidence_weights = torch.softmax(token_logits,dim=-1)
        evidence_vec = torch.einsum("btcn,btnh->btch",evidence_weights,evidence.float())
        # Aggregate similarities at the sentence level (avoid length bias with normalised logsumexp).
        # MIL weights sum to 1; when strength=1 this is a weighted log-mean-exp.
        log_den = torch.logsumexp(prior.masked_fill(~present[:,None,None,:],-1e4),dim=-1)
        level_logits = torch.logsumexp(token_logits,dim=-1)-log_den
        level_logits = level_logits.masked_fill(candidate_mask < 0.5,-1e4)
        level_weights = torch.softmax(level_logits.float(),dim=-1)
        # Pair-features ensure regression requires both rubric and selected evidence.
        r = rubric_vec.float()
        pair = torch.cat([r,evidence_vec,r*evidence_vec,torch.abs(r-evidence_vec)],dim=-1)
        pooled_pair = (level_weights.unsqueeze(-1)*pair).sum(dim=2)
        pred = self.regression_mlp(pooled_pair).squeeze(-1)
        residuals = torch.stack([self.trait_regression_heads[t](pooled_pair[:,j])
                                 for j,t in enumerate(names)],dim=1)
        preds = torch.sigmoid(torch.logit(pred.clamp(1e-6,1-1e-6))+residuals)
        out = {"preds":preds,"level_logits":level_logits,"level_weights":level_weights,
               "mil_sentence_weights":mil_weights}
        if return_alignment:
            out.update({"rubric_vec":rubric_vec,"evidence_vec":evidence_vec,
                        "mil_sentence_vec":sentences,"mil_trait_sentence_vec":adapted_sentences,
                        "mil_sentence_present":present,"evidence_sentence_weights":evidence_weights,
                        "sentence_level_similarity":sims})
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
                         trait_definition_mask=batch["trait_definition_mask"].to(device))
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
    all_preds, all_probs, all_masks, all_indices, all_top_sentences = [], [], [], [], []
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
                return_alignment=True,
            )
            # Sentence count varies across batches, so reduce to one sentence index
            # per essay/trait before collecting batch outputs.
            best_level = out["level_weights"].argmax(dim=-1, keepdim=True)  # [B,T,1]
            top_per_level = out["evidence_sentence_weights"].argmax(dim=-1)  # [B,T,C]
            all_top_sentences.append(top_per_level.gather(-1, best_level).squeeze(-1).cpu().numpy())
            all_preds.append(out["preds"].cpu().numpy())
            all_probs.append(out["level_weights"].cpu().numpy())
            all_masks.append(batch["label_mask"].cpu().numpy())
            all_indices.append(batch["idx"].cpu().numpy())
    if not all_preds:
        return pd.DataFrame()

    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    top_sentences = np.concatenate(all_top_sentences)
    masks = np.concatenate(all_masks)
    indices = np.concatenate(all_indices)
    order = np.argsort(indices)
    preds, probs, masks, indices, top_sentences = preds[order], probs[order], masks[order], indices[order], top_sentences[order]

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
                row[f"top_evidence_sentence_{trait}"] = np.nan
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
            row[f"top_evidence_sentence_{trait}"] = int(top_sentences[row_pos, j])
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
    enable_lora = bool(args.unfreeze_rubric_encoder and args.rubric_lora_r > 0)
    if args.unfreeze_rubric_encoder and args.rubric_lora_r <= 0:
        raise ValueError("--unfreeze_rubric_encoder requires --rubric_lora_r > 0")
    if model.freeze_rubric_encoder == enable_lora:
        raise RuntimeError("Rubric model freeze mode is inconsistent with optimizer configuration")
    for name, param in model.rubric_encoder.named_parameters():
        param.requires_grad_(enable_lora and "lora_" in name)
    active = [name for name, param in model.rubric_encoder.named_parameters() if param.requires_grad]
    if enable_lora and not active:
        raise RuntimeError("No trainable rubric LoRA tensors found")
    print(f"Rubric LoRA enabled={enable_lora}; trainable tensors={len(active)}; backbone frozen", flush=True)

    essay, rubric, cross, align, other = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith("essay_encoder."): essay.append(p)
        elif name.startswith("rubric_encoder."): rubric.append(p)
        elif name.startswith(("essay_projection.", "rubric_projection.", "mil_", "trait_evidence_adapters.", "trait_mil_scorers.")): cross.append(p)
        elif name.startswith(("level_attention.", "regression_mlp.", "trait_regression_heads.", "trait_level_scorers.")): align.append(p)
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
        "model_architecture": "sentence_evidence_sbert_contrastive_v2_rubric_lora",
        "mil_guidance_strength": args.mil_guidance_strength,
        "mil_max_sentences": args.mil_max_sentences,
        "trait_adapter_bottleneck": args.trait_adapter_bottleneck,
        "trait_mil_hidden": args.trait_mil_hidden,
        "trait_attention_rank": args.trait_attention_rank,
        "trait_mil_strength": args.trait_mil_strength,
        "trait_level_hidden": args.trait_level_hidden,
        "trait_regression_hidden": args.trait_regression_hidden,
        "essay_model_name": args.essay_model_name,
        "rubric_model_name": args.rubric_model_name,
        "contrastive_temperature": args.contrastive_temperature,
        "rubric_lora_r": args.rubric_lora_r,
        "rubric_lora_alpha": args.rubric_lora_alpha,
        "rubric_lora_dropout": args.rubric_lora_dropout,
        "rubric_lora_target_modules": args.rubric_lora_target_modules,
        "rubric_lora_trained_in_base": bool(args.unfreeze_rubric_encoder and args.rubric_lora_r > 0),
        "trait_cols": list(trait_cols),
        "dropout": args.dropout,
        "cross_attn_heads": args.cross_attn_heads,
        "alignment_hidden": args.alignment_hidden,
        "pooling_type": args.pooling_type,
        "freeze_rubric_encoder": model.freeze_rubric_encoder,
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
        "contrastive_temperature": args.contrastive_temperature,
        "rubric_lora_r": args.rubric_lora_r,
        "rubric_lora_alpha": args.rubric_lora_alpha,
        "rubric_lora_dropout": args.rubric_lora_dropout,
        "rubric_lora_target_modules": args.rubric_lora_target_modules,
        "rubric_lora_trained_in_base": bool(args.unfreeze_rubric_encoder and args.rubric_lora_r > 0),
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
        "trait_mil_strength": args.trait_mil_strength,
        "trait_level_hidden": args.trait_level_hidden,
        "trait_regression_hidden": args.trait_regression_hidden,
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
    print("Architecture: sentence evidence + MiniLM rubric LoRA + contrastive matching", flush=True)
    print(f"Essay encoder: {args.essay_model_name}", flush=True)
    print(f"Rubric sentence encoder: {args.rubric_model_name}; LoRA training={args.unfreeze_rubric_encoder}", flush=True)

    df = pd.read_csv(args.data_path, sep=args.sep)
    df[args.prompt_col] = df[args.prompt_col].apply(normalize_prompt_id)
    trait_cols = [args.trait]
    if args.trait not in df.columns:
        raise ValueError(f"Required trait column {args.trait!r} missing from dataset")
    for trait in trait_cols:
        if trait in df.columns:
            df[trait] = pd.to_numeric(df[trait], errors="coerce")

    heldout = normalize_prompt_id(args.heldout_prompt)
    args.heldout_prompt = heldout
    all_prompts = sorted(df[args.prompt_col].astype(str).unique().tolist())
    if heldout not in all_prompts:
        raise ValueError(f"Held-out prompt {heldout} not found; found={all_prompts}")

    prompt_meta = load_prompt_meta(args.prompt_meta_json)
    valid_rubric_prompts = {
        pid for pid in all_prompts
        if get_score_level_rubric_items(prompt_meta, pid, args.trait, args.score_rubric_text_field,
                                        args.include_source_excerpt, args.source_excerpt_chars)
    }
    source_all = df[df[args.prompt_col] != heldout].copy()
    source_df = source_all[
        source_all[args.trait].notna() & source_all[args.prompt_col].isin(valid_rubric_prompts)
    ].copy().reset_index(drop=True)
    print(f"Trait source rows: {len(source_df)} / {len(source_all)}; "
          f"rubric-supported source prompts: {sorted(valid_rubric_prompts - {heldout})}", flush=True)
    if source_df.empty:
        raise ValueError("No source rows have selected-trait labels and score rubrics")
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
        trait_mil_strength=args.trait_mil_strength,
        trait_level_hidden=args.trait_level_hidden,
        trait_regression_hidden=args.trait_regression_hidden,
        rubric_lora_r=args.rubric_lora_r,
        rubric_lora_alpha=args.rubric_lora_alpha,
        rubric_lora_dropout=args.rubric_lora_dropout,
        rubric_lora_target_modules=args.rubric_lora_target_modules,
        contrastive_temperature=args.contrastive_temperature,
    ).to(device)
    optimizer = build_optimizer(model, args)
    rubric_lora_parameters = [(name, p) for name, p in model.rubric_encoder.named_parameters() if p.requires_grad and "lora_" in name]
    if args.unfreeze_rubric_encoder and not rubric_lora_parameters:
        raise RuntimeError("No rubric LoRA parameters found after optimizer construction")
    counts = count_parameters(model)
    print(f"Trainable params: {counts['trainable']:,} / {counts['total']:,}", flush=True)

    total_steps = max(1, math.ceil(len(train_loader) / args.grad_accum_steps) * args.num_epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_qwk, best_epoch, no_improve = -1e9, -1, 0
    best_path = os.path.join(args.output_dir, "best_checkpoint", "best_model.pt")
    reuse = bool(args.reuse_existing_checkpoint and os.path.isfile(best_path))
    if reuse:
        print(f"Reusing saved checkpoint for seed {args.seed}; skipping base training.", flush=True)
        history_path = os.path.join(args.output_dir, "training_history.json")
        if os.path.exists(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                past_history = json.load(f).get("history", [])
            valid_history = [row for row in past_history if row.get("dev_mean_qwk") is not None and math.isfinite(float(row["dev_mean_qwk"]))]
            if valid_history:
                best_row = max(valid_history, key=lambda row: float(row["dev_mean_qwk"]))
                best_qwk = float(best_row["dev_mean_qwk"])
                best_epoch = int(best_row["epoch"])
    history = []
    last_train_metrics = {}

    for epoch in range(1, (0 if reuse else args.num_epochs) + 1):
        model.train()
        # Rubric LoRA is trainable during base training.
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
                         trait_definition_mask=batch["trait_definition_mask"].to(device))
                reg = masked_regression_loss_local(out["preds"], labels, lmask, args.loss_type, args.huber_delta)
                ce = masked_level_ce_loss(out["level_logits"], cls, lmask, cmask)
                loss = args.regression_weight * reg + args.ce_weight * ce
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                # Verify actual gradient flow once per base seed before the first update.
                if epoch == 1 and step <= args.grad_accum_steps and rubric_lora_parameters:
                    grad_norms = [float(p.grad.detach().float().norm().item())
                                  for _, p in rubric_lora_parameters if p.grad is not None]
                    max_grad = max(grad_norms, default=0.0)
                    print(f"Rubric LoRA first-step gradient check: {len(grad_norms)}/{len(rubric_lora_parameters)} tensors have gradients; max norm={max_grad:.6g}", flush=True)
                    if not math.isfinite(max_grad) or max_grad <= 0:
                        raise RuntimeError("Rubric LoRA received no nonzero gradients; stopping rather than silently training frozen adapters")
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
