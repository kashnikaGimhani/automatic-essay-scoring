#!/usr/bin/env python3
"""
Create target-prompt few-shot splits for research experiments.

Improved protocol implemented here:
1. For each held-out prompt, create ONE fixed target test set.
   - Default: stratified/proportional by the selected balance label.
   - The same test set is reused for all seeds, all k values, and all methods.

2. For each seed, create separate target train and validation pools from the
   remaining target-prompt data.
   - train_pool and dev_pool are fully disjoint.
   - test is fully disjoint from both pools.

3. For each k, use K labelled target examples for adaptation and K labelled
   target examples for validation:
      fewshot_k = first k examples from train_pool
      dev_k     = first k examples from dev_pool

4. The few-shot sets are nested:
      fewshot_8 ⊂ fewshot_16 ⊂ fewshot_32 ...
   and the dev sets are also nested:
      dev_8 ⊂ dev_16 ⊂ dev_32 ...

5. The fixed seeds are controlled by --seeds.
   Default seeds: 12,22,32,42,52

Output structure:
    output_dir/
      split_summary.csv
      heldout_<prompt>/
        test.tsv
        remaining_after_test.tsv
        fixed_test_manifest.json
        seed_12/
          train_pool_max_<max_k>.tsv
          dev_pool_max_<max_k>.tsv
          fewshot_8.tsv
          dev_8.tsv
          ...
          split_manifest.json
        seed_22/
          ...
"""

import argparse
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


BALANCE_LABEL_COL = "__balance_label__"
ROW_ID_COL = "__split_row_id__"


# -----------------------------------------------------------------------------
# Basic helpers
# -----------------------------------------------------------------------------


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def normalize_prompt_id(value) -> str:
    """Normalize prompt IDs such as 2.0 -> '2'."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def parse_str_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_int_list(text: str) -> List[int]:
    values = []
    for item in parse_str_list(text):
        values.append(int(item))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def parse_prompt_list(text: str, all_prompts: Sequence[str]) -> List[str]:
    text = str(text).strip()
    if text.lower() == "all":
        return list(all_prompts)
    requested = [normalize_prompt_id(x) for x in parse_str_list(text)]
    missing = sorted(set(requested) - set(all_prompts))
    if missing:
        raise ValueError(
            f"Requested heldout prompt(s) not found: {missing}. Available prompts: {list(all_prompts)}"
        )
    return requested


def stable_prompt_offset(prompt_id: str) -> int:
    """Stable deterministic prompt-specific offset for RNG seeds."""
    return sum(ord(c) for c in str(prompt_id))


def label_counts(df: pd.DataFrame, label_col: str = BALANCE_LABEL_COL) -> Dict[str, int]:
    if label_col not in df.columns:
        return {}
    counts = df[label_col].astype(str).value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def ids_for_manifest(df: pd.DataFrame, id_col: str) -> List:
    if id_col in df.columns:
        return df[id_col].tolist()
    return df[ROW_ID_COL].tolist()


def row_ids(df: pd.DataFrame) -> set:
    return set(df[ROW_ID_COL].tolist())


def check_disjoint(df_a: pd.DataFrame, name_a: str, df_b: pd.DataFrame, name_b: str) -> None:
    overlap = row_ids(df_a).intersection(row_ids(df_b))
    if overlap:
        shown = sorted(list(overlap))[:10]
        raise RuntimeError(
            f"Overlap detected between {name_a} and {name_b}. First overlapping row IDs: {shown}"
        )


def save_split(df: pd.DataFrame, path: str) -> None:
    """Save a public split file without internal helper columns."""
    out_df = df.drop(columns=[BALANCE_LABEL_COL, ROW_ID_COL], errors="ignore")
    out_df.to_csv(path, sep="\t", index=False)


# -----------------------------------------------------------------------------
# Arguments
# -----------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create fixed-test repeated K-shot + K-validation splits for target-prompt "
            "few-shot AES experiments."
        )
    )

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--sep", type=str, default="\t")

    parser.add_argument("--prompt_col", type=str, default="essay_set")
    parser.add_argument("--id_col", type=str, default="essay_id")

    parser.add_argument(
        "--heldout_prompts",
        type=str,
        default="all",
        help='Comma list like "1,2,3" or "all".',
    )
    parser.add_argument(
        "--fewshot_sizes",
        type=str,
        default="8,16,32,64,128",
        help='Comma list like "8,16,32,64,128".',
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="12,22,32,42,52",
        help='Comma list of repeat seeds. Default: "12,22,32,42,52".',
    )

    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.2,
        help="Target-prompt test ratio. The script may reduce this if needed to preserve 2*max_k non-test rows.",
    )
    parser.add_argument(
        "--test_seed",
        type=int,
        default=42,
        help="Seed used only for the fixed test split. The test split is not repeated.",
    )

    parser.add_argument(
        "--test_stratification",
        type=str,
        default="proportional",
        choices=["proportional", "random"],
        help=(
            "How to create the fixed test set. 'proportional' preserves the balance-label "
            "distribution approximately; 'random' uses a plain random test split."
        ),
    )
    parser.add_argument(
        "--support_sampling",
        type=str,
        default="balanced",
        choices=["balanced", "random"],
        help=(
            "How to order train/dev pools for nested prefixes. 'balanced' gives approximately "
            "balanced prefixes by score label; 'random' uses random prefixes."
        ),
    )

    parser.add_argument(
        "--balance_col",
        type=str,
        default="overall",
        help=(
            "Preferred column used for stratification/balancing, e.g. overall or overall_score. "
            "If missing, --balance_fallback_cols and then --balance_trait_cols are considered."
        ),
    )
    parser.add_argument(
        "--balance_fallback_cols",
        type=str,
        default="overall_score,target",
        help="Comma-separated fallback score columns used if --balance_col is missing.",
    )
    parser.add_argument(
        "--balance_trait_cols",
        type=str,
        default="",
        help=(
            "Optional comma-separated trait columns used to compute a rounded mean balance label "
            "if no balance score column exists, e.g. "
            "content,organization,word_choice,sentence_fluency,conventions."
        ),
    )
    parser.add_argument(
        "--balance_bins",
        type=int,
        default=0,
        help=(
            "Optional number of quantile bins for balance labels. Use 0 to balance by exact score labels. "
            "For sparse scores, 3 bins can be safer than exact score balancing."
        ),
    )

    return parser.parse_args()


# -----------------------------------------------------------------------------
# Balance label creation
# -----------------------------------------------------------------------------


def choose_balance_raw_score(df: pd.DataFrame, args) -> Tuple[pd.Series, str]:
    """Choose the numeric score series used to create balance labels."""
    candidate_cols = []
    if args.balance_col:
        candidate_cols.append(args.balance_col)
    candidate_cols.extend(parse_str_list(args.balance_fallback_cols))

    # Preserve order while removing duplicates.
    seen = set()
    candidate_cols = [c for c in candidate_cols if not (c in seen or seen.add(c))]

    for col in candidate_cols:
        if col in df.columns:
            raw = pd.to_numeric(df[col], errors="coerce")
            return raw, f"score_column:{col}"

    trait_cols = parse_str_list(args.balance_trait_cols)
    if not trait_cols:
        raise ValueError(
            "Could not find a balance score column. Tried columns: "
            f"{candidate_cols}. Either set --balance_col to an existing column or provide "
            "--balance_trait_cols."
        )

    missing = [c for c in trait_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns from --balance_trait_cols: {missing}")

    raw = df[trait_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1).round()
    return raw, f"rounded_mean_traits:{','.join(trait_cols)}"


def make_balance_label(df: pd.DataFrame, args) -> Tuple[pd.Series, str]:
    """Return balance labels plus a human-readable source description."""
    raw, source = choose_balance_raw_score(df, args)

    if raw.isna().any():
        bad_n = int(raw.isna().sum())
        raise ValueError(
            f"Found {bad_n} missing/non-numeric values in balance labels from {source}. "
            "Check --balance_col, --balance_fallback_cols, or --balance_trait_cols."
        )

    if args.balance_bins and args.balance_bins > 1 and raw.nunique() > args.balance_bins:
        labels = pd.qcut(raw, q=args.balance_bins, duplicates="drop").astype(str)
        return labels, f"{source};quantile_bins:{args.balance_bins}"

    if np.allclose(raw.values, np.round(raw.values)):
        labels = raw.round().astype(int).astype(str)
    else:
        labels = raw.astype(str)
    return labels, source


# -----------------------------------------------------------------------------
# Sampling logic
# -----------------------------------------------------------------------------


def compute_test_size(n: int, test_ratio: float, max_k: int) -> int:
    """
    Compute test size while ensuring enough non-test examples remain for:
        max_k train examples + max_k dev examples.
    """
    if n < 3:
        raise ValueError(f"Need at least 3 target samples, but got n={n}")

    n_test = max(1, int(round(n * test_ratio)))
    required_non_test = 2 * max_k

    while n - n_test < required_non_test and n_test > 1:
        n_test -= 1

    if n - n_test < required_non_test:
        raise ValueError(
            f"Not enough target samples for K-shot + K-validation. n={n}, "
            f"available_after_test={n - n_test}, max_k={max_k}, required_after_test={required_non_test}. "
            "Reduce few-shot sizes, reduce test_ratio, or use a smaller validation budget."
        )

    return n_test


def proportional_quotas(counts: Dict[str, int], total_n: int, rng: np.random.RandomState) -> Dict[str, int]:
    """Allocate total_n approximately proportional to group counts."""
    if total_n <= 0:
        raise ValueError("total_n must be positive")

    labels = sorted(counts.keys())
    total_available = sum(counts.values())
    if total_n > total_available:
        raise ValueError(f"Cannot allocate {total_n} examples from only {total_available} rows")

    exact = {label: total_n * counts[label] / total_available for label in labels}
    quotas = {label: int(np.floor(exact[label])) for label in labels}
    remaining = total_n - sum(quotas.values())

    # Randomized tie-breaker, deterministic under rng.
    tie_noise = {label: rng.rand() for label in labels}
    labels_by_remainder = sorted(
        labels,
        key=lambda label: (exact[label] - quotas[label], tie_noise[label]),
        reverse=True,
    )

    for label in labels_by_remainder:
        if remaining <= 0:
            break
        if quotas[label] < counts[label]:
            quotas[label] += 1
            remaining -= 1

    # Safety fallback in unusual cases.
    while remaining > 0:
        candidates = [label for label in labels if quotas[label] < counts[label]]
        if not candidates:
            break
        rng.shuffle(candidates)
        for label in candidates:
            if remaining <= 0:
                break
            quotas[label] += 1
            remaining -= 1

    if sum(quotas.values()) != total_n:
        raise RuntimeError(f"Quota allocation failed: requested {total_n}, got {sum(quotas.values())}")

    return quotas


def stratified_sample_positions(
    df: pd.DataFrame,
    n: int,
    rng: np.random.RandomState,
    label_col: str = BALANCE_LABEL_COL,
) -> List[int]:
    """Sample n row positions approximately proportional to label distribution."""
    if len(df) < n:
        raise ValueError(f"Cannot sample n={n} from only {len(df)} rows")
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    label_values = df[label_col].astype(str).values
    labels = sorted(pd.unique(label_values).tolist())
    counts = {label: int(np.sum(label_values == label)) for label in labels}
    quotas = proportional_quotas(counts, n, rng)

    selected: List[int] = []
    for label in labels:
        positions = np.where(label_values == label)[0].tolist()
        rng.shuffle(positions)
        selected.extend(positions[: quotas[label]])

    if len(selected) != n:
        raise RuntimeError(f"Stratified sample failed: requested {n}, selected {len(selected)}")

    rng.shuffle(selected)
    return selected


def random_positions(df: pd.DataFrame, n: int, rng: np.random.RandomState) -> List[int]:
    if len(df) < n:
        raise ValueError(f"Cannot sample n={n} from only {len(df)} rows")
    return rng.permutation(len(df))[:n].tolist()


def nested_balanced_order_positions(
    df: pd.DataFrame,
    max_k: int,
    rng: np.random.RandomState,
    label_col: str = BALANCE_LABEL_COL,
) -> List[int]:
    """
    Return an ordering of max_k row positions whose prefixes are approximately balanced.

    The method shuffles rows within each label, shuffles label order, then round-robins
    through labels. This makes fewshot_8, fewshot_16, ..., fewshot_max_k nested while
    keeping each prefix approximately balanced when possible.
    """
    if len(df) < max_k:
        raise ValueError(f"Cannot create max_k={max_k} order from only {len(df)} rows")
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    label_values = df[label_col].astype(str).values
    labels = sorted(pd.unique(label_values).tolist())
    rng.shuffle(labels)

    grouped_positions: Dict[str, List[int]] = {}
    for label in labels:
        positions = np.where(label_values == label)[0].tolist()
        rng.shuffle(positions)
        grouped_positions[label] = positions

    selected: List[int] = []
    while len(selected) < max_k:
        progressed = False
        for label in labels:
            if len(selected) >= max_k:
                break
            if grouped_positions[label]:
                selected.append(grouped_positions[label].pop(0))
                progressed = True
        if not progressed:
            break

    if len(selected) != max_k:
        raise RuntimeError(
            f"Nested balanced ordering failed: requested max_k={max_k}, selected {len(selected)}"
        )

    return selected


def make_pool_order_positions(
    df: pd.DataFrame,
    max_k: int,
    rng: np.random.RandomState,
    support_sampling: str,
) -> List[int]:
    if support_sampling == "balanced":
        return nested_balanced_order_positions(df, max_k=max_k, rng=rng)
    if support_sampling == "random":
        return random_positions(df, n=max_k, rng=rng)
    raise ValueError(f"Unknown support_sampling: {support_sampling}")


# -----------------------------------------------------------------------------
# Main split creation
# -----------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    df = pd.read_csv(args.data_path, sep=args.sep)
    if args.prompt_col not in df.columns:
        raise ValueError(f"Prompt column not found: {args.prompt_col}")

    # Stable internal row ID is used for leakage checks and manifests.
    if ROW_ID_COL in df.columns or BALANCE_LABEL_COL in df.columns:
        raise ValueError(
            f"Input data already contains one of the reserved columns: {ROW_ID_COL}, {BALANCE_LABEL_COL}"
        )

    df[ROW_ID_COL] = np.arange(len(df))
    df[args.prompt_col] = df[args.prompt_col].apply(normalize_prompt_id)

    balance_labels, balance_source = make_balance_label(df, args)
    df[BALANCE_LABEL_COL] = balance_labels

    all_prompts = sorted(df[args.prompt_col].astype(str).unique().tolist())
    heldout_prompts = parse_prompt_list(args.heldout_prompts, all_prompts)
    fewshot_sizes = sorted(parse_int_list(args.fewshot_sizes))
    seeds = parse_int_list(args.seeds)
    max_k = max(fewshot_sizes)

    summary_rows = []

    for heldout_prompt in heldout_prompts:
        target_df = df[df[args.prompt_col] == heldout_prompt].copy().reset_index(drop=True)
        if len(target_df) == 0:
            print(f"Skipping heldout prompt {heldout_prompt}: no rows found")
            continue

        n_test = compute_test_size(n=len(target_df), test_ratio=args.test_ratio, max_k=max_k)

        prompt_dir = os.path.join(args.output_dir, f"heldout_{heldout_prompt}")
        ensure_dir(prompt_dir)

        # ------------------------------------------------------------------
        # Fixed test split: created once per held-out prompt.
        # ------------------------------------------------------------------
        fixed_test_seed = args.test_seed + stable_prompt_offset(heldout_prompt)
        test_rng = np.random.RandomState(fixed_test_seed)

        if args.test_stratification == "proportional":
            test_positions = stratified_sample_positions(target_df, n=n_test, rng=test_rng)
        else:
            test_positions = random_positions(target_df, n=n_test, rng=test_rng)

        test_df = target_df.iloc[test_positions].copy().reset_index(drop=True)
        remaining_df = target_df.drop(index=test_positions).copy().reset_index(drop=True)

        test_path = os.path.join(prompt_dir, "test.tsv")
        remaining_path = os.path.join(prompt_dir, "remaining_after_test.tsv")
        save_split(test_df, test_path)
        save_split(remaining_df, remaining_path)

        fixed_manifest = {
            "heldout_prompt": heldout_prompt,
            "fixed_test_seed": int(fixed_test_seed),
            "base_test_seed": int(args.test_seed),
            "repeat_seeds": seeds,
            "fewshot_sizes": fewshot_sizes,
            "max_k": int(max_k),
            "test_ratio_requested": float(args.test_ratio),
            "test_stratification": args.test_stratification,
            "support_sampling": args.support_sampling,
            "balance_source": balance_source,
            "balance_bins": int(args.balance_bins),
            "n_target_total": int(len(target_df)),
            "n_test": int(len(test_df)),
            "n_remaining_after_test": int(len(remaining_df)),
            "test_path": os.path.basename(test_path),
            "remaining_after_test_path": os.path.basename(remaining_path),
            "test_ids": ids_for_manifest(test_df, args.id_col),
            "remaining_ids": ids_for_manifest(remaining_df, args.id_col),
            "test_balance_counts": label_counts(test_df),
            "remaining_balance_counts": label_counts(remaining_df),
        }
        save_json(fixed_manifest, os.path.join(prompt_dir, "fixed_test_manifest.json"))

        # ------------------------------------------------------------------
        # Repeat-specific K-shot train/dev pools.
        # ------------------------------------------------------------------
        for repeat_idx, seed in enumerate(seeds, start=1):
            repeat_seed = int(seed) + stable_prompt_offset(heldout_prompt)
            rng = np.random.RandomState(repeat_seed)

            seed_dir = os.path.join(prompt_dir, f"seed_{seed}")
            ensure_dir(seed_dir)

            train_positions = make_pool_order_positions(
                remaining_df,
                max_k=max_k,
                rng=rng,
                support_sampling=args.support_sampling,
            )
            train_pool_df = remaining_df.iloc[train_positions].copy().reset_index(drop=True)

            dev_candidate_df = remaining_df.drop(index=train_positions).copy().reset_index(drop=True)
            if len(dev_candidate_df) < max_k:
                raise ValueError(
                    f"Not enough rows left for dev_pool after train_pool. heldout={heldout_prompt}, "
                    f"seed={seed}, left={len(dev_candidate_df)}, max_k={max_k}"
                )

            dev_positions = make_pool_order_positions(
                dev_candidate_df,
                max_k=max_k,
                rng=rng,
                support_sampling=args.support_sampling,
            )
            dev_pool_df = dev_candidate_df.iloc[dev_positions].copy().reset_index(drop=True)

            # Strong leakage checks.
            check_disjoint(test_df, "fixed_test", train_pool_df, "train_pool")
            check_disjoint(test_df, "fixed_test", dev_pool_df, "dev_pool")
            check_disjoint(train_pool_df, "train_pool", dev_pool_df, "dev_pool")

            train_pool_path = os.path.join(seed_dir, f"train_pool_max_{max_k}.tsv")
            dev_pool_path = os.path.join(seed_dir, f"dev_pool_max_{max_k}.tsv")
            save_split(train_pool_df, train_pool_path)
            save_split(dev_pool_df, dev_pool_path)

            manifest = {
                "heldout_prompt": heldout_prompt,
                "repeat_idx": int(repeat_idx),
                "seed": int(seed),
                "effective_seed_with_prompt_offset": int(repeat_seed),
                "fixed_test_seed": int(fixed_test_seed),
                "fewshot_sizes": fewshot_sizes,
                "max_k": int(max_k),
                "test_path": os.path.relpath(test_path, seed_dir),
                "train_pool_path": os.path.basename(train_pool_path),
                "dev_pool_path": os.path.basename(dev_pool_path),
                "balance_source": balance_source,
                "balance_bins": int(args.balance_bins),
                "test_stratification": args.test_stratification,
                "support_sampling": args.support_sampling,
                "n_target_total": int(len(target_df)),
                "n_test": int(len(test_df)),
                "n_remaining_after_test": int(len(remaining_df)),
                "n_train_pool": int(len(train_pool_df)),
                "n_dev_pool": int(len(dev_pool_df)),
                "test_ids": ids_for_manifest(test_df, args.id_col),
                "train_pool_ids": ids_for_manifest(train_pool_df, args.id_col),
                "dev_pool_ids": ids_for_manifest(dev_pool_df, args.id_col),
                "test_balance_counts": label_counts(test_df),
                "train_pool_balance_counts": label_counts(train_pool_df),
                "dev_pool_balance_counts": label_counts(dev_pool_df),
                "fewshot_subsets": {},
            }

            for k in fewshot_sizes:
                fewshot_df = train_pool_df.iloc[:k].copy().reset_index(drop=True)
                dev_df = dev_pool_df.iloc[:k].copy().reset_index(drop=True)

                check_disjoint(test_df, "fixed_test", fewshot_df, f"fewshot_{k}")
                check_disjoint(test_df, "fixed_test", dev_df, f"dev_{k}")
                check_disjoint(fewshot_df, f"fewshot_{k}", dev_df, f"dev_{k}")

                fewshot_path = os.path.join(seed_dir, f"fewshot_{k}.tsv")
                dev_path = os.path.join(seed_dir, f"dev_{k}.tsv")
                save_split(fewshot_df, fewshot_path)
                save_split(dev_df, dev_path)

                fewshot_ids = ids_for_manifest(fewshot_df, args.id_col)
                dev_ids = ids_for_manifest(dev_df, args.id_col)

                manifest["fewshot_subsets"][str(k)] = {
                    "fewshot_path": os.path.basename(fewshot_path),
                    "dev_path": os.path.basename(dev_path),
                    "fewshot_n": int(len(fewshot_df)),
                    "dev_n": int(len(dev_df)),
                    "fewshot_ids": fewshot_ids,
                    "dev_ids": dev_ids,
                    "fewshot_balance_counts": label_counts(fewshot_df),
                    "dev_balance_counts": label_counts(dev_df),
                }

                summary_rows.append(
                    {
                        "heldout_prompt": heldout_prompt,
                        "repeat_idx": repeat_idx,
                        "seed": seed,
                        "fewshot_k": k,
                        "n_target_total": len(target_df),
                        "n_test": len(test_df),
                        "n_remaining_after_test": len(remaining_df),
                        "n_fewshot_train": len(fewshot_df),
                        "n_dev": len(dev_df),
                        "labelled_target_budget_train_plus_dev": len(fewshot_df) + len(dev_df),
                        "test_stratification": args.test_stratification,
                        "support_sampling": args.support_sampling,
                        "balance_source": balance_source,
                        "fewshot_balance_counts": json.dumps(label_counts(fewshot_df), sort_keys=True),
                        "dev_balance_counts": json.dumps(label_counts(dev_df), sort_keys=True),
                        "test_balance_counts": json.dumps(label_counts(test_df), sort_keys=True),
                    }
                )

            save_json(manifest, os.path.join(seed_dir, "split_manifest.json"))
            print(f"Saved splits: heldout={heldout_prompt}, seed={seed}")

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(os.path.join(args.output_dir, "split_summary.csv"), index=False)

    print("Done.")


if __name__ == "__main__":
    main()


# -----------------------------------------------------------------------------
# Example usage
# -----------------------------------------------------------------------------
#
# python3 create_data_splits.py \
#   --data_path ../data/asap_train_with_all_traits.tsv \
#   --output_dir target_splits_v4 \
#   --heldout_prompts 1,3,5,7,8 \
#   --fewshot_sizes 8,16,32,64,128 \
#   --seeds 12,22,32,42,52 \
#   --test_ratio 0.2 \
#   --test_seed 42 \
#   --balance_col overall \
#   --sep $'\t'
#
# If exact score labels are sparse, use score bins:
#
# python3 create_fewshot_splits_improved_protocol.py \
#   --data_path ../data/asap_train_with_all_traits.tsv \
#   --output_dir target_splits_improved_bins \
#   --heldout_prompts 2,4,6 \
#   --fewshot_sizes 8,16,32,64,128 \
#   --seeds 12,22,32,42,52 \
#   --test_ratio 0.2 \
#   --test_seed 42 \
#   --balance_col overall \
#   --balance_bins 3 \
#   --sep $'\t'
