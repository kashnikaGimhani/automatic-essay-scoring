#!/usr/bin/env python3
"""
Trait-wise paired significance testing: Full model vs Ablation model.

Expected input format (both CSVs):
    stage, model_label, heldout_prompt, seed, base_seed, split_seed,
    adaptation_seed, run_id, is_repeat, schedule_phase, repeat_name,
    fewshot_k, trait, n, qwk

The script:
1. Reads the Full and Ablation result CSVs.
2. Keeps the requested stage (default: lora_adapted).
3. Pairs runs by heldout_prompt + fewshot_k + trait + run_id.
4. Runs a two-sided Wilcoxon signed-rank test for each trait and few-shot k.
5. Applies Holm multiple-comparison correction within each few-shot k.
6. Saves a detailed CSV.

Usage:
    python3 significance.py \
        --full full_model.csv \
        --ablation investi_1.csv \
        --output significance_results.csv

Optional:
    --stage lora_adapted
    --alpha 0.05
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PAIR_KEYS = ["heldout_prompt", "fewshot_k", "trait", "run_id"]


def holm_correction(p_values):
    """
    Holm-Bonferroni adjusted p-values.
    NaN p-values remain NaN.
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_idx = np.where(~np.isnan(p_values))[0]
    if len(valid_idx) == 0:
        return adjusted

    valid_p = p_values[valid_idx]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]
    m = len(sorted_p)

    sorted_adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for i, p in enumerate(sorted_p):
        adj = (m - i) * p
        running_max = max(running_max, adj)
        sorted_adjusted[i] = min(running_max, 1.0)

    unsorted_adjusted = np.empty(m, dtype=float)
    unsorted_adjusted[order] = sorted_adjusted
    adjusted[valid_idx] = unsorted_adjusted

    return adjusted


def load_results(path, stage, label):
    df = pd.read_csv(path)

    required = set(PAIR_KEYS + ["qwk", "stage"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{label} file is missing required columns: {sorted(missing)}"
        )

    df = df[df["stage"] == stage].copy()

    if df.empty:
        raise ValueError(
            f"No rows with stage='{stage}' were found in {label} file: {path}"
        )

    # QWK must be numeric; unavailable traits become NaN and are excluded later.
    df["qwk"] = pd.to_numeric(df["qwk"], errors="coerce")

    # There should be only one QWK value per paired run/trait/k.
    duplicates = df.duplicated(PAIR_KEYS, keep=False)
    if duplicates.any():
        example = df.loc[duplicates, PAIR_KEYS].head()
        raise ValueError(
            f"{label} contains duplicate rows for the same pairing keys.\n"
            f"Example:\n{example.to_string(index=False)}"
        )

    return df[PAIR_KEYS + ["qwk"]].copy()


def compare_group(group, alpha):
    full = group["qwk_full"].to_numpy(dtype=float)
    ablation = group["qwk_ablation"].to_numpy(dtype=float)

    valid = ~(np.isnan(full) | np.isnan(ablation))
    full = full[valid]
    ablation = ablation[valid]

    n_pairs = len(full)

    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "full_mean": np.nan,
            "full_std": np.nan,
            "ablation_mean": np.nan,
            "ablation_std": np.nan,
            "mean_difference_full_minus_ablation": np.nan,
            "median_difference_full_minus_ablation": np.nan,
            "wilcoxon_statistic": np.nan,
            "p_value": np.nan,
        }

    difference = full - ablation

    # If every paired difference is exactly zero, scipy's default Wilcoxon
    # cannot compute the usual statistic. The models are identical for this
    # comparison, so p=1 is appropriate.
    if np.allclose(difference, 0.0):
        statistic = 0.0
        p_value = 1.0
    else:
        try:
            result = wilcoxon(
                full,
                ablation,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )
            statistic = float(result.statistic)
            p_value = float(result.pvalue)
        except ValueError as exc:
            warnings.warn(f"Wilcoxon test failed: {exc}")
            statistic = np.nan
            p_value = np.nan

    return {
        "n_pairs": n_pairs,
        "full_mean": np.mean(full),
        "full_std": np.std(full, ddof=1) if n_pairs > 1 else np.nan,
        "ablation_mean": np.mean(ablation),
        "ablation_std": np.std(ablation, ddof=1) if n_pairs > 1 else np.nan,
        "mean_difference_full_minus_ablation": np.mean(difference),
        "median_difference_full_minus_ablation": np.median(difference),
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Trait-wise paired Wilcoxon test: Full vs Ablation."
    )
    parser.add_argument("--full", required=True, help="Full model result CSV")
    parser.add_argument(
        "--ablation", required=True, help="Ablation model result CSV"
    )
    parser.add_argument(
        "--output",
        default="trait_significance_full_vs_ablation.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--stage",
        default="lora_adapted",
        help="Stage to compare (default: lora_adapted)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold (default: 0.05)",
    )
    args = parser.parse_args()

    full_df = load_results(args.full, args.stage, "Full")
    ablation_df = load_results(args.ablation, args.stage, "Ablation")

    # Inner merge ensures that only genuinely matched repeats are tested.
    paired = full_df.merge(
        ablation_df,
        on=PAIR_KEYS,
        how="inner",
        suffixes=("_full", "_ablation"),
        validate="one_to_one",
    )

    if paired.empty:
        raise ValueError(
            "No matched Full/Ablation rows were found. "
            "Check heldout_prompt, fewshot_k, trait, run_id, and stage."
        )

    rows = []

    for (prompt, k, trait), group in paired.groupby(
        ["heldout_prompt", "fewshot_k", "trait"], sort=True
    ):
        stats = compare_group(group, args.alpha)
        rows.append(
            {
                "heldout_prompt": prompt,
                "fewshot_k": k,
                "trait": trait,
                **stats,
            }
        )

    results = pd.DataFrame(rows)

    # Correct trait-wise p-values separately within each few-shot setting.
    results["p_value_holm"] = np.nan

    for (prompt, k), idx in results.groupby(
        ["heldout_prompt", "fewshot_k"]
    ).groups.items():
        results.loc[idx, "p_value_holm"] = holm_correction(
            results.loc[idx, "p_value"].to_numpy()
        )

    results["significant_raw"] = results["p_value"] < args.alpha
    results["significant_holm"] = results["p_value_holm"] < args.alpha

    def direction(row):
        d = row["mean_difference_full_minus_ablation"]
        if pd.isna(d):
            return "NA"
        if np.isclose(d, 0.0):
            return "Equal"
        return "Full > Ablation" if d > 0 else "Ablation > Full"

    results["direction"] = results.apply(direction, axis=1)

    # Friendly column order.
    columns = [
        "heldout_prompt",
        "fewshot_k",
        "trait",
        "n_pairs",
        "full_mean",
        "full_std",
        "ablation_mean",
        "ablation_std",
        "mean_difference_full_minus_ablation",
        "median_difference_full_minus_ablation",
        "wilcoxon_statistic",
        "p_value",
        "p_value_holm",
        "significant_raw",
        "significant_holm",
        "direction",
    ]
    results = results[columns]

    results.to_csv(args.output, index=False)

    print("\nTrait-wise Full vs Ablation significance results")
    print("=" * 80)
    print(results.to_string(index=False))
    print(f"\nSaved to: {args.output}")
    print(
        "\nUse 'p_value_holm' and 'significant_holm' for the "
        "multiple-comparison-corrected interpretation."
    )


if __name__ == "__main__":
    main()
