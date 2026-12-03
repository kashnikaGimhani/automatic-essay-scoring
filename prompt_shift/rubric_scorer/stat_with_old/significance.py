#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

PAIR_KEYS = [
    "heldout_prompt", "run_id", "base_seed", "split_seed",
    "adaptation_seed", "fewshot_k", "trait"
]


def load_lora(path):
    df = pd.read_csv(path)
    required = set(PAIR_KEYS + ["stage", "qwk"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    # This comparison concerns few-shot adapted models, not zero-shot rows.
    df = df[df["stage"].eq("lora_adapted")].copy()
    df["qwk"] = pd.to_numeric(df["qwk"], errors="coerce")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Paired Wilcoxon significance test: new model vs old model."
    )
    parser.add_argument("--new", required=True, help="CSV for the new model")
    parser.add_argument("--old", required=True, help="CSV for the old model")
    parser.add_argument("--output", default="significance_old_vs_new.csv")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--holm-scope", choices=["per_k", "global"], default="per_k",
        help="Correct across traits within each k (default), or across all tests."
    )
    args = parser.parse_args()

    new = load_lora(args.new)
    old = load_lora(args.old)

    # Ensure each pairing key identifies at most one observation in each file.
    for name, df in [("new", new), ("old", old)]:
        dup = df.duplicated(PAIR_KEYS, keep=False)
        if dup.any():
            raise ValueError(
                f"Duplicate paired observations in {name} file. "
                f"Check keys: {PAIR_KEYS}"
            )

    paired = new[PAIR_KEYS + ["qwk"]].merge(
        old[PAIR_KEYS + ["qwk"]],
        on=PAIR_KEYS,
        how="inner",
        suffixes=("_new", "_old"),
        validate="one_to_one"
    )

    rows = []
    for (prompt, k, trait), g in paired.groupby(
        ["heldout_prompt", "fewshot_k", "trait"], sort=True
    ):
        g = g.dropna(subset=["qwk_new", "qwk_old"]).copy()
        if g.empty:
            continue

        new_vals = g["qwk_new"].to_numpy(float)
        old_vals = g["qwk_old"].to_numpy(float)
        diff = new_vals - old_vals

        # Wilcoxon cannot infer a meaningful test if every paired difference is zero.
        if np.allclose(diff, 0.0):
            stat, p = 0.0, 1.0
        else:
            stat, p = wilcoxon(
                new_vals,
                old_vals,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto"
            )

        mean_diff = float(np.mean(diff))
        if mean_diff > 0:
            direction = "New > Old"
        elif mean_diff < 0:
            direction = "New < Old"
        else:
            direction = "New = Old"

        rows.append({
            "heldout_prompt": prompt,
            "fewshot_k": k,
            "trait": trait,
            "n_pairs": len(g),
            "new_mean": np.mean(new_vals),
            "new_std": np.std(new_vals, ddof=1) if len(g) > 1 else np.nan,
            "old_mean": np.mean(old_vals),
            "old_std": np.std(old_vals, ddof=1) if len(g) > 1 else np.nan,
            "mean_difference_new_minus_old": mean_diff,
            "median_difference_new_minus_old": np.median(diff),
            "wilcoxon_statistic": stat,
            "p_value": p,
            "direction": direction,
        })

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No valid paired lora_adapted observations were found.")

    results["p_value_holm"] = np.nan

    if args.holm_scope == "per_k":
        # Family = all traits compared at the same prompt and few-shot k.
        for _, idx in results.groupby(["heldout_prompt", "fewshot_k"]).groups.items():
            idx = list(idx)
            results.loc[idx, "p_value_holm"] = multipletests(
                results.loc[idx, "p_value"].to_numpy(),
                alpha=args.alpha,
                method="holm"
            )[1]
    else:
        results["p_value_holm"] = multipletests(
            results["p_value"].to_numpy(),
            alpha=args.alpha,
            method="holm"
        )[1]

    results["significant_raw"] = results["p_value"] < args.alpha
    results["significant_holm"] = results["p_value_holm"] < args.alpha

    # Friendly column order.
    cols = [
        "heldout_prompt", "fewshot_k", "trait", "n_pairs",
        "new_mean", "new_std", "old_mean", "old_std",
        "mean_difference_new_minus_old", "median_difference_new_minus_old",
        "wilcoxon_statistic", "p_value", "p_value_holm",
        "significant_raw", "significant_holm", "direction"
    ]
    results = results[cols].sort_values(
        ["heldout_prompt", "fewshot_k", "trait"]
    )
    results.to_csv(args.output, index=False)

    print(f"Saved: {args.output}")
    print(f"Holm correction scope: {args.holm_scope}")
    print(f"alpha = {args.alpha}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

# python3 significance.py \
#   --new "new_model.csv" \
#   --old "old_model.csv" \
#   --output significance_old_vs_new.csv