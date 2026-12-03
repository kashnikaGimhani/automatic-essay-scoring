#!/usr/bin/env python3

"""
Paired Wilcoxon significance testing for FULL vs BASELINE AES models.

PAIRING LOGIC
-------------
Few-shot settings (K > 0):
    Pair Full and Baseline by run_id.
    Expected matched pairs: 30.

Zero-shot setting (K = 0):
    Pair Full and Baseline by base_seed.
    Expected matched pairs: 5.

Why zero-shot is different:
    In the provided data format, Baseline zero-shot results have:
        run_id = missing
        split_seed = missing
        adaptation_seed = missing

    They are stored once per base seed:
        12, 22, 32, 42, 52

    The Full-model zero-shot file may repeat the same zero-shot QWK
    several times for the same base seed because the 30-run schedule
    contains different split/adaptation combinations that do not
    change the zero-shot prediction.

    Therefore, for K=0 this script first collapses duplicate Full
    zero-shot rows within:
        aggregation_type × target × base_seed

    It verifies that repeated QWK values are identical (within a
    small tolerance), then keeps one value per base seed.

Tests
-----
For every:
    fewshot_k × aggregation_type × target

the script performs:
    two-sided paired Wilcoxon signed-rank test

Holm correction:
    Applied separately within each:
        aggregation_type × fewshot_k

So:
    - the 8 prompt tests at K=8 are corrected together
    - the trait tests at K=8 are corrected together
    - zero-shot prompt tests form their own family
    - zero-shot trait tests form their own family

Inputs
------
python3 significance_test_fb_fixed.py \
    --full full_model/statistical_test_input.csv \
    --baseline baseline_model/statistical_test_input.csv \
    --output_dir significance_full_vs_baseline

Outputs
-------
descriptive_summary.csv
full_vs_baseline_wilcoxon.csv
paper_ready_results.csv
pairing_validation.csv
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata


REQUIRED_COLUMNS = {
    "fewshot_k",
    "aggregation_type",
    "target",
    "qwk",
    "base_seed",
}


def clean_columns(df):
    df = df.copy()
    df.columns = [
        str(c).strip().replace("**", "").replace("\\_", "_")
        for c in df.columns
    ]
    return df


def normalize_identifier(series):
    """
    Convert identifiers such as 1.0 -> "1".
    Missing values remain missing.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series(index=series.index, dtype="object")

    numeric_mask = numeric.notna()

    result.loc[numeric_mask] = numeric.loc[numeric_mask].apply(
        lambda x: str(int(x)) if float(x).is_integer() else str(x)
    )

    non_numeric_mask = ~numeric_mask & series.notna()
    result.loc[non_numeric_mask] = (
        series.loc[non_numeric_mask].astype(str).str.strip()
    )

    return result


def load_model_file(path, model_name):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)
    df = clean_columns(df)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}"
        )

    df["qwk"] = pd.to_numeric(df["qwk"], errors="coerce")
    df["fewshot_k"] = pd.to_numeric(df["fewshot_k"], errors="coerce")
    df["base_seed"] = pd.to_numeric(df["base_seed"], errors="coerce")

    if "run_id" in df.columns:
        df["run_id"] = normalize_identifier(df["run_id"])
    else:
        df["run_id"] = np.nan

    for col in ["split_seed", "adaptation_seed"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["aggregation_type"] = (
        df["aggregation_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["target"] = (
        df["target"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    before = len(df)

    df = df.dropna(
        subset=[
            "fewshot_k",
            "aggregation_type",
            "target",
            "qwk",
            "base_seed",
        ]
    ).copy()

    dropped = before - len(df)

    if dropped:
        print(
            f"Warning: dropped {dropped} unusable row(s) "
            f"from {model_name}."
        )

    df["model"] = model_name
    df["source_file"] = str(path)

    return df


# ============================================================
# ZERO-SHOT PREPARATION
# ============================================================

def collapse_zero_shot_by_base_seed(df, model_name, tolerance=1e-12):
    """
    For K=0, create exactly one QWK value per:
        aggregation_type × target × base_seed

    Repeated zero-shot rows are allowed only when their QWK values
    are identical (within tolerance).

    This prevents the 30-run schedule from incorrectly treating
    repeated zero-shot copies as independent observations.
    """

    zero = df[df["fewshot_k"] == 0].copy()

    if zero.empty:
        return zero

    group_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "base_seed",
    ]

    rows = []

    for key, group in zero.groupby(
        group_cols,
        dropna=False,
        sort=False,
    ):
        values = group["qwk"].to_numpy(dtype=float)

        qwk_range = np.max(values) - np.min(values)

        if qwk_range > tolerance:
            print(
                "\nERROR: Zero-shot repeated values are not identical."
            )

            display_cols = [
                "fewshot_k",
                "aggregation_type",
                "target",
                "base_seed",
                "run_id",
                "split_seed",
                "adaptation_seed",
                "qwk",
            ]

            display_cols = [
                c for c in display_cols
                if c in group.columns
            ]

            print(
                group[display_cols]
                .to_string(index=False)
            )

            raise ValueError(
                f"{model_name}: repeated K=0 rows for the same "
                "base_seed have different QWK values. "
                "They cannot safely be collapsed."
            )

        fewshot_k, aggregation_type, target, base_seed = key

        rows.append({
            "fewshot_k": fewshot_k,
            "aggregation_type": aggregation_type,
            "target": target,
            "base_seed": base_seed,
            "qwk": float(np.mean(values)),
            "n_original_zero_shot_rows": len(group),
            "model": model_name,
        })

    result = pd.DataFrame(rows)

    return result


def validate_zero_shot_unique(df, model_name):
    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "base_seed",
    ]

    dup = df.duplicated(subset=key, keep=False)

    if dup.any():
        print(
            f"\nERROR: duplicate zero-shot base-seed rows "
            f"remain in {model_name}."
        )
        print(
            df.loc[dup, key + ["qwk"]]
            .sort_values(key)
            .to_string(index=False)
        )
        raise ValueError(
            "Zero-shot collapse failed."
        )


# ============================================================
# FEW-SHOT VALIDATION
# ============================================================

def validate_fewshot_unique(df, model_name):
    """
    For K > 0, run_id must uniquely identify a result for each
    shot/target.
    """

    few = df[df["fewshot_k"] > 0].copy()

    if few.empty:
        return

    if few["run_id"].isna().any():
        bad = few[few["run_id"].isna()]

        raise ValueError(
            f"{model_name}: some K>0 rows have missing run_id. "
            f"Example rows:\n{bad.head(20).to_string(index=False)}"
        )

    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "run_id",
    ]

    dup = few.duplicated(
        subset=key,
        keep=False,
    )

    if dup.any():
        display_cols = key + [
            "base_seed",
            "qwk",
        ]

        for c in ["split_seed", "adaptation_seed"]:
            if c in few.columns:
                display_cols.append(c)

        print(
            f"\nERROR: duplicate K>0 rows found in {model_name}:\n"
        )

        print(
            few.loc[dup, display_cols]
            .sort_values(key)
            .head(100)
            .to_string(index=False)
        )

        raise ValueError(
            f"{model_name} contains more than one K>0 row for "
            "the same fewshot_k / target / run_id."
        )


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_summary(full_df, baseline_df):
    """
    For K=0, use unique base-seed observations.
    For K>0, use run-level observations.
    """

    full_zero = collapse_zero_shot_by_base_seed(
        full_df,
        "Full",
    )

    baseline_zero = collapse_zero_shot_by_base_seed(
        baseline_df,
        "Baseline",
    )

    full_few = full_df[full_df["fewshot_k"] > 0].copy()
    baseline_few = baseline_df[baseline_df["fewshot_k"] > 0].copy()

    common_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "qwk",
        "model",
    ]

    combined = pd.concat(
        [
            full_zero[common_cols],
            baseline_zero[common_cols],
            full_few[common_cols],
            baseline_few[common_cols],
        ],
        ignore_index=True,
        sort=False,
    )

    summary = (
        combined.groupby(
            [
                "model",
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            dropna=False,
        )["qwk"]
        .agg(
            n_observations="count",
            mean_qwk="mean",
            sd_qwk=lambda x: x.std(ddof=1),
            median_qwk="median",
            min_qwk="min",
            max_qwk="max",
        )
        .reset_index()
    )

    summary["mean_sd"] = summary.apply(
        lambda row: (
            f"{row['mean_qwk']:.4f} ± "
            f"{row['sd_qwk']:.4f}"
        )
        if pd.notna(row["sd_qwk"])
        else f"{row['mean_qwk']:.4f}",
        axis=1,
    )

    return summary


# ============================================================
# EFFECT SIZE / HOLM
# ============================================================

def rank_biserial_effect(differences):
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0]

    if len(d) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(d),
        method="average",
    )

    w_plus = ranks[d > 0].sum()
    w_minus = ranks[d < 0].sum()

    denom = w_plus + w_minus

    if denom == 0:
        return 0.0

    return (w_plus - w_minus) / denom


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan, dtype=float)

    valid_idx = np.where(~np.isnan(p))[0]

    if len(valid_idx) == 0:
        return adjusted

    valid_p = p[valid_idx]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]
    m = len(sorted_p)

    sorted_adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for i, p_value in enumerate(sorted_p):
        candidate = (m - i) * p_value
        running_max = max(running_max, candidate)
        sorted_adjusted[i] = min(running_max, 1.0)

    unsorted_adjusted = np.empty(m, dtype=float)
    unsorted_adjusted[order] = sorted_adjusted
    adjusted[valid_idx] = unsorted_adjusted

    return adjusted


# ============================================================
# PAIRING
# ============================================================

def validate_fewshot_seed_metadata(paired):
    """
    After pairing K>0 by run_id, confirm that experimental
    configuration seeds match.
    """

    mismatch_fields = []

    for col in [
        "base_seed",
        "split_seed",
        "adaptation_seed",
    ]:
        full_col = f"{col}_full"
        base_col = f"{col}_baseline"

        if (
            full_col in paired.columns
            and base_col in paired.columns
        ):
            equal = (
                paired[full_col].fillna(-999999)
                == paired[base_col].fillna(-999999)
            )

            if not equal.all():
                mismatch_fields.append(col)

    return mismatch_fields


def pair_zero_shot(
    full_df,
    baseline_df,
    aggregation_type,
    target,
):
    """
    K=0 pairing:
        base_seed -> base_seed
    """

    full_zero = collapse_zero_shot_by_base_seed(
        full_df[
            (full_df["aggregation_type"] == aggregation_type)
            & (full_df["target"] == target)
        ],
        "Full",
    )

    baseline_zero = collapse_zero_shot_by_base_seed(
        baseline_df[
            (baseline_df["aggregation_type"] == aggregation_type)
            & (baseline_df["target"] == target)
        ],
        "Baseline",
    )

    full_part = full_zero[
        ["base_seed", "qwk"]
    ].rename(
        columns={"qwk": "full_qwk"}
    )

    baseline_part = baseline_zero[
        ["base_seed", "qwk"]
    ].rename(
        columns={"qwk": "baseline_qwk"}
    )

    paired = full_part.merge(
        baseline_part,
        on="base_seed",
        how="inner",
        validate="one_to_one",
    )

    paired["pair_id"] = (
        "base_seed_"
        + paired["base_seed"].astype(int).astype(str)
    )

    paired["pairing_method"] = "base_seed"

    return paired


def pair_fewshot(
    full_df,
    baseline_df,
    fewshot_k,
    aggregation_type,
    target,
):
    """
    K>0 pairing:
        run_id -> run_id

    Then validate base/split/adaptation seeds.
    """

    f = full_df[
        (full_df["fewshot_k"] == fewshot_k)
        & (full_df["aggregation_type"] == aggregation_type)
        & (full_df["target"] == target)
    ].copy()

    b = baseline_df[
        (baseline_df["fewshot_k"] == fewshot_k)
        & (baseline_df["aggregation_type"] == aggregation_type)
        & (baseline_df["target"] == target)
    ].copy()

    full_cols = [
        "run_id",
        "qwk",
        "base_seed",
    ]

    baseline_cols = [
        "run_id",
        "qwk",
        "base_seed",
    ]

    for col in ["split_seed", "adaptation_seed"]:
        if col in f.columns:
            full_cols.append(col)

        if col in b.columns:
            baseline_cols.append(col)

    f = f[full_cols].copy()
    b = b[baseline_cols].copy()

    f = f.rename(
        columns={
            "qwk": "full_qwk",
            "base_seed": "base_seed_full",
            "split_seed": "split_seed_full",
            "adaptation_seed": "adaptation_seed_full",
        }
    )

    b = b.rename(
        columns={
            "qwk": "baseline_qwk",
            "base_seed": "base_seed_baseline",
            "split_seed": "split_seed_baseline",
            "adaptation_seed": "adaptation_seed_baseline",
        }
    )

    paired = f.merge(
        b,
        on="run_id",
        how="inner",
        validate="one_to_one",
    )

    mismatch_fields = validate_fewshot_seed_metadata(
        paired
    )

    if mismatch_fields:
        raise ValueError(
            f"K={fewshot_k}, {aggregation_type}, {target}: "
            "run_id matched but seed metadata differs for: "
            f"{mismatch_fields}. "
            "Check that Full and Baseline use the same run schedule."
        )

    paired["pair_id"] = (
        "run_"
        + paired["run_id"].astype(str)
    )

    paired["pairing_method"] = "run_id"

    return paired


# ============================================================
# WILCOXON
# ============================================================

def run_tests(full_df, baseline_df):
    results = []
    validation_rows = []

    targets = (
        pd.concat(
            [
                full_df[
                    ["fewshot_k", "aggregation_type", "target"]
                ],
                baseline_df[
                    ["fewshot_k", "aggregation_type", "target"]
                ],
            ],
            ignore_index=True,
        )
        .drop_duplicates()
        .sort_values(
            [
                "fewshot_k",
                "aggregation_type",
                "target",
            ]
        )
    )

    for _, condition in targets.iterrows():

        k = condition["fewshot_k"]
        agg = condition["aggregation_type"]
        target = condition["target"]

        if float(k) == 0:
            paired = pair_zero_shot(
                full_df,
                baseline_df,
                agg,
                target,
            )
            expected_pairs = 5

        else:
            paired = pair_fewshot(
                full_df,
                baseline_df,
                k,
                agg,
                target,
            )
            expected_pairs = 30

        n_pairs = len(paired)

        for _, row in paired.iterrows():
            validation_rows.append({
                "fewshot_k": k,
                "aggregation_type": agg,
                "target": target,
                "pair_id": row["pair_id"],
                "pairing_method": row["pairing_method"],
                "full_qwk": row["full_qwk"],
                "baseline_qwk": row["baseline_qwk"],
                "difference_full_minus_baseline": (
                    row["full_qwk"] - row["baseline_qwk"]
                ),
            })

        if n_pairs == 0:
            results.append({
                "fewshot_k": k,
                "aggregation_type": agg,
                "target": target,
                "comparison": "Full_vs_Baseline",
                "pairing_method": (
                    "base_seed" if float(k) == 0 else "run_id"
                ),
                "expected_pairs": expected_pairs,
                "n_matched_pairs": 0,
                "full_mean": np.nan,
                "full_sd": np.nan,
                "baseline_mean": np.nan,
                "baseline_sd": np.nan,
                "mean_difference_full_minus_baseline": np.nan,
                "median_difference_full_minus_baseline": np.nan,
                "wilcoxon_statistic": np.nan,
                "p_raw": np.nan,
                "rank_biserial": np.nan,
                "n_full_higher": 0,
                "n_baseline_higher": 0,
                "n_equal": 0,
            })
            continue

        full_values = paired["full_qwk"].to_numpy(dtype=float)
        baseline_values = paired["baseline_qwk"].to_numpy(dtype=float)

        differences = full_values - baseline_values

        n_full_higher = int(np.sum(differences > 0))
        n_baseline_higher = int(np.sum(differences < 0))
        n_equal = int(np.sum(differences == 0))

        if np.allclose(differences, 0):
            statistic = 0.0
            p_value = 1.0
        else:
            statistic, p_value = wilcoxon(
                full_values,
                baseline_values,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )

        results.append({
            "fewshot_k": k,
            "aggregation_type": agg,
            "target": target,
            "comparison": "Full_vs_Baseline",
            "pairing_method": (
                "base_seed" if float(k) == 0 else "run_id"
            ),
            "expected_pairs": expected_pairs,
            "n_matched_pairs": n_pairs,
            "full_mean": np.mean(full_values),
            "full_sd": (
                np.std(full_values, ddof=1)
                if n_pairs > 1 else np.nan
            ),
            "baseline_mean": np.mean(baseline_values),
            "baseline_sd": (
                np.std(baseline_values, ddof=1)
                if n_pairs > 1 else np.nan
            ),
            "mean_difference_full_minus_baseline": (
                np.mean(differences)
            ),
            "median_difference_full_minus_baseline": (
                np.median(differences)
            ),
            "wilcoxon_statistic": statistic,
            "p_raw": p_value,
            "rank_biserial": rank_biserial_effect(
                differences
            ),
            "n_full_higher": n_full_higher,
            "n_baseline_higher": n_baseline_higher,
            "n_equal": n_equal,
        })

    return (
        pd.DataFrame(results),
        pd.DataFrame(validation_rows),
    )


def apply_holm(results):
    """
    Correct prompt tests together within each K,
    and trait tests together within each K.
    """

    results = results.copy()
    results["p_holm"] = np.nan

    family_cols = [
        "aggregation_type",
        "fewshot_k",
    ]

    for _, indexes in results.groupby(
        family_cols,
        dropna=False,
    ).groups.items():

        indexes = list(indexes)

        results.loc[
            indexes,
            "p_holm",
        ] = holm_adjust(
            results.loc[
                indexes,
                "p_raw",
            ].to_numpy(dtype=float)
        )

    results["significant_holm_0.05"] = (
        results["p_holm"] < 0.05
    )

    results["significance"] = ""

    results.loc[
        results["p_holm"] < 0.05,
        "significance",
    ] = "*"

    results.loc[
        results["p_holm"] < 0.01,
        "significance",
    ] = "**"

    results.loc[
        results["p_holm"] < 0.001,
        "significance",
    ] = "***"

    return results


def make_paper_ready_table(results):
    paper = results[
        [
            "fewshot_k",
            "aggregation_type",
            "target",
            "pairing_method",
            "n_matched_pairs",
            "full_mean",
            "full_sd",
            "baseline_mean",
            "baseline_sd",
            "mean_difference_full_minus_baseline",
            "p_raw",
            "p_holm",
            "significant_holm_0.05",
            "significance",
            "rank_biserial",
            "n_full_higher",
            "n_baseline_higher",
            "n_equal",
        ]
    ].copy()

    paper["Full"] = paper.apply(
        lambda r: (
            f"{r['full_mean']:.4f} ± {r['full_sd']:.4f}"
            if pd.notna(r["full_sd"])
            else f"{r['full_mean']:.4f}"
        ),
        axis=1,
    )

    paper["Baseline"] = paper.apply(
        lambda r: (
            f"{r['baseline_mean']:.4f} ± "
            f"{r['baseline_sd']:.4f}"
            if pd.notna(r["baseline_sd"])
            else f"{r['baseline_mean']:.4f}"
        ),
        axis=1,
    )

    columns = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "Baseline",
        "Full",
        "pairing_method",
        "n_matched_pairs",
        "mean_difference_full_minus_baseline",
        "p_raw",
        "p_holm",
        "significant_holm_0.05",
        "significance",
        "rank_biserial",
        "n_full_higher",
        "n_baseline_higher",
        "n_equal",
    ]

    return paper[columns]


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Full-vs-Baseline paired Wilcoxon test with "
            "special zero-shot pairing by base_seed."
        )
    )

    parser.add_argument(
        "--full",
        required=True,
        help="Full-model statistical_test_input.csv",
    )

    parser.add_argument(
        "--baseline",
        required=True,
        help="Baseline-model statistical_test_input.csv",
    )

    parser.add_argument(
        "--output_dir",
        default="significance_full_vs_baseline",
        help="Output directory.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    full_df = load_model_file(
        args.full,
        "Full",
    )

    baseline_df = load_model_file(
        args.baseline,
        "Baseline",
    )

    print("\n==========================================")
    print("INPUT SUMMARY")
    print("==========================================")

    print(f"\nFull rows: {len(full_df)}")
    print(f"Baseline rows: {len(baseline_df)}")

    # --------------------------------------------------------
    # Validate K>0
    # --------------------------------------------------------

    validate_fewshot_unique(
        full_df,
        "Full",
    )

    validate_fewshot_unique(
        baseline_df,
        "Baseline",
    )

    # --------------------------------------------------------
    # Collapse / validate K=0
    # --------------------------------------------------------

    full_zero = collapse_zero_shot_by_base_seed(
        full_df,
        "Full",
    )

    baseline_zero = collapse_zero_shot_by_base_seed(
        baseline_df,
        "Baseline",
    )

    validate_zero_shot_unique(
        full_zero,
        "Full",
    )

    validate_zero_shot_unique(
        baseline_zero,
        "Baseline",
    )

    print(
        f"\nFull zero-shot rows after base-seed collapse: "
        f"{len(full_zero)}"
    )

    print(
        f"Baseline zero-shot rows after base-seed collapse: "
        f"{len(baseline_zero)}"
    )

    print(
        "\nPairing strategy:"
    )

    print(
        "  K=0       -> pair by base_seed (expected 5 pairs)"
    )

    print(
        "  K>0       -> pair by run_id (expected 30 pairs)"
    )

    # --------------------------------------------------------
    # Descriptive statistics
    # --------------------------------------------------------

    descriptive = descriptive_summary(
        full_df,
        baseline_df,
    )

    # --------------------------------------------------------
    # Wilcoxon tests
    # --------------------------------------------------------

    results, validation = run_tests(
        full_df,
        baseline_df,
    )

    # --------------------------------------------------------
    # Holm
    # --------------------------------------------------------

    results = apply_holm(
        results
    )

    # --------------------------------------------------------
    # Paper-ready
    # --------------------------------------------------------

    paper = make_paper_ready_table(
        results
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    descriptive_file = (
        output_dir
        / "descriptive_summary.csv"
    )

    result_file = (
        output_dir
        / "full_vs_baseline_wilcoxon.csv"
    )

    paper_file = (
        output_dir
        / "paper_ready_results.csv"
    )

    validation_file = (
        output_dir
        / "pairing_validation.csv"
    )

    descriptive.to_csv(
        descriptive_file,
        index=False,
    )

    results.to_csv(
        result_file,
        index=False,
    )

    paper.to_csv(
        paper_file,
        index=False,
    )

    validation.to_csv(
        validation_file,
        index=False,
    )

    # --------------------------------------------------------
    # Console results
    # --------------------------------------------------------

    print(
        "\n=========================================="
    )

    print(
        "FULL VS BASELINE TESTING COMPLETE"
    )

    print(
        "=========================================="
    )

    display_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "pairing_method",
        "n_matched_pairs",
        "mean_difference_full_minus_baseline",
        "p_raw",
        "p_holm",
        "significance",
        "n_full_higher",
        "n_baseline_higher",
        "n_equal",
    ]

    print(
        "\nResults:\n"
    )

    print(
        results[
            display_cols
        ]
        .sort_values(
            [
                "fewshot_k",
                "aggregation_type",
                "target",
            ]
        )
        .to_string(index=False)
    )

    bad_counts = results[
        results["n_matched_pairs"]
        != results["expected_pairs"]
    ]

    if not bad_counts.empty:

        print(
            "\nWARNING: Some conditions do not have the "
            "expected number of matched pairs:"
        )

        print(
            bad_counts[
                [
                    "fewshot_k",
                    "aggregation_type",
                    "target",
                    "pairing_method",
                    "expected_pairs",
                    "n_matched_pairs",
                ]
            ]
            .to_string(index=False)
        )

    else:
        print(
            "\nValidation passed:"
        )

        print(
            "  Zero-shot conditions have 5 matched base seeds."
        )

        print(
            "  Few-shot conditions have 30 matched runs."
        )

    print(
        "\nFiles created:"
    )

    print(f"  {descriptive_file}")
    print(f"  {result_file}")
    print(f"  {paper_file}")
    print(f"  {validation_file}")


if __name__ == "__main__":
    main()
