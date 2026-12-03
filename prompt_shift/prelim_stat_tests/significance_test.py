#!/usr/bin/env python3

"""
Corrected statistical significance testing for a 3-model AES ablation study.

Models
------
Full
Intermediate
Baseline

Input
-----
One statistical_test_input.csv per model.

Required statistical columns:
    fewshot_k
    aggregation_type
    target
    qwk
    base_seed

For K > 0, the script prefers the true experimental configuration:
    base_seed + split_seed + adaptation_seed

as the paired-run identifier.

If those three columns are not complete in all models for K > 0,
the script falls back to:
    run_id

For K = 0, the script pairs by:
    base_seed

because zero-shot results are not produced by an adaptation split or
adaptation-training seed. Repeated zero-shot copies within the same
base seed are collapsed only after checking that their QWK values are
identical.

Tests
-----

IMPORTANT:
    Multiple-comparison correction is DISABLED in this version.
    All significance decisions use the raw two-sided Wilcoxon p-value
    with alpha = 0.05. This will generally produce more significant
    results than a Holm-corrected analysis.
1. Descriptive mean ± sample SD.
2. Friedman test: Full vs Intermediate vs Baseline.
3. Paired two-sided Wilcoxon signed-rank tests:
       Full vs Intermediate
       Intermediate vs Baseline
       Full vs Baseline
4. No multiple-comparison correction is applied.
   Significance is based directly on the raw Wilcoxon p-value.

Important validation
--------------------
The script deliberately FAILS instead of silently producing invalid
statistics when:
    - two model input files are identical;
    - two models contain statistically identical prepared input tables
      (likely the same file/result copied twice);
    - a model has duplicate run-level rows;
    - the expected number of matched pairs is not present;
    - the K>0 run configuration does not match across models.

Expected pair counts for this experiment:
    K = 0   -> 5 paired base seeds
    K > 0   -> 30 paired experimental runs

These defaults can be changed on the command line.

Outputs
-------
descriptive_summary.csv
friedman_results.csv
wilcoxon_pairwise_results.csv
paper_ready_results.csv
pairing_validation.csv

Example
-------
python3 significance_test.py \
    --full full_model/statistical_test_input.csv \
    --intermediate abl_model/statistical_test_input.csv \
    --baseline baseline_model/statistical_test_input.csv \
    --output_dir significance_results
"""

from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata


MODEL_COL = "ablation_model"

REQUIRED_COLUMNS = {
    "fewshot_k",
    "aggregation_type",
    "target",
    "qwk",
    "base_seed",
}

SEED_PAIR_COLUMNS = [
    "base_seed",
    "split_seed",
    "adaptation_seed",
]

MODEL_ORDER_DEFAULT = [
    "Full",
    "Intermediate",
    "Baseline",
]


# ============================================================
# BASIC HELPERS
# ============================================================

def clean_columns(df):
    df = df.copy()

    df.columns = [
        str(c)
        .strip()
        .replace("**", "")
        .replace("\\_", "_")
        for c in df.columns
    ]

    return df


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def normalize_id(series):
    """
    Normalize identifiers so 1, 1.0, and "1" match.
    Missing values stay missing.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    out = pd.Series(
        index=series.index,
        dtype="object",
    )

    numeric_mask = numeric.notna()

    out.loc[numeric_mask] = (
        numeric.loc[numeric_mask]
        .apply(
            lambda x:
            str(int(x))
            if float(x).is_integer()
            else str(float(x))
        )
    )

    text_mask = (
        ~numeric_mask
        & series.notna()
    )

    out.loc[text_mask] = (
        series.loc[text_mask]
        .astype(str)
        .str.strip()
    )

    return out


def clean_target(series):
    return (
        series
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


# ============================================================
# LOAD INPUTS
# ============================================================

def load_model_file(path, model_name):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    df = pd.read_csv(path)
    df = clean_columns(df)

    missing = (
        REQUIRED_COLUMNS
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"{path} is missing required columns: "
            f"{sorted(missing)}"
        )

    df["qwk"] = pd.to_numeric(
        df["qwk"],
        errors="coerce",
    )

    df["fewshot_k"] = pd.to_numeric(
        df["fewshot_k"],
        errors="coerce",
    )

    df["base_seed"] = pd.to_numeric(
        df["base_seed"],
        errors="coerce",
    )

    for col in [
        "split_seed",
        "adaptation_seed",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    if "run_id" in df.columns:
        df["run_id"] = normalize_id(
            df["run_id"]
        )

    df["aggregation_type"] = (
        df["aggregation_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["target"] = clean_target(
        df["target"]
    )

    before = len(df)

    df = df.dropna(
        subset=[
            "fewshot_k",
            "qwk",
            "base_seed",
        ]
    ).copy()

    dropped = (
        before - len(df)
    )

    if dropped:
        print(
            f"Warning: dropped {dropped} unusable row(s) "
            f"from {model_name}."
        )

    df[MODEL_COL] = model_name
    df["source_file"] = str(path)

    return df


def check_identical_files(
    paths_by_model,
    allow_identical=False,
):
    """
    Catch the common mistake of passing the same result file for
    two different ablation models.
    """

    hashes = {
        model: sha256_file(path)
        for model, path
        in paths_by_model.items()
    }

    duplicates = []

    models = list(hashes)

    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a = models[i]
            b = models[j]

            if hashes[a] == hashes[b]:
                duplicates.append(
                    (a, b)
                )

    if duplicates and not allow_identical:
        pairs = ", ".join(
            f"{a} == {b}"
            for a, b in duplicates
        )

        raise ValueError(
            "\nIDENTICAL MODEL INPUT FILES DETECTED.\n"
            f"File pairs: {pairs}\n\n"
            "Two different ablation models should not normally "
            "use byte-for-byte identical statistical input files. "
            "Check the --full, --intermediate, and --baseline paths.\n"
            "If identical files are truly intentional, rerun with "
            "--allow_identical_models."
        )


# ============================================================
# DETERMINE K>0 PAIRING STRATEGY
# ============================================================

def choose_fewshot_pair_strategy(model_dfs):
    """
    Prefer the experimental seed tuple:
        base_seed + split_seed + adaptation_seed

    Fallback to run_id only when the seed tuple is unavailable.
    """

    seed_tuple_ok = True

    for model_name, df in model_dfs.items():
        few = df[
            df["fewshot_k"] > 0
        ]

        for col in SEED_PAIR_COLUMNS:
            if col not in few.columns:
                seed_tuple_ok = False
                break

            if few[col].isna().any():
                seed_tuple_ok = False
                break

        if not seed_tuple_ok:
            break

    if seed_tuple_ok:
        return "seed_tuple"

    # Fallback to run_id.
    for model_name, df in model_dfs.items():
        few = df[
            df["fewshot_k"] > 0
        ]

        if "run_id" not in few.columns:
            raise ValueError(
                f"{model_name} has no run_id column and the "
                "base_seed/split_seed/adaptation_seed tuple is "
                "not complete."
            )

        if few["run_id"].isna().any():
            raise ValueError(
                f"{model_name} contains missing run_id values "
                "for K>0, and the seed tuple cannot be used."
            )

    print(
        "\nWARNING: K>0 pairing is falling back to run_id "
        "because the complete seed tuple is unavailable."
    )

    return "run_id"


# ============================================================
# PREPARE ONE INDEPENDENT OBSERVATION PER PAIR
# ============================================================

def collapse_zero_shot(
    df,
    model_name,
    tolerance=1e-12,
):
    """
    Collapse K=0 to one independent value per:
        aggregation_type × target × base_seed

    Repeated copies are accepted only if their QWK values agree.
    """

    zero = df[
        df["fewshot_k"] == 0
    ].copy()

    if zero.empty:
        return pd.DataFrame(
            columns=[
                MODEL_COL,
                "fewshot_k",
                "aggregation_type",
                "target",
                "pair_id",
                "pairing_method",
                "qwk",
                "n_original_rows",
            ]
        )

    group_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "base_seed",
    ]

    rows = []

    for values, group in zero.groupby(
        group_cols,
        dropna=False,
        sort=False,
    ):
        k, agg, target, base_seed = values

        q = group["qwk"].to_numpy(
            dtype=float
        )

        if (
            np.max(q)
            - np.min(q)
        ) > tolerance:

            display_cols = [
                c for c in [
                    "fewshot_k",
                    "aggregation_type",
                    "target",
                    "base_seed",
                    "run_id",
                    "split_seed",
                    "adaptation_seed",
                    "qwk",
                ]
                if c in group.columns
            ]

            print(
                f"\nConflicting repeated zero-shot rows "
                f"for {model_name}:\n"
            )

            print(
                group[
                    display_cols
                ].to_string(
                    index=False
                )
            )

            raise ValueError(
                f"{model_name}: repeated K=0 rows for the "
                "same base_seed contain different QWK values. "
                "They are not safe to collapse."
            )

        base_seed_string = (
            str(int(base_seed))
            if float(base_seed).is_integer()
            else str(base_seed)
        )

        rows.append({
            MODEL_COL: model_name,
            "fewshot_k": 0,
            "aggregation_type": agg,
            "target": target,
            "pair_id": (
                f"base_seed={base_seed_string}"
            ),
            "pairing_method": "base_seed",
            "qwk": float(
                np.mean(q)
            ),
            "n_original_rows": len(group),
        })

    return pd.DataFrame(rows)


def prepare_fewshot(
    df,
    model_name,
    strategy,
):
    few = df[
        df["fewshot_k"] > 0
    ].copy()

    if few.empty:
        return pd.DataFrame(
            columns=[
                MODEL_COL,
                "fewshot_k",
                "aggregation_type",
                "target",
                "pair_id",
                "pairing_method",
                "qwk",
                "n_original_rows",
            ]
        )

    if strategy == "seed_tuple":

        def make_pair_id(row):
            values = []

            for col in SEED_PAIR_COLUMNS:
                value = row[col]

                if float(value).is_integer():
                    value = int(value)

                values.append(
                    f"{col}={value}"
                )

            return "|".join(values)

        few["pair_id"] = (
            few.apply(
                make_pair_id,
                axis=1,
            )
        )

        few["pairing_method"] = (
            "base_seed+split_seed+adaptation_seed"
        )

    elif strategy == "run_id":

        few["pair_id"] = (
            "run_id="
            + few["run_id"].astype(str)
        )

        few["pairing_method"] = (
            "run_id"
        )

    else:
        raise ValueError(
            f"Unknown pairing strategy: {strategy}"
        )

    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "pair_id",
    ]

    duplicate = few.duplicated(
        subset=key,
        keep=False,
    )

    if duplicate.any():

        display_cols = key + [
            "qwk",
        ]

        for col in [
            "run_id",
            "base_seed",
            "split_seed",
            "adaptation_seed",
        ]:
            if (
                col in few.columns
                and col not in display_cols
            ):
                display_cols.append(
                    col
                )

        print(
            f"\nDuplicated K>0 rows detected in "
            f"{model_name}:\n"
        )

        print(
            few.loc[
                duplicate,
                display_cols,
            ]
            .sort_values(key)
            .head(100)
            .to_string(index=False)
        )

        raise ValueError(
            f"{model_name}: more than one result exists "
            "for the same K / target / paired run."
        )

    out = few[
        [
            "fewshot_k",
            "aggregation_type",
            "target",
            "pair_id",
            "pairing_method",
            "qwk",
        ]
    ].copy()

    out[MODEL_COL] = (
        model_name
    )

    out["n_original_rows"] = 1

    return out[
        [
            MODEL_COL,
            "fewshot_k",
            "aggregation_type",
            "target",
            "pair_id",
            "pairing_method",
            "qwk",
            "n_original_rows",
        ]
    ]


def prepare_model(
    df,
    model_name,
    fewshot_strategy,
):
    zero = collapse_zero_shot(
        df,
        model_name,
    )

    few = prepare_fewshot(
        df,
        model_name,
        fewshot_strategy,
    )

    prepared = pd.concat(
        [
            zero,
            few,
        ],
        ignore_index=True,
        sort=False,
    )

    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "pair_id",
    ]

    duplicate = prepared.duplicated(
        subset=key,
        keep=False,
    )

    if duplicate.any():
        raise ValueError(
            f"{model_name}: duplicate prepared observations "
            "remain after normalization."
        )

    return prepared


# ============================================================
# DETECT SEMANTICALLY IDENTICAL MODEL RESULTS
# ============================================================

def check_identical_prepared_models(
    prepared_by_model,
    allow_identical=False,
    tolerance=1e-15,
):
    """
    Catch files that differ in metadata/format but contain exactly
    the same statistical observations.
    """

    models = list(
        prepared_by_model
    )

    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "pair_id",
    ]

    duplicates = []

    for i in range(len(models)):
        for j in range(i + 1, len(models)):

            model_a = models[i]
            model_b = models[j]

            a = (
                prepared_by_model[model_a]
                [key + ["qwk"]]
                .rename(
                    columns={
                        "qwk": "qwk_a"
                    }
                )
            )

            b = (
                prepared_by_model[model_b]
                [key + ["qwk"]]
                .rename(
                    columns={
                        "qwk": "qwk_b"
                    }
                )
            )

            merged = a.merge(
                b,
                on=key,
                how="outer",
                indicator=True,
            )

            same_keys = (
                (merged["_merge"] == "both")
                .all()
                and len(a) == len(b)
                and len(merged) == len(a)
            )

            if not same_keys:
                continue

            same_qwk = np.allclose(
                merged["qwk_a"],
                merged["qwk_b"],
                rtol=0.0,
                atol=tolerance,
                equal_nan=True,
            )

            if same_qwk:
                duplicates.append(
                    (model_a, model_b)
                )

    if duplicates and not allow_identical:
        pairs = ", ".join(
            f"{a} == {b}"
            for a, b in duplicates
        )

        raise ValueError(
            "\nSTATISTICALLY IDENTICAL MODEL INPUTS DETECTED.\n"
            f"Pairs: {pairs}\n\n"
            "The prepared run-level QWK values are identical "
            "for every condition and paired observation. "
            "This almost always means the wrong ablation file "
            "was supplied or copied.\n"
            "Check the model output directories before interpreting "
            "any significance test.\n"
            "Use --allow_identical_models only if identical model "
            "outputs are genuinely expected."
        )


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_summary(prepared):
    result = (
        prepared.groupby(
            [
                MODEL_COL,
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            dropna=False,
        )["qwk"]
        .agg(
            n_observations="count",
            mean_qwk="mean",
            sd_qwk=lambda x:
                x.std(ddof=1),
            median_qwk="median",
            min_qwk="min",
            max_qwk="max",
        )
        .reset_index()
    )

    result["mean_sd"] = (
        result.apply(
            lambda r:
            (
                f"{r['mean_qwk']:.4f} ± "
                f"{r['sd_qwk']:.4f}"
            )
            if pd.notna(
                r["sd_qwk"]
            )
            else
            f"{r['mean_qwk']:.4f}",
            axis=1,
        )
    )

    return result


# ============================================================
# MATCHING / VALIDATION
# ============================================================

def matched_pivot(
    group,
    model_names,
):
    pivot = group.pivot(
        index="pair_id",
        columns=MODEL_COL,
        values="qwk",
    )

    for model in model_names:
        if model not in pivot.columns:
            return pd.DataFrame()

    return pivot.dropna(
        subset=model_names
    )


def build_pairing_validation(
    prepared,
    model_names,
    comparisons,
    expected_zero_pairs,
    expected_fewshot_pairs,
):
    rows = []

    group_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
    ]

    for values, group in prepared.groupby(
        group_cols,
        dropna=False,
    ):
        k, agg, target = values

        expected = (
            expected_zero_pairs
            if float(k) == 0
            else expected_fewshot_pairs
        )

        model_counts = {
            model:
            int(
                (
                    group[MODEL_COL]
                    == model
                ).sum()
            )
            for model in model_names
        }

        all3 = matched_pivot(
            group,
            model_names,
        )

        row = {
            "fewshot_k": k,
            "aggregation_type": agg,
            "target": target,
            "expected_pairs": expected,
            "n_complete_all_models": len(all3),
        }

        for model in model_names:
            row[
                f"n_{model}_observations"
            ] = model_counts[
                model
            ]

        for a, b, name in comparisons:
            pair = matched_pivot(
                group,
                [a, b],
            )

            row[
                f"n_{name}"
            ] = len(pair)

        rows.append(row)

    return pd.DataFrame(rows)


def validate_pair_counts(
    pairing_validation,
    comparisons,
    allow_incomplete=False,
):
    if allow_incomplete:
        return

    problems = []

    for _, row in (
        pairing_validation
        .iterrows()
    ):
        expected = int(
            row["expected_pairs"]
        )

        if int(
            row[
                "n_complete_all_models"
            ]
        ) != expected:
            problems.append(
                (
                    row["fewshot_k"],
                    row["aggregation_type"],
                    row["target"],
                    "Friedman/all-model",
                    int(
                        row[
                            "n_complete_all_models"
                        ]
                    ),
                    expected,
                )
            )

        for _, _, name in comparisons:
            actual = int(
                row[
                    f"n_{name}"
                ]
            )

            if actual != expected:
                problems.append(
                    (
                        row["fewshot_k"],
                        row["aggregation_type"],
                        row["target"],
                        name,
                        actual,
                        expected,
                    )
                )

    if problems:

        preview = "\n".join(
            (
                f"  K={k}, {agg}, {target}, "
                f"{name}: {actual}/{expected}"
            )
            for (
                k,
                agg,
                target,
                name,
                actual,
                expected,
            )
            in problems[:40]
        )

        raise ValueError(
            "\nINVALID PAIRED-RUN COUNTS.\n"
            "The significance test is stopped rather than "
            "writing misleading p-values.\n\n"
            f"{preview}\n\n"
            "Check that all three models use the same "
            "experimental configurations. "
            "Use --allow_incomplete_pairs only if reduced "
            "pair counts are intentional."
        )


# ============================================================
# EFFECT SIZE
# ============================================================

def rank_biserial_effect(
    differences,
):
    d = np.asarray(
        differences,
        dtype=float,
    )

    d = d[
        np.isfinite(d)
    ]

    d = d[
        d != 0
    ]

    if len(d) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(d),
        method="average",
    )

    w_plus = ranks[
        d > 0
    ].sum()

    w_minus = ranks[
        d < 0
    ].sum()

    denominator = (
        w_plus + w_minus
    )

    if denominator == 0:
        return 0.0

    return (
        (w_plus - w_minus)
        / denominator
    )


# ============================================================
# FRIEDMAN
# ============================================================

def run_friedman_tests(
    prepared,
    model_names,
):
    rows = []

    group_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
    ]

    for values, group in prepared.groupby(
        group_cols,
        dropna=False,
    ):
        k, agg, target = values

        pivot = matched_pivot(
            group,
            model_names,
        )

        n = len(pivot)

        if n < 2:
            statistic = np.nan
            p_value = np.nan
            status = (
                "INSUFFICIENT_MATCHED_PAIRS"
            )

        else:
            arrays = [
                pivot[model]
                .to_numpy(
                    dtype=float
                )
                for model
                in model_names
            ]

            all_identical = all(
                np.allclose(
                    arrays[0],
                    other,
                    equal_nan=True,
                )
                for other
                in arrays[1:]
            )

            if all_identical:
                statistic = 0.0
                p_value = 1.0
            else:
                statistic, p_value = (
                    friedmanchisquare(
                        *arrays
                    )
                )

            status = "OK"

        rows.append({
            "fewshot_k": k,
            "aggregation_type": agg,
            "target": target,
            "n_matched_runs": n,
            "friedman_statistic": statistic,
            "p_raw": p_value,
            "significant_0.05": (
                bool(
                    p_value < 0.05
                )
                if pd.notna(
                    p_value
                )
                else pd.NA
            ),
            "test_status": status,
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# WILCOXON
# ============================================================

def run_pairwise_wilcoxon(
    prepared,
    comparisons,
):
    rows = []

    group_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
    ]

    for values, group in prepared.groupby(
        group_cols,
        dropna=False,
    ):
        k, agg, target = values

        pairing_method = (
            group[
                "pairing_method"
            ]
            .dropna()
            .iloc[0]
            if not group[
                "pairing_method"
            ]
            .dropna()
            .empty
            else ""
        )

        for (
            model_a,
            model_b,
            comparison_name,
        ) in comparisons:

            pivot = matched_pivot(
                group,
                [
                    model_a,
                    model_b,
                ],
            )

            n = len(pivot)

            if n == 0:

                rows.append({
                    "fewshot_k": k,
                    "aggregation_type": agg,
                    "target": target,
                    "comparison": comparison_name,
                    "model_a": model_a,
                    "model_b": model_b,
                    "pairing_method": pairing_method,
                    "n_matched_runs": 0,
                    "model_a_mean": np.nan,
                    "model_a_sd": np.nan,
                    "model_b_mean": np.nan,
                    "model_b_sd": np.nan,
                    "mean_difference_a_minus_b": np.nan,
                    "median_difference_a_minus_b": np.nan,
                    "wilcoxon_statistic": np.nan,
                    "p_raw": np.nan,
                    "rank_biserial": np.nan,
                    "n_positive_differences": 0,
                    "n_negative_differences": 0,
                    "n_zero_differences": 0,
                    "test_status": "NO_MATCHED_PAIRS",
                })

                continue

            a = pivot[
                model_a
            ].to_numpy(
                dtype=float
            )

            b = pivot[
                model_b
            ].to_numpy(
                dtype=float
            )

            d = a - b

            n_positive = int(
                np.sum(
                    d > 0
                )
            )

            n_negative = int(
                np.sum(
                    d < 0
                )
            )

            n_zero = int(
                np.sum(
                    d == 0
                )
            )

            if np.allclose(
                d,
                0,
            ):
                statistic = 0.0
                p_value = 1.0

            else:
                statistic, p_value = (
                    wilcoxon(
                        a,
                        b,
                        alternative="two-sided",
                        zero_method="wilcox",
                        method="auto",
                    )
                )

            rows.append({
                "fewshot_k": k,
                "aggregation_type": agg,
                "target": target,
                "comparison": comparison_name,
                "model_a": model_a,
                "model_b": model_b,
                "pairing_method": pairing_method,
                "n_matched_runs": n,
                "model_a_mean": np.mean(a),
                "model_a_sd": (
                    np.std(
                        a,
                        ddof=1,
                    )
                    if n > 1
                    else np.nan
                ),
                "model_b_mean": np.mean(b),
                "model_b_sd": (
                    np.std(
                        b,
                        ddof=1,
                    )
                    if n > 1
                    else np.nan
                ),
                "mean_difference_a_minus_b": (
                    np.mean(d)
                ),
                "median_difference_a_minus_b": (
                    np.median(d)
                ),
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
                "rank_biserial": (
                    rank_biserial_effect(
                        d
                    )
                ),
                "n_positive_differences": n_positive,
                "n_negative_differences": n_negative,
                "n_zero_differences": n_zero,
                "test_status": "OK",
            })

    return pd.DataFrame(
        rows
    )


# ============================================================
# HOLM (legacy helper retained but NOT USED)
# ============================================================

def holm_adjust(
    p_values,
):
    p = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        len(p),
        np.nan,
        dtype=float,
    )

    valid_idx = np.where(
        ~np.isnan(p)
    )[0]

    if len(valid_idx) == 0:
        return adjusted

    pv = p[
        valid_idx
    ]

    order = np.argsort(
        pv
    )

    sorted_p = pv[
        order
    ]

    m = len(
        sorted_p
    )

    sorted_adj = np.empty(
        m,
        dtype=float,
    )

    running_max = 0.0

    for i, value in enumerate(
        sorted_p
    ):
        candidate = (
            (m - i)
            * value
        )

        running_max = max(
            running_max,
            candidate,
        )

        sorted_adj[i] = min(
            running_max,
            1.0,
        )

    unsorted_adj = np.empty(
        m,
        dtype=float,
    )

    unsorted_adj[
        order
    ] = sorted_adj

    adjusted[
        valid_idx
    ] = unsorted_adj

    return adjusted


def apply_holm(
    results,
    scope,
):
    results = (
        results.copy()
    )

    if scope == "all":
        family_cols = [
            "aggregation_type",
            "fewshot_k",
        ]

    elif scope == "comparison":
        family_cols = [
            "aggregation_type",
            "fewshot_k",
            "comparison",
        ]

    elif scope == "target":
        family_cols = [
            "aggregation_type",
            "fewshot_k",
            "target",
        ]

    else:
        raise ValueError(
            "holm_scope must be one of: "
            "all, comparison, target"
        )

    results[
        "p_holm"
    ] = np.nan

    results[
        "holm_family_size"
    ] = 0

    for _, indexes in results.groupby(
        family_cols,
        dropna=False,
    ).groups.items():

        indexes = list(
            indexes
        )

        valid = (
            results.loc[
                indexes,
                "p_raw",
            ]
            .notna()
        )

        valid_indexes = (
            results.loc[
                indexes
            ]
            .index[
                valid
            ]
            .tolist()
        )

        family_size = len(
            valid_indexes
        )

        results.loc[
            indexes,
            "holm_family_size",
        ] = family_size

        if family_size == 0:
            continue

        results.loc[
            valid_indexes,
            "p_holm",
        ] = holm_adjust(
            results.loc[
                valid_indexes,
                "p_raw",
            ]
            .to_numpy(
                dtype=float
            )
        )

    results[
        "significant_holm_0.05"
    ] = pd.Series(
        pd.NA,
        index=results.index,
        dtype="boolean",
    )

    valid_p = (
        results[
            "p_holm"
        ]
        .notna()
    )

    results.loc[
        valid_p,
        "significant_holm_0.05",
    ] = (
        results.loc[
            valid_p,
            "p_holm",
        ]
        < 0.05
    )

    results[
        "significance"
    ] = ""

    results.loc[
        results[
            "p_holm"
        ]
        < 0.05,
        "significance",
    ] = "*"

    results.loc[
        results[
            "p_holm"
        ]
        < 0.01,
        "significance",
    ] = "**"

    results.loc[
        results[
            "p_holm"
        ]
        < 0.001,
        "significance",
    ] = "***"

    return results


# ============================================================
# PAPER-READY TABLE
# ============================================================

def make_paper_ready_table(
    descriptive,
    wilcoxon_results,
    model_names,
):
    summary = (
        descriptive
        .pivot_table(
            index=[
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            columns=MODEL_COL,
            values="mean_sd",
            aggfunc="first",
        )
        .reset_index()
    )

    summary.columns.name = None

    for model in model_names:
        if model not in summary.columns:
            summary[
                model
            ] = np.nan

    p_table = (
        wilcoxon_results
        .pivot_table(
            index=[
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            columns="comparison",
            values="p_raw",
            aggfunc="first",
        )
        .reset_index()
    )

    p_table.columns.name = None

    star_table = (
        wilcoxon_results
        .pivot_table(
            index=[
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            columns="comparison",
            values="significance",
            aggfunc="first",
        )
        .reset_index()
    )

    star_table.columns.name = None

    star_rename = {
        col:
        f"{col}_stars"
        for col
        in star_table.columns
        if col not in [
            "fewshot_k",
            "aggregation_type",
            "target",
        ]
    }

    star_table = (
        star_table.rename(
            columns=star_rename
        )
    )

    paper = summary.merge(
        p_table,
        on=[
            "fewshot_k",
            "aggregation_type",
            "target",
        ],
        how="outer",
    )

    paper = paper.merge(
        star_table,
        on=[
            "fewshot_k",
            "aggregation_type",
            "target",
        ],
        how="outer",
    )

    return paper


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Friedman + paired Wilcoxon tests without multiple-comparison "
            "correction for Full / Intermediate / Baseline AES ablation."
        )
    )

    parser.add_argument(
        "--full",
        required=True,
        help=(
            "Full-model statistical_test_input.csv"
        ),
    )

    parser.add_argument(
        "--intermediate",
        required=True,
        help=(
            "Intermediate-model statistical_test_input.csv"
        ),
    )

    parser.add_argument(
        "--baseline",
        required=True,
        help=(
            "Baseline-model statistical_test_input.csv"
        ),
    )

    parser.add_argument(
        "--full_name",
        default="Full",
    )

    parser.add_argument(
        "--intermediate_name",
        default="Intermediate",
    )

    parser.add_argument(
        "--baseline_name",
        default="Baseline",
    )

    parser.add_argument(
        "--output_dir",
        default="significance_results",
    )


    parser.add_argument(
        "--expected_zero_pairs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--expected_fewshot_pairs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--allow_incomplete_pairs",
        action="store_true",
        help=(
            "Allow fewer than the expected matched pairs. "
            "Not recommended for the planned 5/30-run design."
        ),
    )

    parser.add_argument(
        "--allow_identical_models",
        action="store_true",
        help=(
            "Allow identical input/model results. "
            "Use only if this is genuinely intentional."
        ),
    )

    args = parser.parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_names = [
        args.full_name,
        args.intermediate_name,
        args.baseline_name,
    ]

    paths_by_model = {
        args.full_name:
            Path(args.full),
        args.intermediate_name:
            Path(args.intermediate),
        args.baseline_name:
            Path(args.baseline),
    }

    # --------------------------------------------------------
    # 1. Detect exact duplicate files BEFORE testing.
    # --------------------------------------------------------

    check_identical_files(
        paths_by_model,
        allow_identical=(
            args.allow_identical_models
        ),
    )

    # --------------------------------------------------------
    # 2. Load
    # --------------------------------------------------------

    model_dfs = {
        args.full_name:
            load_model_file(
                args.full,
                args.full_name,
            ),
        args.intermediate_name:
            load_model_file(
                args.intermediate,
                args.intermediate_name,
            ),
        args.baseline_name:
            load_model_file(
                args.baseline,
                args.baseline_name,
            ),
    }

    # --------------------------------------------------------
    # 3. Choose valid K>0 pairing strategy.
    # --------------------------------------------------------

    fewshot_strategy = (
        choose_fewshot_pair_strategy(
            model_dfs
        )
    )

    print(
        "\n=========================================="
    )
    print(
        "PAIRING STRATEGY"
    )
    print(
        "=========================================="
    )

    print(
        "\nK=0:"
        " base_seed"
    )

    print(
        "K>0:",
        (
            "base_seed + split_seed + adaptation_seed"
            if fewshot_strategy == "seed_tuple"
            else "run_id"
        ),
    )

    # --------------------------------------------------------
    # 4. Prepare independent observations.
    # --------------------------------------------------------

    prepared_by_model = {
        model:
            prepare_model(
                df,
                model,
                fewshot_strategy,
            )
        for model, df
        in model_dfs.items()
    }

    # --------------------------------------------------------
    # 5. Detect semantically duplicate model results.
    # --------------------------------------------------------

    check_identical_prepared_models(
        prepared_by_model,
        allow_identical=(
            args.allow_identical_models
        ),
    )

    prepared = pd.concat(
        list(
            prepared_by_model.values()
        ),
        ignore_index=True,
        sort=False,
    )

    # --------------------------------------------------------
    # 6. Define comparisons.
    # --------------------------------------------------------

    comparisons = [
        (
            args.full_name,
            args.intermediate_name,
            "Full_vs_Intermediate",
        ),
        (
            args.intermediate_name,
            args.baseline_name,
            "Intermediate_vs_Baseline",
        ),
        (
            args.full_name,
            args.baseline_name,
            "Full_vs_Baseline",
        ),
    ]

    # --------------------------------------------------------
    # 7. Validate pair counts BEFORE tests.
    # --------------------------------------------------------

    pairing_validation = (
        build_pairing_validation(
            prepared,
            model_names,
            comparisons,
            args.expected_zero_pairs,
            args.expected_fewshot_pairs,
        )
    )

    validation_file = (
        output_dir
        / "pairing_validation.csv"
    )

    pairing_validation.to_csv(
        validation_file,
        index=False,
    )

    try:
        validate_pair_counts(
            pairing_validation,
            comparisons,
            allow_incomplete=(
                args.allow_incomplete_pairs
            ),
        )
    except Exception:
        print(
            f"\nPairing diagnostics were saved to: "
            f"{validation_file}"
        )
        raise

    print(
        "\nPair-count validation passed."
    )

    print(
        f"  K=0 expected matched pairs: "
        f"{args.expected_zero_pairs}"
    )

    print(
        f"  K>0 expected matched pairs: "
        f"{args.expected_fewshot_pairs}"
    )

    # --------------------------------------------------------
    # 8. Descriptive statistics.
    # --------------------------------------------------------

    descriptive = (
        descriptive_summary(
            prepared
        )
    )

    # --------------------------------------------------------
    # 9. Friedman.
    # --------------------------------------------------------

    friedman = (
        run_friedman_tests(
            prepared,
            model_names,
        )
    )

    # --------------------------------------------------------
    # 10. Pairwise Wilcoxon.
    # --------------------------------------------------------

    wilcoxon_results = (
        run_pairwise_wilcoxon(
            prepared,
            comparisons,
        )
    )

    # --------------------------------------------------------
    # 11. Raw p-value significance only.
    #     NO Holm / Bonferroni / FDR correction is applied.
    # --------------------------------------------------------

    wilcoxon_results = wilcoxon_results.copy()

    wilcoxon_results["significant_raw_0.05"] = (
        wilcoxon_results["p_raw"] < 0.05
    )

    wilcoxon_results["significance"] = ""

    wilcoxon_results.loc[
        wilcoxon_results["p_raw"] < 0.05,
        "significance",
    ] = "*"

    wilcoxon_results.loc[
        wilcoxon_results["p_raw"] < 0.01,
        "significance",
    ] = "**"

    wilcoxon_results.loc[
        wilcoxon_results["p_raw"] < 0.001,
        "significance",
    ] = "***"

    # --------------------------------------------------------
    # 12. Paper-ready table.
    # --------------------------------------------------------

    paper_ready = (
        make_paper_ready_table(
            descriptive,
            wilcoxon_results,
            model_names,
        )
    )

    # --------------------------------------------------------
    # 13. Save.
    # --------------------------------------------------------

    descriptive_file = (
        output_dir
        / "descriptive_summary.csv"
    )

    friedman_file = (
        output_dir
        / "friedman_results.csv"
    )

    wilcoxon_file = (
        output_dir
        / "wilcoxon_pairwise_results.csv"
    )

    paper_file = (
        output_dir
        / "paper_ready_results.csv"
    )

    descriptive.to_csv(
        descriptive_file,
        index=False,
    )

    friedman.to_csv(
        friedman_file,
        index=False,
    )

    wilcoxon_results.to_csv(
        wilcoxon_file,
        index=False,
    )

    paper_ready.to_csv(
        paper_file,
        index=False,
    )

    # --------------------------------------------------------
    # 14. Console summary.
    # --------------------------------------------------------

    print(
        "\n=========================================="
    )
    print(
        "STATISTICAL TESTING COMPLETE"
    )
    print(
        "=========================================="
    )

    print(
        "\nMultiple-comparison correction: NONE"
    )

    print(
        "Significance is based on raw two-sided Wilcoxon p-values."
    )

    print(
        "\nFiles created:"
    )

    for path in [
        descriptive_file,
        friedman_file,
        wilcoxon_file,
        paper_file,
        validation_file,
    ]:
        print(
            f"  {path}"
        )

    display_cols = [
        "fewshot_k",
        "aggregation_type",
        "target",
        "comparison",
        "pairing_method",
        "n_matched_runs",
        "mean_difference_a_minus_b",
        "p_raw",
        "significant_raw_0.05",
        "significance",
    ]

    print(
        "\nPairwise Wilcoxon summary:\n"
    )

    print(
        wilcoxon_results[
            display_cols
        ]
        .sort_values(
            [
                "fewshot_k",
                "aggregation_type",
                "target",
                "comparison",
            ]
        )
        .to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
