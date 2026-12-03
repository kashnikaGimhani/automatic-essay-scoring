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
    Holm-Bonferroni multiple-comparison correction is ENABLED.
    By default, the three pairwise Wilcoxon comparisons for each
    K × aggregation_type × target are corrected as one family.
    Raw p-values are retained, but final significance decisions use
    the Holm-adjusted p-value with alpha = 0.05.
1. Descriptive mean ± sample SD.
2. Friedman test: Full vs Intermediate vs Baseline.
3. Paired two-sided Wilcoxon signed-rank tests:
       Full vs Intermediate
       Intermediate vs Baseline
       Full vs Baseline
4. Holm-Bonferroni correction is applied to the pairwise Wilcoxon tests.
   Final significance is based on the Holm-adjusted p-value.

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

Final paper-table layout
------------------------
For each selected adaptation setting:
    Ours:      QWK row + Wilcoxon row
    w/o RC:    QWK row + Wilcoxon row
    Baseline:  QWK row only

The generated LaTeX tables include a caption/title and label.
The visible "Row" column is omitted from the LaTeX table; the first line
contains QWK values and the second line contains Wilcoxon symbols.
The highest mean QWK among the three model variants is bolded separately
for each adaptation setting and each prompt/trait.

New table-ready outputs
-----------------------
prompt_qwk_with_wilcoxon_sign_rows.csv
trait_qwk_with_wilcoxon_sign_rows.csv
prompt_qwk_with_wilcoxon_sign_rows.tex
trait_qwk_with_wilcoxon_sign_rows.tex

For the table-ready outputs:
    + = significantly higher after Holm correction (adjusted p < 0.05)
    - = significantly lower after Holm correction (adjusted p < 0.05)
    ≈ = not statistically significant after Holm correction

Color identifies the comparison in the LaTeX tables:
    blue   = comparison with Intermediate (w/o RC)
    orange = comparison with Baseline

Full/Ours has TWO colored signs per prompt/trait:
    blue sign   = Full vs Intermediate (w/o RC)
    orange sign = Full vs Baseline

Intermediate/w/o RC has ONE orange sign:
    Intermediate vs Baseline

Baseline is the reference and is shown with its QWK row only.

Example
-------
python3 significance_test_v3.py \
    --full full_model/statistical_test_input.csv \
    --intermediate investi_v2_model/statistical_test_input.csv \
    --baseline baseline_model/statistical_test_input.csv \
    --output_dir significance_results_v3 \
    --holm_scope target \
    --table_shots 8,16,64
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
# HOLM MULTIPLE-COMPARISON CORRECTION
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
# PAPER-READY TABLES
# ============================================================

PROMPT_TARGET_ORDER = [str(i) for i in range(1, 9)]

TRAIT_TARGET_ORDER = [
    "overall",
    "content",
    "organization",
    "word_choice",
    "sentence_fluency",
    "conventions",
    "prompt_adherence",
    "language",
    "narrativity",
]

TRAIT_DISPLAY = {
    "overall": "Overall",
    "content": "Content",
    "organization": "Org",
    "word_choice": "WC",
    "sentence_fluency": "SF",
    "conventions": "Conv",
    "prompt_adherence": "PA",
    "language": "Lang",
    "narrativity": "Nar",
}


def make_paper_ready_table(
    descriptive,
    wilcoxon_results,
    model_names,
):
    """
    Existing one-row-per-target output.

    The table contains both raw and Holm-adjusted p-values, plus the
    final Wilcoxon direction/significance symbol for each comparison.
    Final significance decisions use Holm-adjusted p < 0.05.
    """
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
            summary[model] = np.nan

    raw_p_table = (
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

    raw_p_table.columns.name = None
    raw_p_table = raw_p_table.rename(
        columns={
            c: f"{c}_p_raw"
            for c in raw_p_table.columns
            if c not in [
                "fewshot_k",
                "aggregation_type",
                "target",
            ]
        }
    )

    holm_p_table = (
        wilcoxon_results
        .pivot_table(
            index=[
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            columns="comparison",
            values="p_holm",
            aggfunc="first",
        )
        .reset_index()
    )

    holm_p_table.columns.name = None
    holm_p_table = holm_p_table.rename(
        columns={
            c: f"{c}_p_holm"
            for c in holm_p_table.columns
            if c not in [
                "fewshot_k",
                "aggregation_type",
                "target",
            ]
        }
    )

    sign_table = (
        wilcoxon_results
        .pivot_table(
            index=[
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            columns="comparison",
            values="sig_sign",
            aggfunc="first",
        )
        .reset_index()
    )

    sign_table.columns.name = None

    sign_rename = {
        col: f"{col}_sign"
        for col in sign_table.columns
        if col not in [
            "fewshot_k",
            "aggregation_type",
            "target",
        ]
    }

    sign_table = sign_table.rename(
        columns=sign_rename
    )

    paper = summary.merge(
        raw_p_table,
        on=[
            "fewshot_k",
            "aggregation_type",
            "target",
        ],
        how="outer",
    )

    paper = paper.merge(
        holm_p_table,
        on=[
            "fewshot_k",
            "aggregation_type",
            "target",
        ],
        how="outer",
    )

    paper = paper.merge(
        sign_table,
        on=[
            "fewshot_k",
            "aggregation_type",
            "target",
        ],
        how="outer",
    )

    return paper


def qwk_mean_sd_3dp(row):
    """Format one descriptive row as mean ± sample SD with 3 decimals."""
    if row is None:
        return ""

    mean_qwk = row.get("mean_qwk", np.nan)
    sd_qwk = row.get("sd_qwk", np.nan)

    if pd.isna(mean_qwk):
        return ""

    if pd.isna(sd_qwk):
        return f"{mean_qwk:.3f}"

    return f"{mean_qwk:.3f} ± {sd_qwk:.3f}"



def get_direction_symbol(
    wilcoxon_results,
    fewshot_k,
    aggregation_type,
    target,
    comparison,
):
    """
    Return the FINAL Wilcoxon direction symbol for one comparison.

        +  = statistically significant (Holm p < 0.05) and model_a > model_b
        -  = statistically significant (Holm p < 0.05) and model_a < model_b
        ≈  = not statistically significant after Holm correction
        ?  = result unavailable

    Direction is taken from mean_difference_a_minus_b, which is based on
    the matched run-level values used by the paired Wilcoxon test.
    """
    match = wilcoxon_results[
        (wilcoxon_results["fewshot_k"] == fewshot_k)
        & (wilcoxon_results["aggregation_type"] == aggregation_type)
        & (wilcoxon_results["target"].astype(str) == str(target))
        & (wilcoxon_results["comparison"] == comparison)
    ]

    if match.empty:
        return "?"

    row = match.iloc[0]
    p_value = row.get("p_holm", np.nan)
    mean_diff = row.get("mean_difference_a_minus_b", np.nan)

    if pd.isna(p_value):
        return "?"

    if p_value >= 0.05:
        return "≈"

    if pd.isna(mean_diff):
        return "?"

    if mean_diff > 0:
        return "+"

    if mean_diff < 0:
        return "-"

    # A significant test with exactly zero mean difference is unusual,
    # but use ≈ rather than inventing a direction.
    return "≈"


def get_descriptive_row(
    descriptive,
    model_name,
    fewshot_k,
    aggregation_type,
    target,
):
    match = descriptive[
        (descriptive[MODEL_COL] == model_name)
        & (descriptive["fewshot_k"] == fewshot_k)
        & (descriptive["aggregation_type"] == aggregation_type)
        & (descriptive["target"].astype(str) == str(target))
    ]

    if match.empty:
        return None

    return match.iloc[0]


def setting_label(k):
    try:
        value = float(k)
        if value == 0:
            return "Zero-shot"
        if value.is_integer():
            return f"{int(value)}-shot"
    except (TypeError, ValueError):
        pass

    return f"K={k}"


def sort_targets_for_table(targets, aggregation_type):
    targets = [str(x) for x in targets]

    if aggregation_type == "prompt":
        preferred = PROMPT_TARGET_ORDER
    elif aggregation_type == "trait":
        preferred = TRAIT_TARGET_ORDER
    else:
        return sorted(targets)

    ordered = [x for x in preferred if x in targets]
    ordered += [x for x in targets if x not in ordered]
    return ordered


def target_display_name(target, aggregation_type):
    target = str(target)

    if aggregation_type == "prompt":
        if target.isdigit():
            return f"P{target}"
        return target

    if aggregation_type == "trait":
        return TRAIT_DISPLAY.get(target, target)

    return target


def make_sign_row_table(
    descriptive,
    wilcoxon_results,
    model_names,
    display_names,
    aggregation_type,
    table_shots=None,
):
    """
    Build the FINAL table-ready structure.

    Each method has two rows:
        1. QWK      -> mean ± sample SD
        2. Wilcoxon -> direction/significance symbols

    Final symbol convention
    -----------------------
    The LaTeX output uses COLOR to identify the comparison:

        BLUE   = comparison with w/o RC / Intermediate
        ORANGE = comparison with Baseline

    The symbol gives direction/significance:
        + = significantly higher after Holm correction (adjusted p < 0.05)
        - = significantly lower after Holm correction (adjusted p < 0.05)
        ≈ = no statistically significant difference after Holm correction

    Ours / Full:
        contains TWO symbols:
            first  token = Full vs Intermediate  [blue in LaTeX]
            second token = Full vs Baseline      [orange in LaTeX]

    w/o RC / Intermediate:
        contains ONE symbol:
            Intermediate vs Baseline             [orange in LaTeX]

    Baseline:
        reference model -> QWK row only; no separate Wilcoxon/Ref. row.

    The table does NOT include a comparison-name column.
    """
    if aggregation_type not in {"prompt", "trait"}:
        raise ValueError(
            "aggregation_type must be 'prompt' or 'trait'"
        )

    full_name, intermediate_name, baseline_name = model_names

    full_display = display_names[full_name]
    intermediate_display = display_names[intermediate_name]
    baseline_display = display_names[baseline_name]

    subset = descriptive[
        descriptive["aggregation_type"] == aggregation_type
    ].copy()

    if subset.empty:
        return pd.DataFrame()

    shot_values = sorted(
        subset["fewshot_k"]
        .dropna()
        .unique()
        .tolist()
    )

    # Optional table-only filter. Statistical testing is still performed
    # for every available adaptation setting; this only controls which
    # settings are shown in the prompt/trait paper tables.
    if table_shots:
        requested = {float(k) for k in table_shots}
        shot_values = [
            k for k in shot_values
            if float(k) in requested
        ]

        if not shot_values:
            raise ValueError(
                "None of the requested --table_shots values "
                "were found in the descriptive results."
            )

    targets = sort_targets_for_table(
        subset["target"]
        .dropna()
        .astype(str)
        .unique()
        .tolist(),
        aggregation_type,
    )

    rows = []

    for k in shot_values:
        # ----------------------------------------------------
        # Full / Ours
        # ----------------------------------------------------
        qwk_row = {
            "Setting": setting_label(k),
            "Method": full_display,
            "Row": "QWK",
        }

        # Store explicit comparison tokens internally.
        # The LaTeX writer removes these labels and uses colour only.
        sig_row = {
            "Setting": setting_label(k),
            "Method": full_display,
            "Row": "Wilcoxon",
        }

        for target in targets:
            col = target_display_name(
                target,
                aggregation_type,
            )

            qwk_row[col] = qwk_mean_sd_3dp(
                get_descriptive_row(
                    descriptive,
                    full_name,
                    k,
                    aggregation_type,
                    target,
                )
            )

            rc_symbol = get_direction_symbol(
                wilcoxon_results,
                k,
                aggregation_type,
                target,
                "Full_vs_Intermediate",
            )

            baseline_symbol = get_direction_symbol(
                wilcoxon_results,
                k,
                aggregation_type,
                target,
                "Full_vs_Baseline",
            )

            # Internal tags keep the CSV unambiguous.
            sig_row[col] = (
                f"RC:{rc_symbol}|BASE:{baseline_symbol}"
            )

        rows.extend([qwk_row, sig_row])

        # ----------------------------------------------------
        # Intermediate / w/o RC
        # ----------------------------------------------------
        qwk_row = {
            "Setting": setting_label(k),
            "Method": intermediate_display,
            "Row": "QWK",
        }

        sig_row = {
            "Setting": setting_label(k),
            "Method": intermediate_display,
            "Row": "Wilcoxon",
        }

        for target in targets:
            col = target_display_name(
                target,
                aggregation_type,
            )

            qwk_row[col] = qwk_mean_sd_3dp(
                get_descriptive_row(
                    descriptive,
                    intermediate_name,
                    k,
                    aggregation_type,
                    target,
                )
            )

            baseline_symbol = get_direction_symbol(
                wilcoxon_results,
                k,
                aggregation_type,
                target,
                "Intermediate_vs_Baseline",
            )

            sig_row[col] = (
                f"BASE:{baseline_symbol}"
            )

        rows.extend([qwk_row, sig_row])

        # ----------------------------------------------------
        # Baseline reference
        # ----------------------------------------------------
        # Baseline is the reference model, so only its QWK row is
        # displayed. No extra Wilcoxon / Ref. row is added.
        qwk_row = {
            "Setting": setting_label(k),
            "Method": baseline_display,
            "Row": "QWK",
        }

        for target in targets:
            col = target_display_name(
                target,
                aggregation_type,
            )

            qwk_row[col] = qwk_mean_sd_3dp(
                get_descriptive_row(
                    descriptive,
                    baseline_name,
                    k,
                    aggregation_type,
                    target,
                )
            )

        rows.append(qwk_row)

    return pd.DataFrame(rows)


def latex_escape_text(value):
    """Minimal LaTeX escaping for text cells."""
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def method_cell_to_latex(value):
    """
    Render method labels compactly.

    A newline in the display name is converted to a LaTeX shortstack,
    which lets labels such as the Baseline wrap to a second line without
    widening the Method column.
    """
    text = str(value)

    if "\n" in text:
        parts = [
            latex_escape_text(part.strip())
            for part in text.splitlines()
            if part.strip()
        ]

        # Add a little extra vertical space between wrapped lines.
        return (
            r"\shortstack[l]{"
            + r"\\[1pt]".join(parts)
            + "}"
        )

    return latex_escape_text(text)


def direction_symbol_to_latex(symbol, comparison_type):
    """
    Render one direction/significance symbol in the finalized colour.

    comparison_type:
        "rc"       -> blue, comparison with w/o RC
        "baseline" -> orange, comparison with Baseline
    """
    symbol = str(symbol).strip()

    if symbol == "?":
        return "?"

    if comparison_type == "rc":
        color_name = "RCComp"
    elif comparison_type == "baseline":
        color_name = "BaseComp"
    else:
        raise ValueError(
            f"Unknown comparison_type: {comparison_type}"
        )

    if symbol == "+":
        math_symbol = "+"
    elif symbol == "-":
        math_symbol = "-"
    elif symbol == "≈":
        math_symbol = r"\approx"
    else:
        return latex_escape_text(symbol)

    return (
        rf"\textcolor{{{color_name}}}"
        rf"{{\ensuremath{{{math_symbol}}}}}"
    )


def sign_cell_to_latex(value):
    """
    Convert the internal table token to colored LaTeX.

    Examples
    --------
    RC:+|BASE:≈
        -> blue +, orange ≈

    BASE:-
        -> orange -

    Ref.
        -> Ref.

    IMPORTANT:
        Colour identifies WHICH comparison.
        The symbol identifies direction/statistical significance.
    """
    value = str(value).strip()

    if value == "Ref.":
        return "Ref."

    if value == "?":
        return "?"

    parts = value.split("|")
    rendered = []

    for part in parts:
        part = part.strip()

        if part.startswith("RC:"):
            symbol = part.split(":", 1)[1]
            rendered.append(
                direction_symbol_to_latex(
                    symbol,
                    "rc",
                )
            )

        elif part.startswith("BASE:"):
            symbol = part.split(":", 1)[1]
            rendered.append(
                direction_symbol_to_latex(
                    symbol,
                    "baseline",
                )
            )

        else:
            rendered.append(
                latex_escape_text(part)
            )

    return r"\;".join(rendered)


def vertically_center_baseline_cell(latex_text):
    """
    Raise content slightly inside the two-line Baseline row so the QWK label
    and numeric QWK values are visually centered relative to the wrapped
    method name.
    """
    return rf"\raisebox{{1ex}}{{{latex_text}}}"


def extract_mean_qwk_from_cell(value):
    """
    Extract the mean QWK from a table cell such as:
        '0.639 ± 0.039'
    Returns NaN if the mean cannot be parsed.
    """
    value = str(value).strip()

    if not value:
        return np.nan

    mean_part = value.split(" ± ", 1)[0].strip()

    try:
        return float(mean_part)
    except (TypeError, ValueError):
        return np.nan


def qwk_cell_to_latex(value):
    """Convert '0.639 ± 0.039' into LaTeX without escaping the math."""
    value = str(value).strip()

    if " ± " not in value:
        return latex_escape_text(value)

    mean_part, sd_part = value.split(" ± ", 1)

    return (
        f"{latex_escape_text(mean_part)} "
        r"$\pm$ "
        f"{latex_escape_text(sd_part)}"
    )


def save_sign_row_latex(
    table,
    output_path,
    aggregation_type,
):
    """
    Save the FINAL compact LaTeX table.

    Layout
    ------
    * Setting is merged across all rows in that K setting.
      With the final layout this is 5 rows:
          Ours: 2 rows
          w/o RC: 2 rows
          Baseline: 1 row
    * Ours and w/o RC are merged across their QWK + Wilcoxon rows.
      Baseline has only one QWK row.
    * The wrapped Baseline label is rendered as a normal one-row cell
      (not \multirow{1}{*}{...}), so LaTeX reserves its full two-line height.
      A small 2pt gap is also added after the Baseline row.
    * A partial horizontal rule separates methods without cutting
      through the merged Setting cell.
    * No comparison-name column is shown.
    * The internal "Row" field (QWK/Wilcoxon) is not displayed as a
      separate visible column; QWK values appear on the first line and
      Wilcoxon symbols on the second line for Ours and w/o RC.
    * Wilcoxon symbols are color-coded:
        blue   -> comparison with w/o RC
        orange -> comparison with Baseline
    * Direction/significance:
        + -> significantly higher after Holm correction
        - -> significantly lower after Holm correction
        ≈ -> no significant difference after Holm correction
    * Horizontal column padding is increased for clearer column separation,
      while vertical row spacing is reduced to keep the table compact.
    * For each adaptation setting and each prompt/trait, the model with the
      highest mean QWK among Ours, w/o RC, and Baseline is shown in bold.
    """
    if table.empty:
        return

    metric_cols = [
        c for c in table.columns
        if c not in [
            "Setting",
            "Method",
            "Row",
        ]
    ]

    # Visible LaTeX columns:
    # Setting + Method + metric columns.
    # The internal "Row" field is retained only to decide whether a line
    # contains QWK values or Wilcoxon symbols; it is NOT printed.
    n_columns = 2 + len(metric_cols)
    last_col = n_columns

    # Need these packages in the manuscript preamble:
    # \usepackage{booktabs}
    # \usepackage{multirow}
    # \usepackage{xcolor}

    lines = []

    lines.append(
        r"% Required packages: \usepackage{booktabs}, "
        r"\usepackage{multirow}, \usepackage{xcolor}, "
        r"\usepackage{graphicx}"
    )
    lines.append(
        r"\definecolor{RCComp}{RGB}{0,102,204}"
    )
    lines.append(
        r"\definecolor{BaseComp}{RGB}{230,120,20}"
    )

    # Complete table heading/caption.
    if aggregation_type == "prompt":
        caption = "Prompt-wise QWK comparison of the ablation studies."
        label = "tab:ablation_prompt_qwk_wilcoxon"
    elif aggregation_type == "trait":
        caption = "Trait-wise QWK comparison of the ablation studies."
        label = "tab:ablation_trait_qwk_wilcoxon"
    else:
        caption = "QWK comparison of the ablation studies."
        label = "tab:ablation_qwk_wilcoxon"

    lines.append(r"\begin{table}[!tbp]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\small")

    # Keep the table within the page width and reduce excess spacing.
    lines.append(r"\begingroup")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\renewcommand{\arraystretch}{0.92}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(
        r"\begin{tabular}{@{}ll"
        + "c" * len(metric_cols)
        + r"@{}}"
    )
    lines.append(r"\toprule")

    header = (
        ["Setting", "Method"]
        + metric_cols
    )

    lines.append(
        " & ".join(
            rf"\textbf{{{latex_escape_text(x)}}}"
            for x in header
        )
        + r" \\"
    )

    lines.append(r"\midrule")

    # Work setting-by-setting so multirow spans are exact.
    setting_order = table["Setting"].drop_duplicates().tolist()

    for setting_index, setting in enumerate(setting_order):
        setting_df = table[
            table["Setting"] == setting
        ].copy()

        method_order = (
            setting_df["Method"]
            .drop_duplicates()
            .tolist()
        )

        setting_span = len(setting_df)

        # Determine the highest MEAN QWK among the three model variants
        # for every prompt/trait in this adaptation setting.
        # Only QWK rows are considered; Wilcoxon rows are ignored.
        qwk_rows_for_setting = setting_df[
            setting_df["Row"] == "QWK"
        ].copy()

        highest_mean_by_metric = {}

        for metric_col in metric_cols:
            means = (
                qwk_rows_for_setting[metric_col]
                .apply(extract_mean_qwk_from_cell)
            )

            valid_means = means.dropna()

            highest_mean_by_metric[metric_col] = (
                float(valid_means.max())
                if not valid_means.empty
                else np.nan
            )

        first_row_in_setting = True

        for method_index, method in enumerate(method_order):
            method_df = setting_df[
                setting_df["Method"] == method
            ].copy()

            method_span = len(method_df)

            # Put QWK before Wilcoxon even if the DataFrame order changes.
            method_df["_row_order"] = (
                method_df["Row"]
                .map({
                    "QWK": 0,
                    "Wilcoxon": 1,
                })
                .fillna(99)
            )

            method_df = method_df.sort_values(
                "_row_order"
            )

            first_row_in_method = True

            for _, row in method_df.iterrows():
                cells = []

                if first_row_in_setting:
                    cells.append(
                        rf"\multirow{{{setting_span}}}{{*}}"
                        rf"{{{latex_escape_text(setting)}}}"
                    )
                else:
                    cells.append("")

                if first_row_in_method:
                    method_latex = method_cell_to_latex(method)

                    if method_span == 1:
                        # Important for the two-line Baseline label:
                        # avoid \multirow{1}{*}{...}, because multirow
                        # does not reliably contribute the wrapped label's
                        # full height to the row and can overlap the next rule.
                        cells.append(method_latex)
                    else:
                        cells.append(
                            rf"\multirow{{{method_span}}}{{*}}"
                            rf"{{{method_latex}}}"
                        )
                else:
                    cells.append("")

                # Keep the internal Row value only for rendering logic.
                # It is intentionally not shown as a visible table column.
                is_baseline_qwk_row = (
                    method_span == 1
                    and "(Baseline)" in str(method)
                    and row["Row"] == "QWK"
                )

                for col in metric_cols:
                    value = row[col]

                    if row["Row"] == "Wilcoxon":
                        cells.append(
                            sign_cell_to_latex(value)
                        )
                    else:
                        qwk_latex = qwk_cell_to_latex(value)

                        # Bold the highest mean QWK among the three model
                        # variants for this K-shot setting and metric.
                        current_mean = extract_mean_qwk_from_cell(value)
                        highest_mean = highest_mean_by_metric.get(
                            col,
                            np.nan,
                        )

                        if (
                            np.isfinite(current_mean)
                            and np.isfinite(highest_mean)
                            and np.isclose(
                                current_mean,
                                highest_mean,
                                rtol=0.0,
                                atol=5e-4,
                            )
                        ):
                            qwk_latex = (
                                r"\textbf{" + qwk_latex + "}"
                            )

                        if is_baseline_qwk_row:
                            qwk_latex = vertically_center_baseline_cell(
                                qwk_latex
                            )

                        cells.append(
                            qwk_latex
                        )

                # The Baseline label is two lines and occupies a
                # single table row. Give that row a small amount of extra
                # space below it before the next setting separator.
                if (
                    method_span == 1
                    and "(Baseline)" in str(method)
                    and row["Row"] == "QWK"
                ):
                    row_ending = r" \\[1pt]"
                else:
                    row_ending = r" \\"

                lines.append(
                    " & ".join(cells)
                    + row_ending
                )

                first_row_in_setting = False
                first_row_in_method = False

            # Separate methods but do not cross the merged Setting column.
            if method_index < len(method_order) - 1:
                lines.append(
                    rf"\cmidrule(lr){{2-{last_col}}}"
                )

        # Full-width separator between adaptation settings.
        if setting_index < len(setting_order) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\endgroup")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(
        "% FINAL WILCOXON LEGEND:"
    )
    lines.append(
        "% Blue signs (RCComp) = comparison with w/o RC."
    )
    lines.append(
        "% Orange signs (BaseComp) = comparison with Baseline."
    )
    lines.append(
        "% + = significantly higher, - = significantly lower, "
        "≈ = not statistically significant."
    )
    lines.append(
        "% Significance threshold: Holm-adjusted two-sided paired Wilcoxon p < 0.05."
    )
    lines.append(
        "% Baseline is the reference model."
    )

    Path(output_path).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Friedman + paired Wilcoxon tests with Holm-Bonferroni "
            "multiple-comparison correction for Full / Intermediate / Baseline AES ablation."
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
        "--holm_scope",
        choices=["target", "comparison", "all"],
        default="target",
        help=(
            "Family used for Holm-Bonferroni correction. "
            "Default 'target' corrects the three model comparisons "
            "within each K / aggregation_type / target. "
            "'comparison' corrects across targets separately for each comparison; "
            "'all' corrects all pairwise tests within each K / aggregation_type."
        ),
    )


    parser.add_argument(
        "--table_shots",
        default="",
        help=(
            "Comma-separated few-shot settings to show ONLY in the "
            "generated prompt/trait paper tables, e.g. '8,64'. "
            "All statistical tests are still computed for every setting. "
            "If omitted, all settings are shown."
        ),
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

    # Parse optional table-only shot filter.
    table_shots = None

    if str(args.table_shots).strip():
        try:
            table_shots = [
                float(item.strip())
                for item in str(args.table_shots).split(",")
                if item.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                "--table_shots must be a comma-separated list of numbers, "
                "for example: --table_shots 8,64"
            ) from exc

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
    # 11. Holm-Bonferroni multiple-comparison correction.
    #     Raw p-values are retained; final significance uses p_holm.
    # --------------------------------------------------------

    wilcoxon_results = apply_holm(
        wilcoxon_results,
        scope=args.holm_scope,
    )

    # Retain the uncorrected decision as a diagnostic column only.
    valid_raw_p = wilcoxon_results["p_raw"].notna()

    wilcoxon_results["significant_raw_0.05"] = pd.Series(
        pd.NA,
        index=wilcoxon_results.index,
        dtype="boolean",
    )

    wilcoxon_results.loc[
        valid_raw_p,
        "significant_raw_0.05",
    ] = (
        wilcoxon_results.loc[
            valid_raw_p,
            "p_raw",
        ] < 0.05
    )

    # Final direction/significance symbol:
    #   + = significant after Holm correction and model_a > model_b
    #   - = significant after Holm correction and model_a < model_b
    #   ≈ = not significant after Holm correction
    #   ? = adjusted p-value unavailable
    #
    # Direction comes from mean_difference_a_minus_b computed from the
    # same matched run-level values used in the paired Wilcoxon test.
    valid_holm_p = wilcoxon_results["p_holm"].notna()

    wilcoxon_results["sig_sign"] = "?"

    wilcoxon_results.loc[
        valid_holm_p,
        "sig_sign",
    ] = "≈"

    sig_positive = (
        (wilcoxon_results["p_holm"] < 0.05)
        & (wilcoxon_results["mean_difference_a_minus_b"] > 0)
    )

    sig_negative = (
        (wilcoxon_results["p_holm"] < 0.05)
        & (wilcoxon_results["mean_difference_a_minus_b"] < 0)
    )

    wilcoxon_results.loc[
        sig_positive,
        "sig_sign",
    ] = "+"

    wilcoxon_results.loc[
        sig_negative,
        "sig_sign",
    ] = "-"

    # --------------------------------------------------------
    # 12. Paper-ready tables.
    # --------------------------------------------------------

    paper_ready = (
        make_paper_ready_table(
            descriptive,
            wilcoxon_results,
            model_names,
        )
    )

    display_names = {
        args.full_name: "Ours",
        args.intermediate_name: "w/o RC (TE + FL)",
        # Newline is rendered as a two-line LaTeX shortstack,
        # keeping the Method column compact.
        args.baseline_name: "w/o RC, TE, FL\n(Baseline)",
    }

    prompt_sign_rows = make_sign_row_table(
        descriptive,
        wilcoxon_results,
        model_names,
        display_names,
        aggregation_type="prompt",
        table_shots=table_shots,
    )

    trait_sign_rows = make_sign_row_table(
        descriptive,
        wilcoxon_results,
        model_names,
        display_names,
        aggregation_type="trait",
        table_shots=table_shots,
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

    prompt_sign_rows_file = (
        output_dir
        / "prompt_qwk_with_wilcoxon_sign_rows.csv"
    )

    trait_sign_rows_file = (
        output_dir
        / "trait_qwk_with_wilcoxon_sign_rows.csv"
    )

    prompt_sign_rows_tex = (
        output_dir
        / "prompt_qwk_with_wilcoxon_sign_rows.tex"
    )

    trait_sign_rows_tex = (
        output_dir
        / "trait_qwk_with_wilcoxon_sign_rows.tex"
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

    prompt_sign_rows.to_csv(
        prompt_sign_rows_file,
        index=False,
    )

    trait_sign_rows.to_csv(
        trait_sign_rows_file,
        index=False,
    )

    save_sign_row_latex(
        prompt_sign_rows,
        prompt_sign_rows_tex,
        aggregation_type="prompt",
    )

    save_sign_row_latex(
        trait_sign_rows,
        trait_sign_rows_tex,
        aggregation_type="trait",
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
        "\nMultiple-comparison correction: Holm-Bonferroni"
    )

    print(
        f"Holm correction scope: {args.holm_scope}"
    )

    print(
        "Final significance is based on Holm-adjusted two-sided Wilcoxon p-values."
    )

    print(
        "Table symbols: + = significantly higher, - = significantly lower, ≈ = not significant."
    )

    print(
        "Table colors: blue = vs w/o RC; orange = vs Baseline."
    )

    print(
        "Baseline is the reference model; no separate Ref. row is shown."
    )

    if table_shots:
        shown = ", ".join(
            str(int(k)) if float(k).is_integer() else str(k)
            for k in table_shots
        )
        print(
            f"Paper-table shot filter: showing only K={shown}."
        )
    else:
        print(
            "Paper-table shot filter: showing all available settings."
        )


    print(
        "\nFiles created:"
    )

    for path in [
        descriptive_file,
        friedman_file,
        wilcoxon_file,
        paper_file,
        prompt_sign_rows_file,
        trait_sign_rows_file,
        prompt_sign_rows_tex,
        trait_sign_rows_tex,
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
        "p_holm",
        "holm_family_size",
        "significant_holm_0.05",
        "significance",
        "sig_sign",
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
