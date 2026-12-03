#!/usr/bin/env python3

"""
Calculate prompt-wise, trait-wise, and CORRECT overall mean QWK ± SD
from statistical_test_input.csv.

IMPORTANT: Overall SD is NOT calculated by averaging prompt-wise SDs.

For each adaptation setting (fewshot_k = 0, 8, 16, 32, 64):

    Step 1:
        For each run, macro-average the 8 prompt QWK values:

        overall_run_qwk =
            (P1 + P2 + ... + P8) / 8

    Step 2:
        This gives 30 overall QWK values, one for each run.

    Step 3:
        Calculate the mean and SAMPLE standard deviation
        across those 30 overall QWK values.

This produces the correct uncertainty value to use around an
"Average QWK across prompts" point in a graph.

Expected input format
---------------------

The input statistical_test_input.csv should contain columns such as:

stage,model_label,seed,base_seed,split_seed,adaptation_seed,run_id,
is_repeat,schedule_phase,repeat_name,fewshot_k,aggregation_type,
target,qwk,n_aggregated_items

Example prompt rows:

zero_shot,base_zero_shot,1001,12,12,1001,1,False,crossed_5x5,
run_01_B12_S12_A1001,0,prompt,1,0.525092,6

lora_adapted,lora_k_8,1001,12,12,1001,1,False,crossed_5x5,
run_01_B12_S12_A1001,8,prompt,1,0.639000,6

The same file can also contain trait rows. Trait rows are NOT used
when calculating the overall prompt-macro QWK; only
aggregation_type == "prompt" is used.

Outputs
-------

Existing target-level outputs:
    model_mean_sd_all.csv
    model_prompt_mean_sd.csv
    model_trait_mean_sd.csv
    model_prompt_mean_sd_wide.csv
    model_trait_mean_sd_wide.csv

NEW correct overall outputs:
    overall_qwk_by_run.csv
        One row per run × adaptation setting.
        Contains the macro-average across P1-P8 for that run.

    overall_mean_sd.csv
        One row per adaptation setting.
        Contains the correct mean ± SD across the 30 run-level
        overall QWK values.

    overall_mean_sd_wide.csv
        Paper/plot-friendly one-row table:
        target,k_0_mean_sd,k_8_mean_sd,k_16_mean_sd,...

Usage
-----

python3 std_model.py \
    --input baseline_model/statistical_test_input.csv \
    --output_dir baseline_model_sd_results
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "fewshot_k",
    "run_id",
    "aggregation_type",
    "target",
    "qwk",
}


# Columns that identify one experimental run.
# Only columns actually present in the input are used.
RUN_ID_COLUMNS = [
    "stage",
    "model_label",
    "seed",
    "base_seed",
    "split_seed",
    "adaptation_seed",
    "run_id",
    "is_repeat",
    "schedule_phase",
    "repeat_name",
    "fewshot_k",
]


def clean_columns(df):
    """Clean accidental spaces / markdown markers in headers."""
    df = df.copy()

    df.columns = [
        str(c)
        .strip()
        .replace("**", "")
        .replace("\\_", "_")
        for c in df.columns
    ]

    return df


def get_existing_columns(df, columns):
    """Return only columns that actually exist in the dataframe."""
    return [c for c in columns if c in df.columns]


def shot_column_name(value):
    """
    Convert a fewshot_k value into a wide-table column name.

    Examples:
        0  -> k_0_mean_sd
        8  -> k_8_mean_sd
        16 -> k_16_mean_sd
    """
    try:
        f = float(value)
        if f.is_integer():
            return f"k_{int(f)}_mean_sd"
    except (TypeError, ValueError):
        pass

    return f"k_{value}_mean_sd"


def load_input(path):
    """Load and validate statistical_test_input.csv."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    df = pd.read_csv(path)
    df = clean_columns(df)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            "Input file is missing required columns: "
            f"{sorted(missing)}"
        )

    # --------------------------------------------------------
    # Numeric columns
    # --------------------------------------------------------

    df["qwk"] = pd.to_numeric(
        df["qwk"],
        errors="coerce",
    )

    df["fewshot_k"] = pd.to_numeric(
        df["fewshot_k"],
        errors="coerce",
    )

    # --------------------------------------------------------
    # Standardize text
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Remove unusable rows
    # --------------------------------------------------------

    before = len(df)

    df = df.dropna(
        subset=[
            "qwk",
            "fewshot_k",
        ]
    ).copy()

    dropped = before - len(df)

    if dropped > 0:
        print(
            f"Warning: removed {dropped} row(s) "
            "with missing QWK/fewshot_k."
        )

    return df


def check_duplicate_runs(df):
    """
    Ensure that the same run/target does not appear more than once.
    """

    possible_run_cols = [
        "run_id",
        "base_seed",
        "split_seed",
        "adaptation_seed",
    ]

    run_cols = [
        c for c in possible_run_cols
        if c in df.columns
    ]

    key = [
        "fewshot_k",
        "aggregation_type",
        "target",
    ] + run_cols

    duplicated = df.duplicated(
        subset=key,
        keep=False,
    )

    if duplicated.any():

        display_cols = key + ["qwk"]

        print(
            "\nERROR: duplicate run-level QWK values detected:\n"
        )

        print(
            df.loc[duplicated, display_cols]
            .sort_values(key)
            .head(100)
            .to_string(index=False)
        )

        raise ValueError(
            "\nThe same run appears more than once for a "
            "prompt/trait and adaptation setting. "
            "Remove duplicates before calculating statistics."
        )


# ============================================================
# EXISTING PROMPT-WISE / TRAIT-WISE STATISTICS
# ============================================================

def calculate_target_statistics(df):
    """
    Calculate mean ± sample SD across runs separately for each:

        fewshot_k × aggregation_type × target

    This preserves the existing prompt-wise and trait-wise analysis.
    """

    summary = (
        df.groupby(
            [
                "fewshot_k",
                "aggregation_type",
                "target",
            ],
            dropna=False,
        )["qwk"]
        .agg(
            n_runs="count",
            mean_qwk="mean",
            sd_qwk=lambda x: x.std(ddof=1),
            median_qwk="median",
            min_qwk="min",
            max_qwk="max",
        )
        .reset_index()
    )

    summary["variance_qwk"] = (
        summary["sd_qwk"] ** 2
    )

    summary["mean_qwk_3dp"] = (
        summary["mean_qwk"].round(3)
    )

    summary["sd_qwk_3dp"] = (
        summary["sd_qwk"].round(3)
    )

    summary["mean_sd"] = summary.apply(
        lambda row:
        (
            f"{row['mean_qwk']:.3f} ± "
            f"{row['sd_qwk']:.3f}"
        )
        if pd.notna(row["sd_qwk"])
        else f"{row['mean_qwk']:.3f}",
        axis=1,
    )

    summary["has_expected_30_runs"] = (
        summary["n_runs"] == 30
    )

    return summary


def print_target_run_count_warnings(summary):
    """Warn whenever a prompt/trait group does not have 30 runs."""

    unexpected = summary[
        summary["n_runs"] != 30
    ]

    if unexpected.empty:
        print(
            "\nValidation: every prompt/trait × adaptation setting "
            "contains exactly 30 QWK values."
        )
        return

    print(
        "\nWARNING: some prompt/trait groups do not contain "
        "exactly 30 runs:"
    )

    print(
        unexpected[
            [
                "fewshot_k",
                "aggregation_type",
                "target",
                "n_runs",
            ]
        ]
        .to_string(index=False)
    )


def make_target_wide_table(summary, aggregation_type):
    """
    Make prompt-wise or trait-wise paper-friendly tables.

    Example:

    target,k_0_mean_sd,k_8_mean_sd,k_16_mean_sd,...
    1,0.533 ± 0.019,0.639 ± 0.039,...
    """

    subset = summary[
        summary["aggregation_type"] == aggregation_type
    ].copy()

    if subset.empty:
        return pd.DataFrame()

    wide = subset.pivot(
        index="target",
        columns="fewshot_k",
        values="mean_sd",
    ).reset_index()

    wide.columns = [
        "target"
        if c == "target"
        else shot_column_name(c)
        for c in wide.columns
    ]

    return wide


# ============================================================
# NEW: CORRECT OVERALL QWK WITHIN EACH RUN
# ============================================================

def create_overall_qwk_by_run(df):
    """
    Calculate ONE overall prompt-macro QWK for each run.

    IMPORTANT:
    Only aggregation_type == "prompt" rows are used.

    For each run:

        overall_macro_qwk =
            mean(P1_qwk, P2_qwk, ..., P8_qwk)

    This is the quantity whose SD should be used as the uncertainty
    band around an overall Average-QWK point.
    """

    prompt_df = df[
        df["aggregation_type"] == "prompt"
    ].copy()

    if prompt_df.empty:
        raise ValueError(
            "No aggregation_type='prompt' rows were found. "
            "Cannot calculate overall prompt-macro QWK."
        )

    run_cols = get_existing_columns(
        prompt_df,
        RUN_ID_COLUMNS,
    )

    if "run_id" not in run_cols:
        raise ValueError(
            "run_id is required to calculate overall QWK by run."
        )

    # --------------------------------------------------------
    # Validate one value per prompt inside a run
    # --------------------------------------------------------

    duplicate_key = run_cols + ["target"]

    duplicated = prompt_df.duplicated(
        subset=duplicate_key,
        keep=False,
    )

    if duplicated.any():

        display_cols = duplicate_key + ["qwk"]

        print(
            "\nERROR: duplicate prompt rows detected when "
            "calculating overall QWK:\n"
        )

        print(
            prompt_df.loc[duplicated, display_cols]
            .sort_values(duplicate_key)
            .head(100)
            .to_string(index=False)
        )

        raise ValueError(
            "A run contains more than one QWK row for the same prompt."
        )

    # --------------------------------------------------------
    # Average P1-P8 WITHIN each run
    # --------------------------------------------------------

    grouped = (
        prompt_df.groupby(
            run_cols,
            dropna=False,
            sort=False,
        )
        .agg(
            n_prompts=("target", "nunique"),
            overall_macro_qwk=("qwk", "mean"),
        )
        .reset_index()
    )

    # Record which prompts were included.
    prompts_used = (
        prompt_df.groupby(
            run_cols,
            dropna=False,
            sort=False,
        )["target"]
        .apply(
            lambda s: "|".join(
                sorted(
                    s.astype(str).unique(),
                    key=lambda x: int(x) if x.isdigit() else x,
                )
            )
        )
        .reset_index(name="prompts_used")
    )

    grouped = grouped.merge(
        prompts_used,
        on=run_cols,
        how="left",
    )

    grouped["has_expected_8_prompts"] = (
        grouped["n_prompts"] == 8
    )

    sort_cols = get_existing_columns(
        grouped,
        [
            "fewshot_k",
            "run_id",
            "base_seed",
            "split_seed",
            "adaptation_seed",
        ],
    )

    if sort_cols:
        grouped = grouped.sort_values(sort_cols)

    return grouped.reset_index(drop=True)


def print_overall_prompt_warnings(overall_run_df):
    """Warn if a run does not contain all 8 prompts."""

    incomplete = overall_run_df[
        overall_run_df["n_prompts"] != 8
    ]

    if incomplete.empty:
        print(
            "\nValidation: every run × adaptation setting "
            "contains all 8 prompts for overall averaging."
        )
        return

    print(
        "\nWARNING: some runs do not contain all 8 prompts. "
        "Their overall_macro_qwk is therefore based on fewer prompts:"
    )

    display_cols = get_existing_columns(
        incomplete,
        [
            "fewshot_k",
            "run_id",
            "base_seed",
            "split_seed",
            "adaptation_seed",
            "n_prompts",
            "prompts_used",
        ],
    )

    print(
        incomplete[display_cols]
        .to_string(index=False)
    )


def calculate_overall_statistics(overall_run_df):
    """
    Calculate the CORRECT overall mean ± SD.

    For each adaptation setting:
        input = 30 run-level overall_macro_qwk values
        mean  = mean of those 30 values
        SD    = sample SD of those 30 values (ddof=1)
    """

    summary = (
        overall_run_df.groupby(
            ["fewshot_k"],
            dropna=False,
        )["overall_macro_qwk"]
        .agg(
            n_runs="count",
            mean_qwk="mean",
            sd_qwk=lambda x: x.std(ddof=1),
            median_qwk="median",
            min_qwk="min",
            max_qwk="max",
        )
        .reset_index()
    )

    summary["variance_qwk"] = (
        summary["sd_qwk"] ** 2
    )

    summary["mean_qwk_3dp"] = (
        summary["mean_qwk"].round(3)
    )

    summary["sd_qwk_3dp"] = (
        summary["sd_qwk"].round(3)
    )

    summary["mean_sd"] = summary.apply(
        lambda row:
        (
            f"{row['mean_qwk']:.3f} ± "
            f"{row['sd_qwk']:.3f}"
        )
        if pd.notna(row["sd_qwk"])
        else f"{row['mean_qwk']:.3f}",
        axis=1,
    )

    summary["has_expected_30_runs"] = (
        summary["n_runs"] == 30
    )

    return summary


def print_overall_run_count_warnings(overall_summary):
    """Warn if an adaptation setting does not have 30 overall runs."""

    unexpected = overall_summary[
        overall_summary["n_runs"] != 30
    ]

    if unexpected.empty:
        print(
            "\nValidation: every adaptation setting contains "
            "exactly 30 overall run-level QWK values."
        )
        return

    print(
        "\nWARNING: some adaptation settings do not contain "
        "exactly 30 overall run-level QWK values:"
    )

    print(
        unexpected[
            [
                "fewshot_k",
                "n_runs",
            ]
        ]
        .to_string(index=False)
    )


def make_overall_wide_table(overall_summary):
    """
    Make one row suitable for a paper table / plotting script.

    Example:

    target,k_0_mean_sd,k_8_mean_sd,k_16_mean_sd,k_32_mean_sd,k_64_mean_sd
    overall,0.496 ± 0.007,0.636 ± 0.017,...
    """

    if overall_summary.empty:
        return pd.DataFrame()

    row = {"target": "overall"}

    for _, item in overall_summary.sort_values("fewshot_k").iterrows():
        row[shot_column_name(item["fewshot_k"])] = item["mean_sd"]

    return pd.DataFrame([row])


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Calculate prompt-wise, trait-wise, and correct "
            "run-level overall mean QWK ± sample SD."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to statistical_test_input.csv."
        ),
    )

    parser.add_argument(
        "--output_dir",
        default="model_sd_results",
        help="Directory for generated CSV files.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Load + validate
    # --------------------------------------------------------

    df = load_input(args.input)

    print(
        f"\nLoaded {len(df)} run-level QWK rows."
    )

    shot_values = sorted(
        df["fewshot_k"]
        .dropna()
        .unique()
        .tolist()
    )

    print(
        f"Adaptation settings found: {shot_values}"
    )

    check_duplicate_runs(df)

    # --------------------------------------------------------
    # 2. Existing prompt-wise / trait-wise Mean ± SD
    # --------------------------------------------------------

    target_summary = calculate_target_statistics(df)

    print_target_run_count_warnings(
        target_summary
    )

    prompt_summary = target_summary[
        target_summary["aggregation_type"] == "prompt"
    ].copy()

    trait_summary = target_summary[
        target_summary["aggregation_type"] == "trait"
    ].copy()

    prompt_wide = make_target_wide_table(
        target_summary,
        "prompt",
    )

    trait_wide = make_target_wide_table(
        target_summary,
        "trait",
    )

    # --------------------------------------------------------
    # 3. NEW correct overall calculation
    #
    #    P1-P8 -> average WITHIN each run
    #    then Mean ± SD across the 30 run averages.
    # --------------------------------------------------------

    overall_run_df = create_overall_qwk_by_run(
        df
    )

    print_overall_prompt_warnings(
        overall_run_df
    )

    overall_summary = calculate_overall_statistics(
        overall_run_df
    )

    print_overall_run_count_warnings(
        overall_summary
    )

    overall_wide = make_overall_wide_table(
        overall_summary
    )

    # --------------------------------------------------------
    # 4. Output paths
    # --------------------------------------------------------

    all_file = (
        output_dir
        / "model_mean_sd_all.csv"
    )

    prompt_file = (
        output_dir
        / "model_prompt_mean_sd.csv"
    )

    trait_file = (
        output_dir
        / "model_trait_mean_sd.csv"
    )

    prompt_wide_file = (
        output_dir
        / "model_prompt_mean_sd_wide.csv"
    )

    trait_wide_file = (
        output_dir
        / "model_trait_mean_sd_wide.csv"
    )

    # NEW
    overall_run_file = (
        output_dir
        / "overall_qwk_by_run.csv"
    )

    overall_summary_file = (
        output_dir
        / "overall_mean_sd.csv"
    )

    overall_wide_file = (
        output_dir
        / "overall_mean_sd_wide.csv"
    )

    # --------------------------------------------------------
    # 5. Save
    # --------------------------------------------------------

    target_summary.to_csv(
        all_file,
        index=False,
    )

    prompt_summary.to_csv(
        prompt_file,
        index=False,
    )

    trait_summary.to_csv(
        trait_file,
        index=False,
    )

    prompt_wide.to_csv(
        prompt_wide_file,
        index=False,
    )

    trait_wide.to_csv(
        trait_wide_file,
        index=False,
    )

    overall_run_df.to_csv(
        overall_run_file,
        index=False,
    )

    overall_summary.to_csv(
        overall_summary_file,
        index=False,
    )

    overall_wide.to_csv(
        overall_wide_file,
        index=False,
    )

    # --------------------------------------------------------
    # 6. Console summary
    # --------------------------------------------------------

    print(
        "\n=========================================="
    )

    print(
        "STANDARD DEVIATION CALCULATION COMPLETE"
    )

    print(
        "=========================================="
    )

    print(
        "\nSD type: SAMPLE SD (ddof=1)"
    )

    print(
        "\nCorrect overall procedure:"
    )

    print(
        "  1. Average P1-P8 within each run."
    )

    print(
        "  2. Obtain 30 overall QWK values per setting."
    )

    print(
        "  3. Calculate mean ± SD across those 30 values."
    )

    print(
        "\nCorrect Overall Mean QWK ± SD:"
    )

    print(
        overall_summary[
            [
                "fewshot_k",
                "n_runs",
                "mean_qwk",
                "sd_qwk",
                "mean_sd",
            ]
        ]
        .sort_values("fewshot_k")
        .to_string(index=False)
    )

    print(
        "\nUse THESE overall SD values for the shaded "
        "uncertainty bands around overall Average-QWK points."
    )

    print("\nFiles created:")

    print(f"  {all_file}")
    print(f"  {prompt_file}")
    print(f"  {trait_file}")
    print(f"  {prompt_wide_file}")
    print(f"  {trait_wide_file}")
    print(f"  {overall_run_file}")
    print(f"  {overall_summary_file}")
    print(f"  {overall_wide_file}")


if __name__ == "__main__":
    main()
