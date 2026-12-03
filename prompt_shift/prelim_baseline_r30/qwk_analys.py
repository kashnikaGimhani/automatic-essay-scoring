#!/usr/bin/env python3
"""
Calculate prompt-wise and trait-wise Mean QWK ± SAMPLE SD across repeated runs.

This version MUST use the run-level QWK file:
    all_test_trait_qwk_by_repeat.csv

Do NOT use:
    all_test_mean_trait_qwk_across_repeats.csv
for the prompt-wise / trait-wise macro SD calculation, because that file already
contains aggregated means/SDs and no longer preserves the run-level pairing
needed to calculate the SD of macro-QWK correctly.

Prompt-wise calculation
-----------------------
For each setting × run × prompt:
    1. Take all valid trait QWKs for that prompt (n > 0, qwk numeric).
    2. Macro-average them to get one prompt QWK for that run.
Then, for each setting × prompt:
    3. Calculate the mean and SAMPLE SD (ddof=1) across the run-level prompt QWKs.

Trait-wise calculation
----------------------
For each setting × run × trait:
    1. Take that trait's valid QWK across prompts where the trait exists.
    2. Macro-average them to get one trait QWK for that run.
Then, for each setting × trait:
    3. Calculate the mean and SAMPLE SD (ddof=1) across the run-level trait QWKs.

Overall/Avg columns
-------------------
Prompt table Avg:
    For each run, macro-average P1-P8, then calculate Mean ± SD across runs.

Trait table Avg:
    For each run, macro-average the available trait-level macro QWKs, then
    calculate Mean ± SD across runs.

Outputs
-------
Run-level data:
    prompt_qwk_by_run.csv
    trait_qwk_by_run.csv

Detailed Mean/SD:
    prompt_mean_sd_long.csv
    trait_mean_sd_long.csv

Paper-friendly wide tables:
    prompt_mean_by_setting.csv
    prompt_sd_by_setting.csv
    prompt_mean_sd_by_setting.csv
    trait_mean_by_setting.csv
    trait_sd_by_setting.csv
    trait_mean_sd_by_setting.csv

LaTeX tables:
    prompt_mean_sd_by_setting.tex
    trait_mean_sd_by_setting.tex

Usage
-----
python3 prelim_baseline_r30/qwk_analys.py \
    --input_root prelim_baseline_r30/results/ \
    --output_dir prelim_baseline_r30/summary_tables_std

The script recursively searches for:
    all_test_trait_qwk_by_repeat.csv
inside the prompt result folders.
"""

import os
import re
import glob
import argparse
import pandas as pd
import numpy as np


TRAIT_ORDER = [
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

# Columns used to identify the same experimental run across prompt folders.
# Only columns that actually exist are used.
RUN_KEY_CANDIDATES = [
    "run_id",
    "base_seed",
    "split_seed",
    "adaptation_seed",
    "seed",
    "is_repeat",
    "schedule_phase",
    "repeat_name",
]


def infer_prompt_from_path(file_path):
    """Infer prompt id from folder/file path when heldout_prompt is absent."""

    path = file_path.lower()

    patterns = [
        r"qwk[_-]?results[_-]?(\d+)",
        r"heldout[_-]?prompt[_-]?(\d+)",
        r"prompt[_-]?(\d+)",
        r"/p(\d+)/",
        r"\\p(\d+)\\",
    ]

    for pattern in patterns:
        match = re.search(pattern, path)
        if match:
            return int(match.group(1))

    return None


def load_all_prompt_files(input_root, file_name):
    """Recursively load all run-level trait-QWK files."""

    search_pattern = os.path.join(input_root, "**", file_name)
    files = sorted(glob.glob(search_pattern, recursive=True))

    if not files:
        raise FileNotFoundError(
            f"No files named '{file_name}' found inside: {input_root}\n"
            "For correct SD calculation, use the run-level file "
            "'all_test_trait_qwk_by_repeat.csv'."
        )

    print(f"\nFound {len(files)} run-level prompt result files:")
    for f in files:
        print(" -", f)

    dfs = []

    for f in files:
        df = pd.read_csv(f)
        df["source_file"] = f

        # Guard against accidentally using the already-aggregated file.
        if "qwk" not in df.columns and {"mean_qwk", "std_qwk"}.issubset(df.columns):
            raise ValueError(
                f"\nThe file {f} is already aggregated across repeats.\n"
                "It cannot be used to calculate the SD of prompt-wise or "
                "trait-wise macro-QWK correctly.\n"
                "Use 'all_test_trait_qwk_by_repeat.csv' instead."
            )

        if "heldout_prompt" not in df.columns:
            prompt_id = infer_prompt_from_path(f)

            if prompt_id is None:
                raise ValueError(
                    f"Could not infer prompt id from path: {f}\n"
                    "Please include heldout_prompt or use folder names such as prompt_1."
                )

            df["heldout_prompt"] = prompt_id

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def validate_and_clean(df):
    """Validate raw run-level columns and remove invalid trait rows."""

    required = [
        "stage",
        "heldout_prompt",
        "fewshot_k",
        "trait",
        "qwk",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    run_keys = [c for c in RUN_KEY_CANDIDATES if c in df.columns]

    if not run_keys:
        raise ValueError(
            "No run-identification columns were found. Expected at least one of: "
            + ", ".join(RUN_KEY_CANDIDATES)
        )

    df = df.copy()

    df["heldout_prompt"] = pd.to_numeric(df["heldout_prompt"], errors="coerce")
    df["fewshot_k"] = pd.to_numeric(df["fewshot_k"], errors="coerce")
    df["qwk"] = pd.to_numeric(df["qwk"], errors="coerce")
    df["trait"] = df["trait"].astype(str).str.strip().str.lower()
    df["stage"] = df["stage"].astype(str).str.strip().str.lower()

    # n > 0 means the trait really exists for that prompt/test set.
    if "n" in df.columns:
        df["n"] = pd.to_numeric(df["n"], errors="coerce")
        df = df[(df["n"] > 0) & df["qwk"].notna()].copy()
    else:
        print(
            "\nWARNING: column 'n' is missing. "
            "Filtering valid traits using non-missing qwk only."
        )
        df = df[df["qwk"].notna()].copy()

    df = df[
        df["heldout_prompt"].notna()
        & df["fewshot_k"].notna()
        & df["trait"].isin(TRAIT_ORDER)
    ].copy()

    df["heldout_prompt"] = df["heldout_prompt"].astype(int)
    df["fewshot_k"] = df["fewshot_k"].astype(int)

    return df, run_keys


def create_setting_column(df):
    """Create display labels: Zero-shot, K=8, K=16, ..."""

    df = df.copy()

    def label_row(row):
        stage = str(row["stage"]).lower()
        k = int(row["fewshot_k"])

        if stage == "zero_shot" or k == 0:
            return "Zero-shot"

        return f"K={k}"

    df["setting"] = df.apply(label_row, axis=1)
    return df


def get_setting_order(df):
    """Zero-shot first, then K values in ascending order."""

    settings = df["setting"].dropna().unique().tolist()

    def sort_key(setting):
        if setting == "Zero-shot":
            return -1
        return int(setting.replace("K=", ""))

    return sorted(settings, key=sort_key)


def check_duplicate_raw_rows(df, run_keys):
    """Ensure one QWK row per setting × run × prompt × trait."""

    key = ["setting", "heldout_prompt", "trait"] + run_keys
    duplicated = df.duplicated(subset=key, keep=False)

    if duplicated.any():
        display_cols = key + ["qwk", "source_file"]
        print("\nDuplicate raw run-level QWK rows detected:\n")
        print(
            df.loc[duplicated, display_cols]
            .sort_values(key)
            .head(100)
            .to_string(index=False)
        )
        raise ValueError(
            "The same run × prompt × trait appears more than once. "
            "Remove duplicate result CSVs before calculating statistics."
        )


def create_prompt_qwk_by_run(df, run_keys):
    """
    One prompt-wise macro QWK per run.

    For each setting × run × prompt:
        mean(valid trait QWKs)
    """

    group_cols = ["setting", "fewshot_k", "heldout_prompt"] + run_keys

    out = (
        df.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_traits=("trait", "nunique"),
            prompt_macro_qwk=("qwk", "mean"),
        )
        .reset_index()
    )

    return out


def create_trait_qwk_by_run(df, run_keys):
    """
    One trait-wise macro QWK per run.

    For each setting × run × trait:
        mean(QWK across prompts where that trait exists)
    """

    group_cols = ["setting", "fewshot_k", "trait"] + run_keys

    out = (
        df.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_prompts=("heldout_prompt", "nunique"),
            trait_macro_qwk=("qwk", "mean"),
        )
        .reset_index()
    )

    return out


def summarize_prompt_mean_sd(prompt_run_df):
    """Mean ± SAMPLE SD across run-level prompt macro QWK values."""

    summary = (
        prompt_run_df.groupby(
            ["setting", "fewshot_k", "heldout_prompt"],
            dropna=False,
            sort=False,
        )["prompt_macro_qwk"]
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

    summary["mean_sd"] = summary.apply(
        lambda r: (
            f"{r['mean_qwk']:.3f} ± {r['sd_qwk']:.3f}"
            if pd.notna(r["sd_qwk"])
            else f"{r['mean_qwk']:.3f}"
        ),
        axis=1,
    )

    return summary


def summarize_trait_mean_sd(trait_run_df):
    """Mean ± SAMPLE SD across run-level trait macro QWK values."""

    summary = (
        trait_run_df.groupby(
            ["setting", "fewshot_k", "trait"],
            dropna=False,
            sort=False,
        )["trait_macro_qwk"]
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

    summary["mean_sd"] = summary.apply(
        lambda r: (
            f"{r['mean_qwk']:.3f} ± {r['sd_qwk']:.3f}"
            if pd.notna(r["sd_qwk"])
            else f"{r['mean_qwk']:.3f}"
        ),
        axis=1,
    )

    return summary


def build_prompt_overall_by_run(prompt_run_df, run_keys):
    """Average P1-P8 within each run for the prompt-table Avg column."""

    group_cols = ["setting", "fewshot_k"] + run_keys

    return (
        prompt_run_df.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_prompts=("heldout_prompt", "nunique"),
            avg_qwk=("prompt_macro_qwk", "mean"),
        )
        .reset_index()
    )


def build_trait_overall_by_run(trait_run_df, run_keys):
    """Average trait macro-QWKs within each run for the trait-table Avg column."""

    group_cols = ["setting", "fewshot_k"] + run_keys

    return (
        trait_run_df.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_traits=("trait", "nunique"),
            avg_qwk=("trait_macro_qwk", "mean"),
        )
        .reset_index()
    )


def summarize_avg(avg_run_df):
    """Mean ± sample SD for an Avg column, computed from run-level averages."""

    return (
        avg_run_df.groupby(["setting", "fewshot_k"], dropna=False, sort=False)["avg_qwk"]
        .agg(
            n_runs="count",
            mean_qwk="mean",
            sd_qwk=lambda x: x.std(ddof=1),
        )
        .reset_index()
    )


def format_mean_sd(mean_value, sd_value):
    if pd.isna(mean_value):
        return ""
    if pd.isna(sd_value):
        return f"{mean_value:.3f}"
    return f"{mean_value:.3f} ± {sd_value:.3f}"


def create_prompt_wide_tables(prompt_summary, prompt_avg_summary, max_prompt):
    """Create mean-only, SD-only, and Mean ± SD prompt tables."""

    rows_mean = []
    rows_sd = []
    rows_mean_sd = []

    setting_order = get_setting_order(prompt_summary)

    for setting in setting_order:
        subset = prompt_summary[prompt_summary["setting"] == setting]
        avg_subset = prompt_avg_summary[prompt_avg_summary["setting"] == setting]

        mean_row = {"Setting": setting}
        sd_row = {"Setting": setting}
        mean_sd_row = {"Setting": setting}

        for p in range(1, max_prompt + 1):
            item = subset[subset["heldout_prompt"] == p]

            if item.empty:
                mean_value = np.nan
                sd_value = np.nan
            else:
                mean_value = item.iloc[0]["mean_qwk"]
                sd_value = item.iloc[0]["sd_qwk"]

            mean_row[f"P{p}"] = mean_value
            sd_row[f"P{p}"] = sd_value
            mean_sd_row[f"P{p}"] = format_mean_sd(mean_value, sd_value)

        if avg_subset.empty:
            avg_mean = np.nan
            avg_sd = np.nan
        else:
            avg_mean = avg_subset.iloc[0]["mean_qwk"]
            avg_sd = avg_subset.iloc[0]["sd_qwk"]

        mean_row["Avg"] = avg_mean
        sd_row["Avg"] = avg_sd
        mean_sd_row["Avg"] = format_mean_sd(avg_mean, avg_sd)

        rows_mean.append(mean_row)
        rows_sd.append(sd_row)
        rows_mean_sd.append(mean_sd_row)

    return (
        pd.DataFrame(rows_mean),
        pd.DataFrame(rows_sd),
        pd.DataFrame(rows_mean_sd),
    )


def create_trait_wide_tables(trait_summary, trait_avg_summary):
    """Create mean-only, SD-only, and Mean ± SD trait tables."""

    rows_mean = []
    rows_sd = []
    rows_mean_sd = []

    setting_order = get_setting_order(trait_summary)

    for setting in setting_order:
        subset = trait_summary[trait_summary["setting"] == setting]
        avg_subset = trait_avg_summary[trait_avg_summary["setting"] == setting]

        mean_row = {"Setting": setting}
        sd_row = {"Setting": setting}
        mean_sd_row = {"Setting": setting}

        for trait in TRAIT_ORDER:
            item = subset[subset["trait"] == trait]

            if item.empty:
                mean_value = np.nan
                sd_value = np.nan
            else:
                mean_value = item.iloc[0]["mean_qwk"]
                sd_value = item.iloc[0]["sd_qwk"]

            col = TRAIT_DISPLAY[trait]
            mean_row[col] = mean_value
            sd_row[col] = sd_value
            mean_sd_row[col] = format_mean_sd(mean_value, sd_value)

        if avg_subset.empty:
            avg_mean = np.nan
            avg_sd = np.nan
        else:
            avg_mean = avg_subset.iloc[0]["mean_qwk"]
            avg_sd = avg_subset.iloc[0]["sd_qwk"]

        mean_row["Avg"] = avg_mean
        sd_row["Avg"] = avg_sd
        mean_sd_row["Avg"] = format_mean_sd(avg_mean, avg_sd)

        rows_mean.append(mean_row)
        rows_sd.append(sd_row)
        rows_mean_sd.append(mean_sd_row)

    return (
        pd.DataFrame(rows_mean),
        pd.DataFrame(rows_sd),
        pd.DataFrame(rows_mean_sd),
    )


def round_numeric_table(df, decimals=3):
    """Round numeric columns while preserving Setting."""

    out = df.copy()
    numeric_cols = [c for c in out.columns if c != "Setting"]
    out[numeric_cols] = out[numeric_cols].round(decimals)
    return out


def save_latex_table(df, output_path, caption, label):
    latex = df.to_latex(
        index=False,
        escape=False,
        column_format="l" + "c" * (len(df.columns) - 1),
        caption=caption,
        label=label,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex)


def print_run_count_warnings(prompt_summary, trait_summary, expected_runs):
    """Warn if any prompt/trait setting does not have the expected number of runs."""

    bad_prompt = prompt_summary[prompt_summary["n_runs"] != expected_runs]
    bad_trait = trait_summary[trait_summary["n_runs"] != expected_runs]

    if bad_prompt.empty:
        print(f"\nValidation: every prompt × setting has {expected_runs} run-level macro QWK values.")
    else:
        print(f"\nWARNING: some prompt × setting groups do not have {expected_runs} runs:")
        print(
            bad_prompt[["setting", "heldout_prompt", "n_runs"]]
            .to_string(index=False)
        )

    if bad_trait.empty:
        print(f"Validation: every trait × setting has {expected_runs} run-level macro QWK values.")
    else:
        print(f"\nWARNING: some trait × setting groups do not have {expected_runs} runs:")
        print(
            bad_trait[["setting", "trait", "n_runs"]]
            .to_string(index=False)
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_root",
        required=True,
        help="Root folder containing all prompt result folders",
    )

    parser.add_argument(
        "--file_name",
        default="all_test_trait_qwk_by_repeat.csv",
        help=(
            "RUN-LEVEL trait QWK file to search for inside each prompt folder. "
            "Default: all_test_trait_qwk_by_repeat.csv"
        ),
    )

    parser.add_argument(
        "--output_dir",
        default="summary_tables_std",
        help="Folder to save Mean/SD output tables",
    )

    parser.add_argument(
        "--max_prompt",
        type=int,
        default=8,
        help="Maximum prompt number, default is 8",
    )

    parser.add_argument(
        "--expected_runs",
        type=int,
        default=30,
        help="Expected number of repeated runs per setting, default is 30",
    )

    args = parser.parse_args()

    # Prevent accidental use of the already-aggregated file by name.
    if args.file_name == "all_test_mean_trait_qwk_across_repeats.csv":
        raise ValueError(
            "Use 'all_test_trait_qwk_by_repeat.csv', not "
            "'all_test_mean_trait_qwk_across_repeats.csv'. "
            "The latter is already aggregated and cannot give the correct "
            "prompt-wise/trait-wise macro SD across runs."
        )

    os.makedirs(args.output_dir, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load raw per-run trait QWK rows
    # ---------------------------------------------------------
    df = load_all_prompt_files(args.input_root, args.file_name)
    df, run_keys = validate_and_clean(df)
    df = create_setting_column(df)

    print("\nRun identity columns used:", run_keys)
    print(f"Valid raw trait-QWK rows loaded: {len(df)}")

    check_duplicate_raw_rows(df, run_keys)

    # ---------------------------------------------------------
    # 2. Build run-level prompt and trait macro QWKs
    # ---------------------------------------------------------
    prompt_run_df = create_prompt_qwk_by_run(df, run_keys)
    trait_run_df = create_trait_qwk_by_run(df, run_keys)

    # ---------------------------------------------------------
    # 3. Mean ± sample SD across runs
    # ---------------------------------------------------------
    prompt_summary = summarize_prompt_mean_sd(prompt_run_df)
    trait_summary = summarize_trait_mean_sd(trait_run_df)

    prompt_avg_run = build_prompt_overall_by_run(prompt_run_df, run_keys)
    trait_avg_run = build_trait_overall_by_run(trait_run_df, run_keys)

    prompt_avg_summary = summarize_avg(prompt_avg_run)
    trait_avg_summary = summarize_avg(trait_avg_run)

    print_run_count_warnings(
        prompt_summary,
        trait_summary,
        args.expected_runs,
    )

    # ---------------------------------------------------------
    # 4. Create wide tables
    # ---------------------------------------------------------
    prompt_mean, prompt_sd, prompt_mean_sd = create_prompt_wide_tables(
        prompt_summary,
        prompt_avg_summary,
        args.max_prompt,
    )

    trait_mean, trait_sd, trait_mean_sd = create_trait_wide_tables(
        trait_summary,
        trait_avg_summary,
    )

    prompt_mean = round_numeric_table(prompt_mean)
    prompt_sd = round_numeric_table(prompt_sd)
    trait_mean = round_numeric_table(trait_mean)
    trait_sd = round_numeric_table(trait_sd)

    # ---------------------------------------------------------
    # 5. Save all outputs
    # ---------------------------------------------------------
    output_files = {
        "prompt_run": os.path.join(args.output_dir, "prompt_qwk_by_run.csv"),
        "trait_run": os.path.join(args.output_dir, "trait_qwk_by_run.csv"),
        "prompt_long": os.path.join(args.output_dir, "prompt_mean_sd_long.csv"),
        "trait_long": os.path.join(args.output_dir, "trait_mean_sd_long.csv"),
        "prompt_mean": os.path.join(args.output_dir, "prompt_mean_by_setting.csv"),
        "prompt_sd": os.path.join(args.output_dir, "prompt_sd_by_setting.csv"),
        "prompt_mean_sd": os.path.join(args.output_dir, "prompt_mean_sd_by_setting.csv"),
        "trait_mean": os.path.join(args.output_dir, "trait_mean_by_setting.csv"),
        "trait_sd": os.path.join(args.output_dir, "trait_sd_by_setting.csv"),
        "trait_mean_sd": os.path.join(args.output_dir, "trait_mean_sd_by_setting.csv"),
        "prompt_tex": os.path.join(args.output_dir, "prompt_mean_sd_by_setting.tex"),
        "trait_tex": os.path.join(args.output_dir, "trait_mean_sd_by_setting.tex"),
    }

    prompt_run_df.to_csv(output_files["prompt_run"], index=False)
    trait_run_df.to_csv(output_files["trait_run"], index=False)
    prompt_summary.to_csv(output_files["prompt_long"], index=False)
    trait_summary.to_csv(output_files["trait_long"], index=False)

    prompt_mean.to_csv(output_files["prompt_mean"], index=False)
    prompt_sd.to_csv(output_files["prompt_sd"], index=False)
    prompt_mean_sd.to_csv(output_files["prompt_mean_sd"], index=False)

    trait_mean.to_csv(output_files["trait_mean"], index=False)
    trait_sd.to_csv(output_files["trait_sd"], index=False)
    trait_mean_sd.to_csv(output_files["trait_mean_sd"], index=False)

    save_latex_table(
        prompt_mean_sd,
        output_files["prompt_tex"],
        caption="Prompt-wise mean QWK $\\pm$ sample standard deviation across repeated runs.",
        label="tab:prompt_qwk_mean_sd_by_setting",
    )

    save_latex_table(
        trait_mean_sd,
        output_files["trait_tex"],
        caption="Trait-wise mean QWK $\\pm$ sample standard deviation across repeated runs.",
        label="tab:trait_qwk_mean_sd_by_setting",
    )

    # ---------------------------------------------------------
    # 6. Console output
    # ---------------------------------------------------------
    print("\n============================================")
    print("PROMPT-WISE MEAN QWK ± SAMPLE SD")
    print("============================================")
    print(prompt_mean_sd.to_string(index=False))

    print("\n============================================")
    print("TRAIT-WISE MEAN QWK ± SAMPLE SD")
    print("============================================")
    print(trait_mean_sd.to_string(index=False))

    print("\nSD type: SAMPLE SD (ddof=1)")
    print("\nSaved files:")
    for path in output_files.values():
        print(" -", path)


if __name__ == "__main__":
    main()
