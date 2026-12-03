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


def infer_prompt_from_path(file_path):
    """
    Tries to infer prompt id from folder/file path.

    Works with names like:
    qwk_results_1
    qwk_results_2
    prompt_1
    prompt1
    heldout_prompt_1
    p1
    P1
    """

    path = file_path.lower()

    patterns = [
        r"qwk[_-]?results[_-]?(\d+)",      # qwk_results_1, qwk-results-1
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
    """
    Searches recursively for all prompt result files.

    Example:
    input_root/
      prompt_1/all_test_mean_trait_qwk_across_repeats.csv
      prompt_2/all_test_mean_trait_qwk_across_repeats.csv
      prompt_3/all_test_mean_trait_qwk_across_repeats.csv
    """

    search_pattern = os.path.join(input_root, "**", file_name)
    files = sorted(glob.glob(search_pattern, recursive=True))

    if not files:
        raise FileNotFoundError(
            f"No files named '{file_name}' found inside: {input_root}"
        )

    print(f"\nFound {len(files)} prompt result files:")
    for f in files:
        print(" -", f)

    dfs = []

    for f in files:
        df = pd.read_csv(f)
        df["source_file"] = f

        # If heldout_prompt column is missing or empty, infer it from folder name
        if "heldout_prompt" not in df.columns:
            prompt_id = infer_prompt_from_path(f)

            if prompt_id is None:
                raise ValueError(
                    f"Could not infer prompt id from path: {f}\n"
                    f"Please include heldout_prompt column or use folder names like prompt_1, prompt_2."
                )

            df["heldout_prompt"] = prompt_id

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def create_setting_column(df):
    """
    Creates setting labels:
    Zero-shot
    K=8
    K=16
    K=32
    ...
    """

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
    """
    Keeps Zero-shot first, then K-shot settings in ascending order.
    """

    settings = df["setting"].dropna().unique().tolist()

    def sort_key(setting):
        if setting == "Zero-shot":
            return -1

        return int(setting.replace("K=", ""))

    return sorted(settings, key=sort_key)


def create_trait_summary_table(df):
    """
    Creates table:

    Setting | Overall | Content | Org | WC | SF | Conv | PA | Lang | Nar | Avg

    Each row is:
    Zero-shot, K=8, K=16, ...
    """

    rows = []
    setting_order = get_setting_order(df)

    for setting in setting_order:
        subset = df[df["setting"] == setting]

        row = {"Setting": setting}
        trait_values = []

        for trait in TRAIT_ORDER:
            value = subset.loc[subset["trait"] == trait, "mean_qwk"].mean()
            row[TRAIT_DISPLAY[trait]] = value
            trait_values.append(value)

        row["Avg"] = np.nanmean(trait_values)
        rows.append(row)

    return pd.DataFrame(rows)


def create_prompt_summary_table(df, max_prompt=8):
    """
    Creates table:

    Setting | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | Avg

    Each row is:
    Zero-shot, K=8, K=16, ...

    For each prompt, it averages all available trait QWK values.
    """

    rows = []
    setting_order = get_setting_order(df)

    for setting in setting_order:
        subset = df[df["setting"] == setting]

        row = {"Setting": setting}
        prompt_values = []

        for p in range(1, max_prompt + 1):
            value = subset.loc[
                subset["heldout_prompt"] == p,
                "mean_qwk"
            ].mean()

            row[f"P{p}"] = value
            prompt_values.append(value)

        row["Avg"] = np.nanmean(prompt_values)
        rows.append(row)

    return pd.DataFrame(rows)


def format_values(df):
    """
    Format QWK values to 3 decimals.
    """

    formatted = df.copy()

    for col in formatted.columns:
        if col != "Setting":
            formatted[col] = formatted[col].apply(
                lambda x: "" if pd.isna(x) else f"{x:.3f}"
            )

    return formatted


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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_root",
        required=True,
        help="Root folder containing all prompt result folders",
    )

    parser.add_argument(
        "--file_name",
        default="all_test_mean_trait_qwk_across_repeats.csv",
        help="Result CSV filename to search for inside each prompt folder",
    )

    parser.add_argument(
        "--output_dir",
        default="summary_tables",
        help="Folder to save output tables",
    )

    parser.add_argument(
        "--max_prompt",
        type=int,
        default=8,
        help="Maximum prompt number, default is 8",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_all_prompt_files(args.input_root, args.file_name)

    required_cols = [
        "stage",
        "heldout_prompt",
        "fewshot_k",
        "trait",
        "mean_qwk",
    ]

    missing_cols = [c for c in required_cols if c not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["heldout_prompt"] = pd.to_numeric(df["heldout_prompt"], errors="coerce")
    df["fewshot_k"] = pd.to_numeric(df["fewshot_k"], errors="coerce")
    df["mean_qwk"] = pd.to_numeric(df["mean_qwk"], errors="coerce")

    df = create_setting_column(df)

    trait_table = create_trait_summary_table(df)
    prompt_table = create_prompt_summary_table(df, max_prompt=args.max_prompt)

    trait_table_fmt = format_values(trait_table)
    prompt_table_fmt = format_values(prompt_table)

    trait_csv = os.path.join(args.output_dir, "trait_summary_by_setting.csv")
    prompt_csv = os.path.join(args.output_dir, "prompt_summary_by_setting.csv")

    trait_tex = os.path.join(args.output_dir, "trait_summary_by_setting.tex")
    prompt_tex = os.path.join(args.output_dir, "prompt_summary_by_setting.tex")

    trait_table_fmt.to_csv(trait_csv, index=False)
    prompt_table_fmt.to_csv(prompt_csv, index=False)

    save_latex_table(
        trait_table_fmt,
        trait_tex,
        caption="Trait-wise QWK results for zero-shot and few-shot settings.",
        label="tab:trait_qwk_by_setting",
    )

    save_latex_table(
        prompt_table_fmt,
        prompt_tex,
        caption="Prompt-wise QWK results for zero-shot and few-shot settings.",
        label="tab:prompt_qwk_by_setting",
    )

    print("\nTrait-wise summary table:")
    print(trait_table_fmt.to_string(index=False))

    print("\nPrompt-wise summary table:")
    print(prompt_table_fmt.to_string(index=False))

    print("\nSaved files:")
    print(trait_csv)
    print(prompt_csv)
    print(trait_tex)
    print(prompt_tex)


if __name__ == "__main__":
    main()

# python3 qwk_analys.py \
#   --input_root prelim_abl_r30/results/ \
#   --output_dir prelim_abl_r30/summary_tables