# plot_aes_results.py

import os
import re
import math
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap


# ------------------------------------------------------------
# Heatmap styling
# ------------------------------------------------------------

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "orange_yellow_green",
    ["#d95f02", "#fff7bc", "#1a9850"]
)
HEATMAP_LABEL_FONTSIZE = 12
HEATMAP_TICK_FONTSIZE = 11
HEATMAP_ANNOTATION_FONTSIZE = 10


# ------------------------------------------------------------
# 1. File configuration
# ------------------------------------------------------------

METHOD_FILES = {
    "Baseline": {
        "prompt": "bl_v2_prompt.csv",  # this is the baseline with attention pooling
        "trait": "bl_v2_trait.csv",
    },
    "Proposed Method": {
        "prompt": "cross_attention_prompt.csv",
        "trait": "cross_attention_trait.csv",
    }
}


# ------------------------------------------------------------
# 2. Utility functions
# ------------------------------------------------------------

def setting_sort_key(setting):
    """
    Sort settings as:
    Zero-shot, K=8, K=16, K=32, K=64, K=128
    """
    setting = str(setting).strip()

    if setting.lower() in ["zero-shot", "zeroshot", "zero shot"]:
        return 0

    match = re.search(r"\d+", setting)
    if match:
        return int(match.group())

    return 9999


def read_summary_csv(path):
    df = pd.read_csv(path)
    df["Setting"] = df["Setting"].astype(str)

    value_cols = [c for c in df.columns if c != "Setting"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")

    df = df.sort_values(
        by="Setting",
        key=lambda x: x.map(setting_sort_key)
    )

    return df


def get_ordered_settings(dfs):
    settings = set()
    for df in dfs:
        settings.update(df["Setting"].tolist())

    return sorted(settings, key=setting_sort_key)


def save_figure(fig, output_dir, filename):
    png_path = os.path.join(output_dir, filename + ".png")
    pdf_path = os.path.join(output_dir, filename + ".pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def get_prompt_cols(df):
    return [c for c in df.columns if re.fullmatch(r"P\d+", c)]


def get_trait_cols(df):
    return [c for c in df.columns if c not in ["Setting", "Avg"]]


# ------------------------------------------------------------
# 3. Figure 1: Average QWK vs K-shot setting
# ------------------------------------------------------------

def plot_average_qwk_vs_k(prompt_dfs, trait_dfs, output_dir):
    """Create two separate average-QWK figures.

    Figure 1a: Prompt-wise average QWK vs K-shot setting.
    Figure 1b: Trait-wise average QWK vs K-shot setting.

    The previous version created both plots as subplots in one figure. This
    version saves them separately so each can be used independently in the
    paper/report.
    """

    # --------------------------------------------------------
    # Figure 1a: Prompt-wise average QWK vs K-shot setting
    # --------------------------------------------------------
    fig_prompt, ax_prompt = plt.subplots(figsize=(5.5, 3.5))

    for method_name, df in prompt_dfs.items():
        ax_prompt.plot(df["Setting"], df["Avg"], marker="o", label=method_name)

    # ax_prompt.set_title("Prompt-wise Average QWK vs K-shot Setting")
    ax_prompt.set_xlabel("Adaptation setting")
    ax_prompt.set_ylabel("Average QWK")
    ax_prompt.tick_params(axis="x", rotation=0)
    ax_prompt.grid(True, alpha=0.3)
    ax_prompt.legend()
    ax_prompt.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    fig_prompt.tight_layout()
    save_figure(fig_prompt, output_dir, "fig1a_prompt_average_qwk_vs_k")

    # --------------------------------------------------------
    # Figure 1b: Trait-wise average QWK vs K-shot setting
    # --------------------------------------------------------
    fig_trait, ax_trait = plt.subplots(figsize=(8, 5))

    for method_name, df in trait_dfs.items():
        ax_trait.plot(df["Setting"], df["Avg"], marker="o", label=method_name)

    # ax_trait.set_title("Trait-wise Average QWK vs K-shot Setting")
    ax_trait.set_xlabel("Adaptation setting")
    ax_trait.set_ylabel("Average QWK")
    ax_trait.tick_params(axis="x", rotation=45)
    ax_trait.grid(True, alpha=0.3)
    ax_trait.legend()
    ax_trait.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    fig_trait.tight_layout()
    save_figure(fig_trait, output_dir, "fig1b_trait_average_qwk_vs_k")


# ------------------------------------------------------------
# 4. Figure 2: Prompt-wise improvement heatmap
# ------------------------------------------------------------

def plot_prompt_improvement_heatmap(prompt_dfs, output_dir):
    for method_name, df in prompt_dfs.items():
        prompt_cols = get_prompt_cols(df)

        zero_row = df[df["Setting"].str.lower().str.contains("zero")]
        if zero_row.empty:
            raise ValueError(f"No Zero-shot row found for {method_name}")

        zero_values = zero_row[prompt_cols].iloc[0]

        k_df = df[~df["Setting"].str.lower().str.contains("zero")].copy()
        improvement = k_df[prompt_cols].subtract(zero_values, axis=1)

        heatmap_data = improvement[prompt_cols].T
        heatmap_data.columns = k_df["Setting"].tolist()

        fig, ax = plt.subplots(figsize=(9, 5))

        im = ax.imshow(heatmap_data.values, aspect="auto", cmap=HEATMAP_CMAP)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("QWK improvement over zero-shot", fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")
        cbar.ax.tick_params(labelsize=HEATMAP_TICK_FONTSIZE)

        ax.set_xticks(np.arange(len(heatmap_data.columns)))
        ax.set_xticklabels(heatmap_data.columns, rotation=45, fontsize=HEATMAP_TICK_FONTSIZE, fontweight="bold")

        ax.set_yticks(np.arange(len(heatmap_data.index)))
        ax.set_yticklabels(heatmap_data.index, fontsize=HEATMAP_TICK_FONTSIZE, fontweight="bold")

        # ax.set_title(f"Figure 2: Prompt-wise QWK Improvement - {method_name}")
        ax.set_xlabel("Few-shot setting", fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")
        ax.set_ylabel("Prompt", fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")

        for i in range(heatmap_data.shape[0]):
            for j in range(heatmap_data.shape[1]):
                value = heatmap_data.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=HEATMAP_ANNOTATION_FONTSIZE, fontweight="bold")

        fig.tight_layout()

        safe_name = method_name.lower().replace(" ", "_")
        save_figure(fig, output_dir, f"fig2_prompt_improvement_heatmap_{safe_name}")


# ------------------------------------------------------------
# 5. Figure 3: Trait-wise comparison using small multiple line charts
# ------------------------------------------------------------

def plot_trait_small_multiples(trait_dfs, output_dir):
    first_df = next(iter(trait_dfs.values()))
    trait_cols = get_trait_cols(first_df)

    n_traits = len(trait_cols)
    n_cols = 3
    n_rows = math.ceil(n_traits / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4.3 * n_rows + 1.0),
        sharex=True,
        sharey=True
    )

    axes = np.array(axes).reshape(-1)

    for idx, trait in enumerate(trait_cols):
        ax = axes[idx]

        for method_name, df in trait_dfs.items():
            ax.plot(df["Setting"], df[trait], marker="o", label=method_name)

        ax.set_title(trait, pad=10)
        ax.set_xlabel("Setting", labelpad=8)
        ax.set_ylabel("QWK", labelpad=8)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

    for idx in range(n_traits, len(axes)):
        axes[idx].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()

    # Keep the figure title and method labels in separate reserved spaces.
    fig.suptitle("Figure 3: Trait-wise QWK Comparison", fontsize=14, y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(trait_dfs),
        frameon=False
    )

    # Reserve top space for the title and legend. The extra hspace avoids
    # overlap between rotated x-axis labels and the subplot row below.
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.subplots_adjust(hspace=0.55, wspace=0.30)

    save_figure(fig, output_dir, "fig3_trait_small_multiples")


# ------------------------------------------------------------
# 6. Figure 4: Dumbbell plot for K=8 prompt-wise comparison
# ------------------------------------------------------------

def plot_dumbbell_k8(prompt_dfs, output_dir, target_setting="K=8"):
    method_names = list(prompt_dfs.keys())

    if len(method_names) != 2:
        raise ValueError("Dumbbell plot requires exactly two methods.")

    method_a, method_b = method_names

    df_a = prompt_dfs[method_a]
    df_b = prompt_dfs[method_b]

    prompt_cols = get_prompt_cols(df_a)

    row_a = df_a[df_a["Setting"] == target_setting]
    row_b = df_b[df_b["Setting"] == target_setting]

    if row_a.empty or row_b.empty:
        raise ValueError(f"{target_setting} row missing in one of the method files.")

    values_a = row_a[prompt_cols].iloc[0]
    values_b = row_b[prompt_cols].iloc[0]

    y_positions = np.arange(len(prompt_cols))

    fig, ax = plt.subplots(figsize=(8, 6))

    for i, prompt in enumerate(prompt_cols):
        ax.plot(
            [values_a[prompt], values_b[prompt]],
            [y_positions[i], y_positions[i]],
            linewidth=2,
            alpha=0.7
        )

    ax.scatter(values_a.values, y_positions, label=method_a, s=60)
    ax.scatter(values_b.values, y_positions, label=method_b, s=60)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(prompt_cols)

    ax.set_xlabel("QWK")
    ax.set_ylabel("Prompt")
    ax.set_title(f"Figure 4: Prompt-wise Method Comparison at {target_setting}")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    save_figure(fig, output_dir, "fig4_dumbbell_prompt_comparison_k8")


# ------------------------------------------------------------
# 7. Figure 5: Prompt-wise small multiple line charts
# ------------------------------------------------------------

def plot_prompt_small_multiples(prompt_dfs, output_dir):
    first_df = next(iter(prompt_dfs.values()))
    prompt_cols = get_prompt_cols(first_df)

    n_prompts = len(prompt_cols)
    n_cols = 4
    n_rows = math.ceil(n_prompts / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4.3 * n_rows + 1.0),
        sharex=True,
        sharey=False
    )

    axes = np.array(axes).reshape(-1)

    # Use an explicit two-decimal y-axis scale for every prompt subplot.
    # This creates labels such as 0.60, 0.65, 0.70, 0.75.
    y_tick_step = 0.05

    for idx, prompt in enumerate(prompt_cols):
        ax = axes[idx]

        prompt_values = []
        for method_name, df in prompt_dfs.items():
            ax.plot(df["Setting"], df[prompt], marker="o", label=method_name)
            prompt_values.extend(df[prompt].dropna().tolist())

        ax.set_title(prompt, pad=10)
        ax.set_xlabel("Setting", labelpad=8)
        ax.set_ylabel("QWK", labelpad=8)

        if prompt_values:
            raw_min = min(prompt_values) - 0.03
            raw_max = max(prompt_values) + 0.03

            y_min = max(0.0, math.floor(raw_min / y_tick_step) * y_tick_step)
            y_max = min(1.0, math.ceil(raw_max / y_tick_step) * y_tick_step)

            if y_min == y_max:
                y_min = max(0.0, y_min - y_tick_step)
                y_max = min(1.0, y_max + y_tick_step)

            ax.set_ylim(y_min, y_max)

            ticks = np.arange(y_min, y_max + y_tick_step / 2, y_tick_step)
            ticks = np.round(ticks, 2)
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{tick:.2f}" for tick in ticks])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

    for idx in range(n_prompts, len(axes)):
        axes[idx].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()

    # Keep the figure title and method labels in separate reserved spaces.
    fig.suptitle("Figure 5: Prompt-wise QWK Comparison", fontsize=14, y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(prompt_dfs),
        frameon=False
    )

    # Reserve top space for the title and legend. The extra hspace avoids
    # overlap between rotated x-axis labels and the subplot row below.
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.subplots_adjust(hspace=0.55, wspace=0.30)

    save_figure(fig, output_dir, "fig5_prompt_small_multiples")


# ------------------------------------------------------------
# 8. Figure 6 and Figure 7: Cross-attention gain heatmaps
# ------------------------------------------------------------

def _ensure_method_available(method_dfs, method_name, kind):
    if method_name not in method_dfs:
        available = ", ".join(method_dfs.keys())
        raise ValueError(
            f"{kind} data for method '{method_name}' was not found. "
            f"Available methods: {available}"
        )


def _align_method_frames(baseline_df, comparison_df, value_cols):
    """Return baseline and comparison frames aligned by common settings/columns."""
    baseline = baseline_df.set_index("Setting")
    comparison = comparison_df.set_index("Setting")

    common_settings = [
        s for s in sorted(set(baseline.index).intersection(set(comparison.index)), key=setting_sort_key)
    ]
    if not common_settings:
        raise ValueError("No common Setting values found between baseline and comparison files.")

    common_cols = [c for c in value_cols if c in baseline.columns and c in comparison.columns]
    if not common_cols:
        raise ValueError("No common QWK columns found between baseline and comparison files.")

    baseline = baseline.loc[common_settings, common_cols]
    comparison = comparison.loc[common_settings, common_cols]
    return baseline, comparison, common_settings, common_cols


def _signed_annotation(value):
    if pd.isna(value):
        return ""
    return f"{value:+.3f}"


def _plot_gain_heatmap(
    gain_data,
    output_dir,
    filename,
    # title,
    y_label,
    colorbar_label,
):
    """Plot a centered diverging heatmap with signed QWK-gain annotations."""
    values = gain_data.to_numpy(dtype=float)
    finite_values = values[np.isfinite(values)]
    max_abs = float(np.max(np.abs(finite_values))) if finite_values.size else 0.0
    if max_abs == 0.0:
        max_abs = 0.001

    fig_width = max(9, 1.6 * len(gain_data.columns) + 2)
    fig_height = max(5, 0.65 * len(gain_data.index) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    im = ax.imshow(
        values,
        aspect="auto",
        cmap=HEATMAP_CMAP,
        vmin=-max_abs,
        vmax=max_abs,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label, fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")
    cbar.ax.tick_params(labelsize=HEATMAP_TICK_FONTSIZE)

    ax.set_xticks(np.arange(len(gain_data.columns)))
    ax.set_xticklabels(gain_data.columns, rotation=45, ha="right", fontsize=HEATMAP_TICK_FONTSIZE, fontweight="bold")
    ax.set_yticks(np.arange(len(gain_data.index)))
    ax.set_yticklabels(gain_data.index, fontsize=HEATMAP_TICK_FONTSIZE, fontweight="bold")

    # ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel("Setting", fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=HEATMAP_LABEL_FONTSIZE, fontweight="bold")

    for i in range(gain_data.shape[0]):
        for j in range(gain_data.shape[1]):
            value = gain_data.iloc[i, j]
            ax.text(
                j,
                i,
                _signed_annotation(value),
                ha="center",
                va="center",
                fontsize=HEATMAP_ANNOTATION_FONTSIZE,
                fontweight="bold",
                color="black",
            )

    fig.tight_layout()
    save_figure(fig, output_dir, filename)


def plot_promptwise_method_gain_heatmap(
    prompt_dfs,
    output_dir,
    baseline_method="Baseline",
    comparison_method="Cross Attention",
):
    """Plot prompt-wise QWK gain of comparison_method over baseline_method.

    Rows are prompts (P1, P2, ...), columns are settings, and each cell is:
        comparison_method QWK - baseline_method QWK
    """
    _ensure_method_available(prompt_dfs, baseline_method, "Prompt-wise")
    _ensure_method_available(prompt_dfs, comparison_method, "Prompt-wise")

    baseline_df = prompt_dfs[baseline_method]
    comparison_df = prompt_dfs[comparison_method]
    prompt_cols = get_prompt_cols(baseline_df)

    baseline, comparison, settings, prompt_cols = _align_method_frames(
        baseline_df=baseline_df,
        comparison_df=comparison_df,
        value_cols=prompt_cols,
    )

    gain = comparison.subtract(baseline)
    heatmap_data = gain.T
    heatmap_data.columns = settings
    heatmap_data.index = prompt_cols

    safe_comparison = comparison_method.lower().replace(" ", "_")
    safe_baseline = baseline_method.lower().replace(" ", "_")
    _plot_gain_heatmap(
        gain_data=heatmap_data,
        output_dir=output_dir,
        filename=f"fig6_promptwise_{safe_comparison}_gain_over_{safe_baseline}",
        # title=f"Figure 6: Prompt-wise QWK Gain of {comparison_method} over {baseline_method}",
        y_label="Prompt",
        colorbar_label=f"QWK gain: {comparison_method} - {baseline_method}",
    )


def plot_traitwise_method_gain_heatmap(
    trait_dfs,
    output_dir,
    baseline_method="Baseline",
    comparison_method="Cross Attention",
):
    """Plot trait-wise QWK gain of comparison_method over baseline_method.

    Rows are traits, columns are settings, and each cell is:
        comparison_method QWK - baseline_method QWK
    """
    _ensure_method_available(trait_dfs, baseline_method, "Trait-wise")
    _ensure_method_available(trait_dfs, comparison_method, "Trait-wise")

    baseline_df = trait_dfs[baseline_method]
    comparison_df = trait_dfs[comparison_method]
    trait_cols = get_trait_cols(baseline_df)

    baseline, comparison, settings, trait_cols = _align_method_frames(
        baseline_df=baseline_df,
        comparison_df=comparison_df,
        value_cols=trait_cols,
    )

    gain = comparison.subtract(baseline)
    heatmap_data = gain.T
    heatmap_data.columns = settings
    heatmap_data.index = trait_cols

    safe_comparison = comparison_method.lower().replace(" ", "_")
    safe_baseline = baseline_method.lower().replace(" ", "_")
    _plot_gain_heatmap(
        gain_data=heatmap_data,
        output_dir=output_dir,
        filename=f"fig7_traitwise_{safe_comparison}_gain_over_{safe_baseline}",
        # title=f"Figure 7: Trait-wise QWK Gain of {comparison_method} over {baseline_method}",
        y_label="Trait",
        colorbar_label=f"QWK gain: {comparison_method} - {baseline_method}",
    )


# ------------------------------------------------------------
# 9. Main function
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default=".",
        help="Folder containing the four CSV files."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="aes_charts",
        help="Folder where charts will be saved."
    )
    parser.add_argument(
        "--baseline_method",
        type=str,
        default="Baseline",
        help="Method name used as the baseline for gain heatmaps."
    )
    parser.add_argument(
        "--comparison_method",
        type=str,
        default="Cross Attention",
        help="Method name compared against the baseline for gain heatmaps."
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    prompt_dfs = {}
    trait_dfs = {}

    for method_name, files in METHOD_FILES.items():
        prompt_path = os.path.join(args.input_dir, files["prompt"])
        trait_path = os.path.join(args.input_dir, files["trait"])

        if not os.path.exists(prompt_path):
            raise FileNotFoundError(f"Missing file: {prompt_path}")

        if not os.path.exists(trait_path):
            raise FileNotFoundError(f"Missing file: {trait_path}")

        prompt_dfs[method_name] = read_summary_csv(prompt_path)
        trait_dfs[method_name] = read_summary_csv(trait_path)

    plot_average_qwk_vs_k(prompt_dfs, trait_dfs, args.output_dir)
    # plot_prompt_improvement_heatmap(prompt_dfs, args.output_dir)
    # plot_trait_small_multiples(trait_dfs, args.output_dir)
    # plot_dumbbell_k8(prompt_dfs, args.output_dir, target_setting="K=8")
    # plot_prompt_small_multiples(prompt_dfs, args.output_dir)
    # plot_promptwise_method_gain_heatmap(
    #     prompt_dfs,
    #     args.output_dir,
    #     baseline_method=args.baseline_method,
    #     comparison_method=args.comparison_method,
    # )
    # plot_traitwise_method_gain_heatmap(
    #     trait_dfs,
    #     args.output_dir,
    #     baseline_method=args.baseline_method,
    #     comparison_method=args.comparison_method,
    # )

    print("\nAll figures created successfully.")


if __name__ == "__main__":
    main()

# python3 prelim_main_results/plot.py --input_dir ./prelim_main_results/results_copy --output_dir ./prelim_main_results/aes_charts_copy