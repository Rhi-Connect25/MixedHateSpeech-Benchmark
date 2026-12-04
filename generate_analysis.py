import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_tradeoffs(results_df: pd.DataFrame, out_path: str) -> None:
    """Generate a publication-ready 300-DPI dual-panel chart."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    df = results_df.copy()
    df["label"] = df["model"] + "\n(" + df["strategy"] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel 1: Macro-F1 comparison
    palette = sns.color_palette("viridis", n_colors=len(df))
    sns.barplot(
        data=df,
        x="label",
        y="macro_f1",
        hue="label",
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Macro-F1 by Model & Prompting Strategy", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Macro-F1 Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(
            f"{h:.3f}",
            (p.get_x() + p.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )

    # Panel 2: Accuracy vs Mean Latency trade-off
    sns.scatterplot(
        data=df,
        x="mean_latency_ms",
        y="accuracy",
        hue="model",
        style="strategy",
        s=160,
        ax=axes[1],
    )
    for _, row in df.iterrows():
        axes[1].annotate(
            f"{row['strategy']}",
            (row["mean_latency_ms"], row["accuracy"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[1].set_title("Accuracy vs. Mean Latency Trade-off", fontweight="bold")
    axes[1].set_xlabel("Mean Latency (ms)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(title="Model / Strategy", fontsize=8, title_fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dual-panel chart to {out_path}")


def export_sample_errors(preds_df: pd.DataFrame, out_path: str, n: int = 15) -> None:
    """Export up to n misclassified rows for qualitative error analysis."""
    errors = preds_df[preds_df["true_label"] != preds_df["pred_label"]].copy()
    sample = errors.head(n)
    sample.to_csv(out_path, index=False)
    print(f"Exported {len(sample)} misclassified rows to {out_path}")


def main() -> None:
    results_path = os.path.join("results", "benchmark_results.csv")
    preds_path = os.path.join("results", "predictions_error_analysis.csv")

    if not os.path.exists(results_path) or not os.path.exists(preds_path):
        raise FileNotFoundError(
            "Benchmark results not found. Run run_benchmark.py first."
        )

    results_df = pd.read_csv(results_path)
    preds_df = pd.read_csv(preds_path)

    plot_tradeoffs(results_df, os.path.join("results", "f1_latency_tradeoff.png"))
    export_sample_errors(preds_df, os.path.join("results", "sample_errors.csv"), n=15)


if __name__ == "__main__":
    main()
