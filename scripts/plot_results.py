"""Generate comparison figures from an evaluation CSV (never fabricates numbers)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import settings  # noqa: E402


def plot_comparison(csv_path: Path, figures_dir: Path) -> List[Path]:
    """Create accuracy and latency comparison PNG charts from `comparison_table.csv`."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Comparison CSV is empty: {csv_path}")

    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    systems = df["system"].tolist()
    x = list(range(len(systems)))

    # 1. Accuracy & Faithfulness chart
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    ax.bar([i - width for i in x], df["top1_accuracy_pct"], width, label="Top-1 Accuracy (%)")
    ax.bar(x, df["top3_accuracy_pct"], width, label="Top-3 Accuracy (%)")
    faith_col = "grounded_claim_rate_pct" if "grounded_claim_rate_pct" in df.columns else "evidence_faithfulness_pct"
    ax.bar([i + width for i in x], df[faith_col], width, label="Grounded / Faithfulness (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=15)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("IncidentGraph: System Comparison (Accuracy & Groundedness)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    acc_path = figures_dir / "accuracy_comparison.png"
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    outputs.append(acc_path)

    # 2. Latency chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lat_col = "median_latency_sec" if "median_latency_sec" in df.columns else "avg_latency_sec"
    ax.bar(systems, df[lat_col], color="#3b82f6")
    ax.set_ylabel("Seconds")
    ax.set_title(f"IncidentGraph: Latency per Incident ({lat_col})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    lat_path = figures_dir / "latency_comparison.png"
    fig.savefig(lat_path, dpi=150)
    plt.close(fig)
    outputs.append(lat_path)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot IncidentGraph evaluation results.")
    parser.add_argument("--csv", type=Path, default=settings.COMPARISON_CSV)
    parser.add_argument("--out-dir", type=Path, default=settings.FIGURES_DIR)
    args = parser.parse_args()

    paths = plot_comparison(args.csv, args.out_dir)
    for p in paths:
        print(f"Saved figure: {p}")


if __name__ == "__main__":
    main()
