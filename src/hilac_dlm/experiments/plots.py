from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRIC_LABELS = {
    "freshness": "Data Freshness",
    "delay": "End-to-End Delay (s)",
    "energy": "Energy Consumption (J)",
}


def plot_scenario(frame: pd.DataFrame, scenario_name: str, output_dir: str | Path) -> list[Path]:
    """برای سه معیار اصلی، نمودار مستقل و مناسب پایان‌نامه تولید می‌کند."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for metric, ylabel in METRIC_LABELS.items():
        summary = (
            frame.groupby(["value", "method"])[metric]
            .agg(["mean", "std"])
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for method in summary["method"].unique():
            part = summary[summary["method"] == method]
            ax.errorbar(
                part["value"],
                part["mean"],
                yerr=part["std"].fillna(0.0),
                marker="o",
                capsize=3,
                label=method,
            )
        ax.set_xlabel(scenario_name)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"{scenario_name}_{metric}.png"
        fig.savefig(path, dpi=220)
        plt.close(fig)
        paths.append(path)
    return paths
