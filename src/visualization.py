"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_latency_by_request(observations: pd.DataFrame, output_path: str | Path) -> None:
    """Plot rolling request latency for each method."""
    output_path = Path(output_path)
    plt.figure(figsize=(9, 4.8))
    for method, df in observations.groupby("method"):
        per_request = df.groupby("request_id")["request_latency"].first().rolling(20, min_periods=1).mean()
        plt.plot(per_request.index, per_request.values, label=method)
    plt.xlabel("Request id")
    plt.ylabel("Rolling mean latency")
    plt.title("Adaptive routing under changing queue pressure")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_load_balance(observations: pd.DataFrame, output_path: str | Path) -> None:
    """Plot accelerator usage counts per method."""
    output_path = Path(output_path)
    counts = observations.groupby(["method", "accelerator"]).size().unstack(fill_value=0)
    counts.plot(kind="bar", figsize=(8, 4.8))
    plt.ylabel("Operator assignments")
    plt.title("Accelerator usage by policy")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
