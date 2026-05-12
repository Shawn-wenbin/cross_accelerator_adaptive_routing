"""Run a reproducible routing experiment.

Example:
    python experiments/run_experiment.py --seed 7 --requests 400 --output-dir outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd

# Allow running directly from repository root without package installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import generate_workload
from src.baseline import StaticLatencyRouter
from src.model import LinUCBRouter
from src.evaluation import simulate_policy, summarize_metrics, routing_summary
from src.visualization import plot_latency_by_request, plot_load_balance


def run(seed: int, requests: int, output_dir: str) -> pd.DataFrame:
    """Run baseline and adaptive policies, save outputs, and return metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    workload = generate_workload(num_requests=requests, seed=seed)

    baseline = StaticLatencyRouter(workload.operators, workload.accelerators)
    adaptive = LinUCBRouter(workload.accelerators, alpha=0.35, ridge=2.0)

    observations = pd.concat(
        [
            simulate_policy(baseline, workload.operators, workload.accelerators, workload.requests),
            simulate_policy(adaptive, workload.operators, workload.accelerators, workload.requests),
        ],
        ignore_index=True,
    )

    metrics = summarize_metrics(observations)
    routes = routing_summary(observations)

    observations.to_csv(out / "observations.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    routes.to_csv(out / "routing_summary.csv", index=False)
    plot_latency_by_request(observations, out / "latency_by_request.png")
    plot_load_balance(observations, out / "load_balance.png")

    print("\nExperiment complete. Metrics:\n")
    print(metrics.to_string(index=False))
    print(f"\nSaved outputs to: {out.resolve()}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-accelerator adaptive routing experiment")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()
    run(seed=args.seed, requests=args.requests, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
