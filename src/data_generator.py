"""Synthetic data generation for cross-accelerator routing experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Workload:
    """Container for a generated synthetic workload."""

    operators: pd.DataFrame
    edges: pd.DataFrame
    accelerators: pd.DataFrame
    requests: pd.DataFrame


def generate_recommender_dag(seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a small DAG resembling a recommender inference pipeline.

    The DAG is intentionally compact so the experiment runs quickly. Features are
    synthetic but chosen to represent common operator classes: embedding-heavy,
    dense compute, feature interaction, ranking, and post-processing.
    """
    rng = np.random.default_rng(seed)
    stages = [
        ("user_embedding", "embedding", 0.25, 0.95, 3.0),
        ("item_embedding", "embedding", 0.30, 1.00, 4.0),
        ("context_features", "feature", 0.35, 0.45, 1.3),
        ("feature_cross", "interaction", 0.70, 0.55, 2.0),
        ("dense_ranker", "dense", 1.00, 0.45, 1.5),
        ("calibration", "dense", 0.60, 0.35, 0.8),
        ("topk_filter", "postprocess", 0.35, 0.25, 0.4),
    ]
    rows = []
    for idx, (name, op_type, compute, memory, out_mb) in enumerate(stages):
        rows.append(
            {
                "op_id": idx,
                "name": name,
                "op_type": op_type,
                "topological_order": idx,
                "compute_intensity": max(0.05, compute + rng.normal(0, 0.03)),
                "memory_intensity": max(0.05, memory + rng.normal(0, 0.03)),
                "output_mb": max(0.1, out_mb + rng.normal(0, 0.05)),
            }
        )
    operators = pd.DataFrame(rows)
    edges = pd.DataFrame(
        [
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
        ],
        columns=["src", "dst"],
    )
    return operators, edges


def generate_accelerators() -> pd.DataFrame:
    """Return a synthetic heterogeneous accelerator table."""
    return pd.DataFrame(
        [
            {"accel_id": 0, "name": "cpu_vector", "compute_coeff": 4.2, "memory_coeff": 2.3, "queue_coeff": 0.45},
            {"accel_id": 1, "name": "gpu_batch", "compute_coeff": 1.5, "memory_coeff": 2.8, "queue_coeff": 0.75},
            {"accel_id": 2, "name": "embedding_asic", "compute_coeff": 2.2, "memory_coeff": 1.1, "queue_coeff": 0.55},
        ]
    )


def generate_request_stream(num_requests: int = 400, seed: int = 0) -> pd.DataFrame:
    """Generate a non-stationary request stream with changing load phases."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for t in range(num_requests):
        phase = t / max(1, num_requests - 1)
        # Non-stationary pressure: GPU-like device gets congested mid-run, then recovers.
        burst = np.exp(-((phase - 0.55) ** 2) / 0.025)
        base_load = np.array([0.25 + 0.10 * phase, 0.20 + 1.10 * burst, 0.30 + 0.25 * np.sin(5 * phase) ** 2])
        noise = rng.gamma(shape=1.5, scale=0.08, size=3)
        rows.append(
            {
                "request_id": t,
                "arrival_pressure": 0.7 + 0.5 * burst + rng.normal(0, 0.03),
                "queue_cpu_vector": max(0.0, base_load[0] + noise[0]),
                "queue_gpu_batch": max(0.0, base_load[1] + noise[1]),
                "queue_embedding_asic": max(0.0, base_load[2] + noise[2]),
            }
        )
    return pd.DataFrame(rows)


def generate_workload(num_requests: int = 400, seed: int = 0) -> Workload:
    """Generate all tables needed by the experiment."""
    operators, edges = generate_recommender_dag(seed)
    accelerators = generate_accelerators()
    requests = generate_request_stream(num_requests, seed + 11)
    return Workload(operators=operators, edges=edges, accelerators=accelerators, requests=requests)
