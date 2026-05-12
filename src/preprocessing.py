"""Preprocessing utilities for routing policies."""
from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd

OP_TYPE_WEIGHTS: Dict[str, float] = {
    "embedding": 1.0,
    "feature": 0.4,
    "interaction": 0.7,
    "dense": 0.6,
    "postprocess": 0.3,
}


def request_queue_vector(request_row: pd.Series, accelerators: pd.DataFrame) -> np.ndarray:
    """Return queue values ordered by accelerator id."""
    values = []
    for _, acc in accelerators.sort_values("accel_id").iterrows():
        values.append(float(request_row[f"queue_{acc['name']}"]))
    return np.array(values, dtype=float)


def operator_feature_vector(op_row: pd.Series) -> np.ndarray:
    """Encode operator-level characteristics into a numeric vector."""
    op_weight = OP_TYPE_WEIGHTS.get(str(op_row["op_type"]), 0.5)
    return np.array(
        [
            float(op_row["compute_intensity"]),
            float(op_row["memory_intensity"]),
            float(op_row["output_mb"]),
            op_weight,
            1.0,
        ],
        dtype=float,
    )


def action_feature_vector(op_row: pd.Series, acc_row: pd.Series, queue_value: float) -> np.ndarray:
    """Build contextual features for an operator-accelerator action."""
    op = operator_feature_vector(op_row)
    return np.array(
        [
            op[0] * float(acc_row["compute_coeff"]),
            op[1] * float(acc_row["memory_coeff"]),
            op[2],
            op[3],
            float(queue_value) * float(acc_row["queue_coeff"]),
            float(acc_row["accel_id"] == 0),
            float(acc_row["accel_id"] == 1),
            float(acc_row["accel_id"] == 2),
            1.0,
        ],
        dtype=float,
    )


def estimate_compute_latency(op_row: pd.Series, acc_row: pd.Series, queue_value: float) -> float:
    """Synthetic latency model used by both simulator and policy feedback."""
    compute = float(op_row["compute_intensity"]) * float(acc_row["compute_coeff"])
    memory = float(op_row["memory_intensity"]) * float(acc_row["memory_coeff"])
    queue = float(queue_value) * float(acc_row["queue_coeff"])
    # Embedding operators are favored on the embedding accelerator.
    embedding_bonus = -0.55 if op_row["op_type"] == "embedding" and acc_row["name"] == "embedding_asic" else 0.0
    dense_bonus = -0.35 if op_row["op_type"] == "dense" and acc_row["name"] == "gpu_batch" else 0.0
    return max(0.05, compute + memory + queue + embedding_bonus + dense_bonus)


def transfer_latency(prev_accel: int | None, current_accel: int, output_mb: float) -> float:
    """Approximate transfer penalty when consecutive operators use different accelerators."""
    if prev_accel is None or prev_accel == current_accel:
        return 0.0
    return 0.18 * float(output_mb) + 0.08
