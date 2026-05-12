"""Adaptive contextual routing model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .preprocessing import action_feature_vector


class LinUCBRouter:
    """Small contextual-bandit router using LinUCB-style optimism.

    Reward is negative latency, so larger reward means faster execution.
    The implementation keeps one linear model per accelerator and updates after
    observing each routed operator. This is intentionally lightweight and easy to
    inspect rather than optimized for scale.
    """

    name = "adaptive_linucb"

    def __init__(self, accelerators: pd.DataFrame, alpha: float = 0.25, ridge: float = 1.0):
        self.accelerators = accelerators.sort_values("accel_id").reset_index(drop=True)
        self.alpha = float(alpha)
        self.dim = 9
        self.A = {int(a): ridge * np.eye(self.dim) for a in self.accelerators["accel_id"]}
        self.b = {int(a): np.zeros(self.dim) for a in self.accelerators["accel_id"]}
        self.last_features: dict[tuple[int, int], np.ndarray] = {}

    def choose(self, op_row: pd.Series, request_row: pd.Series) -> int:
        """Select an accelerator using current context and uncertainty."""
        best_score = -np.inf
        best_accel = 0
        for _, acc in self.accelerators.iterrows():
            accel_id = int(acc["accel_id"])
            queue_value = float(request_row[f"queue_{acc['name']}"])
            x = action_feature_vector(op_row, acc, queue_value)
            inv_A = np.linalg.inv(self.A[accel_id])
            theta = inv_A @ self.b[accel_id]
            mean_reward = float(theta @ x)
            uncertainty = self.alpha * float(np.sqrt(x @ inv_A @ x))
            score = mean_reward + uncertainty
            if score > best_score:
                best_score = score
                best_accel = accel_id
                self.last_features[(int(op_row["op_id"]), accel_id)] = x
        return best_accel

    def update(self, op_row: pd.Series, accel_id: int, observed_latency: float) -> None:
        """Update linear reward model using observed negative latency."""
        key = (int(op_row["op_id"]), int(accel_id))
        x = self.last_features.get(key)
        if x is None:
            return
        reward = -float(observed_latency)
        self.A[int(accel_id)] += np.outer(x, x)
        self.b[int(accel_id)] += reward * x
