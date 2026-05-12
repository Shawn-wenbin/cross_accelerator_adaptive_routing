"""Static routing baseline."""
from __future__ import annotations

import pandas as pd
from .preprocessing import estimate_compute_latency


class StaticLatencyRouter:
    """Choose the accelerator with the lowest average compute latency per operator.

    This baseline ignores the live request queue and represents a simple static
    graph-placement heuristic.
    """

    name = "static_baseline"

    def __init__(self, operators: pd.DataFrame, accelerators: pd.DataFrame):
        self.operators = operators
        self.accelerators = accelerators
        self.assignment = self._build_assignment()

    def _build_assignment(self) -> dict[int, int]:
        assignment: dict[int, int] = {}
        for _, op in self.operators.iterrows():
            scores = []
            for _, acc in self.accelerators.iterrows():
                # Static baseline assumes moderate queue = 0.35 for all devices.
                scores.append((estimate_compute_latency(op, acc, queue_value=0.35), int(acc["accel_id"])))
            assignment[int(op["op_id"])] = min(scores)[1]
        return assignment

    def choose(self, op_row: pd.Series, request_row: pd.Series) -> int:
        """Return selected accelerator id for an operator."""
        return self.assignment[int(op_row["op_id"])]

    def update(self, *args, **kwargs) -> None:
        """Static policy has no online update."""
        return None
