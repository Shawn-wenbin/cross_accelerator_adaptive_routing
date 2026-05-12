"""Simulation and evaluation routines."""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
from .preprocessing import estimate_compute_latency, transfer_latency


def simulate_policy(policy, operators: pd.DataFrame, accelerators: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    """Run a policy over request stream and return per-operator observations."""
    acc_by_id = {int(row["accel_id"]): row for _, row in accelerators.iterrows()}
    op_order = operators.sort_values("topological_order")
    records: List[Dict[str, float]] = []

    for _, req in requests.iterrows():
        prev_accel = None
        request_latency = 0.0
        choices = []
        for _, op in op_order.iterrows():
            accel_id = int(policy.choose(op, req))
            acc = acc_by_id[accel_id]
            queue_value = float(req[f"queue_{acc['name']}"])
            compute = estimate_compute_latency(op, acc, queue_value)
            transfer = transfer_latency(prev_accel, accel_id, float(op["output_mb"]))
            observed_latency = compute + transfer
            policy.update(op, accel_id, observed_latency)
            request_latency += observed_latency
            prev_accel = accel_id
            choices.append(accel_id)
            records.append(
                {
                    "method": policy.name,
                    "request_id": int(req["request_id"]),
                    "op_id": int(op["op_id"]),
                    "op_name": op["name"],
                    "accel_id": accel_id,
                    "accelerator": acc["name"],
                    "compute_latency": compute,
                    "transfer_latency": transfer,
                    "operator_latency": observed_latency,
                    "partial_request_latency": request_latency,
                }
            )
        # Store final request latency on all rows for easy grouping.
        for row in records[-len(op_order):]:
            row["request_latency"] = request_latency
            row["unique_accelerators"] = len(set(choices))
    return pd.DataFrame(records)


def summarize_metrics(observations: pd.DataFrame) -> pd.DataFrame:
    """Compute latency and load-balance metrics for each policy."""
    rows = []
    for method, df in observations.groupby("method"):
        per_request = df.groupby("request_id")["request_latency"].first()
        counts = df["accelerator"].value_counts(normalize=True)
        load_imbalance = float(counts.max() - counts.min()) if len(counts) > 1 else 1.0
        rows.append(
            {
                "method": method,
                "mean_latency": float(per_request.mean()),
                "median_latency": float(per_request.median()),
                "p95_latency": float(np.percentile(per_request, 95)),
                "std_latency": float(per_request.std(ddof=0)),
                "load_imbalance": load_imbalance,
                "mean_unique_accelerators": float(df.groupby("request_id")["unique_accelerators"].first().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("method")


def routing_summary(observations: pd.DataFrame) -> pd.DataFrame:
    """Return counts of accelerator choices by operator and method."""
    return (
        observations.groupby(["method", "op_name", "accelerator"])
        .size()
        .reset_index(name="count")
        .sort_values(["method", "op_name", "count"], ascending=[True, True, False])
    )
