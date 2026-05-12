from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import generate_workload
from src.baseline import StaticLatencyRouter
from src.model import LinUCBRouter
from src.evaluation import simulate_policy, summarize_metrics


def test_workload_shapes():
    workload = generate_workload(num_requests=10, seed=1)
    assert len(workload.operators) == 7
    assert len(workload.accelerators) == 3
    assert len(workload.requests) == 10
    assert {"op_id", "compute_intensity", "memory_intensity"}.issubset(workload.operators.columns)


def test_simulation_outputs_metrics():
    workload = generate_workload(num_requests=12, seed=2)
    policy = StaticLatencyRouter(workload.operators, workload.accelerators)
    obs = simulate_policy(policy, workload.operators, workload.accelerators, workload.requests)
    metrics = summarize_metrics(obs)
    assert len(obs) == 12 * 7
    assert "p95_latency" in metrics.columns
    assert metrics["mean_latency"].iloc[0] > 0


def test_adaptive_router_runs():
    workload = generate_workload(num_requests=8, seed=3)
    policy = LinUCBRouter(workload.accelerators)
    obs = simulate_policy(policy, workload.operators, workload.accelerators, workload.requests)
    assert obs["accelerator"].nunique() >= 1
    assert obs["operator_latency"].min() > 0
