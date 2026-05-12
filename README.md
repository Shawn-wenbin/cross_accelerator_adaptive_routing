# Cross-Accelerator Adaptive Routing

A lightweight research prototype for studying **adaptive operator routing in cross-accelerator recommender-system inference graphs**.

This repository is designed as a focused, reproducible prototype inspired by research themes in cross-accelerator graph optimization and adaptive routing convergence optimization. It does **not** claim production deployment or real-system performance. It provides a laptop-friendly experiment that compares a static heuristic baseline with a simple adaptive routing method on synthetic recommendation-inference DAGs.

## Project overview

Modern recommender inference often contains a directed acyclic graph of small operators: embedding lookups, feature transforms, interaction layers, ranking heads, and post-processing. When these operators can run on multiple accelerator types, a routing decision must assign each operator to a device while considering latency, transfer cost, and temporary congestion.

This prototype asks a narrow question:

> Can a lightweight contextual-bandit router reduce tail latency compared with a static latency-only heuristic when synthetic cross-accelerator congestion changes over time?

The prototype creates synthetic inference graphs and accelerator profiles, runs two routing methods, and evaluates them with reproducible metrics.

## Research problem

**Narrow problem:** adaptive per-operator routing for small recommender-system inference DAGs across heterogeneous accelerators under time-varying queue congestion.

The experiment compares:

1. **Baseline:** static latency-only routing that assigns each operator to the accelerator with the lowest expected compute time.
2. **Improved method:** a contextual LinUCB-style router that uses operator features and live queue state to adapt routing decisions over repeated inference requests.

## Why the topic matters

Recommendation inference workloads can be graph-structured and latency-sensitive. Static routing can work when accelerator conditions are stable, but can become fragile when queue pressure or transfer overhead changes. A small adaptive routing prototype is useful because it isolates one research question without requiring a full production serving system or heavy deep-learning framework.

## Repository structure

```text
cross_accelerator_adaptive_routing/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py --seed 7 --requests 400 --output-dir outputs
```

Run tests:

```bash
pytest -q
```

## Methodology summary

The synthetic workload generator builds request streams from a small recommender inference DAG. Each operator has features such as compute intensity, memory intensity, output size, and stage type. Each accelerator has different compute and memory coefficients. Queue congestion changes across requests.

The baseline makes a static choice using average compute and transfer cost. The improved method uses a contextual bandit formulation: for each operator and accelerator candidate, it builds a feature vector from operator characteristics and current queue length, then updates a ridge-regression reward model after observing negative latency. This keeps the experiment lightweight while still representing adaptive decision-making.

## Example output

A typical run writes:

```text
outputs/metrics.csv
outputs/routing_summary.csv
outputs/latency_by_request.png
outputs/load_balance.png
```

The console prints a compact comparison similar to:

```text
method              mean_latency   p95_latency   load_imbalance
static_baseline     ...            ...           ...
adaptive_linucb     ...            ...           ...
```

Exact values vary by seed and request count.

## Limitations

This is a research prototype using synthetic workloads. It does not model every detail of GPU, CPU, or custom accelerator execution. It does not include a real recommender model, production scheduler, compiler backend, or distributed serving environment. See `docs/limitations.md` for details.

## Future work

Future extensions could use traces from real serving systems, add batching decisions, model communication contention more realistically, test non-stationary routing policies, or connect the router to a graph compiler simulator.

## Disclaimer

This repository is a research prototype for demonstrating a reproducible technical implementation of one narrow idea. It is not a production recommender-serving platform and does not make claims about deployment impact.
