# Methodology

## Scope

This prototype studies one narrow problem: adaptive routing of operators in a synthetic recommender-system inference DAG across heterogeneous accelerators.

The purpose is to make the research idea executable and reproducible on a laptop, not to reproduce a full-scale serving system.

## Synthetic workload

The generated DAG contains seven operators:

1. user embedding lookup
2. item embedding lookup
3. context feature transform
4. feature-cross interaction
5. dense ranking layer
6. calibration layer
7. top-k filtering

Each operator has synthetic features: compute intensity, memory intensity, output size, and operator type. The DAG has dependencies similar to a compact recommendation-inference pipeline.

## Accelerator model

The simulator uses three accelerator profiles:

- CPU-like vector device
- GPU-like batch device
- embedding-oriented accelerator

Each device has different compute, memory, and queue coefficients. The request stream includes changing queue pressure so that a static assignment can become suboptimal during the run.

## Baseline method

The static baseline assigns every operator to the accelerator with the lowest expected compute latency under a fixed assumed queue value. It does not react to changing congestion.

This is a deliberately simple baseline: it represents a static graph-placement heuristic rather than an adaptive controller.

## Improved method

The improved method is a lightweight LinUCB-style contextual bandit. For each operator-accelerator action, it constructs features from:

- operator compute intensity
- operator memory intensity
- operator output size
- operator type weight
- current queue pressure
- accelerator identity

The model receives reward equal to negative observed latency. It updates online after every operator decision. This allows it to adapt to changing congestion without using a heavy deep-learning framework.

## Evaluation metrics

The experiment reports:

- mean request latency
- median request latency
- 95th percentile request latency
- latency standard deviation
- accelerator load imbalance
- average number of accelerators used per request

The 95th percentile metric is included because routing instability often appears in tail latency before it appears in the mean.

## Reproducibility

The experiment is deterministic for a fixed seed. The command below regenerates the workload, runs both policies, writes CSV outputs, and creates plots:

```bash
python experiments/run_experiment.py --seed 7 --requests 400 --output-dir outputs
```
