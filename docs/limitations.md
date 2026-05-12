# Limitations

This repository is intentionally small and synthetic. Its main limitations are:

1. **Synthetic latency model.** The simulator does not represent all low-level hardware effects, such as kernel launch overhead, memory hierarchy behavior, batching, thermal limits, or communication fabric contention.
2. **No real recommender model.** Operators are abstract workload units, not real neural-network or embedding-table kernels.
3. **Small DAG.** The graph is compact so the experiment can run quickly on a laptop. Larger production graphs may require different optimization strategies.
4. **Simple online learner.** LinUCB is interpretable and lightweight, but it is not necessarily the best policy for all routing environments.
5. **Limited transfer model.** Cross-device transfer penalties are simplified to a function of output size.
6. **No distributed serving stack.** The prototype does not include real request queues, RPC, graph compilation, or accelerator runtime integration.

These limitations are acceptable for the intended goal: demonstrating a reproducible implementation of a focused research idea.
