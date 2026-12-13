# Methods

All algorithms are implemented from scratch in pure Python (manual backprop,
Adam, no autograd framework). "Lite" = the core loss of each paper at toy
scale, not the full published system.

| Method | Core idea | Reference |
|---|---|---|
| BC | Cross-entropy / MSE imitation of logged actions | — |
| DQN (offline) | Fitted Q iteration, target network, max bootstrap | Mnih et al., Nature 2015 |
| CQL-lite | TD loss + alpha*(logsumexp_a Q(s,a) - Q(s,a_data)) | Kumar et al., NeurIPS 2020 |
| IQL-lite | Expectile value V, Q toward r+gamma*V(s'), advantage-weighted policy extraction | Kostrikov et al., ICLR 2022 |
| TD3+BC-lite | Twin critics, target smoothing, delayed actor, actor loss -lambda*Q + MSE(a,a_data), lambda=alpha/mean|Q| | Fujimoto & Gu, NeurIPS 2021 |

## Environments (labelled toy benchmarks)
- `GridWorld`: 5x5, goal +10, hazard -5 terminal, step -0.1, slip 0.1, gamma 0.95.
  Behavior policy: epsilon-greedy around a BFS expert (known propensities).
- `PointMass`: 2-D continuous control, PD expert + Gaussian noise, gamma 0.97.

Returns are comparable only within these environments. Nothing here claims
D4RL-level performance; the point is a correct, inspectable, runnable
reference implementation of the losses.
