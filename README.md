# Offline Reinforcement Learning

![Measured results](docs/assets/results.svg)

![Architecture](docs/assets/architecture.svg)


[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtillaAiGroup/offline-reinforcement-learning/blob/main/notebooks/offline_rl_colab.ipynb)
![CI](https://github.com/AtillaAiGroup/offline-reinforcement-learning/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-none-orange)

Reference implementations of the core offline-RL losses — **behavior cloning,
offline DQN, CQL, IQL, TD3+BC** — and **off-policy evaluation (WIS, FQE)**,
written from scratch in pure Python (manual backpropagation, Adam, no
autograd framework, zero dependencies). Every gradient in the repository is
inspectable; every number below is reproducible from fixed seeds.

## Abstract

Offline RL learns a policy from a fixed logged dataset without environment
interaction. The central difficulty is distributional shift: bootstrapping
on out-of-distribution actions overestimates their value. This repository
implements, at toy scale, the three canonical responses to that problem —
value pessimism (CQL), in-sample learning with expectile regression (IQL),
and behavior regularization (TD3+BC) — against BC and unconstrained offline
DQN baselines, on two labelled toy environments whose behavior policies have
known propensities, which additionally makes exact weighted-importance-
sampling OPE possible. The qualitative ordering predicted by the literature
is reproduced: unconstrained DQN degrades sharply, CQL recovers most of the
gap, and IQL matches or exceeds BC.

## Results

Logged data: 300 trajectories per environment (GridWorld: ε-greedy, ε=0.3,
around a BFS expert, 2,039 transitions, mean trajectory return 8.62;
PointMass: PD expert + Gaussian noise σ=0.35). Evaluation: 100 episodes,
seed 123, undiscounted return. Reproduce with
`PYTHONPATH=src python -m offline_rl benchmark`.

**GridWorld** (5×5, goal +10, hazard −5, slip 0.1, γ=0.95)

| Method | Mean return | Std | Success |
|---|---:|---:|---:|
| Random | −2.41 | 6.80 | 0.27 |
| BC | 8.44 | 4.00 | 0.92 |
| DQN (offline, unconstrained) | 2.83 | 7.23 | 0.56 |
| CQL | 7.38 | 5.30 | 0.85 |
| **IQL** | **8.59** | 3.76 | **0.93** |

**PointMass** (continuous 2-D control, γ=0.97)

| Method | Mean return | Std | Success |
|---|---:|---:|---:|
| Random | −97.76 | 28.79 | 0.04 |
| **BC** | **−5.52** | 2.58 | **1.00** |
| TD3+BC | −6.40 | 3.43 | 0.96 |

**Off-policy evaluation** of the IQL policy (ε-soft, ε=0.1; discounted):
WIS = 5.76 (effective sample size 89.4 / 300 trajectories), FQE = 7.48,
Monte-Carlo rollout return (undiscounted, for scale) = 8.23. Both estimators
are conservative relative to the rollout value, WIS markedly so — the
expected behaviour under limited overlap.

Honest reading: BC is strong here because the behavior policy is already
near-expert; TD3+BC does not beat BC on PointMass at this scale (α=0.5;
the D4RL default α=2.5 was unstable in this toy setting). These are
mechanism demonstrations, not D4RL benchmarks.

## Reproduce

```bash
git clone https://github.com/AtillaAiGroup/offline-reinforcement-learning
cd offline-reinforcement-learning
PYTHONPATH=src python -m offline_rl benchmark        # full table above
PYTHONPATH=src python -m offline_rl benchmark --fast # quicker pass
PYTHONPATH=src python -m offline_rl train --algo iql --epsilon 0.3
PYTHONPATH=src python -m offline_rl ope --algo iql
PYTHONPATH=src python examples/demo.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

Or run everything in the browser:
[notebooks/offline_rl_colab.ipynb](notebooks/offline_rl_colab.ipynb) is
self-contained (no installs) and reproduces the tables cell by cell.

## Method summary

| Method | Loss / mechanism | Source |
|---|---|---|
| BC | Cross-entropy (discrete) / MSE (continuous) on logged actions | — |
| DQN | Fitted-Q, target network, max bootstrap | Mnih et al., 2015 |
| CQL | TD + α·(logsumexpₐ Q(s,a) − Q(s,a_data)), α=0.5 | Kumar et al., 2020 |
| IQL | Expectile V (τ=0.8), Q→r+γV(s′), advantage-weighted extraction (β=3) | Kostrikov et al., 2022 |
| TD3+BC | Twin critics, target smoothing, delayed actor, −λQ+MSE(a,a_data), λ=α/mean\|Q\| | Fujimoto & Gu, 2021 |
| WIS / FQE | Self-normalised importance sampling with ESS; fitted-Q evaluation | — |

Details: [docs/methods.md](docs/methods.md) · [docs/ope.md](docs/ope.md) ·
[docs/faq.md](docs/faq.md)

## Repository structure

```
src/offline_rl/
  nn.py         MLP, manual backprop, Adam (gradient-checked in tests)
  envs.py       GridWorld, PointMass (labelled toy environments)
  data.py       Logged-dataset generation with known propensities
  agents.py     BC, DQN, CQL, IQL, TD3+BC, evaluation
  ope.py        WIS (+ESS), FQE
  benchmark.py  Fixed-seed benchmark producing the tables above
  cli.py        benchmark / demo / train / ope
notebooks/offline_rl_colab.ipynb   Self-contained Colab reproduction
tests/                             unittest suite (stdlib only)
```

## Scope and limitations

Toy environments and small MLPs (hidden 32) by design: the goal is correct,
auditable implementations of the losses, not benchmark records. Datasets are
generated in-repo from known behavior policies — this is what makes exact
propensities and honest WIS available, and it is also why results do not
transfer numerically to D4RL or real logs. Custom datasets can be supplied
as `offline_rl.data.Dataset` records; see docs/faq.md.

## Citation

```bibtex
@software{offline_reinforcement_learning_atillai,
  title  = {Offline Reinforcement Learning: BC, DQN, CQL, IQL, TD3+BC and OPE from scratch},
  author = {AtillAI},
  year   = {2026},
  url    = {https://github.com/AtillaAiGroup/offline-reinforcement-learning}
}
```

## References

1. Mnih, V. et al. Human-level control through deep reinforcement learning. *Nature* 518, 2015.
2. Kumar, A. et al. Conservative Q-Learning for Offline Reinforcement Learning. *NeurIPS* 2020.
3. Kostrikov, I., Nair, A., Levine, S. Offline Reinforcement Learning with Implicit Q-Learning. *ICLR* 2022.
4. Fujimoto, S., Gu, S. S. A Minimalist Approach to Offline Reinforcement Learning. *NeurIPS* 2021.

---

## خلاصه فارسی

پیاده‌سازی مرجع و از صفرِ الگوریتم‌های یادگیری تقویتی آفلاین — کلون‌سازی رفتار
(BC)، DQN آفلاین، CQL، IQL و TD3+BC — به‌همراه ارزیابی خارج از سیاست
(WIS و FQE)، فقط با پایتون خالص و بدون هیچ وابستگی. نتایج بالا با بذر ثابت
قابل بازتولیدند و نوت‌بوک کولب همهٔ جدول‌ها را بدون نصب هیچ بسته‌ای اجرا
می‌کند. محیط‌ها اسباب‌بازی و برچسب‌خورده‌اند؛ ادعایی دربارهٔ بنچمارک‌های
بزرگ مثل D4RL وجود ندارد.

By [AtillAI](https://atillai.ir) · MIT License
