# FAQ

**Why pure Python / no PyTorch?** So every gradient is inspectable and the
repo runs anywhere (including a fresh Colab) with zero installs. The price
is scale: toy environments, small MLPs, CPU minutes not GPU hours.

**Is this D4RL?** No. Datasets are generated in-repo from known behavior
policies on labelled toy envs, which also makes exact propensities (and
therefore honest WIS) available.

**Can I plug in my own dataset?** Yes: build `offline_rl.data.Dataset`
with `Transition(s, a, r, ns, done, mu_prob)` records matching an env's
`features()`/`n_actions`, then call the `train_*` functions.
