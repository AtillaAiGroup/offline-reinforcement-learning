"""Minimal end-to-end example. Run: PYTHONPATH=src python examples/demo.py"""
from offline_rl import GridWorld, collect_grid, train_iql, train_bc, evaluate
from offline_rl.ope import wis, fqe

env = GridWorld()
ds = collect_grid(env, n_traj=300, epsilon=0.3, seed=0)   # logged data only
print("dataset:", ds.stats())
for name, fn in [("BC", train_bc), ("IQL", train_iql)]:
    policy = fn(env, ds, seed=0)
    print(name, evaluate(env, policy, episodes=100, seed=123))
    print(name, "OPE  WIS:", wis(env, ds, policy), " FQE:", fqe(env, ds, policy))
print("random", evaluate(env, None, episodes=100, seed=123))
