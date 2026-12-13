"""Reproducible benchmark: fixed seeds, labelled toy envs, honest table."""
from __future__ import annotations
from .envs import GridWorld, PointMass
from .data import collect_grid, collect_pointmass
from . import agents
from .ope import wis, fqe

def run_benchmark(fast=False, seed=0):
    steps = 300 if fast else 700
    bc_steps = 250 if fast else 500
    episodes = 60 if fast else 100
    out = {}

    env = GridWorld()
    ds = collect_grid(env, n_traj=300, epsilon=0.3, seed=seed, behavior="medium")
    out["grid_dataset"] = ds.stats()
    rows = {"random": agents.evaluate(env, None, episodes, seed=123)}
    policies = {}
    for name, fn in [("bc", lambda: agents.train_bc(env, ds, steps=bc_steps, seed=seed)),
                     ("dqn", lambda: agents.train_dqn(env, ds, steps=steps, seed=seed)),
                     ("cql", lambda: agents.train_cql(env, ds, steps=steps, seed=seed)),
                     ("iql", lambda: agents.train_iql(env, ds, steps=steps, seed=seed))]:
        policies[name] = fn()
        rows[name] = agents.evaluate(env, policies[name], episodes, seed=123)
    out["gridworld"] = rows

    # OPE for the IQL policy (epsilon-soft) vs its true MC value
    out["ope_iql"] = {
        **wis(env, ds, policies["iql"]),
        **fqe(env, ds, policies["iql"], iterations=8 if fast else 12,
              steps_per_iter=100 if fast else 150, seed=seed),
        "mc_discounted_approx": agents.evaluate(
            env, policies["iql"], episodes, seed=999, epsilon=0.1)["mean_return"],
    }

    pm = PointMass()
    pds = collect_pointmass(pm, n_traj=300, noise=0.35, seed=seed, behavior="medium")
    out["pointmass_dataset"] = pds.stats()
    out["pointmass"] = {
        "random": agents.evaluate(pm, None, episodes, seed=123),
        "bc": agents.evaluate(pm, agents.train_bc_continuous(
            pm, pds, steps=bc_steps, seed=seed), episodes, seed=123),
        "td3_bc": agents.evaluate(pm, agents.train_td3bc(
            pm, pds, steps=steps, seed=seed), episodes, seed=123),
    }
    return out

def format_table(res):
    lines = []
    for env_name in ("gridworld", "pointmass"):
        lines.append(f"## {env_name}")
        lines.append("| method | mean return | std | success |")
        lines.append("|---|---:|---:|---:|")
        for name, r in res[env_name].items():
            lines.append(f"| {name} | {r['mean_return']:.2f} | {r['std']:.2f} "
                         f"| {r['success_rate']:.2f} |")
        lines.append("")
    o = res["ope_iql"]
    lines.append("## OPE (IQL policy, epsilon-soft, discounted)")
    lines.append(f"WIS={o['wis_estimate']:.2f} (ESS={o['effective_sample_size']:.1f}/"
                 f"{o['trajectories']})  FQE={o['fqe_estimate']:.2f}  "
                 f"MC(undiscounted, for scale)={o['mc_discounted_approx']:.2f}")
    return "\n".join(lines)
