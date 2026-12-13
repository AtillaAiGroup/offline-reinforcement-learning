"""Offline dataset generation with known logging (behavior) propensities,
which is what makes WIS off-policy evaluation possible here."""
from __future__ import annotations
import random
from dataclasses import dataclass, field

@dataclass
class Transition:
    s: tuple; a: object; r: float; ns: tuple; done: bool
    mu_prob: float = 1.0   # behavior propensity (discrete envs)

@dataclass
class Dataset:
    transitions: list = field(default_factory=list)
    trajectories: list = field(default_factory=list)  # list of list[Transition]
    env_name: str = ""
    behavior: str = ""

    def __len__(self):
        return len(self.transitions)

    def stats(self):
        rets = [sum(t.r for t in tr) for tr in self.trajectories]
        return {"transitions": len(self), "trajectories": len(rets),
                "mean_traj_return": sum(rets) / max(1, len(rets)),
                "mean_reward": sum(t.r for t in self.transitions) / max(1, len(self))}

def collect_grid(env, n_traj=300, epsilon=0.3, seed=0, behavior="medium"):
    """epsilon-greedy around the BFS expert (epsilon=1 -> random, 0 -> expert)."""
    rng = random.Random(seed)
    ds = Dataset(env_name="gridworld", behavior=behavior)
    for _ in range(n_traj):
        s, traj = env.reset(rng), []
        for _ in range(env.horizon):
            ea = env.expert_action(s)
            if rng.random() < epsilon:
                a = rng.randrange(env.n_actions)
            else:
                a = ea
            mu = epsilon / env.n_actions + ((1 - epsilon) if a == ea else 0.0)
            ns, r, done = env.step(s, a, rng)
            t = Transition(s, a, r, ns, done, mu)
            traj.append(t); ds.transitions.append(t)
            s = ns
            if done:
                break
        ds.trajectories.append(traj)
    return ds

def collect_pointmass(env, n_traj=300, noise=0.35, seed=0, behavior="medium"):
    """PD expert + Gaussian exploration noise, clipped to [-1,1]."""
    rng = random.Random(seed)
    ds = Dataset(env_name="pointmass", behavior=behavior)
    for _ in range(n_traj):
        s, traj = env.reset(rng), []
        for _ in range(env.horizon):
            ea = env.expert_action(s)
            a = [max(-1.0, min(1.0, ea[i] + rng.gauss(0, noise))) for i in range(2)]
            ns, r, done = env.step(s, a, rng)
            t = Transition(s, a, r, ns, done)
            traj.append(t); ds.transitions.append(t)
            s = ns
            if done:
                break
        ds.trajectories.append(traj)
    return ds
