"""Off-policy evaluation: Weighted Importance Sampling (WIS) and
Fitted Q Evaluation (FQE), for a discrete policy on logged data with
known behavior propensities. The evaluated policy is epsilon-soft
(epsilon=0.1) so importance weights stay finite."""
from __future__ import annotations
import math, random
from .nn import MLP

def wis(env, ds, policy, epsilon=0.1):
    num = den = 0.0
    weights = []
    for traj in ds.trajectories:
        rho, ret, disc = 1.0, 0.0, 1.0
        for t in traj:
            rho *= policy.probs(t.s, epsilon)[t.a] / t.mu_prob
            ret += disc * t.r
            disc *= env.gamma
        weights.append(rho)
        num += rho * ret; den += rho
    ess = (sum(weights) ** 2) / max(1e-12, sum(w * w for w in weights))
    return {"wis_estimate": num / den if den else float("nan"),
            "effective_sample_size": ess, "trajectories": len(weights)}

def fqe(env, ds, policy, iterations=12, steps_per_iter=150, batch=32,
        hidden=32, lr=1e-3, epsilon=0.1, seed=0):
    """Iteratively regress Q toward r + gamma * E_pi[Q(s',.)]."""
    rng = random.Random(seed)
    q = MLP([env.feature_dim, hidden, env.n_actions], seed)
    tr = ds.transitions
    for _ in range(iterations):
        qt = MLP([env.feature_dim, hidden, env.n_actions], seed); qt.copy_from(q)
        for _ in range(steps_per_iter):
            b = [tr[rng.randrange(len(tr))] for _ in range(batch)]
            acc = None
            for t in b:
                x = env.features(t.s)
                qv, cache = q.forward(x)
                if t.done:
                    y = t.r
                else:
                    p = policy.probs(t.ns, epsilon)
                    qn = qt.predict(env.features(t.ns))
                    y = t.r + env.gamma * sum(pi * qi for pi, qi in zip(p, qn))
                grad = [0.0] * env.n_actions
                grad[t.a] = 2.0 * (qv[t.a] - y) / batch
                acc = MLP.add_grads(acc, q.backward(grad, cache)[:2])
            q.step(acc, lr)
    starts = [traj[0].s for traj in ds.trajectories if traj]
    vals = []
    for s in starts:
        p = policy.probs(s, epsilon)
        qv = q.predict(env.features(s))
        vals.append(sum(pi * qi for pi, qi in zip(p, qv)))
    return {"fqe_estimate": sum(vals) / len(vals), "iterations": iterations}
