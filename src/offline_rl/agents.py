"""Offline RL algorithms, from scratch, 'lite' scale for CPU/toy envs.

Discrete (GridWorld): BC, DQN (offline fitted-Q), CQL-lite, IQL-lite.
Continuous (PointMass): BC (actor regression), TD3+BC-lite.
References: Fujimoto & Gu 2021 (TD3+BC); Kumar et al. 2020 (CQL);
Kostrikov et al. 2022 (IQL); Mnih et al. 2015 (DQN). These are faithful
small-scale reimplementations of the core losses, not the full systems."""
from __future__ import annotations
import math, random
from .nn import MLP

def _softmax(z):
    m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e)
    return [v / s for v in e]

def _batches(ds, batch, steps, rng):
    tr = ds.transitions
    for _ in range(steps):
        yield [tr[rng.randrange(len(tr))] for _ in range(batch)]

class DiscretePolicy:
    def __init__(self, net, env): self.net, self.env = net, env
    def act(self, s, rng=None):
        q = self.net.predict(self.env.features(s))
        return max(range(len(q)), key=lambda i: q[i])
    def probs(self, s, epsilon=0.1):
        a = self.act(s); n = self.env.n_actions
        return [epsilon / n + ((1 - epsilon) if i == a else 0.0) for i in range(n)]

def train_bc(env, ds, steps=600, batch=32, hidden=32, lr=2e-3, seed=0):
    rng = random.Random(seed)
    net = MLP([env.feature_dim, hidden, env.n_actions], seed)
    for b in _batches(ds, batch, steps, rng):
        acc = None
        for t in b:
            logits, cache = net.forward(env.features(t.s))
            p = _softmax(logits)
            grad = [(p[i] - (1.0 if i == t.a else 0.0)) / batch
                    for i in range(env.n_actions)]
            acc = MLP.add_grads(acc, net.backward(grad, cache)[:2])
        net.step(acc, lr)
    return DiscretePolicy(net, env)

def _q_train(env, ds, mode, steps=900, batch=32, hidden=32, lr=1e-3,
             alpha=1.0, tau_expectile=0.8, beta=3.0, seed=0):
    """Shared fitted-Q loop for DQN / CQL-lite / IQL-lite."""
    rng = random.Random(seed)
    q = MLP([env.feature_dim, hidden, env.n_actions], seed)
    qt = MLP([env.feature_dim, hidden, env.n_actions], seed); qt.copy_from(q)
    v = MLP([env.feature_dim, hidden, 1], seed + 1) if mode == "iql" else None
    gamma = env.gamma
    for step, b in enumerate(_batches(ds, batch, steps, rng)):
        if mode == "iql":  # expectile V regression toward Q_target(s,a)
            acc = None
            for t in b:
                qa = qt.predict(env.features(t.s))[t.a]
                val, cache = v.forward(env.features(t.s))
                diff = qa - val[0]
                w = tau_expectile if diff > 0 else 1 - tau_expectile
                acc = MLP.add_grads(acc, v.backward([-2 * w * diff / batch], cache)[:2])
            v.step(acc, lr)
        acc = None
        for t in b:
            x = env.features(t.s)
            qv, cache = q.forward(x)
            if mode == "iql":
                y = t.r if t.done else t.r + gamma * v.predict(env.features(t.ns))[0]
            else:
                y = t.r if t.done else t.r + gamma * max(qt.predict(env.features(t.ns)))
            grad = [0.0] * env.n_actions
            grad[t.a] += 2.0 * (qv[t.a] - y) / batch
            if mode == "cql":  # push down logsumexp Q, push up data action
                p = _softmax(qv)
                for i in range(env.n_actions):
                    grad[i] += alpha * (p[i] - (1.0 if i == t.a else 0.0)) / batch
            acc = MLP.add_grads(acc, q.backward(grad, cache)[:2])
        q.step(acc, lr)
        if step % 50 == 49:
            qt.copy_from(q)
    if mode != "iql":
        return DiscretePolicy(q, env)
    # IQL policy extraction: advantage-weighted regression (AWR)
    pi = MLP([env.feature_dim, hidden, env.n_actions], seed + 2)
    for b in _batches(ds, batch, 500, rng):
        acc = None
        for t in b:
            x = env.features(t.s)
            adv = q.predict(x)[t.a] - v.predict(x)[0]
            w = min(20.0, math.exp(beta * adv))
            logits, cache = pi.forward(x)
            p = _softmax(logits)
            grad = [w * (p[i] - (1.0 if i == t.a else 0.0)) / batch
                    for i in range(env.n_actions)]
            acc = MLP.add_grads(acc, pi.backward(grad, cache)[:2])
        pi.step(acc, 2e-3)
    return DiscretePolicy(pi, env)

def train_dqn(env, ds, **kw): return _q_train(env, ds, "dqn", **kw)
def train_cql(env, ds, alpha=0.5, **kw): return _q_train(env, ds, "cql", alpha=alpha, **kw)
def train_iql(env, ds, **kw): return _q_train(env, ds, "iql", **kw)

# ---------------- continuous ----------------
class ContinuousPolicy:
    def __init__(self, actor, env): self.actor, self.env = actor, env
    def act(self, s, rng=None):
        return [math.tanh(v) for v in self.actor.predict(self.env.features(s))]

def train_bc_continuous(env, ds, steps=600, batch=32, hidden=32, lr=2e-3, seed=0):
    rng = random.Random(seed)
    actor = MLP([env.feature_dim, hidden, 2], seed)
    for b in _batches(ds, batch, steps, rng):
        acc = None
        for t in b:
            raw, cache = actor.forward(env.features(t.s))
            grad = []
            for i in range(2):
                a = math.tanh(raw[i])
                grad.append(2.0 * (a - t.a[i]) * (1 - a * a) / batch)
            acc = MLP.add_grads(acc, actor.backward(grad, cache)[:2])
        actor.step(acc, lr)
    return ContinuousPolicy(actor, env)

def train_td3bc(env, ds, steps=900, batch=32, hidden=32, lr=1e-3,
                alpha=0.5, seed=0):
    """TD3+BC-lite: twin critics, target smoothing, delayed actor,
    actor loss = -lambda*Q + MSE(a, a_data), lambda = alpha/mean|Q|."""
    rng = random.Random(seed)
    fd = env.feature_dim
    actor = MLP([fd, hidden, 2], seed)
    actor_t = MLP([fd, hidden, 2], seed); actor_t.copy_from(actor)
    critics = [MLP([fd + 2, hidden, 1], seed + 1 + i) for i in range(2)]
    critics_t = [MLP([fd + 2, hidden, 1], seed + 1 + i) for i in range(2)]
    for c, ct in zip(critics, critics_t): ct.copy_from(c)
    gamma = env.gamma
    for step, b in enumerate(_batches(ds, batch, steps, rng)):
        # critic update
        for ci in range(2):
            acc = None
            for t in b:
                x = env.features(t.s) + list(t.a)
                qv, cache = critics[ci].forward(x)
                if t.done:
                    y = t.r
                else:
                    na = [math.tanh(v) for v in actor_t.predict(env.features(t.ns))]
                    na = [max(-1, min(1, na[i] + max(-0.2, min(0.2, rng.gauss(0, 0.1)))))
                          for i in range(2)]
                    y = t.r + gamma * min(ct.predict(env.features(t.ns) + na)[0]
                                          for ct in critics_t)
                acc = MLP.add_grads(acc, critics[ci].backward(
                    [2.0 * (qv[0] - y) / batch], cache)[:2])
            critics[ci].step(acc, lr)
        # delayed actor update
        if step % 2 == 1:
            qs = [abs(critics[0].predict(env.features(t.s) + list(t.a))[0]) for t in b]
            lam = alpha / (sum(qs) / len(qs) + 1e-8)
            acc = None
            for t in b:
                x = env.features(t.s)
                raw, cache = actor.forward(x)
                a = [math.tanh(v) for v in raw]
                _, ccache = critics[0].forward(x + a)
                _, _, grad_in = critics[0].backward([1.0], ccache)
                grad = []
                for i in range(2):
                    g = -lam * grad_in[fd + i] + 2.0 * (a[i] - t.a[i])
                    grad.append(g * (1 - a[i] * a[i]) / batch)
                acc = MLP.add_grads(acc, actor.backward(grad, cache)[:2])
            actor.step(acc, lr)
            actor_t.soft_update_from(actor)
            for c, ct in zip(critics, critics_t): ct.soft_update_from(c)
    return ContinuousPolicy(actor, env)

# ---------------- evaluation ----------------
def evaluate(env, policy, episodes=100, seed=123, epsilon=0.0):
    rng = random.Random(seed)
    returns, successes = [], 0
    for _ in range(episodes):
        s, total = env.reset(rng), 0.0
        for _ in range(env.horizon):
            if epsilon and hasattr(policy, "probs"):
                p = policy.probs(s, epsilon)
                u, a, cum = rng.random(), 0, 0.0
                for i, pi in enumerate(p):
                    cum += pi
                    if u <= cum: a = i; break
            elif policy is None:  # random
                a = (rng.randrange(env.n_actions) if isinstance(env.n_actions, int)
                     and env.__class__.__name__ == "GridWorld"
                     else [rng.uniform(-1, 1), rng.uniform(-1, 1)])
            else:
                a = policy.act(s, rng)
            s, r, done = env.step(s, a, rng)
            total += r
            if done:
                successes += 1 if env.is_success(s) else 0
                break
        returns.append(total)
    mean = sum(returns) / len(returns)
    sd = math.sqrt(sum((x - mean) ** 2 for x in returns) / len(returns))
    return {"mean_return": mean, "std": sd, "success_rate": successes / episodes,
            "episodes": episodes}
