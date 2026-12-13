"""Tiny MLP with manual backprop + Adam. Zero dependencies."""
from __future__ import annotations
import copy, math, random

def _zeros_like(x):
    if isinstance(x, list):
        return [_zeros_like(v) for v in x]
    return 0.0

class MLP:
    """Tanh-hidden MLP. forward/backward operate on single vectors;
    agents accumulate gradients over a minibatch, then call step()."""

    def __init__(self, sizes, seed=0):
        rng = random.Random(seed)
        self.sizes = list(sizes)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            scale = math.sqrt(2.0 / (sizes[i] + sizes[i + 1]))
            self.W.append([[rng.gauss(0, scale) for _ in range(sizes[i])]
                           for _ in range(sizes[i + 1])])
            self.b.append([0.0] * sizes[i + 1])
        self._mW, self._vW = _zeros_like(self.W), _zeros_like(self.W)
        self._mb, self._vb = _zeros_like(self.b), _zeros_like(self.b)
        self._t = 0

    def forward(self, x):
        acts, pre = [list(x)], []
        h = list(x)
        for li in range(len(self.W)):
            z = [sum(w * v for w, v in zip(row, h)) + self.b[li][j]
                  for j, row in enumerate(self.W[li])]
            pre.append(z)
            h = z if li == len(self.W) - 1 else [math.tanh(v) for v in z]
            acts.append(h)
        return h, (acts, pre)

    def predict(self, x):
        return self.forward(x)[0]

    def backward(self, grad_out, cache):
        """Return (grad_W, grad_b, grad_input)."""
        acts, _ = cache
        gW = _zeros_like(self.W); gb = _zeros_like(self.b)
        delta = list(grad_out)
        for li in reversed(range(len(self.W))):
            prev = acts[li]
            for j in range(len(self.W[li])):
                gb[li][j] = delta[j]
                row = gW[li][j]
                dj = delta[j]
                for i in range(len(prev)):
                    row[i] = dj * prev[i]
            grad_in = [sum(self.W[li][j][i] * delta[j]
                           for j in range(len(self.W[li])))
                       for i in range(len(prev))]
            if li > 0:
                delta = [g * (1.0 - a * a) for g, a in zip(grad_in, prev)]
            else:
                return gW, gb, grad_in
        raise AssertionError  # unreachable

    @staticmethod
    def add_grads(acc, g, scale=1.0):
        if acc is None:
            acc = (_zeros_like(g[0]), _zeros_like(g[1]))
        for li in range(len(g[0])):
            for j in range(len(g[0][li])):
                drow, srow = acc[0][li][j], g[0][li][j]
                for i in range(len(drow)):
                    drow[i] += scale * srow[i]
                acc[1][li][j] += scale * g[1][li][j]
        return acc

    def step(self, grads, lr=1e-3, clip=10.0):
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        def upd(p, g, m, v):
            for i in range(len(p)):
                if isinstance(p[i], list):
                    upd(p[i], g[i], m[i], v[i])
                else:
                    gi = max(-clip, min(clip, g[i]))
                    m[i] = b1 * m[i] + (1 - b1) * gi
                    v[i] = b2 * v[i] + (1 - b2) * gi * gi
                    mh = m[i] / (1 - b1 ** self._t)
                    vh = v[i] / (1 - b2 ** self._t)
                    p[i] -= lr * mh / (math.sqrt(vh) + eps)
        upd(self.W, grads[0], self._mW, self._vW)
        upd(self.b, grads[1], self._mb, self._vb)

    def copy_from(self, other):
        self.W = copy.deepcopy(other.W)
        self.b = copy.deepcopy(other.b)

    def soft_update_from(self, other, tau=0.005):
        def rec(p, o):
            for i in range(len(p)):
                if isinstance(p[i], list):
                    rec(p[i], o[i])
                else:
                    p[i] += tau * (o[i] - p[i])
        rec(self.W, other.W); rec(self.b, other.b)
