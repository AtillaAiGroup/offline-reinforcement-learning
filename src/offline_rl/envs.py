"""Labelled toy environments. These are teaching/benchmark sandboxes,
not real-world simulators; all reported returns are on these envs only."""
from __future__ import annotations
import math, random
from collections import deque

class GridWorld:
    """5x5 grid, goal bottom-right (+10), hazard cell (-5, terminal),
    step cost -0.1, slip probability 0.1. Actions: 0 up 1 down 2 left 3 right."""
    n_actions = 4
    size = 5
    goal = (4, 4)
    hazard = (2, 2)
    walls = {(1, 2), (3, 1)}
    gamma = 0.95
    horizon = 50

    def reset(self, rng):
        while True:
            s = (rng.randrange(self.size), rng.randrange(self.size))
            if s not in (self.goal, self.hazard) and s not in self.walls:
                return s

    def step(self, s, a, rng):
        if rng.random() < 0.1:
            a = rng.randrange(4)
        dx, dy = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        ns = (min(self.size - 1, max(0, s[0] + dx)),
              min(self.size - 1, max(0, s[1] + dy)))
        if ns in self.walls:
            ns = s
        if ns == self.goal:
            return ns, 10.0, True
        if ns == self.hazard:
            return ns, -5.0, True
        return ns, -0.1, False

    def features(self, s):
        # compact engineered features (keeps pure-Python training fast)
        return [s[0] / 4.0, s[1] / 4.0,
                (self.goal[0] - s[0]) / 4.0, (self.goal[1] - s[1]) / 4.0,
                (self.hazard[0] - s[0]) / 4.0, (self.hazard[1] - s[1]) / 4.0,
                1.0 if s[0] == self.goal[0] else 0.0,
                1.0 if s[1] == self.goal[1] else 0.0]

    @property
    def feature_dim(self):
        return 8

    def is_success(self, s):
        return s == self.goal

    def expert_action(self, s):
        """BFS shortest path to goal avoiding walls/hazard."""
        prev = {self.goal: None}
        q = deque([self.goal])
        while q:
            cur = q.popleft()
            for a, (dx, dy) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                nb = (cur[0] - dx, cur[1] - dy)  # cell that moves into cur via a
                if (0 <= nb[0] < self.size and 0 <= nb[1] < self.size
                        and nb not in prev and nb not in self.walls
                        and nb != self.hazard):
                    prev[nb] = a
                    q.append(nb)
        return prev.get(s, 0)


class PointMass:
    """2-D point mass, continuous actions in [-1,1]^2, reach target (0.8,0.8).
    Reward = -distance - 0.01*|a|^2, +5 bonus & terminal within 0.08."""
    n_actions = 2
    gamma = 0.97
    horizon = 60
    target = (0.8, 0.8)
    dt = 0.1

    def reset(self, rng):
        return (rng.uniform(-0.8, 0.2), rng.uniform(-0.8, 0.2), 0.0, 0.0)

    def step(self, s, a, rng):
        x, y, vx, vy = s
        ax, ay = (max(-1.0, min(1.0, a[0])), max(-1.0, min(1.0, a[1])))
        vx = 0.9 * vx + ax * self.dt * 3
        vy = 0.9 * vy + ay * self.dt * 3
        x = max(-1.2, min(1.2, x + vx * self.dt))
        y = max(-1.2, min(1.2, y + vy * self.dt))
        d = math.hypot(self.target[0] - x, self.target[1] - y)
        r = -d - 0.01 * (ax * ax + ay * ay)
        done = d < 0.08
        if done:
            r += 5.0
        return (x, y, vx, vy), r, done

    def features(self, s):
        return [s[0], s[1], s[2], s[3],
                self.target[0] - s[0], self.target[1] - s[1]]

    @property
    def feature_dim(self):
        return 6

    def is_success(self, s):
        return math.hypot(self.target[0]-s[0], self.target[1]-s[1]) < 0.08

    def expert_action(self, s):
        return [max(-1.0, min(1.0, 2.0 * (self.target[0] - s[0]) - 0.6 * s[2])),
                max(-1.0, min(1.0, 2.0 * (self.target[1] - s[1]) - 0.6 * s[3]))]
