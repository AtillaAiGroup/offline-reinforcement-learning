import math, random, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from offline_rl.nn import MLP
from offline_rl.envs import GridWorld, PointMass
from offline_rl.data import collect_grid, collect_pointmass
from offline_rl import agents
from offline_rl.ope import wis, fqe

class TestNN(unittest.TestCase):
    def test_gradient_check(self):
        net = MLP([3, 5, 2], seed=1)
        x, target = [0.3, -0.7, 1.2], [1.0, -0.5]
        def loss():
            out = net.predict(x)
            return sum((o - t) ** 2 for o, t in zip(out, target))
        out, cache = net.forward(x)
        grad = [2 * (o - t) for o, t in zip(out, target)]
        gW, gb, _ = net.backward(grad, cache)
        eps = 1e-6
        for li in range(len(net.W)):
            for j in range(len(net.W[li])):
                for i in range(len(net.W[li][j])):
                    orig = net.W[li][j][i]
                    net.W[li][j][i] = orig + eps; lp = loss()
                    net.W[li][j][i] = orig - eps; lm = loss()
                    net.W[li][j][i] = orig
                    self.assertAlmostEqual(gW[li][j][i], (lp - lm) / (2 * eps), places=4)

class TestEnvsData(unittest.TestCase):
    def test_expert_reaches_goal(self):
        env, rng = GridWorld(), random.Random(0)
        s, done = (0, 0), False
        for _ in range(env.horizon):
            s, r, done = env.step(s, env.expert_action(s), rng)
            if done: break
        self.assertTrue(done); self.assertEqual(s, env.goal)

    def test_dataset_propensities(self):
        env = GridWorld()
        ds = collect_grid(env, n_traj=20, epsilon=0.3, seed=0)
        self.assertGreater(len(ds), 0)
        for t in ds.transitions:
            self.assertGreater(t.mu_prob, 0); self.assertLessEqual(t.mu_prob, 1)

    def test_pointmass_expert_progresses(self):
        env, rng = PointMass(), random.Random(0)
        s = (-0.8, -0.8, 0.0, 0.0)
        d0 = math.hypot(0.8 - s[0], 0.8 - s[1])
        for _ in range(env.horizon):
            s, r, done = env.step(s, env.expert_action(s), rng)
            if done: break
        self.assertLess(math.hypot(0.8 - s[0], 0.8 - s[1]), d0)

class TestAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = GridWorld()
        cls.ds = collect_grid(cls.env, n_traj=150, epsilon=0.3, seed=0)

    def test_bc_beats_random(self):
        pol = agents.train_bc(self.env, self.ds, steps=250, seed=0)
        bc = agents.evaluate(self.env, pol, episodes=50, seed=7)
        rnd = agents.evaluate(self.env, None, episodes=50, seed=7)
        self.assertGreater(bc["mean_return"], rnd["mean_return"])

    def test_q_methods_train_and_act(self):
        for fn in (agents.train_dqn, agents.train_cql, agents.train_iql):
            pol = fn(self.env, self.ds, steps=150, seed=0)
            self.assertIn(pol.act((0, 0)), range(4))
            p = pol.probs((0, 0), epsilon=0.1)
            self.assertAlmostEqual(sum(p), 1.0, places=6)

    def test_td3bc_and_bc_continuous(self):
        pm = PointMass()
        ds = collect_pointmass(pm, n_traj=120, seed=0)
        for pol in (agents.train_bc_continuous(pm, ds, steps=150, seed=0),
                    agents.train_td3bc(pm, ds, steps=150, seed=0)):
            a = pol.act(pm.reset(random.Random(0)))
            self.assertEqual(len(a), 2)
            self.assertTrue(all(-1 <= v <= 1 for v in a))

class TestOPE(unittest.TestCase):
    def test_wis_fqe_finite(self):
        env = GridWorld()
        ds = collect_grid(env, n_traj=120, epsilon=0.3, seed=0)
        pol = agents.train_bc(env, ds, steps=150, seed=0)
        w = wis(env, ds, pol)
        self.assertTrue(math.isfinite(w["wis_estimate"]))
        self.assertGreater(w["effective_sample_size"], 0)
        f = fqe(env, ds, pol, iterations=3, steps_per_iter=40, seed=0)
        self.assertTrue(math.isfinite(f["fqe_estimate"]))

if __name__ == "__main__":
    unittest.main()
