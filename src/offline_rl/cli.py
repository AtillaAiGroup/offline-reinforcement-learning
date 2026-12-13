from __future__ import annotations
import argparse, json
from .benchmark import run_benchmark, format_table
from .envs import GridWorld
from .data import collect_grid
from . import agents
from .ope import wis, fqe

def main(argv=None):
    p = argparse.ArgumentParser(prog="offline-rl",
        description="Offline RL from scratch: BC, DQN, CQL, IQL, TD3+BC, OPE.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark"); b.add_argument("--fast", action="store_true")
    b.add_argument("--json", action="store_true")
    d = sub.add_parser("demo"); d.add_argument("--fast", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--algo", choices=["bc", "dqn", "cql", "iql"], default="iql")
    t.add_argument("--epsilon", type=float, default=0.3,
                   help="behavior exploration (0=expert, 1=random)")
    t.add_argument("--steps", type=int, default=900)
    o = sub.add_parser("ope"); o.add_argument("--algo", default="iql",
                                              choices=["bc", "dqn", "cql", "iql"])
    args = p.parse_args(argv)

    if args.cmd in ("benchmark", "demo"):
        res = run_benchmark(fast=args.fast or args.cmd == "demo")
        print(json.dumps(res, indent=2) if getattr(args, "json", False)
              else format_table(res))
        return 0
    env = GridWorld()
    ds = collect_grid(env, epsilon=getattr(args, "epsilon", 0.3))
    print("dataset:", ds.stats())
    fn = {"bc": agents.train_bc, "dqn": agents.train_dqn,
          "cql": agents.train_cql, "iql": agents.train_iql}[args.algo]
    kw = {} if args.algo == "bc" else {"steps": getattr(args, "steps", 900)}
    policy = fn(env, ds, **kw)
    print(args.algo, agents.evaluate(env, policy, episodes=100, seed=123))
    print("random", agents.evaluate(env, None, episodes=100, seed=123))
    if args.cmd == "ope":
        print("WIS", wis(env, ds, policy))
        print("FQE", fqe(env, ds, policy))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
