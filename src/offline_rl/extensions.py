"""Advanced extensions: doubly-robust OPE, bootstrap confidence
intervals, dataset-coverage / concentrability diagnostics, and
regularisation-path sweeps (CQL pessimism, TD3+BC cloning strength).

Everything here is computed from the logged dataset and the same toy
environments as the core package -- no number is hard-coded, and every
estimator states what it does *not* identify:

* The doubly-robust (DR) estimator is the per-decision form of
  Jiang & Li (2016) / Thomas & Brunskill (2016), with the FQE network of
  :mod:`offline_rl.ope` as outcome model.  It is consistent if either the
  propensities or the Q model are correct; here propensities are known
  exactly, so DR mainly buys variance reduction over plain IS.
* Bootstrap intervals resample whole trajectories.  For DR the fitted Q
  network is held fixed, so the interval is conditional on that outcome
  model and does not include Q-fitting uncertainty.
* The true concentrability coefficient is a supremum over state-action
  distributions and is not identifiable from a finite logged sample.
  :func:`coverage_diagnostics` therefore reports *empirical proxies*
  (density-ratio quantiles, ESS ratios, coverage fractions) and labels
  them as such.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

from . import agents
from .nn import MLP
from .ope import effective_sample_size, fit_fqe_q, policy_value, trajectory_terms

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .agents import DiscretePolicy
    from .data import Dataset
    from .envs import GridWorld, PointMass


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _std(vals: Sequence[float]) -> float:
    if not vals:
        return float("nan")
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


# --------------------------------------------------------------------------
# bootstrap confidence intervals
# --------------------------------------------------------------------------

def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[list[float]], float] = _mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap CI for ``statistic(values)``.

    Resamples ``values`` with replacement ``n_boot`` times (fixed ``seed``,
    so the interval is reproducible) and reports the ``alpha/2`` and
    ``1 - alpha/2`` percentiles of the resampled statistics, plus the
    bootstrap standard error.  Use it on episode returns
    (:func:`offline_rl.agents.episode_returns`) or on per-trajectory
    pseudo-outcomes; for ratio estimators such as WIS use
    :func:`bootstrap_ope_ci`, which resamples the underlying pairs.
    """
    vals = [float(v) for v in values]
    if len(vals) < 2:
        raise ValueError("bootstrap_ci needs at least 2 values")
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100 for a stable percentile CI")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    rng = random.Random(seed)
    n = len(vals)
    stats = sorted(
        statistic([vals[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_boot)
    )
    return {
        "estimate": statistic(vals),
        "ci_low": _quantile(stats, alpha / 2.0),
        "ci_high": _quantile(stats, 1.0 - alpha / 2.0),
        "std_error": _std(stats),
        "alpha": alpha,
        "n_boot": n_boot,
        "n": n,
    }


# --------------------------------------------------------------------------
# doubly-robust off-policy evaluation
# --------------------------------------------------------------------------

def dr_pseudo_outcomes(
    env: "GridWorld",
    ds: "Dataset",
    policy: "DiscretePolicy",
    q_net: MLP,
    epsilon: float = 0.1,
    clip: Optional[float] = None,
) -> list[float]:
    """Per-trajectory DR pseudo-outcomes; their mean is the DR estimate.

    For each logged trajectory the pseudo-outcome is

        V(s0) + sum_t gamma^t * rho_{0:t}
                * (r_t + gamma * V(s_{t+1}) - Q(s_t, a_t))

    with ``V(s) = sum_a pi_eps(a|s) Q(s, a)``, ``V(terminal) = 0`` and
    ``rho_{0:t}`` the cumulative importance ratio up to step ``t``.
    ``clip`` optionally caps the cumulative ratio at every step (a
    bias/variance trade-off; the unclipped estimator is the default).
    With ``Q == 0`` this reduces exactly to per-decision importance
    sampling, which the test-suite checks against a hand computation.
    """
    if clip is not None and clip <= 0:
        raise ValueError("clip must be positive when given")
    out: list[float] = []
    for traj in ds.trajectories:
        if not traj:
            continue
        total = policy_value(env, policy, q_net, traj[0].s, epsilon)
        rho, disc = 1.0, 1.0
        for t in traj:
            rho *= policy.probs(t.s, epsilon)[t.a] / t.mu_prob
            w = min(rho, clip) if clip is not None else rho
            q_sa = q_net.predict(env.features(t.s))[t.a]
            v_next = 0.0 if t.done else policy_value(
                env, policy, q_net, t.ns, epsilon)
            total += disc * w * (t.r + env.gamma * v_next - q_sa)
            disc *= env.gamma
        out.append(total)
    return out


def doubly_robust_ope(
    env: "GridWorld",
    ds: "Dataset",
    policy: "DiscretePolicy",
    epsilon: float = 0.1,
    q_net: Optional[MLP] = None,
    clip: Optional[float] = None,
    fqe_iterations: int = 12,
    fqe_steps: int = 150,
    seed: int = 0,
) -> dict[str, Any]:
    """Doubly-robust OPE estimate of the epsilon-soft ``policy``.

    The outcome model is an FQE network fitted on the same logged data
    (or ``q_net`` if supplied, e.g. to reuse one fit across estimators).
    The dict also carries the WIS estimate and trajectory-weight ESS on
    the same data, so the three OPE numbers can be compared directly.
    """
    fitted_here = q_net is None
    if q_net is None:
        q_net = fit_fqe_q(env, ds, policy, iterations=fqe_iterations,
                          steps_per_iter=fqe_steps, epsilon=epsilon,
                          seed=seed)
    pseudo = dr_pseudo_outcomes(env, ds, policy, q_net, epsilon, clip)
    if not pseudo:
        raise ValueError("dataset has no non-empty trajectories")
    weights, returns = trajectory_terms(env, ds, policy, epsilon)
    den = sum(weights)
    return {
        "dr_estimate": _mean(pseudo),
        "wis_estimate": (sum(w * r for w, r in zip(weights, returns)) / den
                         if den else float("nan")),
        "effective_sample_size": effective_sample_size(weights),
        "trajectories": len(pseudo),
        "epsilon": epsilon,
        "clip": clip,
        "q_source": "fqe" if fitted_here else "provided",
    }


def bootstrap_ope_ci(
    env: "GridWorld",
    ds: "Dataset",
    policy: "DiscretePolicy",
    estimator: str = "wis",
    n_boot: int = 2000,
    alpha: float = 0.05,
    epsilon: float = 0.1,
    q_net: Optional[MLP] = None,
    clip: Optional[float] = None,
    fqe_iterations: int = 12,
    fqe_steps: int = 150,
    seed: int = 0,
) -> dict[str, Any]:
    """Trajectory-bootstrap CI for the WIS or DR OPE estimate.

    Whole trajectories are resampled with replacement.  WIS is recomputed
    as a ratio on each resample (resampling ``(weight, return)`` pairs);
    DR resamples its per-trajectory pseudo-outcomes with the fitted Q
    network held fixed, so the DR interval is conditional on the outcome
    model and excludes Q-fitting uncertainty -- read it as a lower bound
    on the true uncertainty, not the whole of it.
    """
    if estimator not in ("wis", "dr"):
        raise ValueError("estimator must be 'wis' or 'dr'")
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100 for a stable percentile CI")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    rng = random.Random(seed)

    if estimator == "dr":
        if q_net is None:
            q_net = fit_fqe_q(env, ds, policy, iterations=fqe_iterations,
                              steps_per_iter=fqe_steps, epsilon=epsilon,
                              seed=seed)
        pseudo = dr_pseudo_outcomes(env, ds, policy, q_net, epsilon, clip)
        result = bootstrap_ci(pseudo, n_boot=n_boot, alpha=alpha, seed=seed)
    else:
        weights, returns = trajectory_terms(env, ds, policy, epsilon)
        pairs = list(zip(weights, returns))
        if len(pairs) < 2:
            raise ValueError("need at least 2 trajectories to bootstrap")

        def ratio(sample: list[tuple[float, float]]) -> float:
            den = sum(w for w, _ in sample)
            return (sum(w * r for w, r in sample) / den
                    if den else float("nan"))

        n = len(pairs)
        stats = sorted(
            ratio([pairs[rng.randrange(n)] for _ in range(n)])
            for _ in range(n_boot)
        )
        result = {
            "estimate": ratio(pairs),
            "ci_low": _quantile(stats, alpha / 2.0),
            "ci_high": _quantile(stats, 1.0 - alpha / 2.0),
            "std_error": _std(stats),
            "alpha": alpha,
            "n_boot": n_boot,
            "n": n,
        }
    result["estimator"] = estimator
    result["epsilon"] = epsilon
    return result


# --------------------------------------------------------------------------
# dataset coverage / concentrability diagnostics
# --------------------------------------------------------------------------

def coverage_diagnostics(
    env: Any,
    ds: "Dataset",
    policy: Optional["DiscretePolicy"] = None,
    epsilon: float = 0.1,
) -> dict[str, Any]:
    """Coverage and overlap diagnostics for a logged dataset.

    Reports trajectory/transition counts, return and reward summaries,
    state and state-action coverage (exact for the discrete GridWorld,
    where the reachable state set is known), behavior-action shares and
    entropy, and propensity summaries.  When a discrete ``policy`` is
    given, also reports empirical density-ratio proxies for
    concentrability: per-step ``pi(a|s)/mu(a|s)`` quantiles, the share of
    steps with ratio above 2/5/10, and the trajectory-weight ESS ratio.
    These proxies describe overlap *in this sample*; the true
    concentrability coefficient (a supremum over distributions) is not
    identifiable from finite logged data and is not claimed here.
    """
    if not ds.transitions:
        raise ValueError("cannot diagnose an empty dataset")
    traj_returns = [sum(t.r for t in tr) for tr in ds.trajectories]
    traj_lengths = [len(tr) for tr in ds.trajectories]
    rewards = [t.r for t in ds.transitions]
    states = [t.s for t in ds.transitions]
    distinct_states = set(states)
    discrete = all(isinstance(t.a, int) for t in ds.transitions)

    out: dict[str, Any] = {
        "env_name": ds.env_name,
        "behavior": ds.behavior,
        "transitions": len(ds.transitions),
        "trajectories": len(ds.trajectories),
        "trajectory_length_mean": _mean([float(x) for x in traj_lengths]),
        "trajectory_length_max": max(traj_lengths) if traj_lengths else 0,
        "trajectory_return_mean": _mean(traj_returns),
        "trajectory_return_std": _std(traj_returns),
        "reward_mean": _mean(rewards),
        "reward_min": min(rewards),
        "reward_max": max(rewards),
        "terminal_rate": _mean([1.0 if t.done else 0.0
                                for t in ds.transitions]),
        "distinct_states": len(distinct_states),
    }

    # Exact reachable-state coverage when the env exposes its grid.
    size = getattr(env, "size", None)
    walls = getattr(env, "walls", None)
    if isinstance(size, int) and walls is not None:
        reachable = {(x, y) for x in range(size) for y in range(size)} - set(walls)
        out["reachable_states"] = len(reachable)
        out["state_coverage"] = len(distinct_states & reachable) / len(reachable)
        if discrete:
            pairs = {(t.s, t.a) for t in ds.transitions}
            possible = len(reachable) * env.n_actions
            out["distinct_state_action_pairs"] = len(pairs)
            out["state_action_coverage"] = len(pairs) / possible

    if discrete:
        counts = Counter(t.a for t in ds.transitions)
        total = len(ds.transitions)
        shares = {str(a): counts.get(a, 0) / total
                  for a in range(env.n_actions)}
        out["action_counts"] = {str(a): counts.get(a, 0)
                                for a in range(env.n_actions)}
        out["action_shares"] = shares
        out["action_entropy_nats"] = -sum(
            p * math.log(p) for p in shares.values() if p > 0)
        mus = sorted(t.mu_prob for t in ds.transitions)
        out["propensity_min"] = mus[0]
        out["propensity_mean"] = _mean(mus)
        out["propensity_p05"] = _quantile(mus, 0.05)
    else:
        dims = len(ds.transitions[0].a)
        out["action_mean"] = [
            _mean([float(t.a[i]) for t in ds.transitions]) for i in range(dims)]
        out["action_std"] = [
            _std([float(t.a[i]) for t in ds.transitions]) for i in range(dims)]

    if policy is not None:
        if not discrete:
            raise ValueError("density-ratio diagnostics need discrete actions")
        ratios = sorted(
            policy.probs(t.s, epsilon)[t.a] / t.mu_prob
            for t in ds.transitions)
        weights, _ = trajectory_terms(env, ds, policy, epsilon)
        ess = effective_sample_size(weights)
        out["density_ratio"] = {
            "epsilon": epsilon,
            "step_ratio_mean": _mean(ratios),
            "step_ratio_p50": _quantile(ratios, 0.50),
            "step_ratio_p90": _quantile(ratios, 0.90),
            "step_ratio_p95": _quantile(ratios, 0.95),
            "step_ratio_p99": _quantile(ratios, 0.99),
            "step_ratio_max": ratios[-1],
            "share_ratio_gt_2": _mean([1.0 if r > 2 else 0.0 for r in ratios]),
            "share_ratio_gt_5": _mean([1.0 if r > 5 else 0.0 for r in ratios]),
            "share_ratio_gt_10": _mean([1.0 if r > 10 else 0.0
                                        for r in ratios]),
            "trajectory_ess": ess,
            "trajectory_ess_ratio": ess / len(weights) if weights else 0.0,
            "note": ("empirical overlap proxies in this sample; the true "
                     "concentrability coefficient is not identifiable "
                     "from finite logged data"),
        }
    return out


# --------------------------------------------------------------------------
# regularisation-path sweeps
# --------------------------------------------------------------------------

def _check_alphas(alphas: Iterable[float]) -> list[float]:
    vals = [float(a) for a in alphas]
    if not vals:
        raise ValueError("alphas must be non-empty")
    if any(a < 0 for a in vals):
        raise ValueError("alphas must be >= 0")
    return vals


def pessimism_sweep(
    env: "GridWorld",
    ds: "Dataset",
    alphas: Iterable[float] = (0.0, 0.1, 0.5, 1.0, 2.0),
    steps: int = 700,
    episodes: int = 100,
    seed: int = 0,
    eval_seed: int = 123,
) -> list[dict[str, Any]]:
    """CQL pessimism path: retrain CQL at each ``alpha`` and evaluate.

    ``alpha = 0`` recovers unconstrained offline DQN (the same fitted-Q
    loop with the conservative penalty switched off); increasing ``alpha``
    strengthens the logsumexp push-down on out-of-distribution actions.
    Every row is a fresh training run from ``seed`` evaluated on
    ``episodes`` rollouts from ``eval_seed`` -- the path shows the
    bias/variance trade-off of pessimism on this dataset, nothing more.
    """
    rows: list[dict[str, Any]] = []
    for alpha in _check_alphas(alphas):
        policy = agents.train_cql(env, ds, alpha=alpha, steps=steps, seed=seed)
        ev = agents.evaluate(env, policy, episodes=episodes, seed=eval_seed)
        rows.append({"alpha": alpha, **ev})
    return rows


def bc_regularization_path(
    env: "PointMass",
    ds: "Dataset",
    alphas: Iterable[float] = (0.0, 0.1, 0.5, 1.0, 2.5),
    steps: int = 700,
    episodes: int = 100,
    seed: int = 0,
    eval_seed: int = 123,
) -> list[dict[str, Any]]:
    """TD3+BC cloning-strength path over the Fujimoto & Gu ``alpha``.

    The actor loss is ``-lambda * Q + MSE(a, a_data)`` with
    ``lambda = alpha / mean|Q|``, so *smaller* ``alpha`` means stronger
    behavior-cloning regularisation and ``alpha = 0`` is pure cloning
    pressure on the actor (the critics still train).  Each row also
    reports ``mean_action_deviation``: the mean per-dimension absolute
    gap between the learned action and the logged action at logged
    states, which makes the cloning strength directly visible.
    """
    rows: list[dict[str, Any]] = []
    for alpha in _check_alphas(alphas):
        policy = agents.train_td3bc(env, ds, alpha=alpha, steps=steps,
                                    seed=seed)
        ev = agents.evaluate(env, policy, episodes=episodes, seed=eval_seed)
        deviation = _mean([
            abs(policy.act(t.s)[i] - float(t.a[i]))
            for t in ds.transitions for i in range(len(t.a))
        ])
        rows.append({"alpha": alpha, "mean_action_deviation": deviation, **ev})
    return rows
