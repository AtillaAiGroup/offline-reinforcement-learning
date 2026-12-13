# Off-policy evaluation

- **WIS** (weighted importance sampling): per-trajectory product of
  pi(a|s)/mu(a|s) using the known logging propensities, self-normalised.
  Report includes effective sample size (ESS); low ESS = unreliable.
- **FQE** (fitted Q evaluation): iteratively regress Q toward
  r + gamma * E_pi[Q(s',.)], then average E_pi[Q(s0,.)] over logged starts.

The evaluated policy is epsilon-soft (epsilon=0.1) so importance weights
stay finite. WIS/FQE estimates are *discounted* returns; the Monte-Carlo
rollout returns in the benchmark table are undiscounted, so compare
magnitudes with that in mind, not digit-for-digit.
