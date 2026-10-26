# Walkthrough 84: Uniform injection by default for QMIX MACA

## Major design choices

1. **Default to uniform placement in both variants.** `maca_qmix_aux.yaml` and `maca_qmix_sum.yaml` now declare `maca.injection=uniform`. Missing injection settings also resolve to uniform. For an episode of actual length `T`, distribute its full applied credit as `credit / T` on each valid transition, excluding the final observation and padding. Preserve signed credit and its undiscounted episode total.
2. **Apply the same rule to each learning objective.** Individual mode computes finite-episode discounted Monte Carlo targets from the uniformly shaped individual reward streams. Summed mode adds the uniformly distributed sum of credits to the team TD reward stream. Normalization uses the existing common environment-reward standard deviation.
3. **Retain explicit terminal placement.** A direct Sacred override `maca.injection=last_step` selects the earlier behavior. The shared reward helper implements both placements, and manifests and episode ledgers identify the selected convention.
4. **Make checkpoint interpretation explicit.** New checkpoints store the effective injection setting even if omitted from input configuration. A legacy checkpoint without that setting means `last_step`. Loading it with the new uniform default fails before replacing learner weights; selecting `last_step` permits continuation. Adapter state receives the same legacy interpretation.

## Reward and return formulas

Let `c[i]` be the signed episode credit already multiplied by its collection-time
dynamic beta, `T` the actual episode length, and `sigma` the shared environment
reward standard deviation from the current replay normalization update:

```text
r_norm[t] = (r_environment[t] - mean) / sigma

# individual_aux
r_individual[i,t] = r_norm[t] + c[i] / (T * sigma), for 0 <= t < T
G[i,t] = sum_{k=t}^{T-1} gamma^(k-t) * r_individual[i,k]

# team_sum
r_team[t] = r_norm[t] + sum_i c[i] / (T * sigma), for 0 <= t < T
```

Uniform placement preserves the raw episode bonus while changing its discounted
contribution relative to terminal placement. No extra discount compensation is
applied. Individual targets still use finite episodes without bootstrap; their
auxiliary loss remains restricted to episodes with nonzero applied credit.

Replay continues to store original environment rewards and the full applied
episode credit separately. Placement occurs when constructing replay training
rewards. Collection-time eligibility, donor sampling, score labels and beta are
not recomputed during replay.

## Launching

The requested two-task wrapper automatically uses the new YAML defaults:

```bash
./run_qmix_3agent_lbf.sh --dry-run
./run_qmix_3agent_lbf.sh --tmux
```

It selects the recurrent QMIX baseline, individual MACA and summed MACA on
standard full-sight 8x8 3p2f and 10x10 3p3f LBF, with MACA beta 0.1 only.
The default four-seed cohort is 24 jobs, 2M steps per 8x8 run and 4M per 10x10
run. The wrapper's task, method and beta selections are fixed after forwarded
arguments; `--seeds`, `--max-parallel` and `--smoke` remain available.

For an explicit terminal ablation or a legacy terminal checkpoint, use a direct
Sacred command with the selected algorithm and `maca.injection=last_step`.

## Validation

- All **69 repository tests pass**, including 20 QMIX tests. Numerical checks cover equal per-step bonuses, unequal episode lengths, padding exclusion, preserved signed episode totals, discounted individual targets, summed-credit cancellation and common reward normalization.
- Checkpoint tests verify identical next fixed-batch updates under uniform injection, refusal to reinterpret legacy terminal checkpoints as uniform, and exact next updates when those checkpoints are explicitly loaded with `last_step`.
- The requested wrapper completed **six 6k-step smoke runs**, three methods on each selected task, seed 1587, beta 0.1. MACA manifests and episode ledgers report uniform injection. Results are under `results/qmix_suite/20261026T214717Z_moifqtd8/`. These establish execution, not full-budget learning performance.
- The wrapper dry run still yields 24 jobs; Git whitespace checks pass.
