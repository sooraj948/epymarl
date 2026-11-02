# Walkthrough 108: True-CF rollout count option and K=8 cumulative-value launcher

## Major design choices

1. **Make the true-CF rollout count a config option.** Add `maca.true_cf_samples` (default 3, declared in `maca_mappo.yaml`). It replaces the hard-coded `ORACLE_ROLLOUTS` only for `counterfactual_mode=true`. Reset-oracle and action-replay paths keep `ORACLE_ROLLOUTS=3`. The ledger's `requested_samples` and the manifest's `true_cf.rollouts_per_agent` record the configured value. Checkpoints saved before the option existed load as K=3 and are refused for any other K. LBF base code is unchanged.
2. **Match the best splice cohort except the CF mode.** The walkthrough-106 sweep's best 15x15 4p3f variant was cumulative reward + mean V, β .065, ramp .7 (evaluation AUC .517 vs vanilla .433). The new launcher uses the same task, seeds 1587/2398/2875/3370, 3M steps, `score_kind=cumulative_value_mean`, `return_sign_switch=False`, `shape_nonperfect=True`, `use_cuda=False` and all other trainer settings. It changes only `counterfactual_mode=true` and `true_cf_samples=8`. Vanilla is reused.
3. **Why K=8 and cumulative V.** Walkthrough-102 true-CF ledgers under ±V showed that 38% of agent-episodes contain a counterfactual whose outcome class differs from the factual one; those cases carry 95% of the credit variance. Without flips, K=3 left 48% of credits with SNR < 2. Cumulative V has no sign discontinuity. K=8 roughly halves the share of low-SNR credits (projected from the same ledgers).
4. **Seeding is exact.** Training uses the existing Sacred seed. True-CF sampling uses the checkpointed oracle RNG (`seed + 1_000_003`), and everything runs on CPU. Two independent 6k smoke campaigns, all four seeds, produced byte-identical credit ledgers (130 scored episodes per seed, K=8) and identical Sacred metrics apart from the two wall-clock timing metrics.

## Use

```bash
./scripts/run_15x15_true_cf_cumulative_v.sh --dry-run
./scripts/run_15x15_true_cf_cumulative_v.sh --tmux                 # default 4 trainers
./scripts/run_15x15_true_cf_cumulative_v.sh --resume results/lbf_true_cf_cumulative_v/<campaign> --tmux
```

Output: `results/lbf_true_cf_cumulative_v/15x15_4p_3f__maca_true_cf_k8_cumulative_v_b0p065_r0p7__reward-norm__3m__4seeds__<UTC>_<id>/`. Native CF simulation is extra to the 3M policy budget: 8 rollouts × 4 agents × up to 50 steps per scored episode.

## Validation

- `tests/test_true_cf_samples.py` (7 tests). The configured K reaches the rollouts, ledger and manifest. Old checkpoints load only with the default. Invalid values (0, −1, 2.5, True) are rejected. Launcher settings match the reference cohort.
- Full suite: 192 tests pass.
- A dry run from `/tmp` through the shell wrapper printed four commands identical to the sweep cohort apart from the CF mode, K, names and paths.
- The reproducibility smoke (above) is in the scratchpad. The full 3M campaign was not launched.
