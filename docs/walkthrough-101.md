# Walkthrough 101: Optional initial-value plus TD-target score and 15x15 launcher

## Major design choices

1. **Add an alternate score; preserve existing defaults.** Select it with `maca.score_kind=initial_td_mean`. Keep `negative_mean_gae` as the YAML default and preserve the existing `mean_value` and sign-switch behavior. No additional hyperparameters are introduced. Shared/recurrent and separate/feedforward MAPPO use the same numerical scorer. The generic MAPPO trajectory hook also makes this option available for direct native true-CF scoring, though the requested launcher uses mixer splices.
2. **Implement the agreed equation exactly.** For T transitions, use `(V(s0) + sum_t(r_scaled[t] + gamma*V(s[t+1]))) / (T+1)`. Include the initial state's value explicitly, count each transition reward once, and set the terminal bootstrap to zero for native termination or the configured finite episode horizon. Rewards use the same frozen batch teacher moments as critic values. The numerical helper accepts an explicit final bootstrap for callers handling a recording cutoff; the complete-episode training path uses zero. Do not query a terminal neural-network prediction or add cumulative rewards.
3. **Launch the requested task with existing experiment conventions.** Four seeds 1587/2398/2875/3370 on non-forced, full-sight `Foraging-15x15-4p-3f-v3`, 50-step episodes, 3M policy steps per seed, and beta maximum .075 with the existing performance ramp. Keep shared recurrent MAPPO, environment reward normalization, 16 donor splices, agent/food levels, original mixer capacity/refit settings and uniform temporal credit injection. Enable shaping for zero/partial returns with food remaining and exclude cleared-board wins. `return_sign_switch=False` preserves the exact proposed score at all returns.
4. **Reuse comparison and recovery infrastructure.** New `.sh`/`.py` entry points use descriptive experiment paths, baseline provenance resolution and the existing campaign runner. No vanilla jobs are created. Plot against the four existing completed vanilla seeds and a complete historical level-aware beta=.1 reference when available, capped at 3M on common observed support. Support tmux, dry run, 6k smoke runs, and locked resume which skips completed seeds. Preserve existing checkpoint retention.
5. **Keep the scientific scope explicit.** This implements a trajectory score; it does not establish correct causal credit or improved learning. Factual food context remains fixed during donor splicing. Including the initial value does not create an extra agent-specific signal for direct CFs with the same initial state and equal trajectory lengths, since that term cancels. No full 3M run was started for validation.

## Implementation and use

- `src/maca/credit_pipelines.py`: `initial_td_mean_score` validates complete finite input vectors and evaluates the scalar target with optional explicit final bootstrap.
- `src/modules/maca_adapter.py`: routes `initial_td_mean` through reward normalization and the shared teacher hook, accepts the new option, and records the formula and zero terminal convention in manifests. Existing episode ledgers record `score_type=initial_td_mean`. Existing strict checkpoint configuration matching prevents silently loading a mixer trained for a different score.
- `src/maca/config.py`, `src/config/algs/maca_mappo*.yaml`: document the alternate option without changing defaults.
- `scripts/run_15x15_initial_td.py` and executable `.sh`: construct four MACA-only jobs, reuse baseline/plotting helpers, and provide tmux/dry-run/resume/smoke workflows.
- `tests/test_initial_td_score.py` plus expanded integration tests: cover arithmetic, actual live-critic teacher targets, normalization, terminal masking, initial-state inclusion, real mixer fitting, native CF dispatch, launcher settings and checkpoint recovery.

From the repository root:

```bash
./scripts/run_15x15_initial_td.sh --dry-run
./scripts/run_15x15_initial_td.sh --tmux
./scripts/run_15x15_initial_td.sh --resume results/lbf_initial_td/<campaign> --tmux
```

The default is four MACA jobs × 3M policy steps, 12M total configured policy budget; no additional counterfactual simulation is used for splices. The launcher creates a `15x15-initial-td-b0p075` window in the existing `epymarl-maca` tmux session, creating the session if needed, and prints the permanent console log path. Result paths follow:

`results/lbf_initial_td/15x15_4p_3f__maca_initial_td_b0p075__reward-norm__3m__4seeds__<UTC>_<id>/`

Plans/commands, training logs, manifests, ledgers and retained checkpoints live under that directory. On completion, `plots/comparison.png`, `comparison_per_seed.png`, matching PDFs and CSVs compare raw environment returns. The executable shell wrapper derives repository paths from its own location and honors `MACA_PYTHON`.

## Validation

**62 focused tests passed:** 41 scorer/launcher/MAPPO/true-CF tests, then one additional independent live-critic equation check and 20 QMIX tests covering the shared adapter's existing behavior. Real shared/separate mixer fitting and PPO updates, exact checkpoint/RNG round trips, and direct true-CF use of the new score all pass. Existing negative-GAE and mean-V checks remain unchanged. Shell syntax, Python compilation and whitespace checks pass.

The dry run was executed from `/tmp` through the absolute shell-wrapper path. It validated the actual 15x15 environment and found all four existing completed vanilla seeds. It printed the expected four 3M commands with beta .075, `score_kind=initial_td_mean`, `counterfactual_mode=splice`, `shape_nonperfect=True` and `return_sign_switch=False`, using the descriptive dry-run output scheme without creating that experiment directory.

All four configured 6k-step smoke jobs completed, performed an actual mixer refit and applied nonzero shaping. Results and comparison PNG/PDF/CSV artifacts are in [the smoke campaign](../results/lbf_initial_td/15x15_4p_3f__maca_initial_td_b0p075__reward-norm__6k__4seeds__20261029T202835Z_zhitiip7/).

| Seed | Recorded episodes | Scored episodes | Maximum fit version | Episodes with nonzero applied credit |
| --- | ---: | ---: | ---: | ---: |
| 1587 | 130 | 30 | 1 | 30 |
| 2398 | 130 | 29 | 1 | 29 |
| 2875 | 130 | 30 | 1 | 30 |
| 3370 | 130 | 30 | 1 | 30 |

The campaign's `score_validation.json` records the independent audit. All manifests select the new score, exact formula, zero terminal value and partial-win eligibility. Every ledger target is finite and labeled correctly; every scored raw credit equals factual mixer score minus the agent's mean donor score within 1e-6. Both aggregate/per-seed PNG and PDF exports exist, and campaign status is completed. The separate live-critic test independently checks the target equation against critic outputs and known nonzero reward sequences for two different episode lengths, excluding terminal critic predictions. Smoke outcomes demonstrate execution only, not a learning-performance improvement.
