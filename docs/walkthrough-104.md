# Walkthrough 104: Live cumulative-collected-reward plus value scoring

## Major design choices

1. **Add the earlier cumulative augmentation as a distinct live score.** Set `maca.score_kind=cumulative_value_mean`, preserving the existing negative-GAE, mean-V and initial-TD defaults/choices. Score `mean_t[V(s_t) + sum_{k<t} r_scaled[k]]`. This matches the prior offline augmented-score experiment in walkthrough 100. No additional hyperparameters are introduced.
2. **Make timing and units explicit.** States are pre-action states, so the prefix contains rewards collected strictly before the current state. It is zero at s0; exclude the current transition reward to avoid adding a reward still represented in V(s_t). Average the T pre-action states, with no extra terminal state. The final transition reward therefore has no later pre-action prefix term. Transform each environment reward using the frozen batch teacher mean/std before accumulation. Centering means a raw-zero reward can make a negative standardized prefix contribution. Apply no extra discount to the prefix; the critic retains its original gamma and shaped-return training convention. This is an experimental trajectory statistic, not an exact discounted environment-return decomposition.
3. **Launch the requested setting using established defaults.** Non-forced full-sight 15x15 4p3f, beta maximum .05, ramp .35, four seeds 1587/2398/2875/3370, 3M policy steps per seed and four trainers in parallel. Keep shared recurrent MAPPO, environment reward normalization, agent/food level inputs, 16 donor splices, original mixer architecture/refit cadence and uniform intrinsic-reward injection. Set `shape_nonperfect=True` and `return_sign_switch=False`: shape failures and partial wins with food remaining, excluding cleared-board wins, while retaining the exact score sign.
4. **Preserve experiment and recovery behavior.** New Python/shell entry points use descriptive output directories, record exact commands, reuse existing vanilla and campaign plotting, and support dry run, tmux, 6k smoke runs and locked resume. Incomplete seeds restart from scratch; completed seeds are reused. Existing latest-checkpoint retention and strict score/configuration compatibility checks remain active. The generic MAPPO trajectory hook also supports the new score with native true CF, although this launch uses mixer splices.
5. **Validate before starting the full campaign and retain launch provenance.** Run the focused mathematical/integration suite, four native smoke jobs and an outside-repository dry run. Commit implementation before launching so the four full-run manifests identify the exact source revision. Then verify all four full runs' manifests and progressing episode ledgers. Leave other running experiments untouched.

## Implementation

- `src/maca/credit_pipelines.py`: `cumulative_value_mean_score` validates finite nonempty equal-length value/reward vectors and averages values plus exclusive reward prefixes.
- `src/modules/maca_adapter.py`: normalize rewards in teacher units, dispatch the new score, accept the option and record its exact formula/prefix/boundary semantics. Existing optional sign-switch support remains available generically; this launcher disables it.
- `src/maca/config.py`, `src/config/algs/maca_mappo*.yaml`: document the new option without changing the YAML default.
- `scripts/run_15x15_cumulative_v.py` and executable `.sh`: build the four requested jobs and reuse the existing comparison/campaign infrastructure.
- `tests/test_cumulative_value_score.py` and expanded integration tests: reward-prefix timing, collection bookkeeping, finite inputs, units, live critic/ledger equations, real shared/separate mixer fitting and checkpoint/RNG recovery, true-CF dispatch and exact launcher settings.

From the repository root:

```bash
./scripts/run_15x15_cumulative_v.sh --dry-run
./scripts/run_15x15_cumulative_v.sh --tmux --max-parallel 4
./scripts/run_15x15_cumulative_v.sh --resume results/lbf_cumulative_v/<campaign> --tmux
```

The shell wrapper resolves paths from its own location and honors `MACA_PYTHON`. Default output parent is `results/lbf_cumulative_v/`. The tmux window is `15x15-cumulative-v-b0p05` in session `epymarl-maca`.

## Validation and actual launch

**74 focused tests passed**, including existing initial-TD/GaE behavior, live cumulative-score targets with nonzero known rewards and fixed teacher moments, real MAPPO updates and shared/separate checkpoint round trips, direct native-CF scoring, and the inherited QMIX adapter behavior. Mathematical tests establish that collected progress persists after remaining value falls, that earlier collection contributes to subsequent prefixes, and that the current reward is excluded. Compilation, shell syntax and whitespace checks pass.

An absolute-path dry run executed from `/tmp`, found the correct native task and existing vanilla seeds, and emitted the four 3M commands with the new score, beta .05 and ramp .35.

All four configured 6k-step smoke runs completed, each recording 130 episodes and an actual mixer refit. Scored episodes were 30/29/30/30 in seed order. Manifests and ledgers select the new score; all targets are finite and every sampled raw-credit identity matches factual minus mean donor score within 1e-6. Automatic comparison exports completed. Artifacts and the independent audit are in [the smoke campaign](../results/lbf_cumulative_v/15x15_4p_3f__maca_cumulative_v_b0p05_r0p35__reward-norm__6k__4seeds__20261030T155745Z_06mpdt4b/).

Implementation source commit: `5e68b23e517fc1cc291bb5c14945ce7fd4908db8`.

The sandbox initially blocked the tmux socket. The launch was then authorized and executed outside the sandbox, successfully creating **tmux window @17**. The actual full run started on **2026-10-30 at 16:00 UTC**:

- [Full campaign](../results/lbf_cumulative_v/15x15_4p_3f__maca_cumulative_v_b0p05_r0p35__reward-norm__3m__4seeds__20261030T160027Z__epym2tu/).
- [Permanent launch log](../results/lbf_cumulative_v/launch_20261030T160026Z_elsnlxaj.log).
- `startup_validation.json` in the full campaign records verified source revision, four score/configuration manifests and live progress.

The four host trainer PIDs at launch were 4150671–4150674. All manifests confirm 3M budgets, beta .05, ramp .35, `cumulative_value_mean`, no return sign switch and the committed implementation revision. The startup audit observed progressing ledgers at approximately 43.5k/44.9k/44.9k/45.4k policy steps, with 8/8/8/9 mixer fits. These are startup observations, not final results. No claim about learning benefit is made from smoke or startup behavior.

The full campaign will export aggregate/per-seed PNG/PDF and CSV comparisons against reused vanilla and available historical reference cohorts after completion. Its command manifest, experiment plan, logs, credit ledgers and retained model snapshots remain under the full campaign directory.
