# Walkthrough 102: Thirteen 15x15 score, beta, ramp and true-CF configurations

## Major design choices

1. **Implement exactly 6 + 4 + 3 configurations.** Use non-forced full-sight `Foraging-15x15-4p-3f-v3`, four matched seeds 1587/2398/2875/3370 and 3M policy steps per seed for every configuration, including group 3. This gives 13 experiments, 52 seeded runs and 156M configured policy steps. Do not add another baseline or unrequested beta value.
2. **Use one global pool capped at eight trainers.** Flatten all selected configurations' unfinished seed jobs into one call to the existing bounded `run_pool`. Slots can span configurations; the old sequential four-seed-cohort driver would underfill an eight-trainer request. Retain per-process CPU thread limits, child-process cleanup, failure propagation and the resource report. Each trainer retains ten parallel environment workers. Native true-CF simulation runs serially inside its trainer and its steps are additional to the policy budget.
3. **Retain the two distinct scoring definitions.** Splice/true ±V selects `score_kind=mean_value` and `return_sign_switch=True`: negate mean V at raw return zero and use positive mean V above zero, separately for every true-CF trajectory. The new score selects `initial_td_mean` with `return_sign_switch=False`, retaining `(V(s0) + sum_t(r_scaled[t] + gamma*V(s[t+1]))) / (T+1)` and zero finite-episode terminal bootstrap. All configurations shape nonperfect episodes with food remaining; cleared-board wins remain excluded. Keep agent/food levels, environment reward normalization, shared recurrent MAPPO, uniform injection and original mixer settings for splices.
4. **Change ramp width only where requested.** Beta is the existing performance-ramp maximum, not a fixed episode coefficient. Unspecified ramp widths stay .35; experiments 7–10 use .5/.7 at beta .075. With the existing threshold -.01, `effective_beta = beta * clip((recent_mean_raw_return + .01)/ramp, 0, 1)`. No learner/scorer changes or new scientific hyperparameters are introduced.
5. **Use the existing reactive true-CF path.** Experiments 11–13 reconstruct the factual initial board, randomize one ego over all six nominal actions, let teammates follow the current stochastic recurrent policy on counterfactual observations, and average three complete native rollouts per ego. They have no mixer or donor bank. These are not recorded-action replays or signature splices. Each trajectory uses its own raw return for the score sign.
6. **Preserve baseline provenance and recovery behavior.** Reuse the four existing vanilla seeds, with no new vanilla jobs. Keep original Sacred names/configs and descriptive output paths. Validate the native task and baseline before starting. Support tmux, dry run, subset selection, 6k smoke runs, locked resume and existing latest-checkpoint retention. Resume skips completed seeds, restarts unfinished seeds from scratch and preserves their scientific job identities. After all queued jobs finish, export individual configuration comparisons and three within-group comparisons, capped at the configured policy budget on common observed support.

## Experiment matrix

Each row has four seeds and a 3M-step budget per seed. Unspecified ramp width is .35.

| Experiment | Group | CF | Score | Beta max | Ramp width |
| --- | --- | --- | --- | ---: | ---: |
| 1 | Beta | Mixer splice | ±V | .05 | .35 |
| 2 | Beta | Mixer splice | ±V | .01 | .35 |
| 3 | Beta | Mixer splice | ±V | .1 | .35 |
| 4 | Beta | Mixer splice | Initial TD | .05 | .35 |
| 5 | Beta | Mixer splice | Initial TD | .01 | .35 |
| 6 | Beta | Mixer splice | Initial TD | .1 | .35 |
| 7 | Ramp | Mixer splice | ±V | .075 | .5 |
| 8 | Ramp | Mixer splice | ±V | .075 | .7 |
| 9 | Ramp | Mixer splice | Initial TD | .075 | .5 |
| 10 | Ramp | Mixer splice | Initial TD | .075 | .7 |
| 11 | True CF | Native reactive | ±V | .06 | .35 |
| 12 | True CF | Native reactive | ±V | .03 | .35 |
| 13 | True CF | Native reactive | ±V | .01 | .35 |

## Entry points and artifacts

- `scripts/run_15x15_score_sweep.py`: explicit immutable matrix, stage/job construction, one shared queue, resume validation, status and comparison exports.
- Executable `scripts/run_15x15_score_sweep.sh`: resolves paths relative to itself, honors `MACA_PYTHON`, and forwards all options.
- `tests/test_15x15_score_sweep.py`: exact matrix and 156M budget, unique names/settings, shared eight-slot scheduling, completed/partial resume, comparison membership and dry-run/invalid-option behavior.

From the repository root:

```bash
./scripts/run_15x15_score_sweep.sh --dry-run
./scripts/run_15x15_score_sweep.sh --tmux
./scripts/run_15x15_score_sweep.sh --resume results/lbf_15x15_score_sweep/<campaign> --tmux
```

`--max-parallel` defaults to 8. `--experiments 1 4 11` selects specific configuration numbers. A resumed campaign must retain its saved selection. `--smoke` reduces each selected job's policy budget to 6k; it does not start full training. Unfinished jobs restart from scratch rather than promising exact simulator continuation.

The tmux window is `15x15-score-sweep` in session `epymarl-maca`; create the session if absent and print the permanent console-log path. Default result directories follow:

`results/lbf_15x15_score_sweep/15x15_4p_3f__13variants-beta-ramp-truecf__reward-norm__3m__4seeds__<UTC>_<id>/`

`experiment_plan.json` and `commands.json` preserve the exact matrix and commands. Seeded trainer logs and the shared-pool `summary.json` live at the campaign root. Each `experiment_<number>_<method>/` contains its training artifacts, manifests, ledgers, retained checkpoints and `comparison_sources.json`. After training finishes, each gets aggregate/per-seed `plots/comparison*.png`, PDFs and associated CSV/metadata. The `comparison_beta/`, `comparison_ramp/` and `comparison_true_cf/` folders compare all selected members of those groups with the same vanilla baseline. No smoothing or extrapolation is applied; per-seed original points and mean ± sample SD across four seeds are shown.

## Validation

**44 focused tests passed**, covering this matrix/driver, the initial-TD scorer and launcher, the actual bounded process pool and the existing true-CF score path. Matrix checks verify exactly 52 unique jobs, 156M configured policy steps, every score/sign/mode/beta/ramp combination, no duplicate beta overrides and consistent native task/output routing. A scheduling test verifies one call containing all 52 jobs with parallelism 8, rather than 13 separate four-job calls; the existing real process-pool tests cover bounded execution, cancellation and failure cleanup. Completed resume queues no training; partial resume excludes all finished seeds while queueing missing seeds across configurations. Default full-suite plotting produces 13 individual comparisons and three group comparisons.

An actual dry run through the absolute shell wrapper from `/tmp` found the native task and four existing completed vanilla seeds, printed all 13 configurations and 52 commands, and left experiment directories unchanged. Shell syntax, Python compilation and whitespace checks pass.

The smoke campaign selected experiments **1, 4 and 11**, covering ±V splice, initial-TD splice and reactive true-CF ±V. All **12 configured 6k-step seed jobs completed** in one shared pool with `max_parallel=8`; logs show eight trainers started across the first two configurations before a job finished. As those jobs completed, true-CF seed jobs filled the freed slots. No vanilla training occurred.

Artifacts: [three-path smoke campaign](../results/lbf_15x15_score_sweep/15x15_4p_3f__3variants-beta-ramp-truecf__reward-norm__6k__4seeds__20261029T230117Z_gmdahi0h/).

| Experiment | Path | Episodes per seed | Scored episodes by seed | Mixer fit versions | Native CF steps, all seeds |
| --- | --- | ---: | --- | --- | ---: |
| 1 | ±V splice | 130 | 30, 29, 30, 30 | 1 each | 0 |
| 4 | Initial TD splice | 130 | 30, 29, 30, 30 | 1 each | 0 |
| 11 | True-CF ±V | 130 | 130, 130, 129, 130 | 0; no mixer | 311,205 |

Seed order is 1587/2398/2875/3370. The independent audit in `score_validation.json` checks manifests against planned beta/ramp/score/sign/mode settings, partial-win eligibility, finite targets, four agentwise CF score groups with 16 splice or three native samples, and every raw-credit identity within 1e-6. True-CF records report positive simulator work and no mixer/donor bank. All three individual and both selected group comparisons have aggregate/per-seed PNG and PDF exports; campaign and pool status are completed. These smoke results demonstrate execution, not improved learning. The full 3M campaign was not launched for validation.
