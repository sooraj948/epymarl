# Walkthrough 85: Level-aware MAPPO MACA and consolidated experiment history

## Major design choices

1. **Condition MAPPO's trajectory regressor on actual capabilities.** Append raw initial agent levels in occupancy-block order and raw initial food levels in initial row-major food-slot order to the existing initial/terminal food-coordinate context. This adds `n_agents + n_food` inputs without a new tuning parameter. Both shared and separate MAPPO adapters enable this representation.
2. **Keep capabilities factual during behavior replacement.** Agentwise donor splicing replaces only the original position/action occupancy block. All agent levels and initial food levels remain those of the factual episode, including the replaced agent's level. This asks about alternative behavior by the same capable agent; donor episodes cannot substitute a different strength.
3. **Retain initial food identities after collection.** Food levels are aligned to initial coordinates and survive collection and terminal food-slot compaction. Missing initial food slots have level zero. Existing absent coordinate slots remain `(-1,-1)`; food and agent levels are unnormalized native integers stored as float32 features.
4. **Keep this experiment focused.** The occupancy encoder, negated mean GAE teacher, signed normalization, loss-only eligibility, dynamic beta, uniform temporal injection, PPO settings, environment rewards and donor bank are unchanged. The critic already observes levels. Internal `occupancy_level_input` identifies the representation schema; MAPPO enables it automatically. QMIX and other historical pipelines keep their existing context unless explicitly configured in code.
5. **Version the scorer input and checkpoints.** MAPPO manifests identify `occupancy_food_coordinates_levels_v2`, context dimension and factual-level intervention semantics. Old MAPPO scorer checkpoints lack the new inputs and are rejected as incompatible. Legacy contexts without levels still load with unchanged dimensions, including QMIX's existing legacy-injection interpretation.
6. **Launch the requested eight-run experiment in one pool.** `scripts/run_maca_levels_suite.py` selects MACA MAPPO beta 0.1, four seeds per environment (1587, 2398, 2875, 3370), standard full-sight non-forced 8x8 3p2f and 10x10 3p2f, horizon 50. All eight jobs can run simultaneously. Budgets are 2M steps per 8x8 seed and 4M per 10x10 seed, 24M total; stock environment reward standardization is retained. Existing user-edited launchers are preserved.

This consolidates walkthroughs 81–85 under the five-walkthrough rule. Walkthrough 82 already includes walkthrough 81 and the earlier 78–80 history. The historical sections below retain earlier experiment choices and evidence; the level-aware change above supersedes their MAPPO context representation only. Original documents remain in Git at `98f8f569`, for example `git show 98f8f569:docs/walkthrough-83.md`. The original separate-network integration, installation and benchmarks remain in [walkthrough 77](walkthrough-77.md).

## New representation and validation

```text
input = concat(occupancy[A], ..., occupancy[N],
               initial_food_coordinates, terminal_remaining_food_coordinates,
               initial_agent_levels[A..N], initial_food_levels[initial slots])
context_dim = 4 * n_food + n_agents + n_food
input_dim = n_agents * grid_size**2 * action_dim + context_dim
```

For both requested tasks the context has 13 entries. Total scorer input sizes are 1,165 (8x8) and 1,813 (10x10), compared with the previous 1,160 and 1,808. The shared dimension helper in `src/maca/credit_pipelines.py` is used by `MACAAdapter` when creating the regressor. Context construction and factual/donor scoring use the same layout. Agent levels follow the original agent block order; equal-strength permutations do not invent identities for food.

Validation on 2026-10-27:

- All **74 repository tests pass**. New checks distinguish otherwise identical level assignments, preserve eaten-food levels and initial slot alignment, pad absent foods, validate native 8x8/10x10 dimensions, and verify the exact eight-job/24M-step command matrix. Real fitting tests assert that every scored splice retains the complete factual context. Existing shared/separate MAPPO and QMIX update/checkpoint tests still pass; old MAPPO representation loads are rejected.
- Both **6,000-step smoke runs completed** at seed 1587 under `results/level_suite/20261027T160453Z_1i_furhr/`. Each collected 130 episodes and fitted once. Applied credit was nonzero in 13 episodes on 8x8 3p2f and 21 on 10x10 3p2f. Both manifests record the new schema, 13-entry context and enabled level input. These verify execution and real credit application, not improved learning.
- The full dry run produces four seeds on each exact requested non-forced task, beta 0.1, 100 evaluation episodes every 50k steps, diagnostics every 10k and checkpoints every 100k. Logs have task-specific names so the shared pool cannot overwrite same-seed outputs across environments. Each trainer uses ten environment workers and one BLAS/OpenMP thread, using the existing bounded process-pool implementation.

```bash
../.TPCA/bin/python scripts/run_maca_levels_suite.py --dry-run
../.TPCA/bin/python scripts/run_maca_levels_suite.py --smoke
../.TPCA/bin/python scripts/run_maca_levels_suite.py --tmux
```

The full launcher starts a fresh `maca-levels-3p2f` window in the existing `epymarl-maca` tmux session. It prints a permanent console log and output under `results/level_suite/<unique-id>/`. The suite root holds `commands.json`, all eight trainer logs and a final `summary.json`; task subdirectories hold MACA manifests, donor banks, episode ledgers and checkpoints. Raw-return metrics continue under `results/sacred/`. The existing shared-suite launcher and its queued/running cohorts are not altered by this dedicated launcher.

Remaining limitations are unchanged: marginal occupancies omit load synchronization and action order; initial/terminal food context remains factual during splicing; negative mean GAE is a critic-relative residual; partial-success episodes remain ineligible by default; and regression targets are stored at collection. Adding levels repairs the demonstrated capability ambiguity without claiming causal credit or improved performance in advance.

## Shared MAPPO, normalization, reproducibility and plotting history (81–82)

### Reward processing and options

For team reward `r[t]`, actual episode length `T`, normalized signed credit `c[i]` and scheduled coefficient `b`:

```text
r_shaped[t,i] = r[t] + b * c[i] / T
```

| Choice | Moment source and update | Teacher transform | Policy/critic reward |
| --- | --- | --- | --- |
| `environment` (default) | Raw team rewards, once per batch, retaining upstream padding treatment | Current environment moments | `(r_shaped - mean_environment) / std_environment` |
| `shaped` | All agents' valid shaped rewards, pooled to one stream, once per batch | Previous shaped moments | `(r_shaped - mean_shaped_updated) / std_shaped_updated` |

Both use EPyMARL's existing `RunningMeanStd` initialization and variance convention. These are running statistics over accumulated batches, not independent per-batch standardizers. In shaped mode each valid agent-transition is a sample; common environment rewards are therefore represented once for every agent. This changes sample counts and excludes padded samples relative to the legacy mode, even before nonzero credit is available. A particular batch need not have exactly zero mean/unit variance under running statistics. Agent-specific rewards and advantages remain separate.

The `environment` choice keeps intrinsic credit out of the statistics directly, although changed policies can indirectly change collected environment rewards. Its shaped reward stream need not have unit variance. The `shaped` choice allows beta to influence both numerator and denominator and centers the pooled shaped stream. Neither convention is assumed empirically superior without the comparison.

The teacher averages the current critic's agent predictions and computes negative mean GAE without advantage standardization. Environment rewards are transformed into that teacher's chosen units before subtraction from values. The online critic is itself trained on shaped returns; there is no independent environment-only teacher critic. Critic parameters and teacher moments remain fixed throughout batch scoring. MACA preparation runs before the first critic update and its result is cached for all PPO epochs. The current batch's intrinsic credit is not fed recursively into its own teacher score.

Beta is the maximum coefficient of the existing dynamic schedule:

```text
b = beta * clip((recent_raw_return_mean + 0.01) / 0.35, 0, 1)
```

Only episodes with raw return <= 0 receive shaping by default; positive partial successes are also excluded. The existing mixer uses 16 donor samples, a total-episode readiness quota of 50, refitting every 100 episodes and 20 fitting epochs; `warmup_episodes=0` does not imply immediate credit. Donor counterfactuals splice occupancy features rather than replaying recorded actions through a simulator. Mixer fitting, donor draws and initialization use isolated RNG streams.

**Open experimental issue:** policy advantages remain EPyMARL five-step targets, whereas the teacher uses GAE with lambda 0.95. Terminal/bootstrap conventions are retained. Reward/advantage estimator differences from the historical custom trainer are not resolved here. The historical custom PPO standardized actor advantages; this EPyMARL configuration does not. Reward scaling alone therefore does not imply a particular conversion of beta between implementations.

Beta zero retains the exact stock-PPO bypass, including stock environment normalization. Positive-beta/zero-credit updates in the default environment mode also match stock shared PPO exactly. The new shaped mode intentionally uses its pooled valid-sample convention rather than claiming bitwise stock equivalence.

## Launchers and experiment matrices

Run commands from `/scratch/cluster/sooraj/epymarl-maca`. All wrappers select `../.TPCA/bin/python`, with `MACA_PYTHON` as an override; activation is not required. `--tmux` creates a fresh detached window in the **existing** `epymarl-maca` session and prints its window ID and persistent console log. Omit `--tmux` to run directly in a terminal or an already attached pane. Attach with `tmux attach -t epymarl-maca`.

```bash
# New post-shaping normalization: 8 jobs, 32M budgeted steps.
./run_maca_10x10_shaped_norm.sh --dry-run
./run_maca_10x10_shaped_norm.sh --tmux

# Existing environment-statistics 10x10 sweep: 12 jobs, 48M steps.
./run_maca_10x10.sh --tmux

# Original default comparison: 35 jobs, 86M steps.
./run_shared_suite.sh --tmux
```

The new wrapper is equivalent to:

```bash
./run_shared_suite.sh --tasks 10x10_3p3f --methods maca --betas 0.08 0.1 \
  --maca-reward-standardization shaped --tmux
```

The direct Sacred override is `maca.reward_standardization=shaped`, declared in both MACA algorithm YAMLs. `environment` preserves the earlier rule. The generic launcher supports `--tasks`, explicit `--methods mappo coma maca`, `--betas`, `--seeds` and `--max-parallel`. Explicit MACA selection enables selected betas on any selected supported task. Without selectors, the default cohort below is retained. No NaN, infinite, duplicate or negative beta values are accepted.

| Task, all full sight and horizon 50 | Default methods | Steps/run | Default jobs |
| --- | --- | ---: | ---: |
| `lbforaging:Foraging-8x8-2p-2f-coop-v3` | MAPPO, COMA, MACA 0.08/0.1/0.15 | 2M | 19 |
| `lbforaging:Foraging-8x8-3p-2f-v3` | MAPPO, COMA | 2M | 8 |
| `lbforaging:Foraging-10x10-3p-3f-v3` | MAPPO, COMA | 4M | 8 |

Seeds are 1587, 2398, 2875 and 3370. Only the first task's vanilla MAPPO omits already completed historical seed 1587. Both additional 10x10 launchers use **all four** seeds; earlier image exclusions were plotting choices. The new sweep uses beta 0.08 and 0.1; the existing 10x10 wrapper defaults to all three. Both larger tasks use standard LBF without forced cooperation, matching the requested codebase task variants. The README prescribes a 50-step horizon and supplies no task-specific MAPPO/COMA hyperparameters.

The original shared-suite proposal had 19/20/20 jobs, 59 total and 158M steps, with MACA on all tasks. That was narrowed before the full comparison to the 35-job default above. Concurrency briefly changed from eight to four during the seeding audit and was then restored to **eight**. Environments run sequentially; within a task, freed slots refill across methods/betas/seeds. Each trainer has ten environment workers; the default ceiling is eight trainers plus eighty workers, with one BLAS/OpenMP thread per trainer. Changing source does not alter a queue already loaded by a running launcher.

## Shared architecture, evaluation and runtime

Vanilla uses stock `mappo.yaml`; `maca_mappo.yaml` matches its algorithm settings except learner/name and MACA options. Shared actors use agent identity, and `cv_critic` appends an agent one-hot to centralized state, allowing different agent value predictions despite shared parameters. Hidden size is 128, learning rate 0.0003, entropy coefficient 0.001, PPO epochs 4, clipping 0.2, five-step returns, soft target tau 0.01, reward normalization on and return normalization off. Shared actor/critic implementations are unchanged. The base PPO learner now exposes a small normalization hook with the same default formula.

Stock COMA retains its YAML's shared recurrent actors, hidden size 64, entropy 0.001, ten-step returns, hard target updates every 200 updates and reward standardization. Its architecture is not forced to match MAPPO. Earlier separate/feedforward MAPPO configs and `run_maca_comparison.sh` remain available as documented in walkthrough 77.

Training is CPU, with summed common environment reward and ten fresh episodes per update. Evaluation samples 100 episodes every 50k training steps; diagnostics log every 10k; checkpoints save every 100k, including the usual initial save. Collected/logged returns and gating remain original environment rewards and exclude intrinsic shaping. `--smoke` uses the first selected seed, 6,000 steps per selected variant, ten evaluation episodes, 1,000-step diagnostics and no model saves.

**Evaluation correction:** the prescribed `soft_policies` selector always calls `Categorical.sample()` and ignores `test_mode`. `test_greedy=True` does not make it greedy; earlier chat/documentation descriptions were incorrect. It consumes policy RNG and advances the same runner's environment streams, so changing evaluation frequency can change subsequent training trajectories. The selector and fixed schedule are preserved.

## Output names, provenance and resume

Every invocation creates `results/shared_suite/<unique-id>/`, containing `commands.json`, `suite_status.json` and task directories. Task directories contain per-method/beta/seed `.log` files, `summary.json` with sampled resource usage, `models/` and MACA manifests/credit ledgers/donor banks in `maca/`. Shaped-normalization logs include names such as `maca_beta_0p1_shaped_norm_seed_2398.log`. Policy normalization diagnostics are `maca/policy_reward_mean`, `maca/policy_reward_std` and `maca/normalization_samples`. Manifests specify teacher units, moment source, timing, config, Git revision/status, package versions and device.

| Name/pattern | Meaning |
| --- | --- |
| `20261025T224414Z_wwvf5p9f` | Launch at 2026-10-25 22:44:14 UTC plus random collision-avoidance suffix |
| `8x8_2p2f_coop`, `8x8_3p2f`, `10x10_3p3f` | Grid size, player count (`p`), food count (`f`), optional forced-cooperation suffix |
| `mappo_seed_2398.log`, `coma_seed_3370.log` | Algorithm and seed |
| `maca_beta_0p08_seed_1587.log` | MACA beta 0.08 (`p` replaces decimal point), seed 1587 |
| `results/sacred/<algorithm>/<environment>/<number>/` | Observer run ID, **not seed**; `config.json` gives seed and suite label |
| `models/<method>_<suite>_seed<seed>_<environment>_<local-start-time>/<steps>/` | Checkpoint at that many total training environment steps |
| `maca/<method>_<suite>_seed<seed>_<environment>_<local-start-time>/` | Credit ledgers, random donor bank and manifest |

`100500/` means 100,500 environment steps, not episodes. Model-folder start times are local, while suite names ending in `Z` are UTC. Sacred metrics remain in `metrics.json` under the base-config algorithm folder; identify a cohort by its suite label and method-specific name. The plot index described below maps run IDs to seeds.

```bash
./run_shared_suite.sh --resume results/shared_suite/<unique-id> --tmux
./run_maca_10x10.sh --resume results/shared_suite/<unique-id> --tmux
./run_maca_10x10_shaped_norm.sh --resume results/shared_suite/<unique-id> --tmux
```

Resume requires the original seeds, selectors, beta list, mode and smoke setting; incompatible command manifests are rejected. Completed task groups are skipped. It is not individual checkpoint continuation: preserve/move an incomplete task directory aside before rerunning that group in full. Process groups are terminated on failure/cancellation. Checkpoints preserve models, optimizers, target critic, update counters, MACA buffers/mixer/RNG/teacher transform and reward moments, but not simulator state or exact rollout continuation. Legacy environment-mode checkpoints without the new mode field are accepted; cross-mode loading is rejected.

Implementation sandbox access to the existing tmux socket has been restricted (`Operation not permitted`). The host-side launcher works without an interactive attach; success requires a reported window/console log. Smoke completion does not imply full training has launched.

## Original seeding and reproducibility evidence

`src/main.py` calls the unchanged `src/maca/utils.py:set_seeds()`, byte-identical to `/scratch/cluster/sooraj/Unsupervised-Multi-agent-Credit-Assignment/maca/utils.py:43`. It seeds NumPy, CPU PyTorch and CUDA, sets cuDNN deterministic mode, disables benchmarking, requests deterministic operations with the original `warn_only=True` behavior and retains `CUBLAS_WORKSPACE_CONFIG`. Sacred's Python-RNG seeding remains. Worker `i` receives `seed+i` and resets continue its private environment RNG stream. There is no new hash-seed policy, reset reseeding, loading tie rule or environment patch.

Direct reference comparison matched NumPy/PyTorch draws and flags for all four seeds. Actual subprocess tests compare worker reset observations against directly seeded `1587+i` Gymma instances, confirm distinct workers and repeatable runner creation, and verify continuing rather than repeating reset streams.

```bash
../.TPCA/bin/python scripts/check_reproducibility.py
../.TPCA/bin/python scripts/check_reproducibility.py --seed 2398 --steps 6000 --max-parallel 4
```

The audit instruments the normal entrypoint without altering actions, seeds or updates. It hashes every training/evaluation batch (state, observations, availability, actions, rewards, termination and filled masks); actor/critic/target/old-actor parameters; optimizer states, reward moments and update counters; NumPy/PyTorch/Python RNG; MACA mixer parameters/buffers, isolated and shuffle RNGs, return history, fit version, credit scale and ledgers; and non-timing numerical metrics. Timestamps, paths and wall-clock timings are excluded. Comparisons are byte-exact, not tolerance based.

On 2026-10-25, all nine method/task pairs matched across 18 fresh-process runs at seed 1587 and 6,000 steps, max concurrency four, including real fitting/nonzero credit. Report and traces: `results/reproducibility/20261025T223624Z_ehog0bc6/report.json`. Wall time was about 64.9s. This verifies that tested CPU runtime, not all future full-budget trajectories, arbitrary operations under `warn_only`, simulator checkpoint continuation, historical custom-trainer trajectories or different hardware/dependency versions.

Two distinct native-LBF observations were investigated. First, blocked movement chains can genuinely overlap players; the adapter now preserves those valid observations, tested with a native three-player regression case. Second, a synthetic object-identity loading-order example initially appeared nondeterministic, but its foods were Manhattan distance two apart, which native spawning forbids. Native food neighborhoods are disjoint, so that example does not demonstrate nondeterminism in these tasks. The corrected report marks it unreachable; 300 native resets across the tasks had minimum food distance three and no overlapping loading neighborhoods. Neither investigation modified environment dynamics or original source code.

## Historical run transfer and plotting

Historical small-task MAPPO seed 1587 moved from:

```text
/scratch/cluster/sooraj/epymarl/results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/2
```

to Sacred run **8** in the new repository:

```text
/scratch/cluster/sooraj/epymarl-maca/results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/8
```

The five original files (`config.json`, `run.json`, `metrics.json`, `info.json`, `cout.txt`) were SHA-256 checked before/after moving. Three referenced shared Sacred source files were copied with hash verification. `import_provenance.json` records source/destination IDs, checksums, suite association and runtime. The old path is a relative symlink, not a duplicate. Original metadata, including `default_label`, remains untouched; plots include the run through explicit provenance. That run used CUDA/Python 3.8/PyTorch 2.4.1 versus the current CPU/Python 3.10/PyTorch 2.5.1. The 2M budget matches the original successful baseline.

The completed default suite is `results/shared_suite/20261025T224414Z_wwvf5p9f/`: 35 completed runs plus the historical import gives 36. The separate original 10x10 MACA sweep is `20261026T142720Z_d79nn6d3`. Scientific plots use original environment returns, with evaluation/training separate. Aggregate plots use means and sample SD (`ddof=1`) across seeds, not confidence intervals or within-episode variation. For each task/metric, linear interpolation uses 401 uniform points inside support observed by every included seed/method, without smoothing, leading-zero filling or endpoint extrapolation. Final-common-return summaries can precede nominal budgets. Per-seed plots use original observations, with unfinished curves explicitly marked and not extended.

```bash
../.TPCA/bin/python scripts/plot_shared_suite.py
# Optional --suite <directory> and --output <directory>
```

The exporter validates the exact original cohort: 36 unique completed runs, four seeds in each of nine method/task groups, excluding smoke/audit/separate-network runs. Output is `<suite>/plots/`:

| Artifact | Meaning |
| --- | --- |
| `all_environments_consolidated.png` | Three task columns, training/evaluation rows |
| `8x8_2p2f_coop_consolidated.png` | Full budget plus first-500k-step detail, all methods |
| `8x8_3p2f_consolidated.png`, `10x10_3p3f_consolidated.png` | MAPPO/COMA comparisons |
| `runs.csv` | Task/method/seed, Sacred ID/path, device and historical-import lookup |
| `returns_raw.csv`, `returns_mean_std.csv` | Individual observations and aligned aggregate data |
| `final_common_returns.csv`, `plot_metadata.json` | Last-common-step values and statistical/provenance conventions |

Original export generated PNG/PDF versions of four figures, and Matplotlib was added to requirements. PDFs in that suite's plot folder were subsequently removed at user request; later ad hoc plots generated PNGs only. Comparisons excluding 1587 remove it from **every** compared method; the prior exclusion was a plotting choice. Later requests included MACA-0.1/MAPPO comparisons with/without 1587, cross-seed variance (`sample_SD**2` of seed-mean returns, not logged within-episode variance), and per-seed evaluation figures. The latest grouping puts each seed in its own panel with methods as curves. Historical runtime differences are marked. The plotting tests verify interpolation support, mean/sample SD, duplicate-step handling and nonfinite rejection; overall/detail PNGs were visually inspected and source/cohort checksums/counts verified.

## Files and validation history

| File | Purpose |
| --- | --- |
| `src/config/algs/maca_mappo.yaml`, `maca_mappo_ns.yaml` | Default normalization option declaration; shared config otherwise matches stock MAPPO |
| `src/learners/ppo_learner.py` | Small overridable normalization hook, original default math |
| `src/learners/maca_ppo_learner.py` | Mode validation, deferred pooled update, cached per-agent rewards, diagnostics and checkpoint mode/moments |
| `src/modules/maca_adapter.py` | Shared/state-only critic support, teacher transform, native observation reconstruction, manifests and adapter checkpoint metadata |
| `scripts/run_shared_suite.py` and wrappers | Matrix/task/method/beta/mode selection, bounded pool, tmux forwarding, dry run/smoke/resume |
| `scripts/check_reproducibility.py`, `tests/test_seeding.py` | Fresh-process hashes and actual worker seed/reset validation |
| `scripts/plot_shared_suite.py`, `tests/test_result_plots.py` | Exact-cohort plots and statistical checks |

Validation chronology, preserving prior evidence:

| Work | Evidence |
| --- | --- |
| Initial shared integration, 2026-10-25 | 37 tests; zero-beta and positive-beta/zero-credit default-mode parameter equivalence, once-per-batch scoring, teacher units, padding/RNG isolation and normalized checkpoint round-trip |
| Initial smoke | Failed `20261025T220740Z_60g8j3eh` exposed the overlap rejection; after correction, `20261025T220921Z_aghnfg2r` completed all 15 method/task jobs at 6k steps, all MACA mixers fitted once/nonzero credit |
| Initial five-job resource samples | Task-group times 13.92s/14.72s/15.16s, peak PSS <=2.67 GiB; execution checks, not proof of learning/eight-job throughput |
| Scope/seeding refinement | 38 tests; nine exact audit pairs and direct helper checks described above; shell/whitespace checks passed |
| Plot export | Two plotting tests; 36 unique completed records/four seeds per group, checksum verification and visual inspection |
| Original 10x10 launcher | Nine launcher tests and smoke `20261026T142505Z_od3f8oap`: three betas, 130 episodes/run, one mixer fit and 14 nonzero-shaped episodes/run |
| New post-shaping option, 2026-10-26 | All 49 tests pass, including shared pooled moments, padding/termination exclusion, no environment double-update, previous teacher moments, per-agent targets, epoch caching, beta-zero bypass, invalid-option rejection and mode-safe checkpoints with exact next fixed-batch actor/critic/moment updates |
| New post-shaping smoke | `20261026T185137Z_f_ld4orn`: both beta 0.08/0.1 seed-1587 jobs completed 6k steps; each stored 130 episodes, fitted once and shaped 14 episodes; finite positive teacher scales and manifest timing/source verified |

The new full dry run selects exactly eight 4M-step jobs, 32M budgeted steps, with `_shaped_norm` names, the correct full-sight non-cooperative environment, and tmux forwarding of both beta list and mode. Shell/whitespace checks pass. Smoke runs establish execution and real credit application, not full-budget learning performance or a completed full training launch.

## Recurrent QMIX history (83; initial terminal default)

The terminal formulas in this historical section describe its initial implementation. The uniform-default update in the following section supersedes placement; explicit `last_step` remains supported.


1. **Use EPyMARL QMIX as the base learner.** Retain its Adam optimizer, double Q-learning, monotonic mixing network, replay capacity, batch size, exploration schedule, reward standardization and target-update rule. Stock `qmix.yaml` remains available. The new `qmix_lbf` baseline and both shaped variants share a 64-unit GRU, agent identity and previous-action input. Recurrence and previous action are explicit changes from the upstream EPyMARL feedforward preset, including for fully observable LBF.
2. **Implement both requested injection routes.** `maca_qmix_aux` keeps the team TD target on environment rewards and directly regularizes the actual action-selecting agent utilities against individual shaped Monte Carlo returns. `maca_qmix_sum` uses a single shared terminal bonus equal to the sum of individual credits and has no auxiliary loss. There is no separate prediction head or second critic.
3. **Score factual trajectories with mean target-network team Q for recorded actions.** Reset recurrent history at episode start and unroll observations/previous actions in order. Mix the selected utilities through the target QMIX mixer; average only valid pre-action steps. Exclude the final observation and padding. Higher Q is better; this replaces negative mean GAE as the regression label. Scoring is detached and uses the existing target networks, with no extra target-update schedule.
4. **Reuse the existing credit mechanism.** Keep state-action occupancy signatures, food-goal context, trajectory-score regression, uniform-random donor bank, agentwise occupancy splicing, signed credit normalization, loss-only eligibility and dynamic beta. Counterfactuals are evaluated by the learned trajectory regressor; they are not fabricated recurrent inputs to the QMIX scorer and are not simulator rollouts.
5. **Compute credit once at collection.** Prepare each new complete training episode before replay insertion, store its applied individual credits as episode constants, and retain original environment rewards. Replay sampling never refits MACA, recomputes credit, advances episode counters or changes beta. Evaluation bypasses this preparation. Regression labels also remain fixed at collection, including across target-network versions.
6. **Start with terminal credit and finite-episode auxiliary returns.** Add each bonus once at the last actual transition. The auxiliary return has no bootstrap, including at the configured horizon. This avoids a separate one-step TD estimator for the trajectory-dependent reward. Inputs remain causal local histories; an RNN is not a guarantee that they identify the globally determined credit.
7. **Use one common environment-reward scale.** Retain the stock replay reward normalizer, updated once per learner batch from original rewards. Its padding convention is unchanged. Convert bonuses with the same current standard deviation, without subtracting the reward mean from a bonus. Do not fit moments to shaped rewards or independently normalize agents. Replayed bonuses remain fixed in raw units; their normalized values follow the current replay moments.
8. **Keep the auxiliary objective narrow and inspectable.** Only episodes with nonzero applied individual credit enter the auxiliary loss; otherwise there is no additional return-regression objective. Average over their valid agent-transitions, with `auxiliary_weight=1.0` by default. `maca.beta=0` bypasses the adapter and produces exactly the same tested parameter updates as stock QMIX with the same recurrent architecture.
9. **Persist learner and shaping state.** Save target agent/mixer weights, optimizer, reward moments, target-update counters, credit regressor, donor/episode buffers and isolated shaping RNG. Checkpoint configuration includes architecture, environment, optimizer settings and shaping mode; incompatible loads are rejected. Environment state, full policy replay and global sampling RNG are not saved, so this is not an exact simulator-resume facility.

## Prescribed parameters and deliberate differences

The source is the repository's `default.yaml` plus `qmix.yaml`, matching the
[upstream QMIX preset](https://github.com/uoe-agents/epymarl/blob/main/src/config/algs/qmix.yaml).
The target interval is **200 learner updates in the actual EPyMARL implementation**,
despite the older YAML comment describing episodes. No task-specific tuning is added.

| Setting | All three new variants |
| --- | --- |
| Optimizer / learning rate | Adam / 0.0005 |
| Discount / gradient clipping | 0.99 / norm 10 |
| Shared utility network | Linear-ReLU, GRUCell(64), action-value output |
| Utility inputs | Native observation, previous action one-hot, agent identity |
| Mixing network | Monotonic QMIX; embedding 32; two hypernetwork layers, width 64 |
| Replay / training batch | 5,000 complete episodes / 32 episodes |
| Collection | One environment, one new episode per loop; one update once replay is ready |
| Exploration | Epsilon 1.0 to 0.05 over 50,000 environment steps |
| Evaluation epsilon | 0.0, greedy action selection |
| Target updates | Hard copy every 200 learner updates |
| Rewards / returns | Environment reward standardization on / return standardization off |
| MACA defaults | Max beta 0.1, threshold -0.01, ramp 0.35, 16 donors, fit every 100 collected episodes, 20 fitting epochs |
| Auxiliary coefficient | 1.0, applied only in `individual_aux` mode |

The dynamic coefficient uses the established last-100-episode raw return average:

```text
effective_beta = beta * clip((recent_return_mean + 0.01) / 0.35, 0, 1)
stored_credit[i] = effective_beta * normalized_signed_credit[i]
```

MACA readiness still requires 50 total stored episodes and a fitting boundary.
With the default zero-based 100-episode fit frequency, the first fit occurs on
episode index 100, after collecting 101 episodes. Positive partial returns are
ineligible unless `shape_wins=True`. `warmup_episodes=0` does not bypass readiness.

## Objectives

Let `u[i,t]` be the actual agent utility for its recorded action, `c[i]` the
stored applied credit, `T` the episode length, and `mu`, `sigma` the current
shared environment-reward moments. The factual trajectory label is:

```text
score(episode) = mean_t Q_tot_target(state[t], history[t], recorded_joint_action[t])
```

Individual auxiliary mode uses:

```text
r_norm[t] = (r_environment[t] - mu) / sigma
r_individual[i,t] = r_norm[t] + 1[t == T-1] * c[i] / sigma
G[i,t] = sum_{k=t}^{T-1} gamma^(k-t) * r_individual[i,k]
L_aux = mean_over_active_valid_agent_transitions (u[i,t] - stop_gradient(G[i,t]))^2
L_total = L_QMIX(environment rewards) + auxiliary_weight * L_aux
```

The auxiliary gradients reach the same shared recurrent utility network used for
greedy actions. They do not directly reach the mixing network. The team TD loss
still trains both utilities and mixer. Averaging instead of summing auxiliary
losses prevents the coefficient from automatically increasing with agent count.
These are behavior-policy trajectory returns used as a regularizer, not an
independently justified Bellman target for an agent's QMIX utility.

Summed mode uses:

```text
r_team[t] = r_norm[t] + 1[t == T-1] * sum_i c[i] / sigma
L_total = L_QMIX(r_team)
```

Use a sum, not an agent average, for this requested experiment. Positive and
negative credits can cancel. Logs include both signed sum and absolute credit
sum; the per-episode ledger retains every individual credit. Summing retains
trajectory dependence, and terminal placement does not establish a Markov reward
function or policy-invariance guarantee.

## Scorer timing and experimental limits

The teacher is the lagged QMIX target pair, not an independent environment-only
critic. Both auxiliary utility training and summed reward shaping can influence
subsequent teacher snapshots. Factual scoring itself uses `no_grad` and cannot
backpropagate through credit generation.

Before the first target refresh, scores come from the initial target network.
With replay batch 32 and hard refresh every 200 learner updates, this persists
through roughly the first 231 collected episodes. The current implementation
does not add a teacher warmup rule or relabel the old regression records. Fits
therefore mix labels from different network versions and reward scales. These
are explicit initial experimental choices, not evidence of calibrated scores.

Individual targets can conflict with the utility ordering preferred by the team
loss. The monotonic mixer architecture remains in place, but fitting arbitrary
individual returns need not improve team behavior. Summed bonuses can instead
lose their individual discrimination through cancellation. Compare both with
the matched baseline using original environment returns. The smoke runs below
establish execution and credit application, not learning improvement.

## Files and launch commands

| File | Responsibility |
| --- | --- |
| `src/config/algs/qmix_lbf.yaml` | Recurrent matched baseline |
| `src/config/algs/maca_qmix_aux.yaml` | Individual utility regularization |
| `src/config/algs/maca_qmix_sum.yaml` | Summed shared bonus |
| `src/learners/qmix_lbf_learner.py` | Terminal rewards, Monte Carlo targets, auxiliary loss, checkpoints |
| `src/modules/qmix_maca_adapter.py` | Recurrent Q scoring and collection-time MACA |
| `src/learners/q_learner.py` | Default-preserving reward and auxiliary-loss hooks |
| `src/modules/maca_adapter.py` | Shared environment validation, donor construction and persistence |
| `src/maca/credit_pipelines.py` | Optional externally supplied factual score |
| `src/run.py` | Learner scheme extension and pre-insertion episode preparation |
| `scripts/run_qmix_suite.py`, `run_qmix_suite.sh` | Bounded comparison launcher |
| `tests/test_qmix_lbf.py` | Behavioral, numerical, replay and checkpoint checks |

From the repository root:

```bash
# Review commands without launching training.
./run_qmix_suite.sh --dry-run

# Short three-variant execution check on the small cooperative task.
./run_qmix_suite.sh --smoke --tasks 8x8_2p2f_coop --max-parallel 3

# Full selected-task comparison, in a new window of the existing tmux session.
./run_qmix_suite.sh --tasks 10x10_3p3f --tmux

# Direct individual-regularization run; all full budgets are opt-in launches.
../.TPCA/bin/python src/main.py --config=maca_qmix_aux --env-config=gymma with \
  env_args.key=lbforaging:Foraging-8x8-2p-2f-coop-v3 env_args.time_limit=50 \
  seed=1587 use_cuda=False t_max=2000000
```

The default suite is 36 jobs: three methods, four seeds (1587, 2398, 2875,
3370), and the three existing full-sight, horizon-50 tasks. The two 8x8 tasks
use 2M steps each; the 10x10 task uses 4M, totaling 96M budgeted steps.
Task groups run sequentially, with at most eight trainers at once. All four
seeds are included for the new QMIX baseline. Larger tasks retain standard LBF
without forced cooperation. `--methods`, `--tasks`, `--seeds`, `--beta` and
`--max-parallel` select a smaller comparison. The wrapper uses `../.TPCA/bin/python`
or `MACA_PYTHON`, without requiring shell activation.

Results go under `results/qmix_suite/<run>/`: command manifests, task summaries,
console logs, models, MACA manifests, donor banks and episode credit ledgers.
Sacred continues to store raw environment-return metrics under `results/sacred/`.

## Validation performed

- **66 tests pass** across the repository, including 17 new QMIX tests. They cover prescribed settings, matched architectures, exact baseline/beta-zero updates, taken-action recurrent scoring, padding exclusion, terminal placement, finite returns, active-only auxiliary gradients, summed-credit cancellation, common normalization, replay immutability, RNG isolation, target refreshes, incompatible checkpoint rejection and an identical next fixed-batch update after checkpoint restoration. Existing MAPPO checks pass.
- **Nine 6k-step jobs pass:** every method on every supported task, seed 1587. The small cooperative task applied nonzero credit to 21 episodes in each shaped run; the three-agent 8x8 task applied it to 17 auxiliary / 18 summed episodes; the 10x10 task applied it to 13 / 14 episodes. Each shaped run performed one real regressor fit. These short runs precede the first target refresh.
- **Two 16k-step jobs pass:** individual and summed modes on the small cooperative task. Each collected 321 episodes, fitted three times, applied nonzero credit to 218 episodes, and recorded both initial and update-200 target versions. Model saving was exercised. The unit tests verify the exact checkpoint continuation contract.
- Shell syntax and Git whitespace checks pass. Full-budget training was not launched.

Evidence directories are `results/qmix_suite/20261026T211909Z_s7_bc0v8`
(small task), `results/qmix_suite/20261026T212043Z_bp_1mb9e` (larger tasks),
and `results/qmix_suite/target_refresh_smoke_l2rz8c28` (longer target-refresh checks).

## QMIX uniform-default update (84)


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
