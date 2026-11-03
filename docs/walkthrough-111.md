# Implementation plan: checkpoint gradient alignment and credit ablations

## Major design choices

1. Implement a standalone checkpoint analysis in this EPyMARL fork. Reuse complete episode collection, controller forwards, MACA scoring/injection, and PPO target/loss formulas. Analysis never calls a learner training method or updates an optimizer, critic, mixer, reward moments, or shaping history.
2. Use a **separate frozen vanilla critic** for environmental advantages. Prepare one 500k-step vanilla critic for full-sight 8×8 2p2f cooperative, seed 1587, unless an exactly matching artifact exists. Reuse the running full-sight 15×15 4p3f vanilla run's final `teacher.th`; its current launcher requests **3M**, not 500k, steps. Record the actual budget. Reuse these task-specific baseline critics across shaped-policy seeds.
3. Separate the requested Monte Carlo mechanism measurement from the implementation's n-step PPO measurement. Primary MC shaped/environmental advantages share the vanilla baseline, so their difference isolates injected rewards. The PPO diagnostic uses the saved shaped critic for the shaped objective and the independent vanilla critic for the environmental objective. Never label original rewards passed through the shaped critic as an environmental reference.
4. Treat positive alignment as evidence of a locally helpful direction, conditional on a reliable reference. Establish learning acceleration through matched learning curves/AUC in the ablations; cosine alone cannot establish it.
5. Use the best recorded settings **per task**, superseding the briefly discussed common beta .065. The inspected best comparisons identify 8×8 negative-mean-GAE splice at **beta .08**, and 15×15 sign-switch mean-V splice at **beta .05**. Preserve their score, representation, eligibility, ramp and normalization settings. The .065 cumulative-value setting is a narrower comparison, not the overall winner in the inspected comparisons. Pin selection provenance and validate candidates on common AUC support before execution.
6. Direct-score ablation means one factual trajectory score broadcast to every agent, with no CF subtraction. Historical applied-reward calibration gives **direct beta .0387097471 for 15×15**, down from .05, and **.08 for 8×8**, unchanged because reducing it would worsen magnitude matching. Shuffled-CF ablation permutes the existing per-agent credits within each episode and keeps beta **.08 / .05**. Keep the CF normalization path as a shadow computation in the direct arm so its new magnitude is not canceled by a separately adapting direct-score normalizer.
7. Preserve all current defaults and checkpoint formats. Existing saves retain only the latest checkpoint, so early snapshots may be unavailable. Analyze available artifacts honestly; add optional retention for future runs without restarting shaped training for this analysis.

This is a plan, not an implemented analysis or launched experiment. Inspection used fork commit `0ba72bd` and the existing dirty working tree on 2026-11-03. Unrelated edits, ongoing trainers, result paths and historical artifacts must remain intact. Implementation and operational entry points belong in this fork, not the historical MACA repository.

## Inspected implementation and exact integration points

| Responsibility | Existing code | Consequence for the plan |
| --- | --- | --- |
| Actor objective | `src/learners/ppo_learner.py`: `PPOLearner.train` | Masked mean clipped surrogate plus entropy; global actor gradient clipping followed by Adam. No policy-advantage standardization. |
| Policy advantages | `PPOLearner.nstep_returns`, `train_critic_sequential` | Five-step targets by default; residual against current critic. Training updates the critic and recomputes advantages each PPO epoch. Extract pure computations; never invoke `train_critic_sequential` in analysis. |
| Shaped reward preparation | `src/learners/maca_ppo_learner.py`: `MACAPPOLearner.train_critic_sequential`, `_standardise_rewards` | Cache shaped rewards once per rollout batch. Environment/shaped normalization modes differ and must be recorded. |
| Episode conversion and injection | `src/modules/maca_adapter.py`: `MACAAdapter.prepare` | Converts `EpisodeBatch` to native states/trajectories, maintains running return/beta, calls pipeline, uniformly spreads credits. This method mutates state and writes logs; add a read-only inference path. |
| Teacher values and scores | `EPyMARLScorer.values`, `trajectory_score`, `advantage_score` | Teacher averages centralized per-agent values for scoring. Supports negative mean GAE, signed V, initial TD and cumulative-value scores. These are not the PPO policy advantage estimator. |
| Credits and scaling | `src/maca/credit_pipelines.py`: `CreditPipeline.process`, `target`, `_normalize`, `shaping_eligible` | Factual minus mean CF score; EMA max-absolute scaling and clipping. `process` also fits/stores episodes and updates state, so inference must suppress those operations. |
| Reward spreading | `src/maca/shaper.py`: `CounterfactualRewardShaper.spread_reward` | Reuse existing uniform temporal spreading and beta application. |
| Actor/recurrent state | `src/controllers/basic_controller.py`: `BasicMAC.forward`, `init_hidden`; controller registry's `non_shared_mac` | Preserve action masks, IDs, previous-action inputs where supported, parameter sharing and full recurrent histories. |
| Sampling and boundaries | `src/runners/parallel_runner.py`: `ParallelRunner.run`, `env_worker`; `src/envs/gymma.py`: `GymmaWrapper.step` | Collect complete episodes plus final observation. `soft_policies` samples categorically; preserve this distribution. Audit truncation preservation because workers combine terminated/truncated. |
| Teacher artifacts | `src/learners/teacher_checkpoint.py`: `save_teacher`, `load_teacher`, `metadata` | `teacher.th` contains weights, reward moments and metadata. Existing loader requires equal seeds; analysis must allow a declared fixed vanilla seed across actor seeds while retaining architectural/task validation. |
| Saved shaping state | `MACAPPOLearner.save_models/load_models`; `MACAAdapter.state_dict/load_state_dict` | `maca_state.th` contains target critic, moments, buffer, donors, mixer, RNG and scheduler history. Use an analysis loader without optimizer restoration. |
| Retention/output conventions | `src/run.py`: `save_checkpoint`; `src/utils/checkpointing.py`: `save_latest_checkpoint`; `scripts/experiment_paths.py` | Latest-only pruning is current behavior. Use descriptive output directories, `resolve_result_path` for historical paths, and manifests for identities. |

`scripts/diagnose_epymarl_reward_effect.py` already differentiates same-batch PPO objectives. Reuse its verified algebra where appropriate, but its same-shaped-critic environmental counterfactual is **not** the requested independent environmental reference.

## Experiment 1: gradient analysis

### Checkpoint and critic inventory

Build an explicit task/checkpoint manifest from selected campaign manifests and Sacred configurations; inspect filenames and metadata before loading tensors. Do not recursively scan all result trees. Record actor seed, task, exact environment steps, actor/critic architecture, complete file paths/hashes, shaping state, score variant, reward moments and teacher dependency. Reject incompatible or incomplete artifacts rather than creating an untrained mixer or substituting another critic.

Target initialization/very early, early learning, first reliable successes, middle, late and converged stages. Use saved evaluation histories to annotate success onset, without selecting snapshots by their measured cosine. Retain a fixed training-step grid for cross-seed plots; use phase-selected points as supplementary annotations. Report absent stages and the actual available step coverage. Do not recreate step-zero actors from a seed or present the first post-update checkpoint as initialization. If only final checkpoints survive, the first deliverable supports final-checkpoint analysis and explicitly reports that the requested time course is unavailable.

An optional future `checkpoint_retention=latest|all` flag defaults to `latest`, preserving atomic save-before-prune behavior. A separate optional initial save can capture true step zero. Neither option restores deleted history or changes a running process's configuration.

For 8×8, a separate preparation command should train vanilla shared recurrent MAPPO for 500k **environment steps**, with original rewards, matching the actor architecture/task, and export final `teacher.th`. Train only if an identical completed teacher is absent. This preparation is separate from analysis and from the ablation policy budgets. For 15×15, consume the existing final teacher and `teacher_source.json` only once complete; never read a partially written checkpoint. Do not restart its vanilla run. Critic metadata must include its actual source step, seed, reward moments and task. The running critic is the environmental baseline; it does not replace the selected method's online shaping teacher during ablation training.

### Reward units, reference advantages and estimands

Collect original team rewards with the recorded sum scalarization. Primary reference returns use raw environmental units:

\[
G_t^{env}=\sum_{k=t}^{T-1}\gamma^{k-t}r_k^{env},\qquad
A_{i,t}^{env,MC}=G_t^{env}-B_i(s_t,t).
\]

`B_i` is a detached output of the frozen vanilla critic, using each agent's centralized value head where present. The checkpoint convention may be agent-conditioned; do not silently average it just because the shaping teacher does. A baseline trained under another policy remains a valid action-independent baseline, though its accuracy can affect variance severely.

If the teacher was trained on standardized rewards `z=(r-mu)/sigma`, do not subtract its value directly from raw returns. Use the raw-unit baseline convention `B_i = sigma*V_i^z + mu*H_t`, where `H_t=sum_{j=0}^{L-t-1} gamma^j` and **L is the fixed task time limit**, known before choosing the current action. Never use the realized future stopping time T to form a baseline: that could make it action-dependent and bias the estimate. The fixed-horizon affine correction is a declared baseline convention, not an exact inverse of stopped-episode standardized value predictions. It remains a valid action-independent variance-reduction baseline. Raw MC returns themselves still stop at actual T. Record/test the convention and evaluate reference reliability rather than claiming exact current-policy value calibration. Return-normalized teachers require their saved inverse transform; reject them initially rather than guess.

Let `r_shaped = r_env + r_intrinsic` be the actual pre-policy-normalization rewards produced by the checkpoint's inference shaping path, including its eligibility, beta, scale, clipping and temporal spreading. Define primary

\[
A_{i,t}^{shaped,MC}=G_{i,t}^{shaped}-B_i(s_t,t),\quad
\Delta A_{i,t}^{MC}=G_{i,t}^{shaped}-G_t^{env}.
\]

The common baseline cancels, making this a reward-only mechanism measurement. Use unstandardized advantages for the raw score-function gradient; detach all returns, scores and advantages. Do not differentiate through the teacher, mixer, reward construction or sampled counterfactuals.

For `N` trajectories define `g(A)=N^{-1} sum_e sum_{i,t valid} grad(log pi(a|h))*A`. This episode-mean, time-sum convention matches the requested expression and preserves linearity. Compute `g_env` on the independent large reference batch; compute `g_delta` on the smaller intrinsic batch. On the intrinsic batch also compute paired `g(A_shaped)` and `g(A_env)` for the linearity check. Do not subtract gradients estimated from different batches for this check. Flatten unique joint actor parameters once; shared parameters must not be counted once per agent.

The requested formula omits an outer `gamma^t`. Keep that convention for the primary analysis and label it. If interpreting gradients as those of a start-state discounted-return objective, expose an optional `time_weight=discounted` diagnostic applying `gamma^t` to **both** gradients; do not mix conventions.

### Sampling, frozen inference and reproducibility

- Defaults: 4,000 reference episodes and 1,000 intrinsic episodes per checkpoint/actor seed, configurable within/beyond the proposed 2,000–5,000 and 500–2,000 ranges. Reference and intrinsic pools have independent environment/action/CF random streams. Do not balance or filter trajectories by success: that changes the on-policy expectation.
- Keep the joint policy fixed for collection and differentiation. Collect under `no_grad`, then replay for actor gradients with autograd enabled. Here “frozen actor” means no parameter changes; its parameters must still permit differentiation. Critics/mixer are in eval mode with gradients disabled.
- Extend the existing conversion/scoring path with explicit read-only inference. Keep buffer, mixer weights/BatchNorm statistics, fit version, running scale, score-std divisor, reward moments, return window and beta schedule fixed at checkpoint values. Advance only a local, separately seeded inference RNG for CF/donor samples. Freeze readiness/eligibility rules; an unready early mixer yields zero shaping, not an analysis-time refit.
- Do not call mutating `prepare`/`process` and restore afterward as a substitute for a controlled inference path. Reuse pure scoring, masks, state conversion and spreading helpers. Log new analysis ledgers only in the analysis output directory.
- Preserve stochastic on-policy categorical sampling; deterministic greedy evaluation is a separate performance measure if requested. Prevent selector/test-mode overrides from changing the differentiated distribution. Keep the recorded training step distinct from an analysis rollout counter.
- Reuse filled/termination masks; include every real terminal transition once and exclude padded and final-observation-only actions. Save terminated and truncated separately in an analysis-only sidecar if the runner loses this distinction; defaults for training remain unchanged.
- For primary finite-horizon MC, a completed environment time limit ends the stated return sum with zero tail. A collector interruption is incomplete data and must be rejected. The supplementary PPO diagnostic follows the existing time-limit bootstrap and `add_value_last_step` convention instead; validate wrapper-to-runner behavior with real boundary fixtures.
- Replay whole recurrent episodes from zero hidden state, preserving history and availability. Minibatch by episode, never randomly by timestep. Do not detach hidden state within an episode, since that would change recurrent gradients. If truncated backpropagation becomes necessary, make it a separately labeled approximation.
- Seed Python, NumPy, Torch, worker environments, categorical sampling, CF/donor sampling and bootstrap/split RNG independently from a recorded master seed. Deterministic seeds derive from task, source actor seed, checkpoint step and stream name. Save exact per-episode seeds and package/device versions.

### Reference reliability and PPO comparison

Split the reference episodes into two disjoint equal halves using a recorded random split. Compute `C_self=cos(g_env_half1,g_env_half2)`; use their combined episode-weighted gradient as the main reference. Log both half norms/counts. Add repeated disjoint-half splits for stability estimates without treating those splits as independent training seeds. At early checkpoints with no successes, report that fact alongside cosine and reference reliability rather than asserting the true environmental gradient is zero.

Supplementary PPO measurements use a pure target/residual helper extracted from `train_critic_sequential` and the exact surrogate reduction in `PPOLearner.train`. Evaluate shaped n-step advantages with saved shaped current/target critics and environmental n-step advantages with independent frozen vanilla values. Transform environmental targets and baseline into the same frozen **policy reward coordinates** as shaped targets, including finite-horizon mean shifts, so units are comparable. Keep shaped-mode and environment-mode reward normalization explicit. Report that different critics add baseline/estimator differences beyond the primary pure intrinsic signal.

Use fresh on-policy rollout log probabilities as detached old probabilities; at the frozen checkpoint `ratio=1`, so **PPO clipping is inactive**. Do not manufacture clipping by using an unrelated old checkpoint. Report these separately:

1. Primary raw MC `cos(g_env_MC,g_delta_MC)` and total shaped MC gradient alignment.
2. PPO n-step surrogate difference `g_delta_PPO=g_shaped_PPO-g_env_PPO`, and its alignment with `g_env_MC`; also report within-PPO environmental alignment.
3. Effective actor-direction difference after the learner's entropy term and global norm clipping: `clip(g_shaped_total)-clip(g_env_total)`, compared with `g_env_MC`. Clip each accumulated full gradient with the same reduction as the learner, not individual analysis minibatches and not the difference vector alone. Entropy cancels before clipping but need not cancel after clipping.

Use ascent directions consistently (negative of the implementation's loss gradients). For PPO reduction, weight minibatches by their valid agent-transition counts to reproduce the learner's masked mean. The primary raw estimate instead divides by episodes. Log reductions and unscaled norms. These are frozen, epoch-one diagnostics; they cannot reconstruct later epochs with changed critics/policies or the actual Adam parameter displacement without performing updates. No optimizer steps are permitted.

### Memory, uncertainty and exports

Compute score-function gradients with `torch.autograd.grad`. Accumulate detached parameter-shaped tensors on CPU in float64 and release each episode minibatch's graph. Keep no collection graphs, no per-episode gradient archive by default, and no whole-dataset GPU tensor. Fixed episode-block gradient sums/counts may be stored for sampling uncertainty and repeated reference splits. Recompute graphs for separate objectives as needed. Verify minibatch-size invariance.

Compute dot products and norms in float64. Use a recorded absolute numerical guard (initial default `1e-12`, configurable for precision studies), plus explicit finite checks. If either norm is too small, save cosine as NaN/undefined with a status reason, never zero. Report exact-zero shaping separately from numerical-smallness and sampling-noise concerns; a finite norm alone does not establish statistical reliability.

Write:

- `manifest.json`: fully resolved configuration, source and teacher hashes, selected methods, seeds, parameter ordering, units, estimators, masks, baseline conversion, normalization policy, devices, git revision/dirty status and unavailable stages.
- `alignment.csv`: one row per task/checkpoint/actor seed/gradient definition, including actual training steps, cosine, dot product, both norms, self-alignment, both reference-half norms, total shaped alignment, status, requested/completed trajectory counts, successful episodes, stochastic success rate and raw mean environmental return for **each** pool. Include eligible/scored counts and beta/scale statistics.
- `reference_splits.csv`, `episode_metrics.csv`, optional block-gradient sums/counts, plus `aggregate.csv` and `validation.json`. Preserve per-seed data and valid/undefined seed counts in every aggregation.
- `figures/alignment_vs_steps.{pdf,png}`: mean primary cosine and 95% seed-bootstrap CI, zero line, per-seed points/curves and distinguishable PPO overlays or panels.
- `figures/reference_reliability.{pdf,png}`: self-alignment over actual training steps, with half-batch counts and undefined points visible.
- `figures/alignment_vs_success.{pdf,png}`: per-seed alignment versus stochastic environmental success, colored by stage with an early-training panel. Success means cleared food board, with explicit numerical-return fallback only when board data are unavailable; partial collections are not full successes.

Bootstrap whole training seeds, preserving each seed's trajectory through checkpoints; do not count episodes/checkpoints/splits as independent seeds. With one seed, show sampling uncertainty separately and omit cross-seed CIs. Do not interpolate across unavailable training stages or bridge undefined cosines. For comparable grids use only matched actual checkpoints or declare bins/coverage explicitly. Use vector PDF, high-resolution PNG, consistent typography, accessible colors and figures generated directly from saved CSVs. Cache/resume only complete task/checkpoint/seed results with identical source hashes and full analysis configuration.

## Experiment 2: factual score and shuffled-credit ablations

### Pin the control separately for each task

| Task | Inspected recorded control | Beta cap | Ramp | Selection source |
| --- | --- | ---: | ---: | --- |
| `lbforaging:Foraging-8x8-2p-2f-coop-v3` | Splice negative mean GAE; original no-level representation, failure-only shaping, environment normalization | .08 | .35 | Walkthrough 98 selection metadata; Sacred MACA runs 13–16 |
| `lbforaging:Foraging-15x15-4p-3f-v3` | Splice mean V, trajectory-return sign switch, level inputs, nonperfect shaping, environment normalization | .05 | .35 | Walkthrough 103 `best_signed_v`; Sacred MACA runs 81, 83, 84, 88 |

Both use threshold -.01 and four matched seeds `1587,2398,2875,3370`; copy all remaining settings from their authoritative configs/manifests. The temporary comparison limited to cumulative-value cohorts is not an overall score-variant ranking. Revalidate best-of-available selection using existing common-support evaluation AUC logic and record/pin the candidate set before running ablations. If a newer complete compatible cohort wins, update both calibration and method identity before launching; never silently change the control during a campaign. Selection on these same seeds is exploratory.

Use four arms per task: existing matched vanilla, original CF control, common factual score, and shuffled CF. Reuse complete exactly matching vanilla/CF results; train only missing ablation conditions. Use the original policy-step budgets (2M for 8×8, 3M for 15×15) and evaluation settings. Any change needed to reproduce a historical representation requires explicit compatibility support, not silently enabling current level features. The running 15×15 vanilla teacher is only the gradient reference, unless an explicitly distinct frozen-teacher training comparison is selected later.

### Common factual score and beta calibration

For each eligible episode, replace `c_i = S_factual - mean(S_cf_i)` by `d_i=S_factual` for every agent. Preserve score definition/sign, factual scorer source, warmup/readiness/eligibility and temporal injection. For a mixer control, use its **predicted factual score**, just as that control does; using the exact teacher would change two factors. For a native true-CF control, use its direct factual teacher score. Keep all scores/gradients detached. This is different from the historical `action-replay-direct-score` option, which still subtracts CF scores.

Retain the original CF computation in a shadow branch for the direct arm: update the CF running normalization scale exactly once as usual, then compute direct input `d_norm=clip(S_factual/M_CF)` using that **same** scale and clip limits, without a second normalizer update. This preserves source, gating and normalization semantics and avoids changing readiness by removing donors/mixer fitting. It does retain CF simulation/scoring cost; this experiment isolates reward information, not compute savings.

Calibrate from a fixed, hashed set of the selected control's historical scored episodes, pooled across the four seeds and their training histories. For episode e and agent i compute per-transition standardized intrinsic increments at **unit beta cap**:

\[
u_{e,i}^{CF}=f_e\,c_{e,i}^{norm}/(T_e\sigma_e),\quad
u_{e,i}^{direct}=f_e\,d_e^{norm}/(T_e\sigma_e),\quad
k=\frac{RMS(u^{CF})}{RMS(u^{direct})},\quad
\beta_{direct}=\beta_{best}\min(1,k).
\]

Here `f_e=effective_weight/beta_best` is the existing performance-ramp fraction, `T_e` is episode length and sigma is the control's saved policy reward standard deviation. Use sigma=1 without reward normalization. Within each seed weight squared increments by real transition count, then average the four seed mean squares equally before taking the ratio. Use a common eligible/scored episode set; ineligible zeros cancel from the within-seed ratio, but record counts/coverage. Include all scored episodes even when `f_e=0`; do not select only high-score or successful episodes.

This matches the magnitude of injected, normalized rewards rather than raw score units. It does not guarantee gradient-norm equality or continued magnitude matching after policies diverge. Log actual reward RMS ratios, clipping rates and signed means throughout training. Freeze the chosen beta for the whole campaign; do not add online beta feedback. If direct RMS is zero/nonfinite, fail calibration; if CF RMS is zero, report the lack of a measurable calibration signal. If k>1, retaining the original cap implements the requested reduction-only policy and must be flagged as unmatched magnitude.

Calibration results and source hashes are recorded below; implementation must reproduce them before using them as launcher defaults. These are historical scale matches, not performance-tuned beta optima.

The read-only ledger audit performed for this plan gives:

| Task | CF beta | RMS ratio k | Direct beta cap | Interpretation |
| --- | ---: | ---: | ---: | --- |
| 8×8 cooperative | .08 | 1.1321441068 | **.08** | Reduction-only cap binds. Direct RMS is about 88.33% of CF RMS; exact matching would require .0905715285. Do not reduce on an unsupported assumption that factual scores remain larger after clipping. |
| 15×15 4p3f | .05 | .7741949417 | **.0387097471** | About a 22.58% reduction; matches historical post-normalization injected RMS under this convention. |

These values use all scored records of the pinned source cohorts, clip limit 1, historical per-episode CF scale, ramp, duration and reward std. They are a starting setting based on the existing controls; after training diverges the direct arm's score/normalization distribution can change. Beta .065 is not used. The 8×8 exception is deliberate: the requested reduction is appropriate only where the measured scale requires it.

To reproduce, resolve the Sacred configs listed above, then `local_results_path` through `resolve_result_path`; each ledger is `maca/<config.name>_seed<seed>*/credit_episodes.jsonl`. Require exactly one matching manifest and the hashes below. This is an offline ledger calculation, not a rollout experiment or gradient measurement.

| Task | Seed | Scored episodes | Ledger SHA-256 |
| --- | ---: | ---: | --- |
| 8×8 | 1587 | 2061 | `bb38ecca1d6c9b21f95a659164088c94302acfabee1ea56043f308db0848928d` |
| 8×8 | 2398 | 3406 | `c3469d4ca8abc8628ceac7b0e368bd1b05c8dc063c57c912c9b369d92df4b3b3` |
| 8×8 | 3370 | 3850 | `5560a79c5561d6b827c1c1068f5b0930c1fe053e89f80d493abf3a3ee24a8c85` |
| 8×8 | 2875 | 4051 | `ab579c7f799acd240cb84836bd3f8285f98c061657459b1b38847a673ad9ee70` |
| 15×15 | 2398 | 32076 | `1cf991d48c2635d9e3f57f846ceb6b188316f0c26d1ca326eadf1ffa4d8ea021` |
| 15×15 | 2875 | 31616 | `a0a7841cdb69e224eccb6a92363ac5de4963858eceabd38b9c6f81314ff48e2e` |
| 15×15 | 3370 | 44616 | `52f50fa8469ed4e58b14ba4e1168b887366109aa41ae44c73fc3001463b21f9b` |
| 15×15 | 1587 | 46110 | `4c868f7b80566597aac8f97de6858f3fb078ae989c69400be303560034c2f4d9` |

### Shuffled CF credit

Compute/normalize CF credit exactly as in the control, then assign `credit_applied[i]=credit_normalized[permutation[i]]` before uniform temporal spreading. Use a new independently seeded permutation **per episode**, held fixed across its timesteps. Use a derangement so no agent receives its own credit; two-agent 8×8 necessarily swaps agents. For four-agent 15×15 sample uniformly from derangements. Equal-valued credits may remain numerically unchanged; log this frequency.

This preserves the signed multiset, sum, L1/L2 norms, normalization, beta and per-episode reward magnitude while breaking the agent assignment. Do not shuffle observations, policy identities, environmental rewards, timesteps, episodes, or the teacher/mixer training targets. Record original credits, permutation and applied credits. Use a separately checkpointed shuffle RNG; enabling this ablation must not consume the actor/environment/CF RNG stream. Beta stays **.08 / .05** for the respective inspected controls.

### Backward compatibility and flags

Add only the necessary opt-in settings, declaring them in MACA config, adapter option validation, manifests, result identities and checkpoint compatibility:

- `maca.intrinsic_signal=cf_credit|factual_score|shuffled_cf_credit`, default `cf_credit`.
- `maca.direct_score_calibration` pointing to the task-specific frozen calibration JSON. It records the chosen beta, source configuration/hashes and scale convention; do not add a second silently multiplying beta parameter.
- Analysis CLI: `--manifest`, `--env`, explicit checkpoint/teacher paths or mappings, actor seeds, master analysis seed, episode counts, episode-minibatch size, device, output path, norm guard and time-weight convention. Defaults derive other scientific settings from checkpoint metadata.
- Optional checkpoint retention described above. Do not change latest-only saving unless explicitly enabled.

Missing new fields in legacy checkpoints mean the historical CF mode. Reject loading a checkpoint into a different signal/calibration mode. Preserve disabled-path RNG, outputs and actor/critic updates exactly. Analysis's fixed-teacher cross-seed loader differs intentionally from the existing training teacher loader: validate task, architecture, shapes, discount and transforms while recording both seeds, without weakening training's existing checks. New ablation RNG state must round-trip; old default checkpoints remain loadable. Update `scripts/README.md` only when scripts actually exist.

The ablation launcher must use `experiment_paths.create_run_directory/describe_jobs`, `resolve_result_path`, dry-run/locked resume and exact-setting result reuse. Automatically generate per-task aggregate/per-seed environmental learning curves, PDF/PNG and common-window training/evaluation AUC CSVs after runs complete. Record preparation and extra CF simulator steps separately from policy steps. Include paired seed deltas versus CF and vanilla; four seeds provide descriptive, limited uncertainty.

## Files and implementation sequence

1. **Inventory and calibration:** create `scripts/analyze_checkpoint_gradients.py` with dry-run manifest validation and a small `scripts/calibrate_intrinsic_score.py` exporting the pinned historical scale calculation. Resolve existing checkpoints and teacher artifacts first; report missing history. Do not launch shaped retraining.
2. **Pure helpers:** extract read-only PPO targets/surrogate operations into a learner helper used by analysis and training without changing algebra. Extract MACA inference conversion/scoring/injection helpers shared with training; keep training-only state transitions explicit. Put analysis-specific estimation/serialization in `src/analysis/gradient_alignment.py`, not the main loop.
3. **Checkpoint-only analysis:** load models/state without constructing/loading optimizers where possible; implement complete stochastic collection, MC/raw/n-step estimators, split reliability, CPU accumulation and immutable-state checks. Primary deliverable: `scripts/analyze_checkpoint_gradients.py` evaluates saved policies and writes results without policy retraining.
4. **Plotting:** `scripts/plot_gradient_alignment.py` reads saved CSV/manifest outputs, produces all three requested figures and seed CIs, and supports plot regeneration without rollouts.
5. **Ablations:** add opt-in signal modes at the existing post-score/pre-spread point, compatibility metadata and checkpointed shuffle RNG. Add `scripts/run_credit_signal_ablations.py` with per-task pinned controls, calibrated direct beta and four-arm comparisons. Keep calibration and experiment execution separate commands.
6. **Validation and documentation:** run focused tests below, a tiny isolated analysis smoke run with saved checkpoints, then full required regression checks. A smoke run uses small episode counts and is explicitly non-scientific. Update script catalog and add the next implementation walkthrough with actual commands, validation and departures. Launch full studies only when requested.

Proposed interface (not executable until implemented):

```bash
../.TPCA/bin/python scripts/calibrate_intrinsic_score.py --manifest CONTROL_MANIFEST --output CALIBRATION_JSON
../.TPCA/bin/python scripts/analyze_checkpoint_gradients.py --manifest CHECKPOINT_MANIFEST --reference-episodes 4000 --intrinsic-episodes 1000 --seed 20261103 --device cpu
../.TPCA/bin/python scripts/plot_gradient_alignment.py --analysis ANALYSIS_DIRECTORY
../.TPCA/bin/python scripts/run_credit_signal_ablations.py --manifest ABLATION_MANIFEST --dry-run
```

## Required tests and acceptance criteria

- Identical shaped/environmental advantages yield zero difference gradient and undefined cosine with explicit zero-signal status. Nonidentical toy advantages produce known aligned/opposed/orthogonal gradients.
- On the same batch, raw `g(A_shaped-A_env)` equals `g(A_shaped)-g(A_env)` within dtype tolerance. Include shared and non-shared actors, masks and recurrent histories; use a true recurrent fixture with dependence on earlier observations.
- MC hand calculations cover gamma=1 and gamma<1, terminal transition, time limit, variable length/padding and incomplete collection rejection. Vanilla baseline unit conversion matches a direct normalized-return calculation. Environmental advantages are unaffected by replacing only the shaped critic.
- Pure PPO targets/residuals and surrogate gradients match the inspected learner's pre-update calculations with frozen parameters, masks and moments. Test ratio=1 equivalence, ascent/descent signs, masked-mean weighting and separate global clipping; do not claim a later-epoch equivalence.
- Different episode minibatch sizes yield the same accumulated raw and PPO estimates. BatchNorm eval buffers and recurrent resets behave correctly; unused actor parameters map to explicit zero entries without reordering.
- Before/after hashes and deep state comparisons prove no actor/critic/target/mixer/normalizer/buffer/schedule changes and no source-file modifications. Patch optimizer step, mixer fit and moment-update methods to raise if reached. Repeat a small analysis with identical seeds and compare numerical outputs; independent pool seeds must differ.
- Reference splits are disjoint and counts exact. Zero-success, small/NaN norms, missing checkpoint state, wrong task/architecture, cross-seed vanilla baseline, and absent teacher moments produce correct statuses/errors. Missing historical state is never silently inferred.
- Direct mode broadcasts factual score, uses the CF denominator once and reproduces calibration including clip/ramp/length/std. Shuffled mode preserves the credit multiset/norms, has no fixed points, keeps a constant episode mapping, and resumes its isolated RNG. Default signal mode and legacy checkpoint loading preserve existing behavior.
- Plot fixtures cover undefined points, a single seed, missing stages and unmatched grids. Exported CIs use seed resampling; every figure's numerical inputs are present in CSV. Tiny smoke execution completes without model changes and regenerates figures from saved outputs.

Completion means the standalone script evaluates compatible existing checkpoints, produces auditable numerical estimates and all three PDF/PNG figures, preserves training behavior by default, and exposes the two calibrated ablations through reproducible manifests. Missing early checkpoints remain an explicit scientific coverage limitation, not a reason to retrain policies implicitly.
