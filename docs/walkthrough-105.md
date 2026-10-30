# Walkthrough 105: Partial-sight splice-mixer inputs; consolidation of 101–105

## Major design choices

1. Keep stock recurrent actor inputs and the stock feedforward critic. Actors
   receive their individual native observations; the critic receives their
   concatenation. `obs_last_action=False` remains unchanged.
2. For limited-sight MAPPO MACA only, transport a separate `maca_board` field at
   reset, every transition and the final observation. It contains the native
   global food grid and player coordinates/levels. Only MACA's central feature
   construction consumes it; no privileged features enter the policy or critic.
3. Preserve global occupancy bins, factual food context and level features.
   Construct MACA-only global coordinate trajectories from the recorded board.
   Native limited-sight coordinates are local to each observer and cannot be
   interpreted as board positions or used to infer absent food.
4. Query the live online MAPPO critic using recorded native observations for
   factual trajectory scores. Preserve all score formulas, normalization,
   mixer architecture, donor splicing, beta scheduling and reward injection.
   `pipeline.frozen` is a legacy attribute name, not a frozen critic checkpoint.
   The scorer references the live critic and queries it without gradients.
5. Keep the historical full-sight input path and serialized configuration
   unchanged. No new hyperparameters are introduced. Beta-zero and vanilla runs
   do not collect privileged boards. Partial-sight support is restricted to the
   requested splice-mixer path; native true-CF partial-sight mode fails explicitly.
6. Consolidate the five-walkthrough group below while retaining the source
   documents and their exact artifact links, tables and validation records.

## Partial-sight implementation and validation

- `GymmaWrapper.get_maca_board()` reads `field` and `players` directly from LBF.
  `get_state()` retains stock concatenated-observation behavior.
- `MACAPPOLearner.extend_scheme()` adds the board field only for positive-beta
  limited-sight MACA. The parallel runner sends it through existing worker pipes
  and records aligned initial, intermediate and terminal data.
- Task parsing accepts native sight prefixes without changing board dimensions.
  The adapter decodes and validates global data, stores the actual observations
  alongside states for online scoring, and constructs global occupancy inputs.
  Random donor trajectories already record native global player coordinates;
  their representation requires no change.
- The online scorer requires recorded observations on limited-sight tasks and
  refuses to substitute synthetic full-sight critic inputs. Spliced signatures
  are evaluated by the mixer, not by the critic. Manifests record board and
  critic input sources.
- Fully observable runs retain observation-based reconstruction, original
  schemes and historical checkpoint compatibility. Partial-sight checkpoints
  retain recorded observations in buffered states and resume exactly.

Validation on 2026-10-30: **172 tests passed** across `tests/` (153 warnings from
existing Gymnasium/PyTorch/matplotlib behavior). The new four-test module checks
both native paper tasks, including real multiprocessing train/evaluation
rollouts, correct global occupancy bins, hidden-food preservation, critic scores
matching direct batch evaluation, actual mixer fitting after 50 episodes,
nonzero splice credit, PPO updates and exact checkpoint recovery. Legacy
integration tests also exercise shared/separate critics, score formulas,
normalization and full-sight checkpoint recovery.

An additional direct comparison loaded the pre-change adapter from commit
`667638394c9c38936b43667db2af4ed50b86318c` and compared it against the current
adapter using identical full-sight batches and initial weights. Across 26 batches
(52 episodes), shaped rewards and complete credit ledgers were exactly equal,
including fitted-mixer splice calculations. A following PPO update produced
exactly equal actor and critic parameters (`rtol=0, atol=0`). This checks numerical
backward compatibility on the controlled fixture, not learning performance.

No MACA training campaign was launched for this change. The previously requested
vanilla partial-sight run remains independent: four seeds 1587/2398/2875/3370,
2M steps each, tmux window `epymarl-maca:vanilla-8x8-2s-2m`. Its reusable launcher
is `scripts/run_vanilla_lbf_partial.py`; it validates the native task and uses the
standard descriptive experiment-path helper and bounded pool. The paper names
the task `8x8-2p-2f-2s-c`; the current native ID is
`lbforaging:Foraging-2s-8x8-2p-2f-coop-v3`.

## Consolidated record: walkthroughs 101–104

The authoritative detailed records remain linked below so exact commands,
scientific provenance and numerical artifacts are preserved.

| Record | Scientific/operational change | Validation and artifacts |
| --- | --- | --- |
| [101](walkthrough-101.md) | Optional `initial_td_mean`: `(V(s0)+sum_t(r_scaled[t]+gamma*V(s[t+1])))/(T+1)` with zero terminal bootstrap. Four 15x15 4p3f seeds, 3M each, beta .075; levels, partial-win shaping and uniform injection; no sign switch. Launcher supports dry run, tmux and locked resume, reusing vanilla/historical references. | 62 focused tests; four 6k smoke jobs, 130 episodes per seed, 30/29/30/30 scored, one mixer fit each. Source record links smoke campaign, independent score audit and plot exports. |
| [102](walkthrough-102.md) | Thirteen 15x15 4p3f configurations, four seeds and 3M each (52 jobs, 156M steps), one global eight-trainer pool. Splice ±V/initial-TD at betas .05/.01/.1; beta .075 with ramps .5/.7 for both scores; reactive true-CF ±V at .06/.03/.01. Default ramp .35, threshold -.01. Three native rollouts per ego in true-CF; no mixer there. Reuse baselines and generate individual/group comparisons. | 44 focused tests; experiments 1/4/11 each completed four 6k smoke seeds. Splice scored 30/29/30/30 per configuration; true-CF 130/130/129/130, 311,205 additional native steps. Full matrix, artifact paths, scheduling/resume semantics and audits are in the source. |
| [103](walkthrough-103.md) | Read-only overlay of vanilla, current ±V beta .05, initial-TD beta .05 and previous ±V beta .08. Normalized evaluation AUCs .4330/.5899/.5175/.5883 on shared support. Seeds 1587/3370 spend longer in partial-success phases but later improve; source tables distinguish completion, optimizer/critic diagnostics, shaping and mixer residuals. | Source links all 16 per-seed AUCs, hashed inputs, phase/threshold tables, comparison/diagnostic plots and independent recounts. No training changes or causal/local-optimum claim. |
| [104](walkthrough-104.md) | Optional `cumulative_value_mean`: mean over pre-action states of `V(s_t)+sum_{k<t}r_scaled[k]`, excluding current reward and terminal state, with no prefix discount. Four 15x15 4p3f seeds, 3M each, beta .05, ramp .35, no sign switch. Reuse baseline/plotting/resume infrastructure. | 74 focused tests; four 6k smoke seeds, 130 episodes each, 30/29/30/30 scored and a mixer fit each. Full campaign launched 2026-10-30 16:00 UTC, tmux @17, source commit `5e68b23e517fc1cc291bb5c14945ce7fd4908db8`; startup ledger progress around 43.5–45.4k with 8/8/8/9 fits. Exact campaign/log paths and startup audit remain in 104; startup is not a final performance result. |

All preceding cohorts use the existing four matched seeds, preserve original
Sacred identities/artifacts, retain only the latest successfully saved model per
run, and distinguish smoke execution checks from claims about learning benefit.
