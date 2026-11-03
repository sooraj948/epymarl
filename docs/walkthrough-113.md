# Walkthrough 113: gradient-alignment analysis and credit-signal ablations implemented

## Major design choices

1. **Calibration corrected: no clipping.** Training builds the shaper with `clip_val=None`, so CF credit is never clipped. Recorded normalized credit reaches 25.6 on 8×8 and 6.5 on 15×15. Walkthroughs 111/112 clipped the direct score at 1, which hit 76% (8×8) and 91% (15×15) of scored episodes. With the training convention (`S_factual / M_CF`, unclipped):
   - 8×8: k = 0.2767026744, direct beta **0.0221362140** (CF beta .08).
   - 15×15: k = 0.0882687899, direct beta **0.0044134395** (CF beta .05).

   The factual score is several times larger than CF credit, because credit is a small difference of two similar scores. The beta is therefore much smaller, but the injected RMS is matched. The direct signal also has a nonzero mean, which CF credit largely lacks.
2. **One frozen vanilla critic per task, prepared by the analysis script itself.**
   - 8×8: step 1 of `analyze_checkpoint_gradients.py` trains vanilla MAPPO for 500k steps (seed 1587) if missing. It exports `teacher.th` with reward mean/std to `results/gradient_alignment/teachers/8x8_2p2f_coop__mappo__reward-norm__500k__1seeds_seed1587/teacher.th`, plus `teacher_source.json` and learning-curve plots. Not yet run.
   - 15×15: reuses the completed 3M vanilla teacher (`results/lbf_frozen_true_cf/...z25wfq5q/teacher.th`). Its actual budget is 3M.
   - The loader validates task, discount and reward settings, builds the critic from the teacher's own metadata, and allows the declared fixed seed across actor seeds.
3. **Checkpoints are rebuilt exactly, then frozen.**
   - The stack is rebuilt from each run's Sacred config in an analysis-owned directory.
   - Optimizer steps, learner training, reward-moment updates, `prepare`, `process` and mixer fitting are patched to raise.
   - A fingerprint of actor, critics, moments, shaping counters, scale and mixer is compared before and after every checkpoint.
   - Legacy compatibility: missing `global_critic_state` gets its legacy default (`False`). The 8×8 control's recorded `occupancy_level_input=False` is reproduced so mixer shapes match.
4. **Read-only MACA inference** (`src/analysis/frozen_shaping.py`).
   - It reuses the pipeline's encoder, scorer, mixer, donor splicing and uniform spreading.
   - It never stores episodes, refits the mixer, updates the running credit scale, the return window or the score statistics.
   - Donor sampling uses a local generator. The donor bank has 16 episodes and 16 samples are drawn, so the mean CF is order-independent.
   - Verified against the real training path on the 15×15 seed-1587 checkpoint: raw credit matches on all 21 scored episodes to within 5e-7.
   - Only the splice-mixer CF controls are supported; other modes raise.
5. **Estimators** (`src/analysis/gradient_alignment.py`, `checkpoint_analysis.py`).
   - Primary: Monte Carlo, raw units, `cos(g_env, g_delta)`. `g_env` uses an independent 4,000-episode reference pool; `g_delta` and the total shaped gradient use the 1,000-episode intrinsic pool.
   - Supplementary PPO diagnostics, epoch one with ratio 1:
     - shaped n-step advantages use the checkpoint's critic and target critic;
     - environmental ones use the vanilla critic, mapped into the same policy reward coordinates.
   - Departure from walkthrough 111: the effective (entropy + clipping) direction clips **each learner-sized batch** (10 episodes) and averages over batches, because that is what training clips. Clipping one 1,000-episode mean would not match any real update. PPO gradients therefore weight learner batches equally.
   - Padded steps get pi = 1 before logs, as in the learner, so 0 × NaN cannot leak into gradients.
   - Reliability: 20 repeated disjoint reference half-splits. Undefined cosines carry a status and are never 0.
   - Cross-seed aggregation bins checkpoints on each run's save grid and bootstraps whole seeds.
6. **Ablations are opt-in and leave default runs exactly unchanged** (`src/modules/maca_signal_adapter.py`).
   - The YAML declares `maca.intrinsic_signal: cf_credit` and `maca.occupancy_level_input: null`, because Sacred rejects undeclared keys.
   - At these default values both the learner and `MACAAdapter` drop the keys, so the original adapter sees the historical settings and legacy checkpoints still load.
   - Non-default values select `SignalMACAAdapter`. Its pipeline applies the signal after unchanged scoring and normalization:
     - factual score = `S_factual / M_CF` with the once-updated CF scale, broadcast to every agent;
     - shuffled = a uniform per-episode derangement.
   - The shuffle generator lives on the pipeline, so the existing checkpoint path round-trips it. Mismatched signal modes are rejected at load.
7. **Ablation launcher** (`scripts/run_credit_signal_ablations.py`).
   - Copies each pinned control's command and changes only the signal, beta and run identity (8×8 adds `maca.occupancy_level_input=False`).
   - Reuses the vanilla runs (8×8 Sacred runs 5–8; 15×15 runs 1–4) and the CF controls.
   - `--rerun-control` retrains the control with `checkpoint_retention=all` (save every 25k for 8×8, 100k for 15×15), giving Experiment 1 its time course.
   - Exact-settings reuse, then plots and evaluation AUC (full window plus an early window: 500k for 8×8, 1M for 15×15) with paired seed deltas versus CF and vanilla, plus exact sign-flip p-values.
   - `plot_lbf_experiment.py` now ignores `use_cuda`, `save_model_interval` and `checkpoint_retention` in its config-equality check. The 8×8 vanilla seed-1587 run is the only complete 2M one, and it used CUDA.

8. **Single campaign entry point** (`scripts/run_gradient_ablation_campaign.py`, `--tmux` supported).
   - Step A (existing-checkpoint analysis, which first trains the 8×8 teacher if missing) runs alongside step B (ablations plus CF control rerun).
   - Step C then analyses the rerun's full checkpoint history via `analyze_checkpoint_gradients.py --control-campaign`.
   - Checkpoint analyses run in parallel processes (`--workers`, default 8, one torch thread each). Rollouts are seed-identical to serial runs; cosines agree to ~1e-8 because summation order differs.
9. **Retained snapshots are slim: ~2.3 GB for the rerun instead of ~24 GB.**
   - Models are stored, not just logs, because Experiment 1 differentiates the policy at each stage and recomputes shaping on fresh episodes. That needs the actor weights, critics, mixer, donor bank and credit scale at that moment.
   - About 75% of each `maca_state.th` is the mixer's 1,000-episode replay buffer (89 of 118 MB on 15×15), which only refitting uses.
   - With `checkpoint_retention=all`, each older snapshot is atomically rewritten as an analysis-only one when a newer checkpoint is published. The buffer is replaced by its episode counts, and the shaper's `_X_win` and last-diagnostics caches are dropped. The newest checkpoint stays complete and resumable.
   - Size per snapshot: 115 → 6 MB (15×15), 28 → 3 MB (8×8).
   - Slim snapshots carry an `ANALYSIS_SNAPSHOT` marker and are refused for training resumes. Analysis on a slim 15×15 snapshot is bit-identical to the full one.

## Coverage limitations (unchanged)

Existing artifacts hold only 3M checkpoints (15×15) and 1.8M/1.9M (8×8). On 8×8, 300 sampled episodes at 1.9M produced 0 scored episodes, so the 8×8 shaping gradient there is exactly zero (reported as undefined). A meaningful 8×8 time course needs `--rerun-control`.

## Validation

- Full suite: 232 passed.
- New tests:
  - `tests/test_gradient_alignment.py`: linearity, minibatch invariance, recurrent dependence, masks, shared parameters, derangements.
  - `tests/test_credit_signal_ablation.py`: identical scoring across modes, factual broadcast, no fixed points, isolated and checkpointed RNG, mode mismatch, legacy representation, YAML defaults keep the original adapter.
  - `tests/test_gradient_analysis_tools.py`: aggregation, stream seeds, job overrides, freeze guards, unsupported pipelines.
  - `tests/test_calibrate_intrinsic_score.py`, `tests/test_checkpoint_retention.py`.
- Smoke runs (non-scientific):
  - analysis on all four 15×15 final checkpoints (40/20 episodes) produced every CSV and figure;
  - ablation launcher at 2k steps, seed 1587, both tasks, including resume and AUC tables (`results/credit_signal_ablations/...2k__1seeds__20261103T225553Z_o5v0gfdj`).

## Commands (not launched)

```bash
../.TPCA/bin/python scripts/run_gradient_ablation_campaign.py --tmux     # everything (A, B, C)
../.TPCA/bin/python scripts/analyze_checkpoint_gradients.py            # trains 8x8 teacher first if missing
../.TPCA/bin/python scripts/analyze_checkpoint_gradients.py --prepare-only
../.TPCA/bin/python scripts/plot_gradient_alignment.py --analysis results/gradient_alignment/<dir>
../.TPCA/bin/python scripts/run_credit_signal_ablations.py --dry-run [--rerun-control]
../.TPCA/bin/python scripts/run_credit_signal_ablations.py [--rerun-control]
```
