# Frozen vanilla MAPPO teacher for true CF

Design choices: fresh vanilla MAPPO, seed 1587, 3M steps; a separate fresh
true-CF policy, also 3M steps. Teacher weights and reward moments stay fixed;
the policy critic and its reward normalizer keep learning. Teacher preparation
therefore costs an additional 3M steps beyond the plotted policy budget.

The implementation plan was written first in
`docs/frozen-critic-implementation-plan.md`.

Vanilla PPO checkpoints now include `teacher.th`: versioned compatibility
metadata, critic weights and reward-normalization mean, variance and count.
The existing final-save mechanism captures the final training state. Historical
checkpoints are unchanged. MACA's optional `maca.teacher_checkpoint` loads a
separate frozen critic and uses its saved reward units for teacher scoring.
Task, seed, discount, architecture, input options and normalization settings
must match. Return-normalized teachers are unsupported. MACA recovery
checkpoints record the teacher file hash and reject a changed teacher.

Run from any directory:

```bash
/scratch/cluster/sooraj/.TPCA/bin/python /scratch/cluster/sooraj/epymarl-maca/scripts/run_frozen_true_cf.py
```

The launcher sequentially trains vanilla, copies its final `teacher.th` to the
campaign root, and trains true CF with K=8, cumulative_value_mean, beta .065,
ramp .7 and nonperfect shaping. `teacher_source.json` records the source
checkpoint. Results use descriptive directories under `results/lbf_frozen_true_cf`.
Commands and comparison sources are recorded. Existing matching campaigns and
completed stages are reused; `--resume PATH` selects one explicitly. `--dry-run`
prints commands without training; `--smoke` uses 2K steps per stage.

Comparison output uses the existing plot/AUC exporter, extended to accept one
seed without claiming an uncertainty estimate. It exports comparison figures
and `plots/comparison_summary.csv`, including AUC.

Validation: 32 focused frozen-teacher, true-CF and integration tests passed.
A 2K + 2K end-to-end smoke campaign completed and exported plots/AUC; a repeat
invocation reused both stages without retraining. Smoke output:
`results/lbf_frozen_true_cf/15x15_4p_3f__mappo+frozen_true_cf_k8_b0p065_r0p7__reward-norm__2k__1seeds__20261103T211801Z_fp1uy_m3`.
The full experiment has not been launched.
