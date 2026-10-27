# Walkthrough 91: Add 15x15 4p3f nonperfect shaping

## Major design choices

1. **Add experiment 6 to the default campaign.** Train level-aware MACA on
   `lbforaging:Foraging-15x15-4p-3f-v3` with `maca.shape_nonperfect=True`, maximum
   beta 0.1 and 4M steps per seed. Use the same seeds 1587, 2398, 2875 and 3370
   and the prescribed shared MAPPO/MACA settings, reward normalization and beta
   ramp already documented in [walkthrough 90](walkthrough-90.md).
2. **Reuse the existing vanilla baseline.** Select the completed four-seed
   15x15 MAPPO cohort `20261027T133022Z_x3wfvax9`; do not retrain it. Agent and
   initial food levels remain in every new MACA scorer input.
3. **Generalize the zero-return reference selection.** A nonperfect experiment
   overlays an earlier selected zero-return MACA experiment with the same task
   and a sufficient budget. This pairs 5 with 3 and 6 with 2. Selecting only 6
   produces the vanilla/nonperfect comparison; selecting 2 and 6 adds the
   zero-return MACA curve. Aggregate and combined per-seed figures are generated
   automatically after the group completes.

The default campaign now has **32 new runs and 112M budgeted steps**, adding four
4M-step runs to the earlier 28-run/96M plan. Previously saved five-experiment
plans remain authoritative when resumed; extending a new default does not
change an already loaded queue.

```bash
# Default: all six groups.
./scripts/run_lbf_level_experiments.sh --dry-run
./scripts/run_lbf_level_experiments.sh --tmux
# Only the additional group.
./scripts/run_lbf_level_experiments.sh --experiments 6 --tmux
# Compare both 15x15 shaping rules with the existing vanilla baseline.
./scripts/run_lbf_level_experiments.sh --experiments 2 6 --tmux
```

Validation: all **14 targeted campaign tests pass**, including the revised
matrix/budgets/flags and both automatic reference pairings. The executable
wrapper's group-6 dry run passes from `/tmp`, selecting exactly four 4M-step
MACA jobs, the correct task/reference cohort and the nonperfect flag. Four
6k-step group-6 smoke jobs and both automatic figures completed under
`results/lbf_level_experiments/levels__15x15_4p_3f__maca-b0p1__reward-norm__6k__4seeds__20261027T221849Z_nrjb_osj/`.
Every MACA manifest enables level inputs and nonperfect eligibility. These are
short execution/plot checks, not full-budget learning results. The earlier
95-test full-suite result remains recorded in walkthrough 90.
