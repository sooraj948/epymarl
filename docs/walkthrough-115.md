# Walkthrough 115: reliability-filtered alignment figures

## Major design choices

1. **Alignment is only shown where the reference gradient is itself stable.** A checkpoint counts as reliable when the median cosine between the environmental gradients of two disjoint 2,000-episode halves (20 random splits) is at least **0.5** (`--reliability-threshold`). This criterion does not depend on the shaping gradient, so filtering on it does not bias the alignment result, unlike selecting checkpoints by their measured alignment.
2. **Tasks whose reference is mostly noise are omitted from the figures.** A task is plotted only if more than half of its checkpoints are reliable (`--tasks` overrides). In the completed analyses 8×8 has 38 of 328 reliable checkpoints (12%) and is omitted; 15×15 has 75 of 128 (59%). The decision and reasons are recorded in `reliability_summary.csv`, so no information is lost, only clutter.
3. **No bridging across unreliable or missing checkpoints.** Per-seed lines break at excluded checkpoints. The cross-seed mean and 95% seed bootstrap are drawn only at step bins with at least two reliable seeds with a defined cosine, and recomputed from the reliable subset (`aggregate_reliable.csv`).
4. **Reliability figure** now also shows each seed's per-checkpoint median and the threshold line. The aggregation and CSV helpers moved into `plot_gradient_alignment.py` and are imported by the analysis script.

## Observations (15×15 rerun controls, 75 reliable checkpoints; descriptive, not a conclusion)

- Primary Monte Carlo alignment (shaping vs environmental gradient) fluctuates around zero (roughly −0.6 to +0.5 by step bin) from 1M to 3M, with wide seed intervals.
- Four early reliable checkpoints (seeds 1587 and 3370, 0.1M–0.6M, almost no fully cleared boards but mean return 0.07–0.13) show negative alignment, −0.35 to −0.96, with shaping gradient norm ≈0.02 versus ≈1.1 for the reference. Two seeds only.
- Correction to the earlier explanation: "success" means a cleared board. Early checkpoints with ~0% success still collect single foods, so the environmental signal there is not zero.

## Commands

```bash
../.TPCA/bin/python scripts/plot_gradient_alignment.py --analysis results/gradient_alignment/<dir> [--reliability-threshold 0.5] [--tasks 15x15_4p3f]
```

Regenerated for the step-A and step-C analysis folders (plots only; no rollouts).
