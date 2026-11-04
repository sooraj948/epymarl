# Cumulative-value credit-signal ablations on 15×15 4p3f: results

2026-11-04 · seeds 1587, 2398, 2875, 3370 · 3M steps · evaluation AUC

## Major design choices

1. **Same ablation as walkthrough 113, with the cumulative-value score.** The score is the mean over time of V(s_t) plus the reward collected before t, taken from the splice mixer's predicted score. Only the shuffled-CF and common factual-score arms were trained (8 runs). Vanilla MAPPO and the CF-credit control were reused, not rerun.
2. **Control: splice, beta 0.05, ramp 0.35.** Best of seven complete 3M cumulative-value splice cohorts by common-window evaluation AUC (0.529; next best beta 0.065 / ramp 0.7 at 0.517). It matches `docs/temporary_auc_comparison_2026-11-03.md`. Selection used these same four seeds.
3. **Factual-score beta 0.004085 = 0.05 × 0.0817.** Matches the average size of the injected reward, not performance. From the control's four logged runs (31k–49k credited episodes each), the root-mean-square per-timestep increment at unit beta is 0.3035 for CF credit and 3.714 for the factual score. Training never clips CF credit, so the factual score is left unclipped too.
4. **Shuffled arm keeps beta 0.05.** Per-episode uniform derangement of the normalized CF credits between agents, so magnitudes and per-episode sums are preserved while the agent assignment is broken.
5. **15×15 only.** No complete cumulative-value splice cohort exists for 8×8, so there is no control to reuse and no recorded best beta.

## Summary

CF credit has the highest evaluation AUC, 0.529, against 0.451 for shuffled CF credit, 0.433 for vanilla MAPPO and 0.424 for the common factual score. The first 1M steps show the same order (0.179 for CF versus 0.12–0.13 for the rest).

The evidence is weak. With four seeds the exact paired p-values are 0.25–0.75, and the smallest value four seeds can give is 0.125. The CF control was also picked as the best of seven cohorts on these same seeds, so its lead is probably overstated.

## Setup

Task: LBF 15×15, 4 players, 3 foods, full sight; shared recurrent MAPPO with environment reward normalization; 3M steps.

| Arm | What changes | Beta | Runs |
| --- | --- | ---: | --- |
| CF credit (control) | Factual score minus mean counterfactual score, per agent | 0.05 (ramp 0.35) | Reused, Sacred runs 133–136 |
| Vanilla MAPPO | No shaping | n/a | Reused, Sacred runs 1–4 |
| Shuffled CF credit | Normalized CF credits reassigned between agents by a random derangement per episode | 0.05 (ramp 0.35) | New, 4 seeds |
| Common factual score | Every agent gets the same factual score, divided by the CF running scale | 0.004085 (ramp 0.35) | New, 4 seeds |

## Results

Full window = steps 500 to 2,964,018 (the last evaluation point every run shares); first 1M = steps 500 to 1,000,000. Normalized evaluation AUC of mean test return (piecewise-linear, divided by window length), mean ± sample SD over 4 seeds. Δ is the arm minus CF credit; p is the two-sided exact paired sign-flip test.

| Arm | AUC, full window | Δ vs CF | p | AUC, first 1M | Δ vs CF | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CF credit (control) | 0.529 ± 0.145 | n/a | n/a | 0.179 ± 0.076 | n/a | n/a |
| Shuffled CF credit | 0.451 ± 0.112 | −0.078 | 0.75 | 0.128 ± 0.032 | −0.051 | 0.38 |
| Vanilla MAPPO | 0.433 ± 0.150 | −0.096 | 0.25 | 0.120 ± 0.022 | −0.059 | 0.50 |
| Common factual score | 0.424 ± 0.079 | −0.105 | 0.38 | 0.121 ± 0.023 | −0.058 | 0.38 |

Per-seed Δ versus CF credit over the full window (negative means the arm is below CF):

| Arm | Seed 1587 | Seed 2398 | Seed 2875 | Seed 3370 | Seeds below CF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shuffled CF credit | +0.019 | −0.338 | +0.117 | −0.113 | 2 of 4 |
| Vanilla MAPPO | −0.167 | −0.201 | +0.165 | −0.180 | 3 of 4 |
| Common factual score | −0.075 | −0.234 | +0.077 | −0.189 | 3 of 4 |

## Interpretation and caveats

CF credit is ahead of every other arm on average, by 0.08–0.11 AUC over the full window and 0.05–0.06 over the first 1M steps. That gap is smaller than the spread between seeds (SD 0.08–0.15), so it is a hint, not a result.

- **The lead is not uniform across seeds.** CF credit beats vanilla and the factual score on 3 of 4 seeds, but beats shuffled CF on only 2 of 4 (seed 1587 is a near tie, +0.019 for shuffled). Seed 2875 is the exception for all three: CF is lowest of the four arms there.
- **Shuffled CF credit, vanilla and the factual score are indistinguishable** (0.42–0.45). Shuffling kept the credit values but reassigned them between agents, and its gap to CF is within noise, so this run neither supports nor rules out an effect of agent-specific credit.
- **The CF control is favoured by selection.** It was chosen as the best of seven cohorts using these same four seeds, while the two new arms were not selected at all. Part of its lead is probably the winner's curse.
- **The factual-score beta is a magnitude match, not a tuned value.** Its signal also has a nonzero mean, unlike CF credit, so a different beta could behave differently.
- **The control and the new arms ran days apart** (control trained October 30, new arms November 4) on different code revisions; the default code path was kept unchanged and tested, but the runs were not trained side by side.

What would settle it: at least 8 fresh seeds for all four arms, with the CF control rerun on those seeds rather than reused, and the factual-score beta chosen on separate seeds.

## Provenance

All paths are relative to `epymarl-maca/`.

- New arms and AUC tables: `results/credit_signal_ablations/15x15_4p3f__cumv__factual_score+shuffled_cf_credit__reward-norm__3m__4seeds__20261104T155041Z_7h75uz0y/15x15_4p3f/` (`plots/comparison.png`, `auc/auc_summary.csv`, `window_1000k/auc/`).
- Reused CF control: `results/lbf_cumulative_v/15x15_4p_3f__maca_cumulative_v_b0p05_r0p35__reward-norm__3m__4seeds__20261030T160027Z__epym2tu` (Sacred `maca_mappo` runs 133–136). Reused vanilla: Sacred `mappo` runs 1–4 for this task.
- Control manifest and beta calibration: `scripts/manifests/credit_signal_controls_cumulative_v.json`, `results/credit_signal_ablations/calibration_0250e07d97d7.json`.
- Code: commit `f9bc96c`; implementation notes in `docs/walkthrough-114.md`.
- Command: `../.TPCA/bin/python scripts/run_cumulative_v_signal_ablations.py --tmux`.
