# Walkthrough 114: cumulative-value credit-signal ablations (15×15)

## Major design choices

1. **Same ablation, different score.** The factual-score and shuffled-CF arms from walkthrough 113 are rerun with `score_kind=cumulative_value_mean` (mean over time of V(s_t) plus the cumulative reward before t) instead of the sign-switched mean V. Only the shuffled and common factual-score arms train. Vanilla MAPPO (runs 1–4) and the CF-credit control (Sacred runs 133–136, `lbf_cumulative_v/...epym2tu`) are reused.
2. **Control: splice, beta .05, ramp .35.** Of the seven complete 3M cumulative-value splice cohorts on 15×15 4p3f (full sight), this one has the highest common-window evaluation AUC on seeds 1587/2398/2875/3370 (0.5289; next .065/.7 at 0.5167). It matches `docs/temporary_auc_comparison_2026-11-03.md`. Selection used the same four seeds, so it is exploratory. The control keeps `shape_nonperfect=True`, no return sign switch, level inputs and environment normalization.
3. **Direct-score beta .004085** (k = 0.0817), computed offline by the walkthrough-113 procedure from the control's four hashed ledgers (49k, 33k, 49k and 31k scored episodes): RMS injected increment 0.3035 for CF credit versus 3.714 for the broadcast factual score, so beta = .05 × 0.0817. Unclipped, like training. The shuffled arm keeps beta .05. The factual score used is the mixer's predicted score, as in the control.
4. **15×15 only.** No complete cumulative-value splice cohort exists for 8×8 (the AUC table lists none), so there is no control to reuse or best beta to copy.
5. **Entry point.** `scripts/run_cumulative_v_signal_ablations.py` is a thin wrapper over `run_credit_signal_ablations.py` with the new manifest. The shared launcher gained `--tmux` and a manifest `tag` (`cumv`) in output names and plot titles.

## Commands

```bash
../.TPCA/bin/python scripts/run_cumulative_v_signal_ablations.py --dry-run
../.TPCA/bin/python scripts/run_cumulative_v_signal_ablations.py --tmux
```

Output: `results/credit_signal_ablations/15x15_4p3f__cumv__factual_score+shuffled_cf_credit__reward-norm__3m__4seeds__<UTC>_<id>/15x15_4p3f/` with `plots/`, `auc/` (full window) and `window_1000k/` (early window).

## Validation

Dry run (8 commands, only signal and beta differ from the control); 2k-step smoke run through to plots and AUC tables, including reuse of vanilla and the control; `--tmux` launch path checked; full test suite passes.
