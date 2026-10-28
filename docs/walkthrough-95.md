# Walkthrough 95: Mixer error scale, capability inputs and fit limits; walkthroughs 91–95 synthesis

## Major design choices

1. **Do not compare a new standardized MSE with an old unstandardized MAE.** Use the original repository's reported Pipeline 5.5 diagnostics, identify the measured population, and distinguish factual prediction, feasible-CF score and credit errors. The original diagnostic JSON/CSV artifacts are absent from this checkout, so original numerical references below come from their recorded walkthroughs, not a fresh recomputation. Current CSVs contain both MSE and MAE; multiplying each current residual by its logged reward std is a useful scale diagnostic, not an evaluation with the original critic.
2. **Identify whether the plotted mixer already contains levels.** The walkthrough-94 8x8 seed-2875 mixer already has factual initial agent and food levels. The selected 10x10 beta-0.05 mixer does not. Inspect saved manifests (`maca_config.occupancy_level_input` and `signature_schema`) instead of inferring representation from current source. Exclude QMIX auxiliary/summed-credit adapters, whose teacher/model differs, from MAPPO comparisons.
3. **Compare historical 10x10 runs under matching settings and common completed support.** Use beta 0.1, environment reward normalization, zero-return-only shaping and seeds 1587/2398/2875/3370, with and without levels. Level-aware runs are still progressing toward 3M; every seed has completed 2.4M, so truncate both variants at 2.4M. Define Early/Middle/Late as 0–0.8M/0.8–1.6M/1.6–2.4M. Report equal-seed means and SEs, not pooled episode-weighted means. Each policy/teacher follows its own training trajectory, so this comparison alone does not isolate representation error. No full-run no-level MAPPO baseline exists for 8x8.
4. **Also test inputs, epochs, data and width on identical saved data and a fixed teacher.** Use one level-aware snapshot per task: 8x8 seed 2875 at step 1,902,154 and 10x10 seed 1587 at step 2,403,621. Freeze critic/moments, reconstruct each saved episode's unshaped team rewards from removed-food levels divided by initial food sum, check total against the saved return, and relabel all 1,000 buffered factual trajectories with that frozen negative-GAE teacher. Hold complete initial boards on one side of a stratified 800/200 train/test split (split seed 42), and repeat every fit with network initialization seeds 0/1/2. Remove only the last n_agents+n_food level entries for the no-level condition. All other factual features, labels and test cases stay fixed.
5. **Keep the compute/data comparisons explicit.** The regressor remains Linear/BatchNorm/ReLU at 128/64 hidden widths, learning rate 0.001 and batch size 64; the wider variant uses 256/128. Compare 20 versus 100 epochs (260 versus 1,300 updates). The reduced-data variant trains on 200 records with the same 1,300 optimizer updates as 100 epochs on 800 records. These are fresh offline fits; online fitting warm-starts weights and recreates Adam at every refit. Do not equate this diagnostic with a policy-learning ablation or changing the live training configuration.
6. **Check target drift rather than enlarging stale replay blindly.** The online path stores collection-time teacher targets and does not relabel at later fits. Measure stored-label versus current frozen-label differences and record ages. Additional data should mean useful coverage and consistent labels, not just retaining older examples.

## Original comparison and whether the errors are large

Original reference files:

- [`../Unsupervised-Multi-agent-Credit-Assignment/docs/walkthrough-60.md`](../../Unsupervised-Multi-agent-Credit-Assignment/docs/walkthrough-60.md), especially the target-scale section: original 1x on-policy prequential factual MAE was **0.0206** (seed 3370) and **0.0257** (2398). Its fixed 15-failure-path probe at episode 3,000 had factual MAE **0.0257/0.0530**, feasible reset-CF mean MAE **0.0226/0.0314**, and credit MAE **0.0262/0.0380**. Script: [`analyze_pipeline55_target_scale_10.py`](../../Unsupervised-Multi-agent-Credit-Assignment/analyze_pipeline55_target_scale_10.py). Its `main` computes prequential `abs(prediction_before_fit-target)` and its `summarize` computes held-out path errors; these are different populations.
- [`walkthrough-51.md`](../../Unsupervised-Multi-agent-Credit-Assignment/docs/walkthrough-51.md) and [`analyze_pipeline55_oracle_cf.py`](../../Unsupervised-Multi-agent-Credit-Assignment/analyze_pipeline55_oracle_cf.py): pooled feasible-oracle mean-score MAE **0.0248**, splice/oracle MAE **0.0306**, raw-credit MAE **0.0229**, and credit-sign agreement **68.5%**. Even those small-looking score errors were not small enough for consistently reliable credit. CF score means average three oracle samples and are not the per-episode factual error plotted here.
- [`maca/reducers.py`](../../Unsupervised-Multi-agent-Credit-Assignment/maca/reducers.py) and [`maca/config.py`](../../Unsupervised-Multi-agent-Credit-Assignment/maca/config.py) match the current `src/maca` versions on the relevant 128/64 architecture, 20 fitting epochs, 64 batch size, lr 0.001, 500 per positive/nonpositive buffer and default 100-episode fit cadence. The relevant original comparison froze the teacher; EPyMARL's current teacher and reward normalization evolve online, while buffered labels retain old versions. Original two-player tasks also differ from these three-player tasks.

The selected walkthrough-94 late-stage standardized MAEs are about **0.255–0.369** for 8x8 and **0.359–0.496** for 10x10. Their apparent gap from 0.02 is strongly affected by units. In the matched 10x10 comparison, multiplying residuals by each logged reward std gives late-stage MAE ranges **0.0308–0.0480 without levels** and **0.0237–0.0329 with levels**, across the three return groups. These are the same order as the old reported MAEs, not a controlled cross-repository ranking.

Nevertheless, some errors are high relative to the remaining within-group signal. In the originally selected runs, late MSE/target-variance is **1.09 for 8x8 partial returns** and **1.27 for 10x10 zero returns**. A value near or above one is no better than the retrospective group-mean predictor in that bin. In the matched four-seed 10x10 comparison, the zero-return ratio improves from **1.27 to 0.58** with levels. Absolute factual error alone does not establish credit error, which depends on correlated factual and CF errors and on CF distribution shift.

## Historical comparison with agent and food levels

Each table entry is the equal-seed mean. Both sides use beta 0.1 and the same common 2.4M-step support; capability inputs add both agent and initial food levels, not food levels alone.

| Stage | Return group | No-level MSE | Level-aware MSE | Change |
| --- | --- | ---: | ---: | ---: |
| Early | Zero | 1.0677 | 0.3998 | -62.6% |
| Early | Partial | 1.7212 | 0.8299 | -51.8% |
| Early | Full | 3.2482 | 1.9628 | -39.6% |
| Middle | Zero | 1.2123 | 0.4921 | -59.4% |
| Middle | Partial | 0.5609 | 0.2372 | -57.7% |
| Middle | Full | 1.1494 | 0.5470 | -52.4% |
| Late | Zero | 0.4478 | 0.2268 | -49.4% |
| Late | Partial | 0.2773 | 0.1779 | -35.8% |
| Late | Full | 0.6746 | 0.3400 | -49.6% |

The historical observations show improvement in all nine stage/return groups. The fixed-data input ablation below independently supports a representational benefit. Neither establishes that task performance necessarily improves or that CF credits become correct.

## Fixed-teacher held-out fit

| Fit condition | 8x8 held-out MSE | 10x10 held-out MSE |
| --- | ---: | ---: |
| No levels / 20 epochs | 0.4864 | 0.5881 |
| Levels / 20 epochs | 0.2220 | 0.3039 |
| Levels / 100 epochs | 0.2000 | 0.2902 |
| Levels / 200 records | 0.3113 | 0.3501 |
| Levels / wider / 100 epochs | 0.1834 | 0.2745 |

Means use three network initializations on the same held-out split. The buffers contain 500 zero-return episodes each; positive halves contain 5 partial/495 full episodes for 8x8 and 33 partial/467 full for 10x10. The stratified holdouts therefore have just 1 and 7 partial-return episodes. Do not use these overall offline numbers as a robust partial-only assessment.

Adding levels reduces held-out MSE by **54.4%/48.3%** relative to the same 20-epoch fit without levels. More epochs reduce the level-aware error by **9.9%/4.5%**. Wider layers at 100 epochs reduce it another **8.3%/5.4%**. Training MSEs are roughly 0.02–0.04 while held-out errors stay around 0.18–0.30, supporting a generalization/coverage limit rather than a simple inability to fit the training set. Increasing usable examples from 200 to 800 at matched optimizer steps reduces held-out MSE by **35.7%/17.1%**; this does not prove that increasing beyond the current 1,000-record buffer will help.

Stored-versus-current frozen target MAE is **0.329/0.294** for zero-return records, whose mean ages are **22,785/13,156 episodes**. The full-return label MAE is **0.390/0.306**, with much younger mean ages around 251/256 episodes. These differences include critic and reward-normalization drift; they do not isolate either cause or prove that relabeling alone improves online performance.

The practical priority is: retain level inputs; improve fresh, representative outcome coverage and evaluate a consistent/frozen or refreshed teacher-label strategy; choose fitting duration with held-out error; expand width only if a larger controlled study justifies its smaller gain. More epochs cannot recover omitted trajectory ordering/load synchronization, which initial levels and marginalized occupancy still do not encode. Live learner defaults were not changed.

## Artifacts and verification

- [Four-seed level-input MSE figure](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/levels_mse_comparison.png)
- [Level-aware factual/predicted stage plot](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/with_levels/10x10_3p3f_prediction_errors.png)
- [No-level matched stage plot](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/without_levels/10x10_3p3f_prediction_errors.png)
- [Nine-cell comparison CSV](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/comparison.csv)
- [All 72 per-seed metrics](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/per_seed_metrics.csv)
- [Source manifests and ledgers](../results/mixer_level_comparison/10x10_3p3f__mixer-no-levels+mixer-levels__reward-norm__2400k__4seeds__20261028T195507Z_krnkcl31/metadata.json)
- [Fixed-data fit summary](../results/mixer_fit_diagnostics/lbf2tasks__offline-mixer-fit__reward-norm__2m-3m__2seeds__20261028T195834Z_4rvsle9r/summary.csv)
- [Fixed-data fit figure](../results/mixer_fit_diagnostics/lbf2tasks__offline-mixer-fit__reward-norm__2m-3m__2seeds__20261028T195834Z_4rvsle9r/held_out_fit_comparison.png)
- [All 30 offline fits](../results/mixer_fit_diagnostics/lbf2tasks__offline-mixer-fit__reward-norm__2m-3m__2seeds__20261028T195834Z_4rvsle9r/fits.csv)
- [Stored-target drift](../results/mixer_fit_diagnostics/lbf2tasks__offline-mixer-fit__reward-norm__2m-3m__2seeds__20261028T195834Z_4rvsle9r/stored_target_drift.csv)
- [Frozen dataset/checkpoint metadata](../results/mixer_fit_diagnostics/lbf2tasks__offline-mixer-fit__reward-norm__2m-3m__2seeds__20261028T195834Z_4rvsle9r/metadata.json)

Both figures have PDF exports. Fixed datasets, frozen and historical targets, return labels, record ages and train/test indices are retained in `8x8_dataset.npz`/`10x10_dataset.npz`. A live run may subsequently prune the source checkpoint; the persisted datasets and labels preserve the exact offline fitting inputs. New output folders use the established descriptive directory helpers; original training artifacts are read-only.

Validation: independently streamed all eight training prefixes and reproduced all 72 stage/return/seed counts and MSEs to 1e-12 tolerance, with unchanged prefix hashes and matching fit settings. Checked 800/200 disjoint, complete finite splits, all 30 fits, ten three-initialization means, 260/1,300 update counts and matched small-data compute. Repeated a 20-epoch level-aware fit from each saved dataset and matched its reported held-out MSE. Initial-board hashes are kept on one split side in the generator. Native reward totals are checked before relabeling. Compiled the three utilities, visually inspected the figures, and checked whitespace. Only offline regressors were trained; no policy training or live learner changes occurred.

```bash
# The saved inventory is the complete set of source paths, including manifests.
../.TPCA/bin/python scripts/compare_mixer_level_inputs.py --sources <comparison-output>/sources_inventory.json
../.TPCA/bin/python scripts/diagnose_mixer_fit_limits.py --sources <inventory-containing-level-aware-8x8-and-10x10-runs.json>
```

The fit diagnostic originally consumed the full selected MAPPO inventory. Its source metadata above records the two chosen manifests, so the `sources` array can be exported to JSON and passed to that command. A rerun while training continues may select a newer retained snapshot; use the persisted NPZ arrays with `fit_case` for exact fixed-dataset reproduction.

## Walkthroughs 91–95 synthesis

- **91 — Sixth campaign group.** Add 15x15 4p3f level-aware MACA with nonperfect shaping, beta 0.1, 4M steps and seeds 1587/2398/2875/3370. Reuse the existing MAPPO cohort and pair zero-return/nonperfect MACA references as groups 2/6 (3/5 for 10x10). The default becomes 32 new runs/112M steps; saved resume plans remain authoritative. Four 6k-step group-6 smoke runs and plots completed; 14 targeted campaign tests passed. Full rationale, commands, artifacts and limits: [91](walkthrough-91.md).
- **92 — Checkpoint retention.** Centralize complete staged saves, atomic publication, pruning only older numeric directories within the same run, final-state saving, and matching W&B mirror retention. Preserve prior snapshots on save/publication failure, reject duplicates/regression and retain unrelated files/symlinks. Future runs retain one latest snapshot; historical cleanup retained two. The 107-test suite and four 6k-step MAPPO/MACA/COMA/QMIX jobs verified serialization and final counts. Full failure semantics, settings, files and evidence: [92](walkthrough-92.md).
- **93 — Frozen scenario probes.** Evaluate 104 compatible snapshots on the same 100 fresh boards. The best shared V critics were 8x8 vanilla seed 2875 step 1,802,163 (return 0.924222) and 10x10 MACA seed 1587 step 3,805,140 (0.958333); supplemental best 8x8 MACA was nearly tied at 0.924000. Use five level-compatible native layouts, eight primary scenarios and matched controls: 70 factual cases/3,360 native CFs, plus 30/1,440 supplemental 8x8 cases/CFs. Compare mean V, recoverable negative-GAE targets, saved mixer donor scores, return differences and snapshot beta/EMA/eligibility. Mean remaining V can reverse collection credit; successful partial episodes remain gated out. Frozen weights, native replay, source hashes, identities and four production-pipeline branches were checked; two scientific controls passed. All ideal tables, observed scores, CF semantics, checkpoints, uncertainty and reproduction commands remain in [93](walkthrough-93.md).
- **94 — Online factual error plots.** Use `prediction_before_fit` against collection-time negative-GAE targets, all outcome groups, equal full-run step thirds, and all finite points. Exclude exactly 101 unavailable predictions per run; retain 112,229 8x8 and 153,819 10x10 pairs. MSE falls early-to-late for each group; full returns retain larger late errors. Independent streaming verified all 18 cells, counts, biases, source hashes and boundary handling; plot inputs and PDFs/CSVs are retained. Exact 18-cell values, definitions, files and commands remain in [94](walkthrough-94.md).
- **95 — Current comparison.** Correct the MAE/MSE and scale comparison, verify which historical runs actually used capabilities, match four seeds at beta 0.1 through 2.4M completed steps, and add a fixed-teacher/held-out input/epoch/data/width check. Levels have the largest observed benefit; optimize coverage and teacher consistency before substantially increasing compute. The tables and artifact links above retain this analysis in full. Earlier walkthroughs remain as detailed evidence rather than being deleted.
