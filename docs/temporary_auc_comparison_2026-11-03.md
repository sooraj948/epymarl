# Temporary evaluation AUC comparison — 2026-11-03

**TEMPORARY SNAPSHOT:** preserves the reported comparison while 20×20 QMIX was unfinished. These values are not automatically refreshed as training progresses.

| Environment | AUC through | MACA cumulative + mean V — best | Vanilla MAPPO | QMIX | COMA |
|---|---:|---:|---:|---:|---:|
| 8×8 · 2p2f · cooperative | 1.950M | — | **0.8899 ± 0.0280** | 0.2138 ± 0.1174 | 0.0190 ± 0.0073 |
| 10×10 · 3p3f · full sight | 2.951M | — | **0.7531 ± 0.0682** | 0.0293 ± 0.0033 | 0.0619 ± 0.0194 |
| 10×10 · 3p3f · sight 2 | 2.951M | 0.5552 ± 0.0170 | **0.5695 ± 0.0569** | 0.1318 ± 0.0095 | 0.0720 ± 0.0369 |
| 15×15 · 4p3f · sight 4 | 3.951M | **0.6496 ± 0.0301** | 0.6407 ± 0.0247 | 0.0833 ± 0.0097 | 0.0653 ± 0.0030 |
| 15×15 · 4p3f · full sight | 2.950M | **0.5274 ± 0.1452** | 0.4313 ± 0.1507 | 0.0080 ± 0.0044 | 0.0491 ± 0.0075 |
| 15×15 · 3p5f · full sight | 3.951M | **0.2364 ± 0.0493** | 0.2080 ± 0.0784 | 0.0082 ± 0.0012 | 0.0230 ± 0.0098 |
| 20×20 · 4p3f · full sight | 4.500M* | **0.2213 ± 0.0774** | 0.1094 ± 0.0328 | 0.0053 ± 0.0022* | 0.0344 ± 0.0144 |

Normalized evaluation AUC (`test_return_mean`) ± sample SD across seeds **1587, 2398, 2875, 3370**. Bold identifies the largest mean within a row. Exact piecewise-linear integration of original logged curves; no smoothing or extrapolation. Every method and seed within a row shares the same observed window, starting at step 500. AUC is divided by window length. Different rows have different training budgets.

\* At this snapshot, 20×20 QMIX was unfinished. All methods in that row are truncated to **4,500,080 steps**, the latest evaluation point shared by every included seed, rather than comparing unfinished QMIX against full-budget results.

“—” means no completed cumulative + mean V cohort qualified. Best MACA is selected by mean evaluation AUC on these same four seeds and is descriptive, not an independently validated winner. Partial-observation comparisons use global-state centralized critics/mixers with local actor observations; earlier partial-observation cohorts with different centralized inputs are excluded.

## Selected cumulative + mean V variants and exact windows

| Environment | β | Ramp | Counterfactual mode | Exact AUC window (steps) |
|---|---:|---:|---|---|
| 8×8 2p2f coop | — | — | — | 500–1,950,059 |
| 10×10 3p3f full sight | — | — | — | 500–2,950,866 |
| 10×10 3p3f sight 2 | .008 | .35 | Splice | 500–2,951,108 |
| 15×15 4p3f sight 4 | .05 | .35 | Splice | 500–3,951,382 |
| 15×15 4p3f full sight | .05 | .35 | Splice | 500–2,950,132 |
| 15×15 3p5f full sight | .065 | .2 | Splice | 500–3,950,984 |
| 20×20 4p3f full sight | .065 | .2 | Splice | 500–4,500,080* |

All selected MACA variants use `score_kind=cumulative_value_mean`, `return_sign_switch=False`, `shape_nonperfect=True`, environment reward normalization and agent/food level inputs.

## Result folders and provenance

The links below identify the live result folders used for this snapshot. Their training logs and metric files can advance; this document intentionally retains the temporary numbers above. Sacred `config.json`, `run.json`, and `metrics.json` are authoritative numerical sources. Campaign manifests record planned command names and reused seed paths. Aggregate campaign analysis may not yet exist while training is running.

[Campaign command/seed plan](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/experiment_plan.json) · [Campaign status](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/campaign_status.json)

### 15x15_4p_3f_4s

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/15x15_4p_3f_4s)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-4s-15x15-4p-3f-v3)
- [maca_mappo: Sacred runs](../results/sacred/maca_mappo/lbforaging:Foraging-4s-15x15-4p-3f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-4s-15x15-4p-3f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-4s-15x15-4p-3f-v3)

### 10x10_3p_3f_2s

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/10x10_3p_3f_2s)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-2s-10x10-3p-3f-v3)
- [maca_mappo: Sacred runs](../results/sacred/maca_mappo/lbforaging:Foraging-2s-10x10-3p-3f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-2s-10x10-3p-3f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-2s-10x10-3p-3f-v3)

### 8x8_2p_2f_coop

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/8x8_2p_2f_coop)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-8x8-2p-2f-coop-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-8x8-2p-2f-coop-v3)
- Reused mappo seeds: [1587](../results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/8), [2398](../results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/5), [2875](../results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/7), [3370](../results/sacred/mappo/lbforaging:Foraging-8x8-2p-2f-coop-v3/6)
- Reused coma seeds: [1587](../results/sacred/coma/lbforaging:Foraging-8x8-2p-2f-coop-v3/20), [2398](../results/sacred/coma/lbforaging:Foraging-8x8-2p-2f-coop-v3/21), [2875](../results/sacred/coma/lbforaging:Foraging-8x8-2p-2f-coop-v3/19), [3370](../results/sacred/coma/lbforaging:Foraging-8x8-2p-2f-coop-v3/18)

### 10x10_3p_3f

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/10x10_3p_3f)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-10x10-3p-3f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-10x10-3p-3f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-10x10-3p-3f-v3)
- Reused mappo seeds: [1587](../results/sacred/mappo/lbforaging:Foraging-10x10-3p-3f-v3/4), [2398](../results/sacred/mappo/lbforaging:Foraging-10x10-3p-3f-v3/7), [2875](../results/sacred/mappo/lbforaging:Foraging-10x10-3p-3f-v3/6), [3370](../results/sacred/mappo/lbforaging:Foraging-10x10-3p-3f-v3/5)
- Reused coma seeds: [1587](../results/sacred/coma/lbforaging:Foraging-10x10-3p-3f-v3/4), [2398](../results/sacred/coma/lbforaging:Foraging-10x10-3p-3f-v3/6), [2875](../results/sacred/coma/lbforaging:Foraging-10x10-3p-3f-v3/5), [3370](../results/sacred/coma/lbforaging:Foraging-10x10-3p-3f-v3/7)

### 15x15_4p_3f

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/15x15_4p_3f)
- [Selected historical MACA cohort folder](../results/lbf_cumulative_v/15x15_4p_3f__maca_cumulative_v_b0p05_r0p35__reward-norm__6k__4seeds__20261030T155745Z_06mpdt4b)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-15x15-4p-3f-v3)
- [maca_mappo: Sacred runs](../results/sacred/maca_mappo/lbforaging:Foraging-15x15-4p-3f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-15x15-4p-3f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-15x15-4p-3f-v3)
- Reused mappo seeds: [1587](../results/sacred/mappo/lbforaging:Foraging-15x15-4p-3f-v3/3), [2398](../results/sacred/mappo/lbforaging:Foraging-15x15-4p-3f-v3/1), [2875](../results/sacred/mappo/lbforaging:Foraging-15x15-4p-3f-v3/2), [3370](../results/sacred/mappo/lbforaging:Foraging-15x15-4p-3f-v3/4)

### 15x15_3p_5f

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/15x15_3p_5f)
- [Selected historical MACA cohort folder](../results/large_lbf_sweep/lbf4tasks__vanilla+maca-b0p008-0p5-random6+signedV__reward-norm__3m-4m-5m__4seeds__20261031T034030Z_uh9bnal9/15x15_3p_5f)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-15x15-3p-5f-v3)
- [maca_mappo: Sacred runs](../results/sacred/maca_mappo/lbforaging:Foraging-15x15-3p-5f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-15x15-3p-5f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-15x15-3p-5f-v3)
- Reused mappo seeds: [1587](../results/sacred/mappo/lbforaging:Foraging-15x15-3p-5f-v3/6), [2398](../results/sacred/mappo/lbforaging:Foraging-15x15-3p-5f-v3/5), [2875](../results/sacred/mappo/lbforaging:Foraging-15x15-3p-5f-v3/7), [3370](../results/sacred/mappo/lbforaging:Foraging-15x15-3p-5f-v3/8)

### 20x20_4p_3f

- [Campaign environment folder (logs/artifacts)](../results/partial_and_baselines/lbf7tasks__mappo+maca-b0p05-random3+coma+qmix__globalstate__reward-norm__2m-3m-4m-5m__4seeds__20261102T230255Z_gqt7y_wi/20x20_4p_3f)
- [Selected historical MACA cohort folder](../results/large_lbf_sweep/lbf4tasks__vanilla+maca-b0p008-0p5-random6+signedV__reward-norm__3m-4m-5m__4seeds__20261031T034030Z_uh9bnal9/20x20_4p_3f)
- [mappo: Sacred runs](../results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3)
- [maca_mappo: Sacred runs](../results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3)
- [qmix: Sacred runs](../results/sacred/qmix/lbforaging:Foraging-20x20-4p-3f-v3)
- [coma: Sacred runs](../results/sacred/coma/lbforaging:Foraging-20x20-4p-3f-v3)
- Reused mappo seeds: [1587](../results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/1), [2398](../results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/2), [2875](../results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/3), [3370](../results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/4)

