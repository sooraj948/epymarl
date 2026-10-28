# Walkthrough 93: Three-player scenario credit probes with frozen checkpoints

## Major design choices

1. **Select from actual saved checkpoints, then freeze all parameters.** Inventory all runs of the exact non-forced tasks. Reevaluate every compatible saved shared MAPPO/MACA value-critic policy on the same 100 fresh native boards (seeds 10000–10099). Select by mean environment return; break ties with recorded test return, recent test mean, then proximity of the recorded test to the saved step. This evaluates 16 snapshots on 8x8 and 88 on 10x10. COMA/QMIX action-value critics are inventoried but are not interchangeable with the state-value scorer. These are sample-based selection scores, not an independent confirmation of population performance. No training or checkpoint writes occur.
2. **Use native boards whose levels actually support the intended roles.** Select the first five feasible native seeds for each scenario family, keeping their original food/player positions and levels. Matched controls reconstruct exactly the same initial board. Repeated native reset with the same seed is insufficient by itself: previous player positions affect native empty-cell checks. Public-board reconstruction avoids that dependence. Collision-free scripted routes, correct food rewards, native observation ordering and a second native factual replay are checked.
3. **Keep three different score sources explicit.** The main comparison uses mean pre-action mean-agent V from the best frozen critic. This is available without reward moments, unlike exact negative mean GAE. The winning vanilla 8x8 checkpoint did not save reward moments, so its negative-GAE score is unavailable rather than fabricated. A supplemental best-MACA 8x8 checkpoint preserves moments/mixer state; together with the best 10x10 checkpoint it supplies the original negative-GAE teacher and learned donor-splice scores. Saved mixers were trained online against evolving critics; they are not freshly regressed onto the now-frozen teacher.
4. **Use real random-ego replays for frozen-critic counterfactuals.** Start from the factual initial board, resample all six nominal ego actions uniformly and replay recorded teammate requested actions through native dynamics. Food, collisions and partner positions evolve normally. Use 16 rollouts per ego and five layouts per scenario; recordings last 50 steps. These are fixed-action teammate counterfactuals, not reactive-policy oracles. Different families can use different level-compatible layouts, so matched controls support stronger comparisons than unrelated rows.
5. **Report raw credit and applied shaping separately.** Raw credit is factual minus mean CF score. Saved-mixer CFs use all 16 original donor occupancies and factual partner/food/level context. For an applied-shaping diagnostic, branch each case independently from the saved return window and EMA scale, update the scale by 0.99 old + 0.01 max(abs(raw)), apply the recorded dynamic beta and original eligibility gate, and spread uniformly. No case alters a later case. This estimates the frozen snapshot's next-episode reward without a mixer refit; it is not a reconstruction of a historical training episode or PPO update.

## Ideal outcome-sensitive behavior

For an ideal score measuring realized task quality, higher means more useful food collection. Define C_i = F(factual) - mean F(CF_i). Absolute ideal score values require a scoring definition; signs and relative sizes below use collected-food reward. A dense progress potential would need a separate specification and could credit setup efforts differently.

| Pattern | Ideal factual and CF ordering | Ideal credit (A0, A1, A2) |
| --- | --- | --- |
| All near F1, no LOAD | Low factual; one random ego cannot LOAD the all-required food while both partners never LOAD, so CFs remain similarly low | Approximately (0, 0, 0); joint omission cannot be localized by these single-agent interventions |
| A0+A1 collect; A2 wanders | Partial-success factual; replacing either essential collector substantially lowers CF; replacing A2 changes little | Large positive, large positive, near zero |
| Essential A2 missing | Low factual; replacing A0/A1 does not rescue collection; random A2 occasionally joins the waiting pair, giving CF2 > factual | Near zero, near zero, small negative; size depends on rescue probability |
| Insufficient 2+1 split | Low factual; a random ego can sometimes form a feasible coalition with a teammate at the other food | Small negative for agents whose replacement can rescue collection; near zero otherwise |
| One agent per food, insufficient | Low factual; random replacement can sometimes join a waiting teammate and enable LOAD | Small negative where random relocation can rescue the team |
| All LOAD; any pair suffices | Partial-success factual; either remaining pair still collects, so every CF stays close to factual | Near zero for all; marginal credit does not distribute the whole collected reward |
| Pair and solo collect | Higher factual; replacing a pair member loses the pair's food; replacing the solo agent loses its food | Positive for all, weighted by the food reward each intervention removes |
| A1 bridges two coalitions | Higher factual; replacing A1 threatens both foods, whereas replacing A0/A2 primarily threatens one | Positive for all, with A1 largest when both stages need it |

The native CF returns below are a quantitative outcome benchmark under the actual sampled interventions. Small departures from the qualitative ideal can come from collisions, random collection of other foods, and finite CF sampling.

## Selected checkpoints

| Task | Algorithm | Seed | Saved step | Common-board mean return |
| --- | --- | ---: | ---: | ---: |
| 8x8 3p2f | mappo | 2875 | 1,802,163 | 0.924222 |
| 10x10 3p3f | maca_mappo | 1587 | 3,805,140 | 0.958333 |

The supplemental best MACA 8x8 snapshot is seed 2875, step 1,902,154, common-board mean 0.924000. Its 0.000222 difference from the selected vanilla model is too small to establish a meaningful performance difference. Full paths, SHA-256 digests, source Sacred IDs/configs, original test histories and normalization state are in the linked metadata. The main selected 10x10 snapshot uses beta 0.05; supplemental 8x8 uses beta 0.1.

- 8x8 3p2f, mappo, seed 2875: `/scratch/cluster/sooraj/epymarl-maca/results/shared_suite/lbf3tasks__mappo+coma+maca-b0p08-0p1-0p15__reward-norm__2m-4m__4seeds__20261025T224414Z_wwvf5p9f/8x8_3p2f/models/mappo_20261025T224414Z_wwvf5p9f_seed2875_lbforaging:Foraging-8x8-3p-2f-v3_2026-10-25 20:12:09.472668/1802163`
- 10x10 3p3f, maca_mappo, seed 1587: `/scratch/cluster/sooraj/epymarl-maca/results/shared_suite/10x10_3p3f__maca-b0p02-0p05-0p12-0p18__reward-norm__4m__4seeds__20261027T032119Z_wvu5_ho5/10x10_3p3f/models/maca_beta_0p05_20261027T032119Z_wvu5_ho5_seed1587_lbforaging:Foraging-10x10-3p-3f-v3_2026-10-27 00:54:19.530328/3805140`
- 8x8 3p2f, maca_mappo, seed 2875: `/scratch/cluster/sooraj/epymarl-maca/results/level_suite/levels__lbf2tasks__maca_levels_beta_0p1_8x8_3p2f+maca_levels_beta_0p1_10x10_3p2f__reward-norm__20261027T161615Z_3u9jwu1b/8x8_3p2f/models/maca_levels_beta_0p1_8x8_3p2f_levels__lbf2tasks__maca_levels_beta_0p1_8x8_3p2f+maca_levels_beta_0p1_10x10_3p2f__reward-norm__20261027T161615Z_3u9jwu1b_seed2875_lbforaging:Foraging-8x8-3p-2f-v3_2026-10-27 11:16:24.672560/1902154`

## Main frozen-critic values

F = mean over 50 pre-action states of the mean agent-conditioned V. CF and C are triples (A0, A1, A2). Values remain in each critic's own standardized-reward training units; magnitudes across tasks are not directly comparable. C is a raw diagnostic difference, not an injected reward. The same formula was used by the historical mean-value frozen-critic pipeline; it is different from Pipeline 5.5's negative-GAE mixer teacher.

| Task | Pattern | Task return | F | CF | C |
| --- | --- | ---: | ---: | --- | --- |
| 8x8 3p2f | All near F1, no LOAD | 0.0000 | 6.7151 | +5.9478, +5.9756, +6.2017 | +0.7674, +0.7395, +0.5135 |
| 8x8 3p2f | A0+A1 collect; A2 wanders | 0.5224 | 3.9410 | +5.5430, +5.4975, +4.0805 | -1.6020, -1.5565, -0.1395 |
| 8x8 3p2f | Essential A2 missing | 0.0000 | 5.7255 | +5.3395, +5.3391, +6.0571 | +0.3860, +0.3864, -0.3316 |
| 8x8 3p2f | Insufficient 2+1 split | 0.0000 | 6.3799 | +5.5117, +5.7082, +5.9831 | +0.8682, +0.6717, +0.3968 |
| 10x10 3p3f | One agent per food, insufficient | 0.0000 | 5.5847 | +5.3404, +5.4711, +5.3137 | +0.2443, +0.1136, +0.2710 |
| 10x10 3p3f | All LOAD; any pair suffices | 0.3850 | 4.5731 | +4.6753, +4.6133, +4.5917 | -0.1022, -0.0401, -0.0186 |
| 10x10 3p3f | Pair and solo collect | 0.5833 | 4.6304 | +5.4428, +5.2376, +5.2631 | -0.8123, -0.6072, -0.6326 |
| 10x10 3p3f | A1 bridges two coalitions | 0.6394 | 4.1943 | +5.1998, +5.6572, +4.6610 | -1.0055, -1.4628, -0.4667 |

A state-value critic predicts remaining future reward. Once food has been collected, subsequent V can fall because fewer rewards remain. Averaging those values over the episode can therefore favor uncollected food or waiting and penalize actual collection, even if the critic predicts remaining return well. This is a limitation of using mean remaining V as a trajectory-quality score; these probes do not by themselves establish poor critic calibration.

| Task | Pattern | F = factual environment return | CF environment returns | Outcome difference C |
| --- | --- | ---: | --- | --- |
| 8x8 3p2f | All near F1, no LOAD | 0.0000 | +0.0000, +0.0000, +0.0000 | +0.0000, +0.0000, +0.0000 |
| 8x8 3p2f | A0+A1 collect; A2 wanders | 0.5224 | +0.1448, +0.1161, +0.5191 | +0.3776, +0.4062, +0.0033 |
| 8x8 3p2f | Essential A2 missing | 0.0000 | +0.0000, +0.0000, +0.0498 | +0.0000, +0.0000, -0.0498 |
| 8x8 3p2f | Insufficient 2+1 split | 0.0000 | +0.0671, +0.0107, +0.0555 | -0.0671, -0.0107, -0.0555 |
| 10x10 3p3f | One agent per food, insufficient | 0.0000 | +0.0518, +0.0374, +0.0738 | -0.0518, -0.0374, -0.0738 |
| 10x10 3p3f | All LOAD; any pair suffices | 0.3850 | +0.4009, +0.3709, +0.4188 | -0.0159, +0.0141, -0.0338 |
| 10x10 3p3f | Pair and solo collect | 0.5833 | +0.1968, +0.2155, +0.4323 | +0.3866, +0.3678, +0.1510 |
| 10x10 3p3f | A1 bridges two coalitions | 0.6394 | +0.1775, +0.0321, +0.3431 | +0.4619, +0.6074, +0.2964 |

The pair collectors have positive outcome differences but negative mean-V credit. The same happens for parallel collection and both stages of cooperation. A1's bridge outcome difference is +0.6074, the largest, whereas its mean-V credit is -1.4628, the most negative. Insufficient split/scattered failures instead receive positive mean-V credits even though random replacements improve realized return on average. These observations concern the chosen score and intervention, not causal evidence about training performance.

## Original negative-GAE and mixer recipe

These tables use the supplemental best MACA 8x8 snapshot and the selected best 10x10 snapshot. They retain the historical score definition: negative mean GAE with frozen saved reward moments (gamma 0.99, lambda 0.95, zero finite-horizon bootstrap). Native CFs use their own reward sequence. Direct teacher credits remain diagnostic; training's applied signal comes from the separately saved learned mixer and donor occupancies.

| Task | Pattern | Frozen negative-GAE factual | Native CF | Direct teacher raw credit |
| --- | --- | ---: | --- | --- |
| 8x8 3p2f | All near F1, no LOAD | 5.6676 | +5.2829, +5.3459, +5.4643 | +0.3847, +0.3217, +0.2034 |
| 8x8 3p2f | A0+A1 collect; A2 wanders | 3.9586 | +4.9322, +5.0267, +3.9111 | -0.9736, -1.0681, +0.0475 |
| 8x8 3p2f | Essential A2 missing | 5.2416 | +5.1095, +5.1105, +5.2407 | +0.1321, +0.1311, +0.0009 |
| 8x8 3p2f | Insufficient 2+1 split | 5.4653 | +5.0337, +5.2020, +5.2360 | +0.4316, +0.2633, +0.2294 |
| 10x10 3p3f | One agent per food, insufficient | 5.2505 | +4.9940, +5.0984, +5.0214 | +0.2565, +0.1521, +0.2291 |
| 10x10 3p3f | All LOAD; any pair suffices | 3.9669 | +3.9280, +3.9925, +3.8644 | +0.0389, -0.0256, +0.1025 |
| 10x10 3p3f | Pair and solo collect | 3.4693 | +4.7023, +4.5938, +4.0807 | -1.2330, -1.1246, -0.6115 |
| 10x10 3p3f | A1 bridges two coalitions | 3.2031 | +4.6488, +5.1837, +4.1945 | -1.4457, -1.9807, -0.9914 |

| Task | Pattern | Mixer factual | Donor-splice CF | Mixer raw credit | Applied episode shaping |
| --- | --- | ---: | --- | --- | --- |
| 8x8 3p2f | All near F1, no LOAD | 4.8857 | +4.9349, +4.9495, +4.9482 | -0.0492, -0.0638, -0.0625 | -0.0217, -0.0282, -0.0276 |
| 8x8 3p2f | A0+A1 collect; A2 wanders | 4.3255 | +4.0546, +4.1661, +4.3020 | +0.2709, +0.1593, +0.0234 | +0.0000, +0.0000, +0.0000 |
| 8x8 3p2f | Essential A2 missing | 5.1196 | +5.1396, +5.1284, +5.1801 | -0.0200, -0.0088, -0.0606 | -0.0089, -0.0037, -0.0267 |
| 8x8 3p2f | Insufficient 2+1 split | 5.2741 | +5.2465, +5.2216, +5.2327 | +0.0276, +0.0525, +0.0414 | +0.0121, +0.0231, +0.0183 |
| 10x10 3p3f | One agent per food, insufficient | 5.9570 | +5.8183, +5.7260, +5.8559 | +0.1387, +0.2310, +0.1010 | +0.0177, +0.0297, +0.0130 |
| 10x10 3p3f | All LOAD; any pair suffices | 5.5196 | +5.4053, +5.2976, +5.3294 | +0.1143, +0.2220, +0.1902 | +0.0000, +0.0000, +0.0000 |
| 10x10 3p3f | Pair and solo collect | 4.4278 | +4.2685, +4.1001, +4.0950 | +0.1593, +0.3277, +0.3328 | +0.0000, +0.0000, +0.0000 |
| 10x10 3p3f | A1 bridges two coalitions | 4.8351 | +3.7815, +4.6807, +4.5876 | +1.0536, +0.1545, +0.2476 | +0.0000, +0.0000, +0.0000 |

All four positive-return primary scenarios receive zero applied shaping under these saved checkpoints' nonpositive-return-only gate, including partial successes. Ineligible mixer factual/CF/raw entries above are score-only diagnostics. The split and scattered failures receive positive applied shaping for every agent. In the bridge scenario, the mixer's largest raw credit goes to A0 rather than the indispensable two-stage A1; eligibility suppresses the whole signal anyway. These are snapshot results, not new training outcomes.

## Matched controls, uncertainty, and validation

The main probe contains 40 primary factual trajectories and 30 matched controls (70 total), with 3,360 native CF rollouts. The supplemental 8x8 probe adds 30 factual/control cases and 1,440 native CF rollouts. Controls include all-required LOAD, reunification after a failed split, gathering from separate foods, withholding redundant A2's LOAD, withholding all LOADs from parallel collection, and withholding the partner handoff. CSVs include every control, five-layout standard errors, per-agent CF score standard errors in the case JSON, native mixer scores, and return differences. Five layouts and 16 CFs cannot establish universal rankings or statistical significance.

The two scientific-control tests pass: level-essential omissions versus matched collection, and a handoff required to collect the second food. Every generated factual path was rerun through native simulation; initial boards, 50-step alignment, prescribed food returns and native observation order were checked. All 4,800 retained CF initial boards match their factual boards. Archived score/difference identities and beta/EMA/gate identities pass; critic and mixer tensors are unchanged after the probes. A failed and a positive-return branch for each MACA snapshot were additionally passed through the production `CreditPipeline.process` with refitting excluded; predictions, CF means, raw credits, gated rewards and applied shaping match within 1e-7. A float64 reduction over individual saved float32 donor scores preserves the production averaging convention. Compilation and whitespace checks pass. No training, source learner changes, checkpoint modifications, network calls or external publication occurred.

## Artifacts and reproduction

- [Primary summary](../results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/scenario_summary.csv)
- [Original-recipe summary](../results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/original_recipe_summary.csv)
- [Primary metadata](../results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/metadata.json)
- [Primary validation](../results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/validation.json)
- [Production-pipeline validation](../results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/production_pipeline_validation.json)
- [Supplemental 8x8 summary](../results/scenario_probes/8x8_3p2f__frozen-critic+saved-mixer-probe__reward-norm__1902154__1seeds__20261028T182939Z_097lfw62/scenario_summary.csv)
- [Ranked checkpoint inventory](../results/scenario_probes/lbf2tasks__checkpoint-evaluation__reward-norm__1802064-1802065-1802114-1802163-1802260-1802507__20261028T182514Z_j0l1spwx/ranked_candidates.json)

Each source directory retains `cases.json` and `trajectories.jsonl.gz` with native factual/CF states, requested actions, rewards, per-sample scores, and replay diagnostics. Earlier pilot folders are exploratory and are not the authoritative tables above.

```bash
# Inventory and rank all compatible saved checkpoints on common boards.
../.TPCA/bin/python scripts/probe_frozen_scenarios.py --rank-only --workers 4 --evaluation-episodes 100
# Substitute the printed ranked_candidates.json path below.
../.TPCA/bin/python scripts/probe_frozen_scenarios.py --candidates <ranked_candidates.json> --layouts 5 --samples 16
# Preserve the original teacher/mixer recipe for the near-tied best MACA 8x8 model.
../.TPCA/bin/python scripts/probe_frozen_scenarios.py --candidates <ranked_candidates.json> --require-maca --tasks 8x8_3p2f --layouts 5 --samples 16
../.TPCA/bin/python -m pytest tests/test_frozen_scenarios.py -q
```
