# Plan: visualize factual, spliced, and native counterfactual occupancy

## Major design choices

1. Reuse the eight primary scenario families from [walkthrough 93](walkthrough-93.md): four each for **8×8, 3 players, 2 foods** and **10×10, 3 players, 3 foods**. These include partial successes with attribution failures, not only zero-return episodes.
2. Show both **spatial visitation** and the **actual position–action occupancy supplied to the mixer**. Use interpretable heatmaps with fixed coordinates and action labels, rather than a learned embedding.
3. Keep all three ego interventions separate. A splice changes one agent's occupancy block; a native CF can change every agent's realized path and food outcomes. Show every agent in both.
4. Treat a splice as a synthetic feature vector, not a physically realized joint trajectory. Keep its factual food/level context visible. Never assign it a simulated return, collection event, or synchronized joint path.
5. Start from archived native CFs: uniform random ego actions with recorded teammate requested actions replayed through native dynamics. Label these **native CF — fixed teammate actions**. Reactive-policy CFs answer a different question and are a later extension.
6. Produce static PNG/PDF figures plus a navigable HTML report. Use one deterministic representative board per family for the rendered figures; the other four boards and all samples appear in the report's numerical tables and the exports. An `--all-layouts` option renders detail pages for them too. No retraining is needed.
7. The two settings use **different saved mixers** (supplemental 8×8 MACA with level inputs; main 10×10 MACA without them), trained on different tasks and score units. Compare mixer behavior within a setting, never across settings.
8. The mechanism question below (why the mixer generalizes and why MACA beats vanilla MAPPO without temporal information) is **not answered by these figures**. It is flagged as a separate future analysis; see [Mechanism analysis (future)](#mechanism-analysis-future-implementation).

## Questions the figures should answer

- What behavior distinguishes each factual scenario?
- What does replacing an agent with a donor actually change in the mixer's input?
- How far is that hybrid from occupancies produced by a real native intervention?
- Do native dynamics change partner positions despite their requested actions being fixed?
- What information about food outcomes and synchronized cooperation is retained or lost?
- Does the mixer respond differently to synthetic splices and native CF signatures under the same score definition?
- Importantly, why does the mixer seem to be generalizing well and why is the performance of our MACA better than Vanilla MAPPO when we do not explicitly include temporal information? *These figures only describe the mixer's inputs. Answering this needs the separate [mechanism analysis](#mechanism-analysis-future-implementation), which is planned for later.*

## Scope and source artifacts

| Setting | Four primary scenario families |
| --- | --- |
| 2 food | All near F1, no LOAD; A0+A1 collect while A2 wanders; essential A2 missing; insufficient 2+1 split |
| 3 food | One agent per food, insufficient; all LOAD but any pair suffices; pair and solo collect; A1 bridges two coalitions |

Use the first feasible archived layout in recorded selection order as each family's main board. Do not select for unusually large credit errors or attractive paths. Include the other four layouts as separate report selections; do not average absolute spatial maps across different boards.

Authoritative sources, relative to the repository:

- `results/scenario_probes/8x8_3p2f__frozen-critic+saved-mixer-probe__reward-norm__1902154__1seeds__20261028T182939Z_097lfw62/`: supplemental MACA 2-food archive, with saved mixer and reward moments. Its mixer reads agent/food levels (input dimension 1,165).
- `results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/`: main 3-food archive. Its mixer has no level inputs (input dimension 1,812). Its 2-food vanilla results are not interchangeable with the supplemental MACA mixer results and are not used.
- Each directory's `trajectories.jsonl.gz`, `cases.json`, and metadata supply factual/native CF histories, scores, case identities and checkpoint provenance. Recover the original 16 donors from the corresponding saved adapter.
- Optional second score layer: the archived augmented-score fits and evaluation signatures described in [walkthrough 100](walkthrough-100.md). Keep these distinct from the original negative-GAE mixer.

Before plotting, inventory actual archive fields and checkpoint availability. **Donor recovery is a hard gate.** Load the 16 donors from `maca_state.th` (`adapter.pipeline.random_donor_trajectories`) and require that the rebuilt splice predictions reproduce the archived `saved_mixer.cf_samples`. If this fails, stop. The fallback (archived evaluation signatures only, donor rasters marked unavailable) is a separate, explicitly labeled run mode, never an automatic substitution. Do not generate replacement donors or substitute a newer checkpoint. Audit status, 2026-11-02: both checkpoints exist and contain all 16 donors. Each donor stores per-agent `(observation, action)` histories. Some 8×8 donors are shorter than 50 steps (34 and 16 steps), and their valid length is kept.

## Figure 1: spatial occupancy atlas

Produce **one atlas per setting and ego** (six in total). Each has four scenario rows and three columns:

`Factual | Splice Ai | Native CF Ai`

Each cell contains three aligned miniature board heatmaps, one per agent. That gives 36 maps per figure rather than 84 in a single seven-column overview. Agent identity appears in the frame/label; occupancy uses one shared sequential color scale across all three ego atlases of a setting. This avoids hiding overlapping agents through blended colors.

- Factual: each agent's normalized pre-action cell visitation.
- Splice Ai: factual partner maps and the mean of the 16 original donor occupancy blocks for Ai, using the exact production truncation/normalization convention.
- Native CF Ai: mean per-agent occupancy over that board's 16 native rollouts for intervention Ai.
- Outline the replaced agent's panel. Mark start positions and initial foods with IDs and levels. Keep grid orientation identical to native coordinates.
- Give factual food collection times in a small annotation. Native CF food markers show collection frequency across samples. Splice markers explicitly say **factual food context retained**; they do not imply simulated collection.
- Use the same occupancy scale across factual/splice/native columns within a setting, with an explicit probability legend. Never rescale individual panels independently. If dynamic range requires a nonlinear display, label it and keep underlying values unchanged.

The overview shows ensemble occupancy, not a single CF path. Per-case detail pages add signed `splice − factual`, `native − factual`, and `splice − native` spatial maps with a common symmetric diverging scale. Positive means more visitation in the first named condition.

## Figure 2: state–action occupancy without an unreadable feature vector

The encoder uses local position and requested action, not the full joint environment state:

`p_i(y,x,a) = count(pre-action position=(y,x), requested action=a) / valid timesteps`

This is 384 bins per agent on 8×8 and 600 on 10×10, for six actions. Food/level context is appended separately. The full joint state–action distribution would be much larger and is not what this mixer receives.

Use two complementary views on each scenario/ego detail page:

1. **Compact matrix:** rows are spatial cells, columns are the six named actions grouped under factual / splice / native CF. Put the three agent matrices alongside each other. Retain the union of visited cells across all three conditions, with one shared deterministic row-major cell ordering and explicit `(row,column)` labels. Omitted cells have exactly zero mass in all compared conditions; export the complete grid as well. No top-k cutoff or PCA/UMAP is needed.
2. **Action-conditioned spatial maps:** six board maps per condition for the selected agent, showing `p(y,x,a)` with a shared scale. These preserve spatial adjacency and reveal differences such as waiting versus LOAD at the same cell. Use the native enum-to-name mapping, not assumed action indices. Keep joint probability rather than normalizing each action slice separately.

Add an action-marginal strip `p(a)` and a separate food/level context strip. The context is exactly `occupancy_goal_context(states, final_state)`: initial food coordinates, then **terminal** (post-episode) remaining-food coordinates, both scaled by `grid_size − 1` with −1 for absent slots, then (8×8 only) the initial agent and food levels. For splices, every entry is factual and copied unchanged; mark it so. For a native CF, the initial-food and level entries equal the factual ones (same initial board), and the terminal-food entries come from that rollout's own final state. Show the native terminal block as a per-slot mean over samples and the fraction of samples in which each food remains. This exposes mismatch that occupancy-only plots can miss.

These views directly show the information available to the mixer. They do not recover temporal ordering or joint coordination from marginal occupancy.

## Figure 3: trajectory timing and ensemble variability

For each scenario/ego, add an agent-by-time requested-action raster and food-alive timeline for the factual trajectory and a deterministic native CF sample (first archived sample). Mark movement/LOAD and collection times. Include a separate donor action raster if its history is available; label its clock as an independent donor clock.

Do not draw simultaneous donor/factual paths as if they formed a valid joint rollout. Means hide multimodality, so allow sample selection and display sample-level distance/score distributions beside the ensemble means. Preserve each trajectory's valid length; do not pad occupancy with invented terminal actions.

## Connect the plots to mixer behavior

For each board and ego, report:

- Saved mixer factual prediction, mean of individual donor-splice predictions, and their raw difference.
- Saved mixer predictions on individually encoded native CFs, plus native teacher scores and realized returns where available.
- Separate frozen teacher factual/CF differences from mixer differences, using the original negative-GAE definition and saved reward moments consistently. Any augmented-score comparison gets a separately labeled table.
- Per-agent total variation between splice and native mean position–action occupancy, together with distributions of pairwise splice/native distances and native/native variability. Reuse `src/maca/occupancy_diagnostics.py` where compatible. State that distance between means can hide sample differences.

Always compute `mean(mixer(signature_sample))`, not `mixer(mean(signature_sample))`; the model is nonlinear. Ensemble heatmaps summarize inputs and are not themselves the scored input. Report raw credits separately from beta-scaled, gated shaping. Native returns provide an outcome reference; there is no splice environment return. Keep score units task-specific.

## Implementation sequence and deliverables

1. **Audit and extract:** identify all primary cases and controls, match sources by task/board/scenario, inspect action mapping and coordinate conventions, recover donor signatures and food context, and write a provenance manifest. Pass the donor-recovery gate before anything else.
2. **Build one complete example:** use the 2-food essential-A2-missing case to produce spatial, state–action and timing panels for all three egos. Verify feature reconstruction against saved mixer inputs before expanding.
3. **Render all eight families:** six spatial atlases (setting × ego), eight scenario detail sets for the main boards, and numerical tables for all five layouts per family in the HTML index. `--all-layouts` adds detail pages for the other boards. Controls appear in the score and distance tables as supplementary comparisons.
4. **Export and validate:** write full occupancy arrays, sample IDs, context blocks, score tables and distance tables. Export PNG/PDF alongside the HTML report and a short guide explaining how to read it.

Place the analysis entry point under `scripts/` and list it in `scripts/README.md`. Create the output directory through `scripts/experiment_paths.py` with existing naming conventions. Record source paths/hashes and a reproduction command. Keep source checkpoints and training outputs unchanged.

Acceptance checks:

- All eight primary families, all three egos, all three agents and both visualization types are present.
- Reconstructed signatures reproduce archived inputs/scores within floating-point tolerance; a splice changes only the selected occupancy block and preserves factual context.
- Every nonempty agent occupancy sums to one; action slices sum to the spatial map, and spatial sums reproduce action marginals. Empty/invalid trajectories are reported explicitly.
- Native CF initial boards match factual boards. Requested actions, realized positions and collection events are distinguished correctly.
- Sample counts, layout IDs, axes, color scales, score definitions and intervention semantics appear in the report. Representative samples are labeled separately from ensemble means.

## Mechanism analysis (future implementation)

> **Status: flagged for future implementation. Not part of this stage.** The visualization above only describes the inputs, so it cannot explain why the mixer generalizes or why MACA outperforms vanilla MAPPO. Each analysis below is a self-contained follow-up on the same frozen checkpoints and archives, with no retraining.

1. **Context versus occupancy ablation.** Rescore factual, splice and native CF signatures with (a) the occupancy blocks replaced by the training-buffer mean occupancy and (b) the context block replaced by its training-buffer mean. If most of the score and credit survives (a) but not (b), the mixer mostly reads terminal food outcomes, not behavior. Use buffer means rather than zeros, because zero is off-distribution for normalized occupancy and BatchNorm.
2. **Input saliency on position–action bins.** Compute gradient × input (or integrated gradients from the buffer-mean baseline) of the mixer output per `(y, x, a)` bin and per context entry, for factual and native CF inputs. Test whether the attribution concentrates on LOAD at food-adjacent cells. That would mean marginal occupancy implicitly encodes the coordination event without temporal order. Aggregate by semantic bin class (LOAD next to food, LOAD elsewhere, moving, NONE) so the result is comparable across boards.
3. **Separability without time.** Within each setting, test whether factual occupancy alone (context removed) linearly separates zero, partial and full outcomes in the saved 1,000-episode buffers. Use a board-disjoint split and a logistic probe; report the accuracy against the context-only probe. High occupancy-only accuracy supports "temporal order is mostly recoverable from where agents LOAD".
4. **Distribution shift of splices.** For each splice and native CF signature, report its distance (TV per block, and the mixer's penultimate-layer distance) to its nearest training-buffer signature, relative to factual holdout distances. This tests whether splice predictions are interpolations or extrapolations.
5. **Vanilla comparison (needs a matching baseline).** Explaining the MACA versus MAPPO gap needs matched vanilla data for the same task. It cannot use the main archive's 8×8 vanilla checkpoint against the supplemental MACA mixer, and the 10×10 archive has no vanilla checkpoint. Before implementing, identify a seed-matched vanilla cohort from walkthroughs 97/98. Compare policy behavior (LOAD-at-food occupancy over training checkpoints), not mixer outputs, since vanilla has no mixer. Without that baseline, this question stays out of scope.

Success criterion: each analysis states a prediction in advance (for example, "ablating context removes more than half of the credit magnitude") and reports whether it held, with sample-level uncertainty over the five layouts and 16 samples.

## Scope boundary

This stage creates an explanatory visualization of existing evidence. It does not retrain mixers, alter credit computation, launch policy training, establish causal correctness from visual similarity, or implement the mechanism analysis above. A subsequent experiment could add reactive-policy CFs or isolate food-context mismatch, but those should not be mixed into this initial comparison.
