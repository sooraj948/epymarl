# Walkthrough 107: Factual, splice and native-CF occupancy visualization

## Major design choices

1. **Visualize the inputs the saved mixer actually receives.** Reuse the walkthrough-93 archives and the two saved MACA checkpoints: the supplemental 8×8 3p2f checkpoint (seed 2875, step 1,902,154, level inputs, 1,165-dim) and the main 10×10 3p3f checkpoint (seed 1587, step 3,805,140, no level inputs, 1,812-dim). Show per-agent position–action occupancy `p(row, col, a)` and its spatial sum. Do not use a learned embedding. The two settings use different mixers and units, so compare within a setting only.
2. **Keep the three interventions distinct.** A splice replaces one agent's occupancy block with each of the 16 original donors (from `maca_state.th`) and keeps the partner blocks and the whole food/level context factual. It has no return or collection events. A native CF is an archived rollout with a uniform-random ego and recorded teammate requested actions replayed natively. Every agent's path and the terminal food can change, and its context comes from its own states. Scores are always `mean(mixer(sample))`.
3. **Donor recovery and reconstruction are hard gates.** Every factual, splice-sample, native-sample and negative-GAE teacher score is rebuilt from disk and must match the archive (tolerance 1e-5 for float32 mixer outputs, 1e-6 for the teacher). Native initial boards must equal the factual boards. Occupancies must sum to one, and splices may change only the selected block. Source checkpoint and archive hashes are checked again after rendering. The run fails on any mismatch.
4. **Keep it readable and honest.** There are six spatial atlases (setting × ego) with four families × three conditions × three agents each. Rendered detail is for the first archived (main) board per family. All five boards, all samples and controls go to CSV/NPZ, and `--all-layouts` renders the rest. There is one setting-wide occupancy scale (square-root display) and one symmetric difference scale (signed square-root display); exported values are unchanged.
5. **The mechanism question is not answered here.** Why the mixer generalizes, and why MACA beats vanilla MAPPO without temporal input, is planned as a separate future analysis: context-vs-occupancy ablation, saliency, occupancy-only separability, splice distribution shift, and a matched vanilla baseline. See the [plan](plan-mixer-counterfactual-visualization.md#mechanism-analysis-future-implementation).

## What the figures show

Over the eight primary families and main+other layouts, context excluded:

| Setting | Replaced agent: TV between splice and native means | Pairwise splice×native TV | Pairwise native×native TV | Partner TV between means | Partner position divergence under native CF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8 3p2f | .580 | .925 | .849 | .049 | .055 |
| 10×10 3p3f | .696 | .956 | .863 | .040 | .041 |

- Donor occupancy is spread across the board from each donor's own start position. Native-CF ego occupancy stays anchored to the factual start. Splice/native distance clearly exceeds native/native spread.
- Fixed teammate actions keep partners close to their factual paths: 3–9% of steps diverge, with the most divergence in essential-A2-missing (8.5%) and the bridge (7.7%). Partner blocks are therefore nearly identical in the splice and the native CF. The key differences are the ego block and the terminal-food context.
- The same saved mixer gives very different credit for the two inputs. Native-CF mixer credit tracks the native negative-GAE teacher credit: the correlation across main+other layouts × egos is .76 for 8×8 and .69 for 10×10. Splice credit does not (−.53 and −.29). In the collector families, native mixer credit is negative, like the teacher (for example, bridge A1 is −1.31 against a teacher value of −1.98), while splice credit is positive (+.15). The splice/teacher disagreement documented in walkthrough 93 is therefore associated with the splice inputs (off-path donor occupancy plus retained factual terminal food), not with the mixer's response to physically realized CFs. This is descriptive, not a causal test; the mechanism analysis is the follow-up.
- Native CF samples are multimodal: rare rescue samples (for example 3/16 in essential-A2-missing) score about 1.3 units lower. Means hide this, so the timing pages show per-sample scores.

## Per-sample explorer (correction)

The mixer never receives an averaged occupancy. Production scores each of the 16 splice signatures and each of the 16 native signatures separately, then averages the **scores** (`probe_frozen_scenarios.py:418`). The ensemble-mean maps in the static atlases, differences and action maps are display summaries of an input that does not exist. Read them only as a description of spread, never as "what the mixer saw".

`scripts/build_cf_sample_explorer.py` writes `explorer.html` into the output folder. It shows one donor splice (donor 0–15) and one native rollout (sample 0–15) at a time, for any of the five boards, scenario and replaced agent. Each view has per-agent visitation with the time-ordered path, LOAD and collection markers, every per-sample mixer score with the selected samples highlighted, the context block, requested-action timelines and the replaced agent's action-split input. Data are rebuilt through the same `Setting` reconstruction (70/70 case checks). In-page credits recomputed from the per-sample scores match `scores.csv` within 1e-4 (rounding of embedded values).

```bash
cd /scratch/cluster/sooraj/epymarl-maca/scripts
../../.TPCA/bin/python build_cf_sample_explorer.py --output ../results/mixer_cf_visualization/<run>
```

## Artifacts and validation

Output: [mixer CF visualization](../results/mixer_cf_visualization/lbf2tasks__mixer-cf-occupancy-visualization__reward-norm__1902154-3805140__2seeds__20261102T174605Z_y6_96m4b/index.html).

- `index.html`, `<setting>__<family>.html`, `README.md`: report, per-family pages with score/distance tables for all five layouts, and a reading guide.
- `figures/`: six atlases plus, per main board and ego, difference maps, the state–action matrix, action-conditioned maps with action-marginal and context strips, and timing rasters with sample-level score/TV distributions (PNG and PDF, 204 files).
- `scores.csv`: mixer factual, splice and native CF means and SDs, raw credits, teacher scores, native returns and archived applied shaping, per case and ego, controls included.
- `distances.csv`: TV/JS/Hellinger between means and pairwise distances, per agent role, with partner divergence and blocked requested moves. `samples.csv`: every splice and native sample. `occupancy/*.npz`: complete arrays.
- `manifest.json`, `validation.json`: sources, SHA-256s, git revision, conventions, and 104/104 passing checks.

New code only: `scripts/visualize_mixer_counterfactuals.py` and `tests/test_mixer_cf_visualization.py` (5 tests). It reuses `frozen_models`, the production encoder and context, and `occupancy_diagnostics`, and changes no existing code.

```bash
cd /scratch/cluster/sooraj/epymarl-maca
../.TPCA/bin/python scripts/visualize_mixer_counterfactuals.py            # add --all-layouts, --native-sample k
../.TPCA/bin/python -m pytest tests/test_mixer_cf_visualization.py -q
```
