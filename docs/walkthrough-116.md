# Walkthrough 116: per-agent gradient alignment

## Major design choices

1. **Per-agent gradients come from the same graph as the team gradient.** For each agent i the score-function gradient uses only that agent's terms (`∇ log π(a_i,t | h_i,t) · A_i,t`), in the shared-parameter space. The per-agent gradients sum exactly to the team gradient (relative error ≤2e-7), so the existing team results are unchanged. Cost is ~1.5× per checkpoint.
2. **Two per-agent comparisons are saved.** `mc_delta_agent{i}` is cos(agent i's own environmental gradient, agent i's own shaping gradient) and is the one plotted. `mc_delta_agent{i}_vs_team` compares agent i's shaping gradient with the team environmental gradient (CSV only).
3. **Per-agent reference reliability.** An agent's environmental gradient carries only part of the signal, so it is noisier than the team's. It gets its own repeated half-splits (`reference_splits_agents.csv`, same halves as the team splits) and the same ≥0.5 median criterion. This keeps 39–46 of 128 checkpoints per agent versus 75 for the team.
4. **Per-agent credit is shown next to alignment.** Bottom row: mean signed applied credit (beta × normalized credit) per agent over the intrinsic pool, unfiltered, because it does not depend on gradient reliability.
5. **Computed for 15×15 only** (`--per-agent-tasks 15x15_4p3f`). 8×8 is omitted from all figures because its reference is noise, so per-agent work there would be wasted. Results cached without per-agent data stay valid (the cache key changes only when per-agent is on).

## Results (15×15, rerun controls; descriptive)

| agent | reliable checkpoints | mean own-alignment cos | fraction of checkpoints > 0 | mean credit, 0.8–1.6M |
|---|---|---|---|---|
| 0 | 41/128 | −0.14 | 0.34 | −0.0060 |
| 1 | 46/128 | −0.08 | 0.46 | −0.0059 |
| 2 | 41/128 | −0.05 | 0.46 | −0.0081 |
| 3 | 39/128 | +0.07 | 0.56 | −0.0080 |

- Per-agent alignment is noisy (individual values span about −0.9 to +0.9) and the means are close to zero for every agent. Checkpoints within a seed are correlated, so no confidence claim is made from pooling them.
- All four agents receive net negative credit, concentrated at 0.8–1.6M steps and shrinking afterwards, with similar magnitude across agents (agents 2 and 3 slightly larger). Nothing here points to one agent's shaping behaving differently from the others.

## Files and commands

Outputs in each analysis folder: `figures/alignment_per_agent_<task>.{pdf,png}`, `reference_splits_agents.csv`, `aggregate_agents.csv`, plus `mc_delta_agent*` rows in `alignment.csv`. Regenerated for the step-A and step-C folders (15×15 analysed with per-agent gradients on 4000/1000 episodes).

```bash
../.TPCA/bin/python scripts/analyze_checkpoint_gradients.py --per-agent-tasks 15x15_4p3f --control-campaign <ablation campaign> --output <existing analysis dir>
../.TPCA/bin/python scripts/plot_gradient_alignment.py --analysis <analysis dir>
```

Fix made along the way: cached results from before this change have no `agent_splits` key; the writer now tolerates that.
