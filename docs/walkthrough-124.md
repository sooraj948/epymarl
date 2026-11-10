# Enable MACA credit on positive partial-reward episodes

## Major design choices

- The Overcooked launcher now explicitly enables `maca.shape_wins=True`. Previously, positive environmental return made an episode ineligible, suppressing MACA credit on episodes with intermediate shaping rewards. All Overcooked episodes are now eligible, including zero-return and positive-return episodes.
- Overcooked continuously generates orders and has no LBF-style fully cleared task state. A soup delivery does not end the task. The configured horizon truncates episodes, so eligibility includes every episode; no fictitious completion threshold was introduced.
- This changes eligibility only. The existing 50-episode mixer fit requirement and beta schedule still determine readiness and applied weight. Common environmental shaping rewards remain common; MACA adds individual credit during training.
- Added `--methods` selection to the launcher so MACA can be rerun independently. The four new runs use fresh fingerprints and output directories, retaining the earlier experiments and their baseline queue.

## Live handoff

- Tmux session: `overcooked-maca-all-episodes`.
- Suite: `results/overcooked_comparison/cramped_room__maca-b0p1-all-episodes__reward-norm__3m-partial__4seeds__20261110T163908Z_isuq3jg2/`.
- Four seeds: 1587, 2398, 2875, 3370. Budget 3M steps each, horizon 500, partial common reward, lr=0.0005, entropy=0.01, beta=0.1, threshold=-0.01, ramp=0.35, cumulative-value score.
- The MACA-only dry-run generated four commands, each enabling shape_wins. All four live Sacred configurations were verified RUNNING with shape_wins=True. Initial metrics were pending at this check. Logs, automatic per-seed plots, and AUC reports use the existing suite machinery.
- Resume with `scripts/run_overcooked_comparison.sh --methods maca_mappo --reward-modes partial --output <suite>`.
