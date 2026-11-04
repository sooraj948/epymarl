# Walkthrough 109: Additional unused beta/ramp sweeps

Major design choices: reuse existing task templates, baseline discovery, process
pool, plot and exact normalized AUC export. Add an optional process-pool completion
callback to export results immediately when a variant's four seeds complete.
Keep eight trainers total; finish all full-sight training/analysis before starting
partial-sight tasks. Preserve four established seeds, original step budgets,
cumulative mean-V splice scoring and global-state partial-sight critics.

The launcher is `scripts/run_fresh_beta_ramp.sh`. It schedules 120 new MACA jobs,
reuses completed compatible vanilla, records the complete commands and pairs,
and skips completed seeds on `--resume`. Random draw seed: 20261104. Exclude the
original six pairs and all pairs present in each task's Sacred configurations,
including unfinished attempts and other scoring variants. Each task gets six
pairs from the original 32-pair grid. Runtime plans pin the selection so resume
does not redraw after new records appear.

Dry-run preflight checks all five task rules and pinned vanilla configurations.
Training is separate from dry-run validation. Per-variant outputs include a source
manifest, aggregate and per-seed training/evaluation PNG/PDF, exact common-support
normalized AUC CSVs and a text comparison against vanilla. Failure/cancellation
writes campaign status; the existing pool cleans up active trainer groups.
