# Walkthrough 92: Keep only the latest model checkpoint in future runs

## Major design choices

1. **Enforce retention centrally for every registered learner.** The shared
   `src/run.py` training loop uses `utils.checkpointing.save_latest_checkpoint()`
   for MAPPO, MACA, COMA, QMIX and the other algorithms. All launchers using
   `src/main.py` inherit this policy. There is no retention hyperparameter or
   additional launcher flag; `save_model=False` still disables model saving.
2. **Publish a complete checkpoint before deleting the previous snapshot.** Save
   the learner's full actor/critic/optimizer/MACA state into a hidden temporary
   directory inside the run's model folder. After the saver returns, atomically
   rename that directory to the numeric training timestep, then remove older
   numeric directories in that same run. Readers do not discover partially
   written numeric checkpoints. A save/rename exception removes staging and
   leaves the previous checkpoint intact.
3. **Save the actual final trained state.** After the training loop exits,
   perform one final save when the last periodic checkpoint has a different
   timestep. If the last iteration already saved, skip the duplicate. Native
   full-episode collection can exceed `t_max`; the checkpoint name records the
   actual final environment step.
4. **Apply the same retention to local W&B mirrors.** The optional copied-model
   directory uses the same staged publication and pruning helper. A mirror
   failure cannot turn the valid local checkpoint into a partial model.
5. **Limit deletion to the run being saved.** Keep nonnumeric metadata/folders,
   other runs and symlink targets. Reject overwriting an existing checkpoint or
   replacing a newer saved timestep with an older one. Old historical run folders
   are not globally pruned by this source change; the earlier approved cleanup
   retained its two latest snapshots per historical run.

## Behavior and files

`save_model_interval` retains its existing meaning as the periodic save
frequency, but successful periodic saves replace the previous recovery point
instead of accumulating a history. Completion leaves one numeric checkpoint
containing the normal learner files, including `maca_state.th` or `qmix_lbf.th`
when appropriate. Plots, Sacred records/metrics, configs, donor banks and episode
credit ledgers remain separate and are not retention targets. Numeric loading
and `load_step=0` (choose the largest timestep) remain compatible.

Changes are in `src/utils/checkpointing.py`, `src/run.py`, configuration comments
in `src/config/default.yaml`, the operational README and
`tests/test_checkpoint_retention.py`. Learner/controller `save_models(path)` APIs
remain unchanged for explicit callers and existing round-trip tests. The policy
applies when a new training process imports the updated common runner; it does
not hot-patch a process that already loaded the old loop.

The atomic publication is a same-filesystem rename after normal serialization,
not a guarantee of durability across storage/power failure. An uncatchable kill
can leave hidden staging files; the previous numeric checkpoint remains
untouched. If filesystem errors prevent pruning, the helper raises rather than
reporting that retention succeeded. Normal successful saves retain one snapshot.

## Validation on 2026-10-28

- **All 107 repository tests pass.** Ten new checks cover repeated retention,
  preservation of unrelated files/runs and symlink targets, failed partial saves
  (including disk-full and interruption), failed rename, empty saves, rejection
  of duplicate/regressing timesteps, local W&B mirrors, final-state saving,
  skipping a duplicate final save and honoring `save_model=False`.
- Four real short jobs completed: stock MAPPO, level-aware MACA MAPPO, stock COMA
  and MACA summed-credit QMIX. They used the normal entry point, seed 1587,
  `Foraging-8x8-2p-2f-coop-v3`, `t_max=6000`, saving enabled and a 1k periodic
  interval. Every job ended with **exactly one checkpoint**, complete expected
  learner files and no staging directory. The final step is 6500 for the three
  parallel-episode learners and 6050 for QMIX's single-episode runner.
- Evidence is under
  `results/checkpoint_retention/8x8_2p2f_coop__mappo+maca_mappo+coma+maca_qmix_sum__reward-norm__6k__1seeds__20261028T142717Z_70n62oob/`:
  command manifest, trainer logs, completed pool summary and
  `retention_validation.json`. These are execution/serialization checks, not
  learning-performance comparisons. Git whitespace checks pass.
