# Frozen vanilla critic for true CF

Design choices: train a fresh vanilla MAPPO teacher on 15x15 4p3f, seed 1587,
for 3M steps; save its final critic together with the reward-normalization
mean, variance and count. Start a fresh true-CF policy with the same seed;
freeze the teacher and its normalization while the policy's own critic and
reward normalizer continue learning. This follows the requested fresh vanilla
training approach rather than recalibrating the historical checkpoint.

1. Extend vanilla PPO checkpoints with a versioned teacher bundle containing
   critic weights, normalization and compatibility metadata (task, seed,
   discount, critic dimensions and input options). Preserve existing files.
2. Add optional teacher loading to MACA. Validate metadata, load a separate
   frozen critic, and keep its reward transform fixed for cumulative-value
   scoring. Retain online scoring as the default and support device movement.
3. Add a sequential launcher in scripts/: vanilla 3M, then true CF 3M with
   K=8, beta .065, ramp .7 and cumulative_value_mean. Use experiment_paths,
   record commands and the selected teacher path, support dry runs and reuse
   completed stages. Generate the existing comparison plots and AUC table.
4. Verify bundle round trips, incompatible metadata rejection, immutable
   teacher weights/moments and launcher ordering with focused tests and a
   short end-to-end smoke run. Do not start the full experiment automatically.

Existing unrelated workspace edits will be preserved. The historical critics
remain untouched; no logs or trajectories are needed for implementation.
