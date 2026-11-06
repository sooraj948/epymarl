# Walkthrough 117: vanilla SMAC and SMAClite setup (handoff)

## Major design choices

- Reuse stock MAPPO, COMA and QMIX configs; keep MACA disabled and common team rewards.
- Isolate additional environment dependencies in `.venv-smac`, using Python 3.10 with system packages (torch 2.5.1+cu124). Nested venv creation inherits system packages, not the parent `../.TPCA` packages; Sacred/lbforaging were installed locally. Do not modify shared environments.
- Keep all intermediate progress and takeover instructions in this document, per user request.
- Smoke tests precede full training. Launchers belong in `scripts/`; output naming uses `experiment_paths` and plots/AUC are generated automatically.
- Full benchmark entry point: `scripts/run_smac_benchmark.sh`; native SMAC `3m`/`2s3z`, usual seeds 1587/2398/2875/3370, equal 2.05M-step budgets, stock learning settings, bounded process pool. Four RTX A5500 GPUs are verified usable outside the sandbox; CUDA remains explicit because no end-to-end GPU speedup was measured. See latest correction below.
- Sparse MAPPO campaign uses the same four seeds and both maps, 4M steps/run and **four** CPU trainers in `epymarl-maca:smac-sparse-mappo`. Sparse rewards are unscaled +1/-1 terminal rewards; stock learner reward standardization remains enabled. See latest campaign checkpoint.
- Consolidated SMAC comparisons: one mean ± sample-SD figure per map/reward mode, plus a common-support AUC table, alongside the original per-seed plots. Completed Sacred runs only; MACA remains absent until its campaign completes. See latest checkpoint.

## Progress

- Existing algorithm configs and both environment wrappers located. Python 3.10 base has torch/Sacred but lacks SMAC/SMAClite/PySC2.
- No StarCraft II installation found at standard paths; `SC2PATH` initially unset. Native SMAC requires the game binary and maps in addition to Python packages.
- Existing unrelated working tree changes are left untouched (AGENTS.md, gymma/MACA files, and partial-baseline scripts/tests).

## Original work checklist (completed; see final checkpoint)

1. Install and import-check environment dependencies.
2. Locate/install StarCraft II and SMAC maps, run direct environment checks.
3. Add resumable six-combination launcher and automatic plotting/AUC.
4. Run short training checks, fix actual compatibility failures, document results and commands here.
5. Update script catalog/README and commit only this task's changes.

## Intermediate checkpoint

- Python packages installed in `.venv-smac`; compatible pins recorded in `requirements-smac.txt`. Two pip installs initially overlapped; PySC2 is being reinstalled sequentially to ensure the requested 3.0.0 pin.
- User explicitly accepted Blizzard's AI/ML license. Downloading `https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip` to `3rdparty/SC2.4.10.zip`. Extract with `unzip -P iagreetotheeula`, then install SMAC maps. Runtime must stay excluded from Git.
- Added `scripts/run_smac_baselines.py`; dry-run succeeded. SMAClite one-seed smoke suite started with `--smoke --envs smaclite --seeds 1`.
- Fixed SMAClite reset return contract and marked time-limit truncations with `info.episode_limit=True`, preserving learner bootstrapping. Legacy seed method now uses Gymnasium reset.
- Official installation sources: https://github.com/oxwhirl/smac and https://github.com/Blizzard/s2client-proto .

## Validation checkpoint (21:50 UTC)

- `2s3z` is the shared default. SMAClite does **not** register `3m`; initial `3m` worker startup failed and waited on its pipe. Retained failed logs in `results/smac_baselines/smaclite-3m__mappo+coma+qmix__reward-norm__240__1seeds__20261105T214552Z_y9k7w16w`. New launcher validates SMAClite map registration before spawning workers and kills the whole process group on smoke timeout.
- SMAClite MAPPO, COMA, QMIX all completed real smoke training (seed 1, requested 240 steps, 30-step horizon, batch size 2). Actual collected steps overshoot to 300/300/270 because training collects whole episodes. Finite actor/critic or TD updates and evaluation returns observed. All win rates are zero at this tiny budget; this is an integration check, not a performance benchmark.
- SMAClite artifacts: `results/smac_baselines/smaclite-2s3z__mappo+coma+qmix__reward-norm__240__1seeds__20261105T214727Z_vy7azp8u/{commands.json,status.json,learning_curves.png,auc.csv}`. Sacred IDs are MAPPO/COMA/QMIX `results/sacred/<algorithm>/2s3z/1`.
- `./.venv-smac/bin/python -m pytest -q tests/test_smac_baselines.py`: **2 passed**. Tests use real SMAClite reset/action masks/time-limit behavior and verify completed-only reuse.
- StarCraft II 4.10 and SMAC maps installed under `3rdparty/StarCraftII` (Base75689). PySC2 confirmed pinned to 3.0.0.
- Native SMAC failed in sandbox with `portpicker.NoFreePortFoundError` (local sockets blocked). Authorized elevated rerun started in `results/smac_baselines/sc2-2s3z__mappo+coma+qmix__reward-norm__240__1seeds__20261105T214948Z_ea8gmjii`; game binary starts and listens on local API ports. Earlier sandbox attempt: same prefix, suffix `20261105T214818Z_yw3nkfw0`.
- Resume check started for the completed SMAClite suite: same command plus `--output <suite path>`. It should report all three as reused and not launch new trainers.

## Final checkpoint / takeover instructions

**Setup and integration validation complete.** All six combinations completed training on `2s3z`, seed 1. Every recorded numeric training/evaluation metric was checked for finiteness, including learner loss metrics. Native SMAC recorded 2/2/3 evaluation points (MAPPO/COMA/QMIX); SMAClite recorded 3 each. Regression tests: 2 passed. `pip check`: no broken requirements. Task-specific diff whitespace check passed (unrelated pre-existing AGENTS.md whitespace left alone).

Combined suite (all six existing runs reused, no retraining):
`results/smac_baselines/sc2-2s3z+smaclite-2s3z__mappo+coma+qmix__reward-norm__240__1seeds__20261105T215148Z_6cah545c`.
Read `status.json` for exact Sacred paths and `commands.json` for effective merged configs and invocation settings. `learning_curves.png` separates environments; `auc.csv` includes evaluation return/win-rate AUC per seed and observed integration interval. The AUC is descriptive: episode collection overshoots the budget and sampling grids differ; this tiny smoke budget cannot rank algorithm quality. Stock QMIX's `use_rnn=False` and all stock reward-normalization choices were retained.

The launcher defaults to CPU, both environments, `2s3z`, seeds 1/2/3 and 2,050,000 training steps. It runs jobs sequentially. Smoke mode uses smaller rollout/replay batches to force real learner updates quickly, and a 30-step horizon only for SMAClite. Native SMAC retains the real map horizon. No full-budget benchmark was launched; the completed work establishes that all six paths train and evaluate successfully.

From the repository directory:

```bash
# Repeat integration validation: all six matching completed runs are reused.
.venv-smac/bin/python scripts/run_smac_baselines.py --smoke --seeds 1

# Preview a full benchmark without creating output or launching training.
.venv-smac/bin/python scripts/run_smac_baselines.py --dry-run

# Full benchmark, when needed (18 jobs, sequential).
.venv-smac/bin/python scripts/run_smac_baselines.py

# Resume: supply the same settings as the suite's original command.
.venv-smac/bin/python scripts/run_smac_baselines.py --smoke --seeds 1 --output results/smac_baselines/sc2-2s3z+smaclite-2s3z__mappo+coma+qmix__reward-norm__240__1seeds__20261105T215148Z_6cah545c

.venv-smac/bin/python -m pytest -q tests/test_smac_baselines.py
```

Native SMAC needs permission to bind localhost sockets when run under Codex's network sandbox. Run the launcher outside that sandbox; SMAClite works inside it. The launcher derives repository paths from its own location, so absolute script invocations also work from another working directory. `src/envs/__init__.py` supplies the repository's `3rdparty/StarCraftII` default because subprocesses run from the repository root; alternatively set `SC2PATH` explicitly.

Fresh environment recreation:

```bash
python3.10 -m venv --system-site-packages .venv-smac
.venv-smac/bin/python -m pip install -r requirements-smac.txt
mkdir -p 3rdparty
curl -fL --retry 2 -C - -o 3rdparty/SC2.4.10.zip https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip
# User accepted Blizzard's AI/ML license in this session before extraction.
unzip -q -P iagreetotheeula 3rdparty/SC2.4.10.zip -d 3rdparty
curl -fL -o 3rdparty/SMAC_Maps.zip https://github.com/oxwhirl/smac/releases/download/v0.1-beta1/SMAC_Maps.zip
unzip -q -n 3rdparty/SMAC_Maps.zip -d 3rdparty/StarCraftII/Maps
```

The local runtime and venv are ignored by Git; results remain in the existing ignored results tree. Existing unrelated modifications were not staged. No further implementation steps are pending. Longer benchmarks or different maps can be run using the documented launcher when requested.

## Benchmark launcher checkpoint (2026-11-05)

User requested a ready-to-run script for `3m` and `2s3z`, prescribed MAPPO/COMA/QMIX settings, a suitable step budget and resource-aware parallelism. Added `scripts/run_smac_benchmark.py` and executable `scripts/run_smac_benchmark.sh`. **No benchmark was launched.**

- Recommendation: **2,050,000 environment steps per algorithm/map/seed**, five seeds (1–5), 30 jobs total. This is the [upstream EPyMARL SMAC budget](https://github.com/uoe-agents/epymarl/blob/main/src/config/envs/sc2.yaml). MAPPO/COMA algorithm YAMLs contain longer generic budgets; the benchmark deliberately uses the same SMAC budget for all three algorithms. Steps count joint environment transitions (summed across rollout workers), not per-agent actions or StarCraft engine frames. Whole-episode collection can overshoot slightly. This is a starting comparison budget, not a convergence guarantee.
- All stock learning settings preserved and regression-tested. MAPPO/COMA use ten parallel environments and batch/buffer size ten; QMIX keeps its episode runner, batch size 32, buffer 5000 and checked-in `use_rnn=False`. No learning-rate, entropy, PPO, critic, mixer, exploration, normalization, or architecture tuning. Evaluation: 100 greedy episodes every 50k training steps. Save latest model checkpoints. Explicitly pin game version to the **string** `'4.10'` (a bare numeric 4.10 becomes 4.1 during parsing).
- Resource snapshot: 128 logical CPUs, 64 physical cores, ~126 GiB available memory, host load ~34. NVIDIA driver unavailable (`nvidia-smi` failed). Default at most **three trainers**, up to 30 StarCraft instances for concurrent MAPPO/COMA jobs; QMIX uses one per trainer. Bound further by detected effective CPU ceiling divided by 12 and available memory divided by 16 GiB. Estimates are conservative capacity checks, not exclusive reservations. BLAS/OpenMP threads capped at one per trainer using existing `run_comparison.run_pool`.
- CUDA is opt-in (`--device cuda`); preflight rejects unavailable CUDA rather than silently changing the run. SC2 simulation always runs on CPU. Small 3m/2s3z networks may not benefit from GPU inference overhead; no GPU speedup was measured here. Use `CUDA_VISIBLE_DEVICES` to select an allocated GPU. Concurrency remains bounded by CPU and memory; lower `--max-parallel` for GPU memory contention.
- Reuses completed runs by identity plus exact merged config comparison; resume rejects changed configs. A suite lock prevents concurrent launches into the same output. Local socket/runtime/map/import checks run before trainers. SIGINT/SIGTERM stop pool process trees; incomplete work remains resumable. `--output` resumes completed whole runs; it restarts interrupted runs rather than restoring optimizer/replay/RNG state mid-run.
- Outputs under `results/smac_baselines/smac-3m+2s3z__mappo+coma+qmix__reward-norm__2050k__5seeds__<UTC>_<id>`: commands/config snapshots, statuses, resources, per-run logs, pool summary, latest checkpoints, learning curves and per-seed AUC CSV. Plots/AUC regenerate after every completed run and on exit. Sacred records retain their existing algorithm/map IDs. AUC includes each run's observed integration interval; inspect interval columns before comparisons.

```bash
# From epymarl-maca; wrapper also works via an absolute path from elsewhere.
./scripts/run_smac_benchmark.sh --dry-run
./scripts/run_smac_benchmark.sh

# Fewer simultaneous trainers, or selected seeds:
./scripts/run_smac_benchmark.sh --max-parallel 2 --seeds 1 2 3

# Optional allocated GPU host (unbenchmarked here):
CUDA_VISIBLE_DEVICES=0 ./scripts/run_smac_benchmark.sh --device cuda --max-parallel 2

# Resume with all original options, including device and seeds:
./scripts/run_smac_benchmark.sh --output /absolute/path/to/suite
```

Validation: `bash -n scripts/run_smac_benchmark.sh`; dry-run printed all 30 prescribed commands with no experiment directories created; dry-run from an unrelated working directory passed. `.venv-smac/bin/python -m pytest -q tests/test_smac_benchmark.py tests/test_smac_baselines.py`: **5 passed**. New tests check every stock algorithm setting, CUDA/CPU identity separation, resource limits and external-directory wrapper behavior. Earlier six real training smoke checks remain the environment integration evidence; full prescribed-batch benchmark throughput has not been measured. README/script catalog updated. Continue using this single handoff document per the user's instruction.

## Latest correction: usual four seeds and GPU access

User requested the usual four seeds. Benchmark defaults now use **1587, 2398, 2875, 3370**, producing **24 runs** over both maps and three algorithms. The preceding five-seed checkpoint describes the initial script, not the current defaults. Step budget, learning settings and concurrency cap are unchanged. README/catalog and config/dry-run regression checks updated.

The earlier conclusion that this host lacked a working NVIDIA driver was incorrect: it came from the sandbox hiding `/dev/nvidia*`. An elevated host check found **four NVIDIA RTX A5500 GPUs, 24,564 MiB each**, driver 535.216.03. PyTorch 2.5.1+cu124 reports CUDA available and four devices outside the sandbox. A tiny allocation and tensor arithmetic succeeded on every GPU (result 16.0 on each). Inside the sandbox, PyTorch sees zero GPUs and NVML cannot initialize.

GPU free-memory snapshot during compute checks: GPU 0 ~3.91 GiB, GPU 1 ~2.44 GiB, GPU 2 ~13.24 GiB, GPU 3 ~2.44 GiB. These are shared devices; GPU 2 was at 100% utilization in the preceding `nvidia-smi` snapshot, so free memory alone does not identify an idle device. No training or throughput benchmark was launched. CPU remains the script default, with working CUDA opt-in; no claim of CUDA speedup for these small models has been established.

```bash
# Current defaults: 24 runs, usual four seeds, 2.05M steps each.
./scripts/run_smac_benchmark.sh --dry-run
./scripts/run_smac_benchmark.sh

# CUDA example outside the sandbox, on an allocated/available GPU:
CUDA_VISIBLE_DEVICES=0 ./scripts/run_smac_benchmark.sh --device cuda --max-parallel 2
```

When run through Codex, native SMAC needs elevated socket access and CUDA also needs host device access. Running from a normal host terminal avoids the sandbox restrictions. CUDA is selected by `--device cuda`; `CUDA_VISIBLE_DEVICES` controls physical GPU visibility for all trainers. Resume an older five-seed suite only with its original explicit `--seeds 1 2 3 4 5` options. The four-seed defaults apply to new suites.

## Active tmux benchmark (2026-11-05 22:23 UTC)

User requested CPU seed parallelization and tmux. Started the real benchmark in existing session **`epymarl-maca`**, new window **`1:smac-baselines`**, with `remain-on-exit` enabled to preserve completion/error output.

- Command: `./scripts/run_smac_benchmark.sh --device cpu --max-parallel 8`.
- Actual concurrency: **7 trainers**, reduced from eight by the launcher's available-memory estimate of 16 GiB per trainer.
- 24 jobs, seeds 1587/2398/2875/3370, both maps, all three stock algorithms, 2.05M steps each.
- Active output: `results/smac_baselines/smac-3m+2s3z__mappo+coma+qmix__reward-norm__2050k__4seeds__20261105T222314Z_dtud8zk5`.
- Startup confirmed seven trainer processes launched (first four 3m MAPPO seeds and first three 3m COMA seeds). Jobs run as host processes outside the sandbox, allowing native SC2 sockets.
- Attach: `tmux attach -t epymarl-maca`, then select window 1, or `tmux select-window -t epymarl-maca:smac-baselines` from an existing tmux client.
- Monitor `status.json`, individual logs and eventual `summary.json` in the active output directory. Curves/AUC regenerate after each completed seed. Do not start a duplicate launcher while this window is active.
- If interrupted, resume with `./scripts/run_smac_benchmark.sh --device cpu --max-parallel 8 --output <active output above>`; completed runs will be reused.

## Active sparse MAPPO campaign (2026-11-06 00:13 UTC)

User requested MAPPO on sparse-reward `3m` and `2s3z`, 4M steps each, plotting/AUC tables and tmux. User corrected concurrency to **max parallel 4**. The interrupted earlier eight-trainer launch did not create a tmux window; confirmed before launching the corrected campaign. Dense campaign remains separate.

- Actual command: `./scripts/run_smac_benchmark.sh --algorithms mappo --reward-mode sparse --steps 4000000 --device cpu --max-parallel 4`.
- Session/window: **`epymarl-maca:3`**, named **`smac-sparse-mappo`**, `remain-on-exit` enabled.
- Output: `results/smac_baselines/smac-sparse-3m+2s3z__mappo__reward-norm__4m__4seeds__20261106T001320Z_sv18_6im`.
- Eight jobs total, seeds **1587/2398/2875/3370** on both maps. Four trainers launched; 3m seeds run first, then 2s3z seeds fill freed slots. Up to 40 SC2 worker instances, CPU-only, one BLAS/OpenMP thread per trainer.
- Environment: `reward_sparse=True`, `reward_scale=False`, terminal win +1, defeat -1, other steps/timeouts 0. No damage/kill shaping. Stock MAPPO reward standardization remains enabled; logged evaluation rewards are raw environment rewards. Other learning hyperparameters unchanged, ten rollout workers, greedy 100-episode evaluations every 50k steps, latest checkpoints saved.
- Launcher now accepts `--algorithms` and `--reward-mode`; effective configs include sparse flags in run identity and output names identify sparse mode. Matching completed jobs are reused and changed-config resumes are rejected.
- Outputs after each completed run and at exit: `learning_curves.png`, existing per-seed `auc.csv`, new `auc_common_support.csv`, `auc_summary.csv` and human-readable `auc_summary.txt`. Summary tables report raw and interval-normalized AUC plus last evaluation value, mean and **sample SD** across completed seeds, for return and win rate. Integration uses linear interpolation on common observed support within each map/metric, clipped to training budget, without extrapolation. Single-seed SD is unavailable. Tables are partial until all seeds finish; common support can change as seeds finish.
- Regression checks before launch: **7 passed** (`tests/test_smac_benchmark.py` and `tests/test_smac_baselines.py`). Added sparse/dense identity and stock-batch checks, plus numerical common-support AUC/sample-SD coverage. Dry run verified eight sparse MAPPO commands. Task-specific whitespace checks passed.
- Existing unrelated MACA/SMAC development changes in `src/run.py`, runners and other files were inspected only to confirm vanilla compatibility, and not staged or reverted.

Attach with `tmux attach -t epymarl-maca` and select window 3, or `tmux select-window -t epymarl-maca:smac-sparse-mappo` from a tmux client. To resume after interruption, use the exact command above plus `--output <sparse output path>`. Do not start duplicate campaigns while the window is active.

## Consolidated comparison checkpoint (2026-11-06)

- Dense baseline finished 24/24, sparse MAPPO finished 8/8. MACA campaign failed at startup and completed 0/16; none of its vanilla reference rows were treated as MACA results.
- New `scripts/plot_smac_consolidated.py` reads existing suite manifests, statuses and completed Sacred records, validates identities, rejects duplicates, and generates comparison artifacts without retraining or altering per-seed artifacts. It accepts explicit `--suites` to update or change the inputs when MACA finishes. Source paths, original labels, seed and reward mode are saved in `sources.json`.
- Output: `results/smac_comparisons/smac-dense+sparse-3m+2s3z__mappo+coma+qmix__reward-norm__2050k-4m__4seeds__20261106T165245Z_1ksqbjus`. PNG/PDF files `dense_3m`, `dense_2s3z`, `sparse_3m`, `sparse_2s3z`; `auc_summary.csv` includes raw and normalized AUC and last recorded evaluation mean/sample SD for return and win rate. Dense panels compare all three baseline methods; sparse panels contain MAPPO only.
- Each panel's x-range is the intersection of actual logged intervals across methods and seeds, clipped to training budget; curves are linearly interpolated at the union of evaluation steps. AUC is integrated on the same interval and divided by its span for normalized AUC. Last-recorded evaluation is reported separately and may occur at different steps across seeds. Shaded sample-SD bands are not confidence intervals and can extend beyond the physical win-rate range. Dense and sparse results have different reward scales and are not overlaid. Four completed seeds per method; n is shown in legends.
- Recreate with `.venv-smac/bin/python scripts/plot_smac_consolidated.py`; no need to rerun training. Tests `tests/test_smac_consolidated.py tests/test_smac_benchmark.py tests/test_smac_baselines.py`: **8 passed**. Visual review confirmed dense 3m figure. Script catalog updated. The task did not modify unrelated working-tree changes.
