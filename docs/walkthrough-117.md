# Walkthrough 117: vanilla SMAC and SMAClite setup (handoff)

## Major design choices

- Reuse stock MAPPO, COMA and QMIX configs; keep MACA disabled and common team rewards.
- Isolate additional environment dependencies in `.venv-smac`, using Python 3.10 with system packages (torch 2.5.1+cu124). Nested venv creation inherits system packages, not the parent `../.TPCA` packages; Sacred/lbforaging were installed locally. Do not modify shared environments.
- Keep all intermediate progress and takeover instructions in this document, per user request.
- Smoke tests precede full training. Launchers belong in `scripts/`; output naming uses `experiment_paths` and plots/AUC are generated automatically.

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
