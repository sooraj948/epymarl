# Fresh episodic Overcooked: 10M steps and 100 evaluation episodes

## Major design choices

- Added `scripts/run_episodic_overcooked_10m.py` for MACA and MAPPO only, four seeds each (1587, 2398, 2875, 3370). Every run starts fresh and trains to 10M environment steps. No prior checkpoints, replay buffers, policy state, or evaluation history is imported. The user explicitly rejected mixing earlier 20-episode evaluations with later 100-episode evaluations.
- Every evaluation point uses 100 stochastic policy episodes, at approximately 50k training-step intervals, from the first evaluation onward. The existing `soft_policies` selector samples actions even when test_greedy=True, matching the reference PyMARLZoo+ actor-critic behavior. K=2, horizon=500, and augmented 97/194 observation/state dimensions are retained.
- Environmental reward is common +20 per delivery plus intermediate shaping rewards. MACA shapes unsuccessful quota episodes, including partial/zero return, with beta=0.1, threshold=-0.01, ramp=0.35 and cumulative-value scoring. Actor/critic settings remain lr=0.0005, entropy=0.01, previous-action input disabled, recurrent policies, and target tau=0.01.
- Added a separate `episode_delivery_reward` info field to the episodic adapter, computed as 20 times delivered-soup count at episode end. This changes logging only, preserving the reward and observation dynamics. Native sparse reward remains independently logged.
- Automatic reports include total return, delivery-only return and quota win rate, both per-seed and aggregate mean ± seed SD, with per-seed and summary AUC CSVs. They use only this fresh suite. Delivery reward is checked against 20 times soup count; total reward is checked against delivery plus partial reward. Final checkpoints use the complete compressed continuation-state support, although this launch itself does not resume old state.

## Validation and live handoff

- Dry-run verified exactly eight jobs, both requested algorithms only, t_max=10M, test_nepisode=100, and no checkpoint_path/load_step arguments.
- `PYTHONPATH=src:scripts MPLCONFIGDIR=/tmp/mpl-overcooked .venv-smac/bin/python -m pytest tests/test_overcooked_episodic.py tests/test_overcooked_final_checkpoint.py -q --disable-warnings`: 6 passed.
- Tmux session: `episodic-maca-mappo-10m-eval100`.
- Suite directory: `results/episodic_overcooked_eval100/cramped_room-K2__maca-b0p1+mappo__reward-norm__10m-eval100-fresh__4seeds__20261111T201601Z_c_1phghw/`.
- Launch: `MPLCONFIGDIR=/tmp/mpl-overcooked .venv-smac/bin/python scripts/run_episodic_overcooked_10m.py --output <suite>`.
- At handoff all four MACA seeds were RUNNING around 19,861–20,000 steps; MAPPO is queued. Saved Sacred configurations confirm test_nepisode=100 and checkpoint_path=''. Each seed's first evaluation occurred at 5,000 steps and delivery-only metrics were present.
- Files: `commands.json`, `launcher.log`, `logs/<method>/`, `combined_comparison.png`, `per_seed_comparison.png`, `auc_per_seed.csv`, `auc_summary.csv`, and native/full final checkpoints under `artifacts/models/`. Reports populate after individual runs finish; live metrics are already in Sacred.

## Walkthroughs 126–130 consolidation

Original documents remain linked to preserve exact commands, paths and historical details:
- [126](walkthrough-126.md): Original K=2 episodic 5M suite and following standard continuation/baselines. That cohort used 20 evaluation episodes; its results remain separate from this fresh study.
- [127](walkthrough-127.md): Added separate delivery-aware evaluation reports from historical standard runs without modifying their partial-only training objective or source artifacts.
- [128](walkthrough-128.md): Prepared standard partial-only 5M-to-10M checkpoint continuations, including restoration checks and limitations. This extension was later stopped after the reward-objective correction.
- [129](walkthrough-129.md): Added corrected standard delivery-plus-partial training, launched fresh 5M runs, and validated complete final-state persistence (targets, reward moments, counters, replay and parent RNG). Earlier experiment artifacts were preserved.
- 130 (this document): Fresh episodic-only 10M MACA/MAPPO study with uniform 100-episode evaluation and no historical state or metrics reused.
