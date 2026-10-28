# Walkthrough 96: Lower beta, native true CF and return-conditioned GAE/V campaign

## Major design choices

1. **Seven cohorts, four matched seeds, 3M each.** Apply the requested provisional 3M budget to every new run, including the three lower-beta repetitions of former experiments 1–3. Use seeds 1587/2398/2875/3370, shared recurrent MAPPO, 50-step episodes, environment reward normalization and the existing performance beta ramp. There are 28 new jobs and 84M budgeted policy environment steps. Reuse completed vanilla references, rather than train more baselines.
2. **True CF means native reactive joint trajectories without a mixer.** Reconstruct the factual initial board in a separate simulator; randomize one ego over all six requested actions; run teammates' current stochastic policy on their counterfactual observations with fresh local recurrent states. Average three full native joint rollouts per ego. End at native termination or the configured 50-step horizon, independently of factual length. Food collection, collisions, levels and teammate reactions evolve together. This is a uniform-random ego intervention, not agent removal or recorded teammate-action replay.
3. **Use each scored trajectory's own raw return for the sign switch.** At zero return the score is negative mean GAE or negative mean V; above zero it is positive mean GAE or positive mean V. The same rule applies independently to factual and native CF trajectories. Splice mixers learn the signed factual targets, then predict hybrid scores; a spliced signature has no simulated reward sequence. Enable shaping for R<1 with remaining food, excluding cleared-board wins despite rounding. Perfect episodes still contribute factual mixer training targets.
4. **Mean V is a direct trajectory statistic of the current centralized critic.** Average agent-conditioned joint-state values across agents and pre-action times. It is not a discounted return or a GAE residual. GAE retains the existing teacher reward standardization/gamma/lambda; sign decisions use raw returns before normalization. The beta maxima are .075 for the first three cohorts, .1 for the true-GAE and signed-splice-GAE cohorts, and .08 for both signed-V cohorts.
5. **Preserve capability context, schedules and recovery behavior.** Every mixer retains factual initial agent and food levels alongside occupancy and food-coordinate context. True CF has no mixer or donor cache; its critic already sees levels in native joint observations. Keep existing credit normalization, uniform reward placement, performance beta ramp and PPO update. The common runner keeps only the latest successful checkpoint and saves the final trained state. True-CF simulator work is additional to the policy step budget and is recorded separately.
6. **Plot completed evidence and preserve identities.** Create descriptive campaign folders through `experiment_paths`, retain original Sacred IDs/configs/labels, and resolve archived baseline paths. After each cohort, plot vanilla, previous completed variants on that task, and a complete historical level-aware beta=.1 zero-return reference when available. Do not substitute interrupted historical runs. Export aggregate mean ± sample SD and original per-seed training/evaluation figures, CSV and source hashes, capped at 3M with no extrapolation.

## New campaign and invocation

Entry points: `scripts/run_lbf_cf_experiments.py` and executable `scripts/run_lbf_cf_experiments.sh`.

| New group | Environment | Scoring / CF | Beta maximum | Eligibility |
| --- | --- | --- | ---: | --- |
| 1 | 15x15 3p5f | Negative mean GAE, mixer + splice | .075 | R=0 |
| 2 | 15x15 4p3f | Negative mean GAE, mixer + splice | .075 | R=0 |
| 3 | 10x10 3p3f | Negative mean GAE, mixer + splice | .075 | R=0 |
| 4 | 15x15 4p3f | Negative mean GAE, true CF, no mixer | .1 | R=0 |
| 5 | 15x15 4p3f | Return-conditioned mean GAE, mixer + splice | .1 | R<1 |
| 6 | 15x15 4p3f | Return-conditioned mean V, mixer + splice | .08 | R<1 |
| 7 | 15x15 4p3f | Return-conditioned mean V, true CF, no mixer | .08 | R<1 |

```bash
cd /scratch/cluster/sooraj/epymarl-maca
./scripts/run_lbf_cf_experiments.sh --tmux
```

This creates an `lbf-cf-experiments` window in session `epymarl-maca` (creating the session if absent), runs sequential cohorts with four concurrent trainers, and prints its console log. Outputs live in `results/lbf_cf_experiments/<campaign>/experiment_<group>_<task>_<method>/`; each group has `plots/comparison.png`, `comparison_per_seed.png`, PDFs, CSVs, hashes and `comparison_sources.json`. With all groups selected, the final 15x15 comparison includes all five new 4p3f variants plus vanilla and the historical beta=.1 level-aware splice reference.

```bash
./scripts/run_lbf_cf_experiments.sh --dry-run
./scripts/run_lbf_cf_experiments.sh --experiments 4 7 --tmux
./scripts/run_lbf_cf_experiments.sh --smoke --tmux
./scripts/run_lbf_cf_experiments.sh --resume results/lbf_cf_experiments/<campaign> --tmux
```

Resume reuses completed jobs and restarts unfinished jobs from scratch; it does not promise exact simulator/RNG continuation from a checkpoint. Status is published atomically. A campaign lock prevents duplicate launch into the same output folder. `--max-parallel` changes trainer concurrency.

## Implementation

- `src/modules/maca_adapter.py`: validated `counterfactual_mode={splice,true}`, `score_kind={negative_mean_gae,mean_value}` and `return_sign_switch` options; explicit trajectory scoring; live policy binding for true CF; accurate manifests; no mixer construction/cache for direct CF; optional mixer checkpoint payloads. Legacy checkpoints default missing options to their original splice/negative-GAE/no-switch meanings. New options are explicit in MAPPO YAMLs and `MACAConfig`.
- `src/maca/true_counterfactual.py`: separate native simulator and factual board reconstruction, current reactive actor with local hidden state, three rollouts per ego, direct score samples/raw returns and extra simulator-step count. Sampling uses the checkpointed oracle RNG inside the adapter's isolated RNG context. Actor weights, global training RNG, current hidden tensors and autograd graph are untouched.
- `src/maca/credit_pipelines.py`: trajectory teacher hook, score/sign ledger metadata, and native direct-CF branch; retains shared difference-credit normalization and existing scheduling/injection.
- `src/learners/maca_ppo_learner.py`: passes the current controller to the adapter; PPO and critic updates remain the shared implementation.
- `scripts/plot_lbf_experiment.py`: optional stage labels/colors/title/note permit the new comparisons without relabeling scientific source records.
- `scripts/README.md`: launcher catalog, exact matrix, score semantics, budget accounting and commands.

## Validation and evidence

Full test suite: **118 passed**, with existing optional-environment/Gym/torch.load warnings. New tests cover exact GAE/V sign formulas using raw-return decisions despite nontrivial reward normalization; unchanged default negative-GAE scoring; native initial-board equality and full configured horizon; reactive teammate policy versus randomized ego; policy/global-RNG isolation; true-CF actor backward pass and save/load equivalence; all 28 prescribed jobs/settings; and completed-job resume plus cumulative same-task plotting.

A complete **28-job, 6k-per-job smoke campaign** ran in tmux window `@12`:

`results/lbf_cf_experiments/levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__6k__4seeds__20261028T213033Z_ocehnvsw`

Console log: `results/lbf_cf_experiments/launch_20261028T213033Z_83zcackh.log`.

All seven groups completed and generated aggregate/per-seed PNG/PDF plus data/metadata. Final smoke comparison contains 24 sources: four vanilla seeds and five new same-task methods, four seeds each. Source inspection confirmed all mixer capability flags and direct-CF absence of donor caches. `validation_summary.json` records 520 factual episodes per group. Signed GAE and splice V each exercised 197 positive-return and 323 zero-return sign decisions; true-CF V exercised 172 positive and 348 zero. The direct GAE and V groups scored 337 and 520 factual episodes and used 202,170 and 311,851 additional simulator steps, respectively. These are execution checks, not scientific performance results. Smoke mode disables model saves; real true-CF learner checkpoint reload behavior is covered by three integration cases, while the common retention policy has its own tests.

The executable wrapper passed a dry run from `/tmp`. `git diff --check` passed, and the final cumulative smoke plot was visually inspected for labels and layout. No full 3M campaign was started as part of these checks; the command above launches it.
