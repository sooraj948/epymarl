# Walkthrough 89 — Does shaping change the training update?

## Major design choices

1. **Measure the update, not just signed returns.** Collect a shaped training batch, then compute an unshaped comparison with exactly the same trajectories, actor, critic predictions, bootstrap targets, normalization moments and PPO epoch. Report advantage sign flips, gradient cosine and relative gradient-vector perturbation. This measures the immediate marginal effect of credit at the current learned state; it does not erase earlier shaping effects on the critic or future state visitation.
2. **Run fresh short probes because matching historical original run files are absent.** Use 8×8 2p2f cooperative, seed 1587, 200 episodes / exactly 10,000 training environment steps in each condition: original online random-donor Pipeline 5.5; current shared recurrent EPyMARL with environment moments; current shared recurrent EPyMARL with shaped moments. Beta cap=0.1, threshold=−0.01, ramp=0.35, uniform injection, 16 donors, fit every 100 episodes, 20 mixer epochs, no extra warmup, no credit clipping, no shaping positive-return episodes. Retain the respective native optimization settings rather than claiming these are matched architecture ablations. Evaluation rollouts in EPyMARL are separate from the 10k training-step count.
3. **Keep historical source unchanged.** The original repository remains a historical reference, as requested in its integration plan. The maintained fork's `scripts/diagnose_original_reward_effect.py` imports its trainer and adds runtime observation hooks. Each agent's original environment rewards and rollout values supply its unshaped GAE. The actual original shaped training update is delegated unchanged. The original repository's pre-existing untracked walkthrough is untouched.
4. **Respect different standardization stages.** Original MAPPO does not standardize rewards: it standardizes each agent's GAE advantages over its episode batch before actor optimization. EPyMARL standardizes rewards and uses five-step TD advantages without batch advantage standardization. Environment/shaped EPyMARL comparisons hold each condition's current policy normalizer fixed; they isolate explicit credit injection, not an alternative reward-moment history.
5. **Measure epoch one, before clipping and Adam.** For EPyMARL, shared parameters produce one gradient vector per update; for original MAPPO, separate actors produce one per agent/update. Include entropy in the main actor-gradient metric and export policy-only gradients separately. Use float64 norm/dot reductions to resolve nearly parallel vectors. These are loss gradients, not final Adam parameter displacements or multi-epoch cumulative updates.
6. **Validate that observation does not alter training.** Check that diagnostics consume no Torch training RNG. Rerun each condition without diagnostics and require exact recorded reward/credit histories. For original MAPPO all trackers match exactly; for both EPyMARL conditions every recorded episode ledger matches exactly. Initial float32 metric-reduction probes are retained, but reported figures use the validated float64-reduction reruns.

## How to tell whether a reward is large enough

Let g_plain and g_shaped be actor-loss gradients computed on the same batch with environment-only and shaped advantages. Report:

- Relative gradient perturbation: ‖g_shaped − g_plain‖₂ / ‖g_plain‖₂. This captures both magnitude and direction changes; the ratio of gradient norms alone can miss a rotated vector.
- Gradient cosine: dot(g_plain,g_shaped)/(‖g_plain‖₂‖g_shaped‖₂). Values near one indicate aligned directions; zero is orthogonal, negative indicates opposition. Zero-norm comparisons are undefined and excluded, never replaced with artificial finite values.
- Advantage sign flips: fraction of valid transitions whose actor advantage changes sign. Original MAPPO uses the separately standardized shaped/plain GAE advantages that its actor would actually consume. EPyMARL uses its actual unstandardized n-step advantages.
- Report all updates and shaping-affected updates separately, plus signed and absolute credit. Otherwise startup batches and cancellation can hide effects.

There is no universal reward-return or gradient-percentage threshold that proves usefulness. A measurable change can be helpful, harmful or below ordinary sampling variability. To establish a learning benefit, compare matched vanilla versus MACA across seeds using raw environment evaluation return and learning-curve area/steps to target. A magnitude/coverage-matched shuffled-credit control can test whether the counterfactual assignment adds useful information. Keep architectures, moments/padding rules, budgets and evaluation seeds matched. Adam and future policy/critic feedback can amplify small local changes, so these diagnostics cannot prove a zero long-term effect.

## Measured immediate effects

The table conditions on updates with nonzero shaping influence. It averages agent/update records equally; original MAPPO contributes two actors per batch. It is not a causal comparison between standardization methods because the historical and current trainers also differ in architecture, learning rate, batching, credit context and advantage estimator.

| Trainer | Affected / total updates | Mean actor-gradient change | Maximum change | Mean gradient cosine | Advantage sign flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| EPyMARL: environment reward standardization | 10 / 20 | 0.7631% | 3.4240% | 0.999932701 | 0.1000% |
| EPyMARL: shaped reward standardization | 10 / 20 | 0.9147% | 4.2128% | 0.999904507 | 0.1600% |
| Original: advantage standardization | 14 / 26 | 0.0485% | 0.1268% | 0.999999833 | 0.0357% |

Thus the small early shaping signal is also present in the original implementation, and its measured immediate actor effect is especially weak: about 0.049% average gradient perturbation on affected updates. Current EPyMARL probes show about 0.76–0.91% average changes with a few larger 3.4–4.2% updates. All mean gradient directions remain very close to the unshaped direction. This is evidence of weak early influence, not proof of no learning effect and not evidence that a particular method learns better.

### Reward scale and the performance gate

| Trainer | Mean raw environment return | Mean signed intrinsic return | Mean absolute intrinsic return | Scored episodes |
| --- | ---: | ---: | ---: | ---: |
| EPyMARL: environment reward standardization | 0.022500 | 0.00003345 | 0.00012665 | 47.5% |
| EPyMARL: shaped reward standardization | 0.022500 | 0.00006666 | 0.00015276 | 47.5% |
| Original: advantage standardization | 0.002500 | -0.00000471 | 0.00002269 | 50.0% |

Intrinsic entries are per-agent episode contributions after intrinsic scale normalization and effective beta, before policy reward standardization. They are not unnormalized counterfactual score differences. The original trainer's mean shaped total is 0.00249529 versus 0.00250000 environment-only. Reward standardization columns would be inapplicable to that trainer; advantage standardization does not define a standardized episode reward return.

The first scorer-ready episode is ledger index 100 (the 101st episode) in all conditions. The nominal beta 0.1 is only a cap: among scored episodes, original effective beta averages **0.00327143** (range 0.00285714–0.00428571), and both current EPyMARL probes average **0.00833083** (range 0.00714286–0.01142857). Most of the beta cap is therefore unused in this early regime. The original trainer uses separate 64-unit feedforward actors/critics, learning rate 0.001 and batch size 16; current EPyMARL uses the shared 128-unit recurrent stock configuration, learning rate 0.0003 and batch size 10. Differences in these probes cannot isolate reward standardization as the cause.

The full later-training decline of intrinsic rewards observed in earlier EPyMARL logs is **not empirically established for the original trainer by this 10k-step probe**: it has almost no successful episodes. Both code paths skip positive-return episodes, so an increasing positive-return fraction would structurally reduce shaping coverage. A long original run is needed to check its actual later trajectory. No long run was started for this analysis.

These are fresh probes of current code, not reconstructions of the historical runs in walkthrough 88. Differences in their early raw credits should not be interpreted as contradictions or as a controlled change to one hyperparameter.

## Artifacts and reproduction

Combined output: `results/reward_effect/8x8_2p2f_coop__epy-env-b0p1+epy-shaped-b0p1+orig-b0p1__shaped-reward-norm__10k__1seeds__20261027T195505Z_rdep_4jo`. It contains `comparison.csv`, `sources.json`, and `gradient_effect.png`/`.pdf`. Source directories retain raw results, episode ledgers, per-update diagnostics, configs, seed, original revision and observational validation records.

- EPyMARL: environment reward standardization: `results/reward_effect/8x8_2p2f_coop__maca-b0p1__reward-norm__10k__1seeds__20261027T195148Z_vpjz2jdr`.
- EPyMARL: shaped reward standardization: `results/reward_effect/8x8_2p2f_coop__maca-b0p1__shaped-reward-norm__10k__1seeds__20261027T195148Z_c9sgzmd9`.
- Original: advantage standardization: `results/reward_effect/8x8_2p2f_coop__original_maca_beta_0p1__no-reward-norm__10k__1seeds__20261027T195148Z_53mepcwz`.

Run from the maintained fork:

```bash
../.TPCA/bin/python scripts/diagnose_original_reward_effect.py --episodes 200 --seed 1587
../.TPCA/bin/python scripts/diagnose_epymarl_reward_effect.py --normalization environment
../.TPCA/bin/python scripts/diagnose_epymarl_reward_effect.py --normalization shaped
```

For EPyMARL references, repeat with `--without-diagnostics`. For the original reference, pass the recorded manifest's arguments to its unmodified trainer with a new save path. Compare the original histories/all trackers, or EPyMARL complete episode ledgers, then save `observational_validation.json`. `scripts/summarize_reward_effect.py` selects the latest validated probes and exports their comparison.

Validation also included synthetic identical, orthogonal, opposite and zero-gradient cases; constant-advantage standardization; compilation of the three utilities; whitespace checks; and visual inspection of the exported plot. The original and current probes each completed exactly 200 episodes / 10,000 training steps. No source changes were made in the historical repository, and no optimization/reward behavior was changed in the maintained learner.
