# Walkthrough 88 — Intrinsic rewards and reward standardization

## Major design choices

1. **Reuse recorded training data.** All requested returns are reconstructible from existing MACA ledgers and Sacred normalization metrics. No new training was necessary; no trainer or reward behavior changed. Analyze seed 1587, six shared recurrent MAPPO/MACA runs: 8×8 2p2f cooperative β=0.1 with environment normalization and without normalization; 10×10 3p3f β=0.08/0.1 with environment and shaped normalization.
2. **Compare the first 10k steps and retain the longer context.** Early summaries include complete training batches with `t_env <= 10000` (200 episodes each, ending at 9953–10000). Also export full observed runs and their final 10k-step windows. Full budgets differ: 8×8 normalized 2M, unnormalized 1M, and 10×10 4M. These are separate learned policies, not alternative transforms of one fixed trajectory set. This is a one-seed diagnostic, not evidence of a causal learning advantage.
3. **Use undiscounted episode sums and average across agents.** Environment reward is the common team reward, broadcast to each agent. Intrinsic contributions differ by agent. Average agents rather than summing duplicate environment rewards, then average episodes equally; include skipped episodes as zero intrinsic credit. Discounted n-step critic targets are a downstream, different quantity. No smoothing beyond nonoverlapping 10k-step plotting bins; final partial bins retain their counts.
4. **Use the exact policy moments for each batch.** Environment mode's ledger moments are current. Shaped mode's ledger moments belong to the teacher's previous batch; join `maca/policy_reward_mean` and `maca/policy_reward_std` from Sacred by exact training step instead. Never estimate moments from episode returns or normalize an already-summed return. Without normalization use mean=0/std=1.
5. **Center once and expose signed cancellation.** Report both intrinsic-only credit and total shaped reward, before and after standardization. CSVs also include mean absolute intrinsic credit and positive/negative agent-credit fractions; a near-zero signed mean need not imply no shaping.

## Exact definitions

For episode length T, environment sum R, applied episode credit C_i, and the policy's current running moments μ and σ:

- Raw environment return: R.
- Raw intrinsic-only return: C_i.
- Raw shaped total return: R + C_i.
- Standardized environment return: (R − Tμ)/σ.
- Standardized intrinsic contribution: C_i/σ.
- Standardized total: (R − Tμ + C_i)/σ.

The environment diagnostic uses the same policy normalizer in both modes. In shaped mode it is the environment component under shaped moments, not a separately fitted environment-only normalizer. Intrinsic credit is scaled but not separately centered. Reconstruction is algebraically exact for the uniform injection rule, up to the original float32 stepwise arithmetic.

## Existing intrinsic reward design

The intrinsic signal is signed counterfactual credit, not novelty. A regressor learns the online critic's **negative mean GAE** teacher score from joint state/action occupancy and food/agent-level context. For agent i, raw credit is the predicted factual score minus the mean prediction after replacing that agent's trajectory signature with one of 16 random-donor signatures; this is a signature splice, not a simulated causal rollout.

Divide credit by an exponential moving scale of the per-episode maximum absolute agent credit: initial scale=max(1, current maximum), then scale=0.99×previous+0.01×current. There is no clipping, and this scale is not a strict running maximum or hard bound. Multiply by effective β = β×clip((last-100-episode mean environment return + 0.01)/0.35, 0, 1), then distribute the resulting C_i uniformly across T transitions. Credit also requires a ready regressor. With `shape_wins=False`, **every episode with R>0 receives zero credit**, including partial food collection; “wins” is broader than full task success here.

The selected stock settings use regressor fitting every 100 episodes, 20 fit epochs, no additional warmup, γ=0.99 and teacher GAE λ=0.95. PPO retains its five-step targets, four epochs, recurrent shared actor and 128 hidden units. `standardise_returns=False`: reward standardization is not value-target/return standardization.

## Standardization differences that matter

**Environment mode:** update pooled scalar running moments once per PPO batch from environment rewards, then transform each agent's raw shaped rewards with those moments. The inherited PPO implementation includes padded zero rewards in this moments update.

**Shaped mode:** compute credit using the teacher's previous-batch moments; fit the policy's current pooled scalar moments from shaped rewards over valid transitions and agents only; transform shaped rewards once and reuse them for all PPO epochs. Teacher rewards remain environment rewards expressed in the previous shaped units.

Both use the existing `RunningMeanStd`: float32 moments, initial mean=0/variance=1/count=1e-4, `torch.var` sample batch variance, and division by sqrt(variance). Therefore these runs vary both the source of the moments **and padding inclusion**. Differences cannot be attributed solely to fitting moments before versus after shaping. Running moments span training history, so current-window standardized returns need not average zero. Variable episode lengths also change the centering subtraction Tμ.

## Results

All values below are means per episode, with agent means for intrinsic and shaped quantities. “Intrinsic” means applied credit after its EMA scale and β, before policy standardization.

### First 10k environment steps

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 200 | 0.022500 | -0.000018 | 0.022482 | 0.168586 | 0.167224 | 0.007086 |
| 8x8_beta0.1_none | 200 | 0.012500 | -0.000016 | 0.012484 | 0.012500 | 0.012484 | 0.000041 |
| 10x10_beta0.08_environment | 200 | 0.102478 | 0.000308 | 0.102786 | 0.728415 | 0.740982 | 0.013405 |
| 10x10_beta0.1_environment | 200 | 0.104236 | 0.000368 | 0.104604 | 0.784232 | 0.799146 | 0.016651 |
| 10x10_beta0.08_shaped | 200 | 0.106755 | 0.000346 | 0.107102 | 0.823619 | 0.837453 | 0.015172 |
| 10x10_beta0.1_shaped | 200 | 0.103700 | 0.000426 | 0.104126 | 0.728804 | 0.745939 | 0.019043 |

### Full observed run

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 137210 | 0.973300 | 0.000511 | 0.973811 | 4.824561 | 4.836552 | 0.022210 |
| 8x8_beta0.1_none | 27440 | 0.581523 | 0.001404 | 0.582928 | 0.581523 | 0.582928 | 0.003656 |
| 10x10_beta0.08_environment | 150890 | 0.910257 | 0.000168 | 0.910425 | 6.434061 | 6.437088 | 0.033507 |
| 10x10_beta0.1_environment | 147260 | 0.887241 | 0.000475 | 0.887716 | 6.652572 | 6.664491 | 0.050774 |
| 10x10_beta0.08_shaped | 154640 | 0.910117 | 0.000146 | 0.910263 | 3.699670 | 3.700383 | 0.032272 |
| 10x10_beta0.1_shaped | 151640 | 0.897083 | 0.000048 | 0.897130 | 3.909631 | 3.910238 | 0.046344 |

### Final 10k-step window

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 810 | 0.996296 | 0.000025 | 0.996321 | 3.532066 | 3.532249 | 0.001149 |
| 8x8_beta0.1_none | 430 | 0.950000 | 0.000846 | 0.950846 | 0.950000 | 0.950846 | 0.001476 |
| 10x10_beta0.08_environment | 480 | 0.988693 | 0.000091 | 0.988784 | 6.097092 | 6.098126 | 0.001116 |
| 10x10_beta0.1_environment | 460 | 0.967590 | 0.000000 | 0.967590 | 6.146093 | 6.146093 | 0.000000 |
| 10x10_beta0.08_shaped | 490 | 0.987212 | 0.000051 | 0.987263 | 2.342186 | 2.342643 | 0.003114 |
| 10x10_beta0.1_shaped | 500 | 0.994842 | 0.000000 | 0.994842 | 2.775724 | 2.775724 | 0.000000 |

At 10×10 β=0.1, the first-10k intrinsic increment in standardized units is +0.014914 (environment moments) and +0.017135 (shaped moments). Credit is scored on 29.0% and 28.5% of early episodes, respectively. Across the full runs the signed intrinsic means are +0.011919 and +0.000607, while mean absolute intrinsic magnitudes are 0.050774 and 0.046344: signed cancellation matters. In their final 10k windows both have zero intrinsic credit; raw environment returns are 0.967590 and 0.994842, while standardized totals are 6.146093 and 2.775724. The normalization scale and centering substantially affect the displayed units. Standardized total return is a learning-signal diagnostic, not a task-performance metric or a fixed reward scale across runs.

## Artifacts and reproduction

Output directory: `results/reward_analysis/lbf2tasks__maca-b0.1-0.08__shaped-reward-norm__10k__1seeds__20261027T192940Z_61_6if2s`.

`summary.csv` contains early/full/late summaries, credit signs, absolute magnitudes and moment averages. Six `*_episodes.csv` files contain each episode’s reconstructed components. `progression_10k_bins.csv` and `reward_progression.png`/`.pdf` show full-run trajectories. `sources.json` maps every curve to its original manifest and, where needed, Sacred metrics. Recorded logs and configs are preserved.

Reproduce from any working directory:

```bash
/scratch/cluster/sooraj/.TPCA/bin/python /scratch/cluster/sooraj/epymarl-maca/scripts/analyze_reward_standardization.py --seed 1587
```

Validation: reconstructed 769,080 recorded episodes; checked each per-agent affine decomposition and applied-credit identity; verified all 1,906 plotted bins against exported episode data. A synthetic signed-credit example verifies one-time centering. The exporter compiles, diff whitespace checks pass, and the PNG was visually inspected. No new statistical significance or multi-seed performance claim is made.
