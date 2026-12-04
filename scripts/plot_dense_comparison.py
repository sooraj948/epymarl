import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# We want to compare MAPPO baseline vs MACA (MAPPO) on dense 3m and dense 2s3z
# Baselines are in results/sacred/mappo, coma, qmix
# MACA is in results/sacred/maca_mappo_smac

def load_sacred_metric(base_path, target_algo, target_map, target_sparse=False):
    runs = []
    base_dir = Path(base_path) / target_algo / target_map
    if not base_dir.exists():
        return runs
    for sub in base_dir.iterdir():
        if not sub.is_dir():
            continue
        cfg_path = sub / "config.json"
        info_path = sub / "info.json"
        if not cfg_path.exists() or not info_path.exists():
            continue
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            continue
        
        env_args = cfg.get("env_args", {})
        if env_args.get("map_name") != target_map:
            continue
        if env_args.get("reward_sparse", False) != target_sparse:
            continue
        
        # Load info.json safely (might be active or large)
        try:
            info = json.loads(info_path.read_text())
        except Exception:
            continue
            
        win = info.get("test_battle_won_mean")
        t_steps = info.get("test_battle_won_mean_T")
        if win and t_steps and len(win) == len(t_steps) and len(win) >= 20: # completed runs have ~41 points
            seed = cfg.get("seed")
            runs.append({
                "seed": seed,
                "T": np.array(t_steps),
                "win": np.array(win),
                "algo": target_algo,
                "map": target_map,
                "sparse": target_sparse
            })
    return runs

seeds = [1587, 2398, 2875, 3370]
maps = ["3m", "2s3z"]
algos = [
    ("mappo", "MAPPO (Baseline)", "#1f77b4", "-"),
    ("maca_mappo_smac", "MACA-MAPPO (Splice)", "#d62728", "-"),
    ("qmix", "QMIX (Baseline)", "#2ca02c", "--"),
    ("coma", "COMA (Baseline)", "#7f7f7f", ":")
]

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)

common_T = np.linspace(0, 2050000, 100)

stats_summary = {}

for ax_idx, m in enumerate(maps):
    ax = axes[ax_idx]
    stats_summary[m] = {}
    
    for algo_key, algo_label, color, ls in algos:
        runs = load_sacred_metric("/scratch/cluster/sooraj/epymarl-maca/results/sacred", algo_key, m, target_sparse=False)
        # Filter to target seeds if more runs exist
        runs = [r for r in runs if r["seed"] in seeds]
        
        if not runs:
            continue
            
        interp_wins = []
        final_wins = []
        aucs = []
        for r in runs:
            # Interpolate to common_T
            iw = np.interp(common_T, r["T"], r["win"])
            interp_wins.append(iw)
            final_wins.append(r["win"][-1])
            aucs.append(np.trapz(r["win"], r["T"]) / 2050000.0)
            
        interp_wins = np.array(interp_wins)
        mean_curve = np.mean(interp_wins, axis=0)
        std_curve = np.std(interp_wins, axis=0)
        
        ax.plot(common_T / 1e6, mean_curve * 100, label=f"{algo_label} (N={len(runs)})", color=color, linestyle=ls, linewidth=2.2)
        ax.fill_between(common_T / 1e6, np.clip(mean_curve - std_curve, 0, 1) * 100, np.clip(mean_curve + std_curve, 0, 1) * 100, color=color, alpha=0.15)
        
        stats_summary[m][algo_label] = {
            "n": len(runs),
            "final_mean": np.mean(final_wins) * 100,
            "final_std": np.std(final_wins) * 100,
            "auc_mean": np.mean(aucs) * 100,
            "auc_std": np.std(aucs) * 100,
            "seeds": [r["seed"] for r in runs]
        }

    ax.set_title(f"Dense Reward: {m}", fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel("Environment Steps ($10^6$)", fontsize=12)
    ax.set_ylabel("Test Battle Win Rate (%)", fontsize=12)
    ax.set_ylim(-2, 102)
    ax.set_xlim(0, 2.05)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(fontsize=10, loc="lower right", frameon=True)

plt.tight_layout()
out_dir = Path("/scratch/cluster/sooraj/epymarl-maca/results/smac_maca")
plot_path = out_dir / "dense_comparison_3m_2s3z.png"
plt.savefig(plot_path)
plt.close()
print("Saved plot to:", plot_path)
print("STATS_SUMMARY_JSON_START")
print(json.dumps(stats_summary, indent=2))
print("STATS_SUMMARY_JSON_END")
