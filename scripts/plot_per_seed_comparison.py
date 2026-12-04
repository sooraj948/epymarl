import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def load_sacred_runs_dict(base_path, target_algo, target_map, target_sparse=False):
    runs_by_seed = {}
    base_dir = Path(base_path) / target_algo / target_map
    if not base_dir.exists():
        return runs_by_seed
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
        
        try:
            info = json.loads(info_path.read_text())
        except Exception:
            continue
            
        win = info.get("test_battle_won_mean")
        t_steps = info.get("test_battle_won_mean_T")
        if win and t_steps and len(win) == len(t_steps) and len(win) >= 20:
            seed = cfg.get("seed")
            runs_by_seed[seed] = {
                "seed": seed,
                "T": np.array(t_steps),
                "win": np.array(win),
                "algo": target_algo,
                "map": target_map,
                "sparse": target_sparse
            }
    return runs_by_seed

seeds = [1587, 2398, 2875, 3370]
maps = ["3m", "2s3z"]
algos = [
    ("mappo", "MAPPO", "#1f77b4", "-"),
    ("maca_mappo_smac", "MACA-MAPPO", "#d62728", "-"),
    ("qmix", "QMIX", "#2ca02c", "--"),
    ("coma", "COMA", "#7f7f7f", ":")
]

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# 2 rows (maps: 3m, 2s3z) x 4 columns (seeds: 1587, 2398, 2875, 3370)
fig, axes = plt.subplots(2, 4, figsize=(20, 9), dpi=200, sharex=True, sharey=True)

data_cache = {}
for m in maps:
    data_cache[m] = {}
    for algo_key, algo_label, color, ls in algos:
        data_cache[m][algo_key] = load_sacred_runs_dict("/scratch/cluster/sooraj/epymarl-maca/results/sacred", algo_key, m, target_sparse=False)

for row_idx, m in enumerate(maps):
    for col_idx, s in enumerate(seeds):
        ax = axes[row_idx, col_idx]
        
        for algo_key, algo_label, color, ls in algos:
            run = data_cache[m][algo_key].get(s)
            if run:
                ax.plot(run["T"] / 1e6, run["win"] * 100, label=algo_label, color=color, linestyle=ls, linewidth=2.0)
                
        ax.set_title(f"{m} — Seed {s}", fontsize=13, fontweight='bold', pad=8)
        ax.set_ylim(-2, 102)
        ax.set_xlim(0, 2.05)
        ax.grid(True, linestyle="--", alpha=0.6)
        
        if col_idx == 0:
            ax.set_ylabel(f"{m}\nTest Win Rate (%)", fontsize=12, fontweight='bold')
        if row_idx == 1:
            ax.set_xlabel("Steps ($10^6$)", fontsize=11)
            
        if row_idx == 0 and col_idx == 3:
            ax.legend(fontsize=10, loc="lower right", frameon=True)

plt.suptitle("Dense Reward: Per-Seed Win Rates Across All 4 Seeds (3m vs 2s3z)", fontsize=16, fontweight='bold', y=0.99)
plt.tight_layout()

out_dir = Path("/scratch/cluster/sooraj/epymarl-maca/results/smac_maca")
plot_path = out_dir / "dense_per_seed_comparison.png"
plt.savefig(plot_path)
plt.close()
print("Saved per-seed plot to:", plot_path)
