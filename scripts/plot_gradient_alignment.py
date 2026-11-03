"""Figures for a checkpoint gradient-alignment analysis, regenerated from its saved CSVs only."""

import argparse
import csv
import math
from pathlib import Path

DEFINITION_LABELS = {
    "mc_delta": "MC intrinsic Δg (primary)",
    "mc_shaped_total": "MC total shaped g",
    "ppo_delta": "PPO n-step Δg",
    "ppo_env_within": "PPO environmental g",
    "ppo_effective_delta": "PPO effective Δ (entropy + clipping)",
}
COLORS = {"mc_delta": "#1d4ed8", "mc_shaped_total": "#0f766e", "ppo_delta": "#c2410c",
          "ppo_env_within": "#7c3aed", "ppo_effective_delta": "#be185d"}
SEED_MARKERS = "osD^vP*X"


def read_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value) if key not in ("task", "task_short", "definition", "status",
                                                       "self_status", "actor_seeds", "sacred", "checkpoint") else value
            except (TypeError, ValueError):
                pass
    return rows


def finite(x):
    return isinstance(x, float) and math.isfinite(x)


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def _millions(ax, budget):
    from matplotlib.ticker import FuncFormatter
    ax.set_xlim(-0.02 * budget, 1.04 * budget)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}M"))
    ax.set_xlabel("training environment steps")


def _save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.pdf")
    fig.savefig(directory / f"{stem}.png", dpi=220, facecolor="white")


def plot_analysis(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    directory = Path(directory)
    rows = read_csv(directory / "alignment.csv")
    aggregate = read_csv(directory / "aggregate.csv")
    splits = read_csv(directory / "reference_splits.csv")
    figures = directory / "figures"
    tasks = sorted({r["task_short"] for r in rows})
    if not tasks:
        raise ValueError(f"No alignment rows in {directory}")

    # 1. Alignment vs training steps: primary MC panel + PPO panel per task.
    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 4.2 * len(tasks)), squeeze=False)
    for row_axes, task in zip(axes, tasks):
        task_rows = [r for r in rows if r["task_short"] == task]
        seeds = sorted({int(r["actor_seed"]) for r in task_rows})
        for ax, definitions, title in ((row_axes[0], ("mc_delta", "mc_shaped_total"), "Monte Carlo"),
                                       (row_axes[1], ("ppo_delta", "ppo_env_within", "ppo_effective_delta"), "PPO diagnostics")):
            ax.axhline(0, color="#6b7280", lw=0.8)
            for definition in definitions:
                color = COLORS[definition]
                for k, seed in enumerate(seeds):
                    pts = sorted((r["training_step"], r["cosine"], r["status"]) for r in task_rows
                                 if int(r["actor_seed"]) == seed and r["definition"] == definition)
                    xs = [p[0] for p in pts if finite(p[1])]
                    ys = [p[1] for p in pts if finite(p[1])]
                    ax.plot(xs, ys, color=color, alpha=0.35, lw=0.8, marker=SEED_MARKERS[k % 8], ms=4, ls="-")
                    undefined = [p[0] for p in pts if not finite(p[1])]
                    ax.scatter(undefined, [0] * len(undefined), marker="x", color=color, s=30, zorder=3)
                agg = sorted((a["step_bin"], a) for a in aggregate
                             if a["definition"] == definition and SHORT_OF(a["task"]) == task)
                xs = [s for s, a in agg if finite(a["mean_cosine"])]
                ax.plot(xs, [a["mean_cosine"] for s, a in agg if finite(a["mean_cosine"])],
                        color=color, lw=2.2, marker="o", ms=7, label=DEFINITION_LABELS[definition])
                ci = [(s, a) for s, a in agg if finite(a["ci_low"])]
                if len(ci) > 1:
                    ax.fill_between([s for s, _ in ci], [a["ci_low"] for _, a in ci], [a["ci_high"] for _, a in ci],
                                    color=color, alpha=0.15, lw=0)
                for s, a in ci:  # error bars stay visible for isolated checkpoints
                    ax.errorbar([s], [a["mean_cosine"]], yerr=[[a["mean_cosine"] - a["ci_low"]],
                                [a["ci_high"] - a["mean_cosine"]]], color=color, capsize=4, lw=1.4)
            ax.set_title(f"{task} · {title} (n={len(seeds)} seeds)")
            _millions(ax, max(r["budget_steps"] for r in task_rows))
            ax.set_ylabel("cosine with reference g_env (MC)")
            ax.set_ylim(-1.05, 1.05)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.005, "Thin lines/markers: individual seeds; × at 0: undefined cosine; band: 95% seed bootstrap "
             "(shown only with >1 valid seed). No interpolation across unavailable stages.", fontsize=8, color="#374151")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, figures, "alignment_vs_steps")
    plt.close(fig)

    # 2. Reference reliability.
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        task_splits = [s for s in splits if s["task_short"] == task]
        seeds = sorted({int(s["actor_seed"]) for s in task_splits})
        for k, seed in enumerate(seeds):
            pts = [(s["training_step"], s["self_cosine"]) for s in task_splits if int(s["actor_seed"]) == seed]
            ax.scatter([p[0] for p in pts if finite(p[1])], [p[1] for p in pts if finite(p[1])],
                       marker=SEED_MARKERS[k % 8], s=14, alpha=0.6, label=f"seed {seed}")
            bad = [p[0] for p in pts if not finite(p[1])]
            ax.scatter(bad, [0] * len(bad), marker="x", color="k", s=25)
        halves = sorted({int(s["half1_episodes"]) for s in task_splits})
        ax.axhline(0, color="#6b7280", lw=0.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{task} · self-alignment of disjoint reference halves\n(half size {halves} episodes; all repeated splits)")
        _millions(ax, max(s["budget_steps"] for s in task_splits))
        ax.set_ylabel("cos(g_env half 1, g_env half 2)")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, figures, "reference_reliability")
    plt.close(fig)

    # 3. Alignment vs stochastic environmental success (primary definition), colored by stage.
    import matplotlib.cm as cm
    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(5.2 * (len(tasks) + 1), 4.2), squeeze=False)
    primary = [r for r in rows if r["definition"] == "mc_delta"]
    for ax, task in zip(axes[0], tasks):
        pts = [r for r in primary if r["task_short"] == task]
        budget = max(r["budget_steps"] for r in pts)
        colors = [cm.viridis(r["training_step"] / budget) for r in pts]
        ax.scatter([r["reference_success_rate"] for r in pts],
                   [r["cosine"] if finite(r["cosine"]) else 0 for r in pts], c=colors,
                   marker="o", s=30, edgecolors=["none" if finite(r["cosine"]) else "red" for r in pts])
        ax.axhline(0, color="#6b7280", lw=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{task} · primary MC alignment vs success")
        ax.set_xlabel("stochastic success rate (food board cleared)")
        ax.set_ylabel("cos(g_env, g_delta)")
    early = [r for r in primary if r["training_step"] <= 0.25 * r["budget_steps"]]
    ax = axes[0][-1]
    if early:
        ax.scatter([r["reference_success_rate"] for r in early],
                   [r["cosine"] if finite(r["cosine"]) else 0 for r in early], s=30)
        ax.set_title("Early training (≤25% of budget), all tasks")
    else:
        ax.text(0.5, 0.5, "No early-training checkpoints\nretained for these runs", ha="center", va="center",
                transform=ax.transAxes, color="#6b7280")
        ax.set_title("Early training (≤25% of budget)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("stochastic success rate")
    fig.text(0.01, 0.005, "Color: fraction of training budget (viridis). Red-edged points at 0: undefined cosine.",
             fontsize=8, color="#374151")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, figures, "alignment_vs_success")
    plt.close(fig)
    return figures


def SHORT_OF(task):
    return {"lbforaging:Foraging-8x8-2p-2f-coop-v3": "8x8_2p2f_coop",
            "lbforaging:Foraging-15x15-4p-3f-v3": "15x15_4p3f"}.get(task, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True, help="analysis output directory")
    args = parser.parse_args()
    print(plot_analysis(args.analysis))


if __name__ == "__main__":
    main()
