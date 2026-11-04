"""Figures for a checkpoint gradient-alignment analysis, regenerated from its saved CSVs only.

A cosine against the environmental gradient is only meaningful where that reference gradient is
itself stable, so alignment figures keep checkpoints whose median half-split self-agreement
(``reference_splits.csv``) reaches ``--reliability-threshold`` (default 0.5). Tasks where fewer
than half of the checkpoints qualify are omitted from the figures (listed in
``reliability_summary.csv``); ``--tasks`` overrides that choice.
"""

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


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, n_boot=10000, seed=0):
    """Per task/step-bin/definition mean cosine with a whole-seed bootstrap CI."""
    import numpy as np
    rng = np.random.default_rng(seed)
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["step_bin"], r["definition"]), []).append(r)
    out = []
    for (task, step, definition), members in sorted(groups.items()):
        values = np.asarray([m["cosine"] for m in members if isinstance(m["cosine"], float) and math.isfinite(m["cosine"])])
        row = {"task": task, "step_bin": step, "definition": definition,
               "actual_steps": ";".join(str(int(m["training_step"])) for m in members),
               "seeds": len(members), "valid_seeds": len(values),
               "undefined_seeds": len(members) - len(values),
               "mean_cosine": float(values.mean()) if len(values) else float("nan"),
               "ci_low": float("nan"), "ci_high": float("nan"),
               "mean_self_cosine": float(np.nanmean([m["self_cosine"] for m in members])),
               "actor_seeds": ";".join(str(int(m["actor_seed"])) for m in members)}
        if len(values) > 1:
            boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
            row["ci_low"], row["ci_high"] = map(float, np.percentile(boots, [2.5, 97.5]))
        out.append(row)
    return out


def checkpoint_key(row):
    return row["task_short"], int(row["actor_seed"]), int(row["training_step"])


def reference_reliability(splits):
    """Median half-split self-agreement per (task, seed, step); NaN if every split was undefined."""
    import numpy as np
    values = {}
    for s in splits:
        if finite(s["self_cosine"]):
            values.setdefault(checkpoint_key(s), []).append(s["self_cosine"])
        else:
            values.setdefault(checkpoint_key(s), [])
    return {k: (float(np.median(v)) if v else float("nan")) for k, v in values.items()}


def select_tasks(rows, reliability, threshold, requested=None):
    """Tasks to plot and a per-task summary explaining the choice (also written to CSV)."""
    summary = []
    for task in sorted({r["task_short"] for r in rows}):
        medians = [m for k, m in reliability.items() if k[0] == task]
        reliable = sum(finite(m) and m >= threshold for m in medians)
        fraction = reliable / len(medians) if medians else 0.0
        plotted = (task in requested) if requested else fraction > 0.5
        summary.append({"task": task, "checkpoints": len(medians), "reliable_checkpoints": reliable,
                        "reliable_fraction": fraction, "reliability_threshold": threshold,
                        "mean_median_self_cosine": float(sum(m for m in medians if finite(m)) / max(1, sum(finite(m) for m in medians))),
                        "plotted": plotted,
                        "reason": ("selected with --tasks" if requested and plotted else
                                   "not in --tasks" if requested else
                                   "most checkpoints have a reliable reference" if plotted else
                                   "reference gradient mostly noise (under half of checkpoints reliable)")})
    return [r["task"] for r in summary if r["plotted"]], summary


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


def plot_analysis(directory, threshold=0.5, requested_tasks=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    directory = Path(directory)
    all_rows = read_csv(directory / "alignment.csv")
    all_splits = read_csv(directory / "reference_splits.csv")
    if not all_rows:
        raise ValueError(f"No alignment rows in {directory}")
    reliability = reference_reliability(all_splits)
    tasks, summary = select_tasks(all_rows, reliability, threshold, requested_tasks)
    write_csv(directory / "reliability_summary.csv", summary)
    if not tasks:
        raise ValueError("No task has a reliable reference; see reliability_summary.csv (or pass --tasks)")
    # Alignment is shown only where the reference gradient itself is stable.
    reliable = lambda r: finite(reliability.get(checkpoint_key(r), float("nan"))) and reliability[checkpoint_key(r)] >= threshold
    rows = [r for r in all_rows if r["task_short"] in tasks and reliable(r)]
    splits = [s for s in all_splits if s["task_short"] in tasks]
    aggregate_rows = aggregate(rows)
    write_csv(directory / "aggregate_reliable.csv", aggregate_rows)
    shown = len({checkpoint_key(r) for r in rows})
    total = len({checkpoint_key(r) for r in all_rows if r["task_short"] in tasks})
    omitted = [r["task"] for r in summary if not r["plotted"]]
    note = (f"Reliable-reference checkpoints only (median half-split cosine ≥ {threshold:g}): {shown} of {total} shown"
            + (f"; omitted tasks (reference mostly noise): {', '.join(omitted)}" if omitted else "") + ".")
    figures = directory / "figures"

    # 1. Alignment vs training steps: primary MC panel + PPO panel per task.
    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 4.8 * len(tasks)), squeeze=False)
    for row_axes, task in zip(axes, tasks):
        task_rows = [r for r in rows if r["task_short"] == task]
        seeds = sorted({int(r["actor_seed"]) for r in task_rows})
        for ax, definitions, title in ((row_axes[0], ("mc_delta", "mc_shaped_total"), "Monte Carlo"),
                                       (row_axes[1], ("ppo_delta", "ppo_env_within", "ppo_effective_delta"), "PPO diagnostics")):
            ax.axhline(0, color="#6b7280", lw=0.8)
            for definition in definitions:
                color = COLORS[definition]
                for k, seed in enumerate(seeds):
                    # Every checkpoint of the seed, in order; excluded ones become gaps (no bridging).
                    full = sorted((r["training_step"], r["cosine"], reliable(r)) for r in all_rows
                                  if r["task_short"] == task and int(r["actor_seed"]) == seed and r["definition"] == definition)
                    xs = [x for x, _, _ in full]
                    ys = [c if (ok and finite(c)) else float("nan") for _, c, ok in full]
                    ax.plot(xs, ys, color=color, alpha=0.35, lw=0.8, marker=SEED_MARKERS[k % 8], ms=4, ls="-")
                    undefined = [x for x, c, ok in full if ok and not finite(c)]
                    ax.scatter(undefined, [0] * len(undefined), marker="x", color=color, s=30, zorder=3)
                # Cross-seed summary only where >=2 seeds have a reliable, defined cosine; breaks at gaps.
                agg = sorted((a["step_bin"], a) for a in aggregate_rows
                             if a["definition"] == definition and SHORT_OF(a["task"]) == task)
                nan = float("nan")
                ok = lambda a: a["valid_seeds"] >= 2
                xs = [s_ for s_, _ in agg]
                ax.plot(xs, [a["mean_cosine"] if ok(a) else nan for _, a in agg], color=color, lw=2.2,
                        marker="o", ms=6, label=DEFINITION_LABELS[definition])
                ax.fill_between(xs, [a["ci_low"] if ok(a) and finite(a["ci_low"]) else nan for _, a in agg],
                                [a["ci_high"] if ok(a) and finite(a["ci_high"]) else nan for _, a in agg],
                                color=color, alpha=0.15, lw=0)
            ax.set_title(f"{task} · {title} (n={len(seeds)} seeds)")
            _millions(ax, max(r["budget_steps"] for r in task_rows))
            ax.set_ylabel("cosine with reference g_env (MC)")
            ax.set_ylim(-1.05, 1.05)
            ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(definitions))
    fig.text(0.01, 0.005, note + "\nThin lines/markers: individual seeds (gaps = unreliable or unavailable checkpoints); "
             "× at 0: undefined cosine; bold line/band: mean and 95% seed bootstrap, only at step bins with ≥2 reliable seeds.",
             fontsize=8, color="#374151")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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
            medians = sorted((step, m) for (t, sd, step), m in reliability.items() if t == task and sd == seed and finite(m))
            ax.plot([m[0] for m in medians], [m[1] for m in medians], lw=1.2, alpha=0.9)
        ax.axhline(threshold, color="#b91c1c", lw=0.9, ls="--", label=f"reliability threshold ({threshold:g})")
        halves = sorted({int(s["half1_episodes"]) for s in task_splits})
        ax.axhline(0, color="#6b7280", lw=0.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{task} · self-alignment of disjoint reference halves\n(half size {halves} episodes; dots: repeated splits, lines: per-checkpoint median)")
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
        if not pts:
            ax.text(0.5, 0.5, "No reliable-reference\ncheckpoints", ha="center", va="center", transform=ax.transAxes, color="#6b7280")
            continue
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
        ax.text(0.5, 0.5, "No early-training checkpoint\nhas a reliable reference", ha="center", va="center",
                transform=ax.transAxes, color="#6b7280")
        ax.set_title("Early training (≤25% of budget)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("stochastic success rate")
    fig.text(0.01, 0.005, note + "\nColor: fraction of training budget (viridis). Red-edged points at 0: undefined cosine.",
             fontsize=8, color="#374151")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, figures, "alignment_vs_success")
    plt.close(fig)
    plot_per_agent(directory, all_rows, tasks, threshold, note, plt, figures)
    return figures


def plot_per_agent(directory, all_rows, tasks, threshold, note, plt, figures):
    """Per-agent panel: each agent's shaping gradient vs its own environmental gradient, plus its credit.

    Shown only for analyses run with per-agent gradients. A checkpoint counts for agent i when that
    agent's own half-split reference agreement reaches the threshold (it is noisier than the team's).
    """
    agent_rows = [r for r in all_rows if r["task_short"] in tasks and isinstance(r.get("agent"), float)
                  and math.isfinite(r["agent"]) and r["definition"] == f"mc_delta_agent{int(r['agent'])}"]
    if not agent_rows:
        return
    import numpy as np
    from collections import defaultdict
    agent_splits = read_csv(directory / "reference_splits_agents.csv")
    values = defaultdict(list)
    for sp in agent_splits:
        values[(sp["task_short"], int(sp["actor_seed"]), int(sp["training_step"]), int(sp["agent"]))].append(
            sp["self_cosine"] if finite(sp["self_cosine"]) else None)
    reliability = {k: float(np.median([v for v in vs if v is not None])) if any(v is not None for v in vs) else float("nan")
                   for k, vs in values.items()}
    key = lambda r: (r["task_short"], int(r["actor_seed"]), int(r["training_step"]), int(r["agent"]))
    reliable = lambda r: finite(reliability.get(key(r), float("nan"))) and reliability[key(r)] >= threshold
    kept = [r for r in agent_rows if reliable(r)]
    write_csv(directory / "aggregate_agents.csv", aggregate(kept))
    palette = ["#1d4ed8", "#c2410c", "#15803d", "#7c3aed", "#be185d", "#0f766e"]
    for task in sorted({r["task_short"] for r in agent_rows}):
        rows = [r for r in agent_rows if r["task_short"] == task]
        n_agents = int(max(r["agent"] for r in rows)) + 1
        seeds = sorted({int(r["actor_seed"]) for r in rows})
        budget = max(r["budget_steps"] for r in rows)
        fig, axes = plt.subplots(2, n_agents, figsize=(4.3 * n_agents, 7.4), squeeze=False, sharey="row")
        for i in range(n_agents):
            color = palette[i % len(palette)]
            mine = [r for r in rows if int(r["agent"]) == i]
            top, bottom = axes[0][i], axes[1][i]
            top.axhline(0, color="#6b7280", lw=0.8)
            bottom.axhline(0, color="#6b7280", lw=0.8)
            for k, seed in enumerate(seeds):
                seq = sorted((r["training_step"], r["cosine"], reliable(r), r["agent_mean_applied_credit"])
                             for r in mine if int(r["actor_seed"]) == seed)
                xs = [x for x, _, _, _ in seq]
                top.plot(xs, [c if (ok and finite(c)) else float("nan") for _, c, ok, _ in seq], color=color,
                         alpha=0.35, lw=0.8, marker=SEED_MARKERS[k % 8], ms=3.5)
                bottom.plot(xs, [cr for _, _, _, cr in seq], color=color, alpha=0.35, lw=0.8)
            agg = sorted((a["step_bin"], a) for a in aggregate(kept)
                         if a["definition"] == f"mc_delta_agent{i}" and SHORT_OF(a["task"]) == task)
            nan = float("nan")
            ok = lambda a: a["valid_seeds"] >= 2
            xs = [x for x, _ in agg]
            top.plot(xs, [a["mean_cosine"] if ok(a) else nan for _, a in agg], color=color, lw=2.2, marker="o", ms=5)
            top.fill_between(xs, [a["ci_low"] if ok(a) and finite(a["ci_low"]) else nan for _, a in agg],
                             [a["ci_high"] if ok(a) and finite(a["ci_high"]) else nan for _, a in agg],
                             color=color, alpha=0.15, lw=0)
            by_bin = defaultdict(list)
            for r in mine:
                by_bin[r["step_bin"]].append(r["agent_mean_applied_credit"])
            order = sorted(by_bin)
            bottom.plot(order, [float(np.mean(by_bin[b])) for b in order], color=color, lw=2.2)
            top.set_title(f"{task} · agent {i}")
            top.set_ylim(-1.05, 1.05)
            for ax in (top, bottom):
                _millions(ax, budget)
            if i == 0:
                top.set_ylabel("cos(agent's g_env, agent's shaping g_Δ)")
                bottom.set_ylabel("mean applied shaping credit (signed)")
        counts = ", ".join(f"agent {i}: {sum(reliable(r) for r in rows if int(r['agent']) == i)} of "
                           f"{sum(1 for r in rows if int(r['agent']) == i)}" for i in range(n_agents))
        fig.text(0.01, 0.005, f"Checkpoints with a reliable per-agent reference (median half-split cosine ≥ {threshold:g}) — {counts}.\n"
                 "Top: thin = seeds (gaps = unreliable for that agent), bold/band = mean and 95% bootstrap over ≥2 seeds. "
                 "Bottom: mean over the intrinsic pool of beta × normalized credit; thin = seeds, bold = mean across seeds.",
                 fontsize=8, color="#374151", wrap=True)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _save(fig, figures, f"alignment_per_agent_{task}")
        plt.close(fig)


def SHORT_OF(task):
    return {"lbforaging:Foraging-8x8-2p-2f-coop-v3": "8x8_2p2f_coop",
            "lbforaging:Foraging-15x15-4p-3f-v3": "15x15_4p3f"}.get(task, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True, help="analysis output directory")
    parser.add_argument("--reliability-threshold", type=float, default=0.5,
                        help="minimum median half-split cosine for a checkpoint's reference to count as reliable")
    parser.add_argument("--tasks", nargs="*", help="short task names to plot (default: tasks with a mostly reliable reference)")
    args = parser.parse_args()
    print(plot_analysis(args.analysis, args.reliability_threshold, set(args.tasks) if args.tasks else None))


if __name__ == "__main__":
    main()
