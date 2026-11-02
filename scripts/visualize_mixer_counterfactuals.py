"""Visualize factual, donor-splice and native-CF occupancy for the eight scenario families.

Reads the walkthrough-93 scenario archives and the two saved MACA checkpoints.
No environment is stepped, no model is trained and no source file is written.
Splices are synthetic mixer inputs (one occupancy block replaced, factual food
context retained); native CFs are archived uniform-random-ego rollouts with
recorded teammate requested actions replayed through native dynamics.
"""

import argparse
import csv
import gzip
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiment_paths import ROOT, create_run_directory, describe_jobs, resolve_result_path

sys.path.insert(0, str(ROOT / "src"))
from maca.credit_pipelines import observations_from_state, occupancy_goal_context  # noqa: E402
from maca.encoders import StateActionOccupancyEncoder  # noqa: E402
from maca.occupancy_diagnostics import METRICS, compare_splices_to_oracles, pairwise_distances  # noqa: E402


PROBES = ROOT / "results/scenario_probes"
SETTINGS = (
    dict(setting="8x8_3p2f", title="8×8, 3 players, 2 foods", task="lbforaging:Foraging-8x8-3p-2f-v3",
         folder="8x8_3p2f__frozen-critic+saved-mixer-probe__reward-norm__1902154__1seeds__20261028T182939Z_097lfw62",
         patterns=("all_near_no_load", "pair_collect_a2_wanders", "essential_a2_missing", "split_insufficient")),
    dict(setting="10x10_3p3f", title="10×10, 3 players, 3 foods", task="lbforaging:Foraging-10x10-3p-3f-v3",
         folder="lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r",
         patterns=("one_per_food_insufficient", "all_load_pair_suffices", "pair_plus_solo_collect",
                   "a1_bridges_two_coalitions")),
)
LABELS = {
    "all_near_no_load": "All near F1, no LOAD", "pair_collect_a2_wanders": "A0+A1 collect; A2 wanders",
    "essential_a2_missing": "Essential A2 missing", "split_insufficient": "Insufficient 2+1 split",
    "one_per_food_insufficient": "One agent per food, insufficient",
    "all_load_pair_suffices": "All LOAD; any pair suffices", "pair_plus_solo_collect": "Pair and solo collect",
    "a1_bridges_two_coalitions": "A1 bridges two coalitions",
    "all_join_load": "Control: all join LOAD", "split_reunite": "Control: split then reunite",
    "scatter_gather_load": "Control: scatter then gather", "a2_present_no_load": "Control: A2 present, no LOAD",
    "parallel_no_load": "Control: parallel, no LOAD", "a1_never_joins_a2": "Control: A1 never joins A2",
}
CONDITIONS = ("Factual", "Splice", "Native CF")
N_AGENTS, N_SAMPLES = 3, 16
TOL = 1e-5  # Archived predictions are float32 values serialized to JSON.

# Reference palette (dataviz skill): sequential blue, blue<->red diverging with
# a gray midpoint, categorical slots in fixed order.
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
HIGHLIGHT = "#e34948"


def action_names():
    from lbforaging.foraging.environment import Action
    names = {action.value: action.name for action in Action}
    return [names[i] for i in range(len(names))]


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def food_slots(state):
    """Row-major food slots (the context-vector order): (y, x, level)."""
    grid = np.asarray(state["food_grid"])
    return [(int(y), int(x), int(grid[y, x])) for y, x in np.argwhere(grid > 0)]


def collection_steps(states, final_state, slots):
    """1-based step whose transition removed each initial food; None if never."""
    grids = [np.asarray(s["food_grid"]) for s in states] + [np.asarray(final_state["food_grid"])]
    result = []
    for y, x, _ in slots:
        step = next((t + 1 for t in range(len(grids) - 1)
                     if grids[t][y, x] > 0 and grids[t + 1][y, x] == 0), None)
        result.append(step)
    return result


def trajectories_from_states(states, actions, config):
    """Native per-agent (observation, requested action) pairs from recorded states."""
    obs = [observations_from_state(state, config) for state in states]
    return [[(obs[t][agent], int(actions[t][agent])) for t in range(len(states))]
            for agent in range(config.n_agents)]


def positions(states):
    return np.asarray([[p["position"] for p in s["players"]] for s in states], dtype=int)


def blocked_moves(states, final_state, actions):
    """Requested NORTH/SOUTH/WEST/EAST whose realized position did not change."""
    pos = positions(list(states) + [final_state])
    moves = np.isin(np.asarray(actions), (1, 2, 3, 4))
    unchanged = np.all(pos[1:] == pos[:-1], axis=-1)
    return moves & unchanged


def spatial(occ):
    return occ.sum(axis=-1)


class Setting:
    """All extracted arrays and scores for one task's archive and checkpoint."""

    def __init__(self, spec):
        from probe_frozen_scenarios import frozen_models
        self.spec = spec
        self.source = resolve_result_path(PROBES / spec["folder"])
        metadata = json.loads((self.source / "metadata.json").read_text())
        selected = json.loads(json.dumps(next(s for s in metadata["selected"] if s["task"] == spec["task"])))
        selected["checkpoint"] = str(resolve_result_path(selected["checkpoint"]))
        selected["config"] = str(resolve_result_path(selected["config"]))
        self.checkpoint = Path(selected["checkpoint"])
        self.protected = [self.checkpoint / name for name in ("critic.th", "agent.th", "maca_state.th")]
        self.hashes = {str(p): digest(p) for p in self.protected}
        c, args, scorer, _, mixer, adapter = frozen_models(selected)
        if mixer is None:
            raise RuntimeError(f"Donor gate: {self.checkpoint} has no maca_state.th")
        self.config, self.scorer, self.mixer, self.adapter = c, scorer, mixer, adapter
        self.selected = selected
        self.donors = adapter["pipeline"]["random_donor_trajectories"]
        if len(self.donors) != N_SAMPLES:
            raise RuntimeError(f"Donor gate: expected 16 donors, found {len(self.donors)}")
        self.encoder = StateActionOccupancyEncoder(c.grid_size, c.action_dim)
        self.grid, self.n_actions = c.grid_size, c.action_dim
        self.per_agent_dim = self.encoder.per_agent_dim
        self.archive_sha256 = digest(self.source / "trajectories.jsonl.gz")
        self.cases, self.checks = [], []
        with gzip.open(self.source / "trajectories.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        rows = [row for row in rows if row["result"]["task"] == spec["task"]]
        seen = {}
        for row in rows:
            pattern = row["result"]["pattern"]
            layout = seen.get(pattern, 0)
            seen[pattern] = layout + 1
            self.cases.append(self.extract(row, layout))
        missing = [p for p in spec["patterns"] if p not in seen]
        if missing:
            raise RuntimeError(f"Archive lacks primary families {missing}")

    def check(self, name, passed, **details):
        self.checks.append(dict(setting=self.spec["setting"], check=name, passed=bool(passed), **details))
        if not passed:
            raise AssertionError(f"{self.spec['setting']}: {name} {details}")

    def predict(self, signatures):
        return self.mixer.transform(np.asarray(signatures, dtype=np.float32)).ravel().astype(np.float64)

    def extract(self, row, layout):
        c, enc = self.config, self.encoder
        result, record = row["result"], row["factual"]
        states, actions = record["states"], record["actions"]
        tag = f"{result['pattern']}/seed{result['reset_seed']}"
        initial = states[0]
        slots = food_slots(initial)

        fact_blocks = enc.encode_per_agent(record["trajectories"], N_AGENTS, c)
        rebuilt = enc.encode_per_agent(trajectories_from_states(states, actions, c), N_AGENTS, c)
        for a, b in zip(fact_blocks, rebuilt):
            np.testing.assert_array_equal(a, b)  # State-based rebuild matches archived observations.
        fact_ctx = occupancy_goal_context(states, record["final_state"], c)
        fact_sig = np.concatenate([*fact_blocks, fact_ctx])
        dims = self.per_agent_dim * N_AGENTS

        # Splices: production truncation (donor[:factual length]) and encoder.
        donor_blocks = np.zeros((N_AGENTS, N_SAMPLES, self.per_agent_dim), dtype=np.float32)
        donor_len = np.zeros((N_AGENTS, N_SAMPLES), dtype=int)
        splice_sigs = []
        for ego in range(N_AGENTS):
            for k, donor in enumerate(self.donors):
                truncated = donor[ego][:len(states)]
                donor_len[ego, k] = len(truncated)
                donor_blocks[ego, k] = enc._create_behavioral_signature(truncated, ego, c)
                hybrid = list(fact_blocks)
                hybrid[ego] = donor_blocks[ego, k]
                sig = np.concatenate([*hybrid, fact_ctx])
                unchanged = np.delete(np.arange(len(sig)), np.arange(ego * self.per_agent_dim,
                                                                    (ego + 1) * self.per_agent_dim))
                np.testing.assert_array_equal(sig[unchanged], fact_sig[unchanged])
                splice_sigs.append(sig)
        preds = self.predict([fact_sig] + splice_sigs)
        fact_pred, splice_pred = preds[0], preds[1:].reshape(N_AGENTS, N_SAMPLES)
        saved = result["saved_mixer"]
        err_f = abs(fact_pred - saved["factual"])
        err_s = float(np.max(np.abs(splice_pred - np.asarray(saved["cf_samples"]))))

        # Native CFs: archived states and requested actions; context from each rollout.
        cfs = row["counterfactuals"]
        native_blocks = np.zeros((N_AGENTS, N_SAMPLES, N_AGENTS, self.per_agent_dim), dtype=np.float32)
        native_ctx = np.zeros((N_AGENTS, N_SAMPLES, len(fact_ctx)), dtype=np.float32)
        native_teacher = np.zeros((N_AGENTS, N_SAMPLES))
        native_return = np.zeros((N_AGENTS, N_SAMPLES))
        native_collect = np.full((N_AGENTS, N_SAMPLES, len(slots)), -1, dtype=int)
        divergence = np.zeros((N_AGENTS, N_SAMPLES, N_AGENTS))
        blocked = np.zeros((N_AGENTS, N_SAMPLES, N_AGENTS), dtype=int)
        native_len = np.zeros((N_AGENTS, N_SAMPLES), dtype=int)
        archived_native = np.zeros((N_AGENTS, N_SAMPLES))
        native_sigs = []
        fact_pos = positions(states)
        board_ok = True
        for cf in cfs:
            ego, k = cf["ego"], cf["sample"]
            s0 = cf["states"][0]
            board_ok &= (s0["food_grid"] == initial["food_grid"] and
                         [(p["position"], p["level"]) for p in s0["players"]] ==
                         [(p["position"], p["level"]) for p in initial["players"]])
            blocks = enc.encode_per_agent(trajectories_from_states(cf["states"], cf["actions"], c), N_AGENTS, c)
            ctx = occupancy_goal_context(cf["states"], cf["final_state"], c)
            native_blocks[ego, k] = blocks
            native_ctx[ego, k] = ctx
            native_sigs.append(np.concatenate([*blocks, ctx]))
            native_teacher[ego, k] = self.scorer.advantage_score(cf["states"], cf["rewards"])
            native_return[ego, k] = cf["env_return"]
            native_len[ego, k] = len(cf["states"])
            archived_native[ego, k] = cf["mixer_score"]
            steps = collection_steps(cf["states"], cf["final_state"], slots)
            native_collect[ego, k] = [-1 if s is None else s for s in steps]
            pos = positions(cf["states"])
            n = min(len(pos), len(fact_pos))
            divergence[ego, k] = np.mean(np.any(pos[:n] != fact_pos[:n], axis=-1), axis=0)
            blocked[ego, k] = blocked_moves(cf["states"], cf["final_state"], cf["actions"]).sum(axis=0)
            diag = row["replay_diagnostics"]["samples"][ego][k]
            for j in range(N_AGENTS):
                if j != ego:
                    assert np.isclose(divergence[ego, k, j], diag["non_ego_position_divergence_fraction"][j])
        order = [(cf["ego"], cf["sample"]) for cf in cfs]
        assert sorted(order) == [(e, k) for e in range(N_AGENTS) for k in range(N_SAMPLES)]
        native_pred = np.zeros((N_AGENTS, N_SAMPLES))
        for (ego, k), value in zip(order, self.predict(native_sigs)):
            native_pred[ego, k] = value
        err_n = float(np.max(np.abs(native_pred - archived_native)))
        teacher_factual = self.scorer.advantage_score(states, record["rewards"])
        err_t = max(abs(teacher_factual - result["negative_gae_factual"]),
                    float(np.max(np.abs(native_teacher.mean(axis=1) - np.asarray(result["negative_gae_cf"])))))

        sums = [b.sum() for b in fact_blocks] + list(donor_blocks.sum(-1).ravel()) + list(native_blocks.sum(-1).ravel())
        empty = int(sum(s == 0 for s in sums))
        sums_ok = all(s == 0 or abs(s - 1) < 1e-5 for s in sums)
        self.check("reconstruction", err_f < TOL and err_s < TOL and err_n < TOL and err_t < 1e-6 and board_ok
                   and sums_ok, case=tag, factual_err=float(err_f), splice_err=err_s, native_err=err_n,
                   teacher_err=float(err_t), native_initial_boards_match=bool(board_ok),
                   empty_occupancy_blocks=empty)
        shape = (self.grid, self.grid, self.n_actions)
        return dict(
            pattern=result["pattern"], control=result["control"], reset_seed=result["reset_seed"],
            layout=layout, food_ids=record["food_ids"], initial=initial, slots=slots,
            states=states, actions=actions, final_state=record["final_state"],
            env_return=result["env_return"], fact_collect=collection_steps(states, record["final_state"], slots),
            fact_occ=np.stack(fact_blocks).reshape(N_AGENTS, *shape), fact_ctx=fact_ctx,
            donor_occ=donor_blocks.reshape(N_AGENTS, N_SAMPLES, *shape), donor_len=donor_len,
            fact_pred=float(fact_pred), splice_pred=splice_pred,
            native_occ=native_blocks.reshape(N_AGENTS, N_SAMPLES, N_AGENTS, *shape), native_ctx=native_ctx,
            native_pred=native_pred, native_teacher=native_teacher, native_return=native_return,
            native_collect=native_collect, native_len=native_len, divergence=divergence, blocked=blocked,
            teacher_factual=float(teacher_factual), saved=saved, counterfactuals=cfs,
            splice_sigs=np.asarray(splice_sigs).reshape(N_AGENTS, N_SAMPLES, -1)[..., :dims],
            native_sigs=np.asarray(native_sigs)[np.argsort([e * N_SAMPLES + k for e, k in order])]
            .reshape(N_AGENTS, N_SAMPLES, -1)[..., :dims])

    def splice_mean(self, case, ego):
        """Mean splice occupancy per agent: donor mean for ego, factual for partners."""
        occ = case["fact_occ"].copy()
        occ[ego] = case["donor_occ"][ego].mean(axis=0)
        return occ

    def native_mean(self, case, ego):
        return case["native_occ"][ego].mean(axis=0)

    def condition_occ(self, case, ego):
        return (case["fact_occ"], self.splice_mean(case, ego), self.native_mean(case, ego))

    def main_cases(self):
        return [next(c for c in self.cases if c["pattern"] == p and c["layout"] == 0 and not c["control"])
                for p in self.spec["patterns"]]


def score_rows(setting):
    rows = []
    units = f"{setting.spec['setting']} saved negative-GAE mixer/teacher units"
    for case in setting.cases:
        for ego in range(N_AGENTS):
            splice, native = case["splice_pred"][ego], case["native_pred"][ego]
            rows.append(dict(
                setting=setting.spec["setting"], pattern=case["pattern"], control=case["control"],
                reset_seed=case["reset_seed"], layout=case["layout"], main_board=case["layout"] == 0,
                ego=ego, factual_return=case["env_return"],
                mixer_factual=case["fact_pred"], splice_cf_mean=splice.mean(), splice_cf_sd=splice.std(ddof=1),
                splice_raw_credit=case["fact_pred"] - splice.mean(),
                native_mixer_cf_mean=native.mean(), native_mixer_cf_sd=native.std(ddof=1),
                native_mixer_raw_credit=case["fact_pred"] - native.mean(),
                teacher_factual=case["teacher_factual"], teacher_native_cf_mean=case["native_teacher"][ego].mean(),
                teacher_raw_credit=case["teacher_factual"] - case["native_teacher"][ego].mean(),
                native_return_mean=case["native_return"][ego].mean(),
                return_difference=case["env_return"] - case["native_return"][ego].mean(),
                applied_shaping=case["saved"]["applied_credit"][ego], shaping_eligible=case["saved"]["eligible"],
                effective_beta=case["saved"]["effective_beta"], units=units))
    return rows


def distance_rows(setting):
    rows = []
    for case in setting.cases:
        summary = compare_splices_to_oracles(case["splice_sigs"], case["native_sigs"], N_AGENTS,
                                             setting.per_agent_dim)
        for ego in range(N_AGENTS):
            splice_mean, native_mean = setting.splice_mean(case, ego), setting.native_mean(case, ego)
            for agent in range(N_AGENTS):
                role = "replaced" if agent == ego else f"partner_{agent}"
                mean_d = pairwise_distances(splice_mean[agent].reshape(1, -1), native_mean[agent].reshape(1, -1))
                row = dict(setting=setting.spec["setting"], pattern=case["pattern"], control=case["control"],
                           reset_seed=case["reset_seed"], layout=case["layout"], ego=ego, agent=agent, role=role,
                           partner_position_divergence=(None if agent == ego else
                                                        float(case["divergence"][ego, :, agent].mean())),
                           blocked_requested_moves_mean=float(case["blocked"][ego, :, agent].mean()))
                for metric in METRICS:
                    row[f"{metric}_between_means"] = float(mean_d[metric][0, 0])
                    row[f"{metric}_splice_native_pairwise"] = summary[ego][role]["splice_oracle"][metric]
                    row[f"{metric}_native_native_pairwise"] = summary[ego][role]["oracle_oracle"][metric]
                rows.append(row)
    return rows


def sample_rows(setting):
    rows = []
    for case in setting.cases:
        for ego in range(N_AGENTS):
            for k in range(N_SAMPLES):
                base = dict(setting=setting.spec["setting"], pattern=case["pattern"], control=case["control"],
                            reset_seed=case["reset_seed"], layout=case["layout"], ego=ego, sample=k)
                rows.append(dict(base, kind="splice", donor=k, valid_length=int(case["donor_len"][ego, k]),
                                 mixer_score=case["splice_pred"][ego, k], teacher_score=None, env_return=None,
                                 collected_slots=None))
                collected = [i for i, s in enumerate(case["native_collect"][ego, k]) if s >= 0]
                rows.append(dict(base, kind="native_cf", donor=None, valid_length=int(case["native_len"][ego, k]),
                                 mixer_score=case["native_pred"][ego, k],
                                 teacher_score=case["native_teacher"][ego, k],
                                 env_return=case["native_return"][ego, k],
                                 collected_slots=" ".join(map(str, collected))))
    return rows


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_arrays(setting, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for case in setting.cases:
        np.savez_compressed(
            directory / f"{setting.spec['setting']}__{case['pattern']}__seed{case['reset_seed']}.npz",
            factual_occupancy=case["fact_occ"], factual_context=case["fact_ctx"],
            donor_occupancy=case["donor_occ"], donor_valid_length=case["donor_len"],
            native_occupancy=case["native_occ"], native_context=case["native_ctx"],
            native_valid_length=case["native_len"], mixer_factual=case["fact_pred"],
            splice_mixer=case["splice_pred"], native_mixer=case["native_pred"],
            native_teacher=case["native_teacher"], native_return=case["native_return"],
            native_collection_step=case["native_collect"], partner_divergence=case["divergence"],
            axes=np.asarray(["occupancy: [agent, row, col, action]",
                             "donor/native: [ego, sample, (agent,) row, col, action]",
                             "sample k of donors = original donor bank index k; of native = archived sample k"]))


# --------------------------------------------------------------------------- plotting

def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.titlesize": 7})
    seq = colors.LinearSegmentedColormap.from_list(
        "seq", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    div = colors.LinearSegmentedColormap.from_list(
        "div", ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f3b4b3", "#e34948", "#9b2424"])
    return plt, colors, seq, div


class Renderer:
    def __init__(self, settings, output, formats, native_sample):
        self.plt, self.colors, self.seq, self.div = plotting()
        self.settings, self.output, self.formats, self.sample = settings, output, formats, native_sample
        self.actions = action_names()
        self.figures = output / "figures"
        self.figures.mkdir(parents=True, exist_ok=True)
        self.scales = {}
        for s in settings:
            occ, diff = [], []
            for case in s.main_cases():
                for ego in range(N_AGENTS):
                    f, sp, nat = s.condition_occ(case, ego)
                    occ += [f.max(), sp.max(), nat.max(), spatial(f).max(), spatial(sp).max(), spatial(nat).max()]
                    diff += [np.abs(spatial(sp) - spatial(f)).max(), np.abs(spatial(nat) - spatial(f)).max(),
                             np.abs(spatial(sp) - spatial(nat)).max()]
            self.scales[s.spec["setting"]] = (float(max(occ)), float(max(diff)))

    def save(self, fig, name):
        paths = []
        for fmt in self.formats:
            path = self.figures / f"{name}.{fmt}"
            fig.savefig(path, dpi=160, bbox_inches="tight")
            paths.append(path)
        self.plt.close(fig)
        return paths[0].relative_to(self.output)

    def occ_norm(self, setting):
        return self.colors.PowerNorm(gamma=.5, vmin=0, vmax=self.scales[setting.spec["setting"]][0])

    def board(self, ax, values, case, agent, norm, cmap=None, highlight=False, label=None):
        ax.imshow(values, cmap=cmap or self.seq, norm=norm, origin="upper", interpolation="nearest")
        g = values.shape[0]
        ax.set_xticks(np.arange(-.5, g, 1), minor=True)
        ax.set_yticks(np.arange(-.5, g, 1), minor=True)
        ax.grid(which="minor", color="#e4e3df", lw=.3)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for slot, (y, x, level) in enumerate(case["slots"]):
            ax.add_patch(self.plt.Rectangle((x - .5, y - .5), 1, 1, fill=False, ec=INK, lw=.8, ls="--"))
            ax.text(x, y, f"F{slot}\nL{level}", ha="center", va="center", fontsize=4, color=INK)
        if agent is not None:
            y, x = case["initial"]["players"][agent]["position"]
            ax.plot(x, y, marker="o", ms=4, mfc="none", mec=INK, mew=.8)
        for spine in ax.spines.values():
            spine.set_edgecolor(HIGHLIGHT if highlight else "#c3c2b7")
            spine.set_linewidth(2.2 if highlight else .5)
        if label:
            ax.set_title(label, pad=2, fontsize=6, color=HIGHLIGHT if highlight else INK)

    def colorbar(self, fig, norm, cmap, label, cax_rect=(0.92, 0.25, 0.01, 0.5)):
        cax = fig.add_axes(cax_rect)
        mappable = self.plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(mappable, cax=cax).set_label(label, fontsize=6)

    @staticmethod
    def collect_text(case, ego, condition):
        if condition == "Factual":
            parts = [f"F{i}@{s}" if s else f"F{i} —" for i, s in enumerate(case["fact_collect"])]
            return "collected: " + ", ".join(parts)
        if condition == "Splice":
            return "factual food context retained\n(no simulated collection)"
        hits = (case["native_collect"][ego] >= 0).sum(axis=0)
        return "collected: " + ", ".join(f"F{i} {h}/16" for i, h in enumerate(hits))

    def atlas(self, setting, ego):
        cases = setting.main_cases()
        fig = self.plt.figure(figsize=(12.5, 1.55 * len(cases) + .9))
        grid = fig.add_gridspec(len(cases), 11, width_ratios=[1, 1, 1, .3] * 2 + [1, 1, 1],
                                hspace=.5, wspace=.08, left=.12, right=.9, top=.9, bottom=.05)
        norm = self.occ_norm(setting)
        for r, case in enumerate(cases):
            for c_i, (condition, occ) in enumerate(zip(CONDITIONS, setting.condition_occ(case, ego))):
                for agent in range(N_AGENTS):
                    ax = fig.add_subplot(grid[r, c_i * 4 + agent])
                    self.board(ax, spatial(occ[agent]), case, agent, norm,
                               highlight=condition != "Factual" and agent == ego, label=f"A{agent}")
                    if agent == 1:
                        ax.set_xlabel(self.collect_text(case, ego, condition), fontsize=5, labelpad=3)
                    if agent == 0 and c_i == 0:
                        ax.set_ylabel(f"{LABELS[case['pattern']]}\nseed {case['reset_seed']}, G={case['env_return']:.3f}",
                                      fontsize=6, rotation=0, ha="right", va="center", labelpad=8)
                if r == 0:
                    fig.text((grid[0, c_i * 4].get_position(fig).x0 + grid[0, c_i * 4 + 2].get_position(fig).x1) / 2,
                             .935, condition + ("" if condition == "Factual" else f" A{ego}"),
                             ha="center", fontsize=8, weight="bold")
        fig.suptitle(f"{setting.spec['title']} · ego A{ego} · spatial visitation p(row, col)  "
                     f"(red frame = replaced agent; ○ = start; dashed = initial food F<slot>/L<level>)",
                     fontsize=8, y=.995)
        self.colorbar(fig, norm, self.seq, "visitation probability (square-root display; values unchanged)",
                      (.92, .3, .008, .4))
        return self.save(fig, f"atlas__{setting.spec['setting']}__ego{ego}")

    def differences(self, setting, case, ego):
        f, sp, nat = (spatial(o) for o in setting.condition_occ(case, ego))
        vmax = self.scales[setting.spec["setting"]][1]
        signed_sqrt = (lambda x: np.sign(x) * np.sqrt(np.abs(x)), lambda y: np.sign(y) * y ** 2)
        norm = self.colors.FuncNorm(signed_sqrt, vmin=-vmax, vmax=vmax)
        fig, axes = self.plt.subplots(3, N_AGENTS, figsize=(5.4, 5.6))
        for r, (name, a, b) in enumerate((("Splice − Factual", sp, f), ("Native − Factual", nat, f),
                                          ("Splice − Native", sp, nat))):
            for agent in range(N_AGENTS):
                self.board(axes[r, agent], a[agent] - b[agent], case, agent, norm, cmap=self.div,
                           highlight=agent == ego, label=f"{name} · A{agent}")
        fig.suptitle(f"{LABELS[case['pattern']]} · seed {case['reset_seed']} · ego A{ego}\n"
                     "signed spatial differences (positive = more visitation in the first condition)", fontsize=7)
        self.colorbar(fig, norm, self.div, "probability difference (signed square-root display; "
                      "setting-wide symmetric scale)",
                      (.93, .25, .015, .5))
        return self.save(fig, f"diff__{self.case_id(setting, case)}__ego{ego}")

    def matrix(self, setting, case, ego):
        conds = setting.condition_occ(case, ego)
        g = setting.grid
        cells = sorted({(y, x) for occ in conds for agent in range(N_AGENTS)
                        for y, x in zip(*np.nonzero(spatial(occ[agent])))})
        norm = self.occ_norm(setting)
        height = max(2.5, .085 * len(cells) + 1.2)
        fig, axes = self.plt.subplots(1, N_AGENTS, figsize=(11, height), sharey=True)
        for agent, ax in enumerate(axes):
            mat = np.concatenate([np.asarray([occ[agent][y, x] for y, x in cells]) for occ in conds], axis=1)
            ax.imshow(mat, cmap=self.seq, norm=norm, aspect="auto", interpolation="nearest")
            ax.set_xticks(range(3 * setting.n_actions))
            ax.set_xticklabels([a[:4] for a in self.actions] * 3, rotation=90, fontsize=5)
            for b in (1, 2):
                ax.axvline(b * setting.n_actions - .5, color=INK, lw=1)
            for i, cond in enumerate(CONDITIONS):
                ax.text((i + .5) * setting.n_actions - .5, -1.2, cond, ha="center", fontsize=6, weight="bold")
            ax.set_title(f"A{agent}" + (" (replaced)" if agent == ego else ""), pad=14,
                         color=HIGHLIGHT if agent == ego else INK)
            ax.set_yticks(range(len(cells)))
            ax.set_yticklabels([f"({y},{x})" for y, x in cells], fontsize=4.5)
        fig.suptitle(f"{LABELS[case['pattern']]} · seed {case['reset_seed']} · ego A{ego} · joint p(row, col, action); "
                     f"rows = union of visited cells (row-major), {len(cells)} of {g * g}; omitted cells are zero "
                     "in all conditions", fontsize=7)
        fig.subplots_adjust(right=.9, top=1 - .7 / height)
        self.colorbar(fig, norm, self.seq, "probability (square-root display)", (.92, .2, .008, .6))
        return self.save(fig, f"matrix__{self.case_id(setting, case)}__ego{ego}")

    def context_labels(self, setting):
        n_food, labels = setting.config.n_food, []
        for when in ("init", "term"):
            for k in range(n_food):
                labels += [f"{when} s{k} row", f"{when} s{k} col"]
        if setting.config.occupancy_level_input:
            labels += [f"lvl A{i}" for i in range(N_AGENTS)] + [f"lvl s{k}" for k in range(n_food)]
        return labels

    def action_maps(self, setting, case, ego):
        conds = setting.condition_occ(case, ego)
        norm = self.occ_norm(setting)
        fig = self.plt.figure(figsize=(9.5, 8.6))
        grid = fig.add_gridspec(5, setting.n_actions, height_ratios=[1, 1, 1, .9, .9], hspace=.45, wspace=.08,
                                top=.93, bottom=.02)
        for r, (cond, occ) in enumerate(zip(CONDITIONS, conds)):
            for a in range(setting.n_actions):
                ax = fig.add_subplot(grid[r, a])
                self.board(ax, occ[ego][..., a], case, ego, norm, label=self.actions[a] if r == 0 else None)
                if a == 0:
                    ax.set_ylabel(cond, fontsize=7, weight="bold")
        ax = fig.add_subplot(grid[3, :3])
        width = .27
        for i, (cond, occ) in enumerate(zip(CONDITIONS, conds)):
            marg = occ[ego].sum(axis=(0, 1))
            ax.bar(np.arange(setting.n_actions) + (i - 1) * width, marg, width - .02, color=CATEGORICAL[i],
                   label=cond)
        ax.set_xticks(range(setting.n_actions))
        ax.set_xticklabels(self.actions)
        ax.set_ylabel("p(action)")
        ax.set_title(f"A{ego} action marginal p(a)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center")
        ax.spines[["top", "right"]].set_visible(False)
        # Context strip: factual, splice (copied), native mean and remaining fraction.
        ax = fig.add_subplot(grid[4, :])
        ax.axis("off")
        labels = self.context_labels(setting)
        native = case["native_ctx"][ego]
        rows = [case["fact_ctx"], case["fact_ctx"], native.mean(axis=0)]
        n_food = setting.config.n_food
        remain = (native[:, 2 * n_food:4 * n_food:2] >= 0).mean(axis=0)
        text = [[f"{v:.2f}" for v in row] for row in rows]
        cell_colors = [["#ffffff"] * len(labels), ["#e4e3df"] * len(labels),
                       ["#fbd8c9" if not np.isclose(native[:, j], case["fact_ctx"][j]).all() else "#ffffff"
                        for j in range(len(labels))]]
        table = ax.table(cellText=text, rowLabels=["Factual", "Splice (= factual)", "Native mean"],
                         colLabels=labels, cellColours=cell_colors, bbox=[.12, 0, .88, .8])
        table.auto_set_font_size(False)
        table.set_fontsize(5)
        ax.set_title("mixer context block (gray = copied from factual; orange = varies across native samples)\n"
                     "native terminal food remains in: " +
                     ", ".join(f"s{k} {f:.0%}" for k, f in enumerate(remain)), fontsize=6)
        fig.suptitle(f"{LABELS[case['pattern']]} · seed {case['reset_seed']} · A{ego} action-conditioned "
                     "joint occupancy p(row, col, a) (slices sum to the spatial map)", fontsize=8)
        self.colorbar(fig, norm, self.seq, "probability (square-root display)", (.92, .5, .008, .35))
        return self.save(fig, f"actions__{self.case_id(setting, case)}__ego{ego}")

    def raster(self, ax, actions, n_steps, ylabels, blocked=None, events=(), title=""):
        acts = np.full((len(ylabels), n_steps), np.nan)
        for t, row in enumerate(actions):
            acts[:, t] = row
        cmap = self.colors.ListedColormap(CATEGORICAL)
        ax.imshow(np.ma.masked_invalid(acts), cmap=cmap, vmin=-.5, vmax=5.5, aspect="auto", interpolation="nearest")
        if blocked is not None:
            ys, xs = np.nonzero(blocked.T)
            ax.scatter(xs, ys, marker="x", s=6, c=INK, lw=.6, label="move requested, position unchanged")
        for slot, step in events:
            ax.axvline(step - .5, color=INK, lw=.8, ls=":")
            ax.text(step - .5, -.7, f"F{slot}", fontsize=5, ha="center")
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=5)
        ax.set_xlim(-.5, n_steps - .5)
        ax.set_title(title, fontsize=6, loc="left")
        ax.tick_params(length=2)

    def alive(self, ax, states, final_state, slots, title):
        grids = [np.asarray(s["food_grid"]) for s in states]
        for k, (y, x, _) in enumerate(slots):
            alive = np.asarray([g[y, x] > 0 for g in grids])
            ax.fill_between(np.arange(len(alive) + 1) - .5, k - .35, k + .35,
                            where=np.r_[alive, alive[-1]], step="post", color="#86b6ef", lw=0)
        ax.set_yticks(range(len(slots)))
        ax.set_yticklabels([f"F{k}" for k in range(len(slots))], fontsize=5)
        ax.set_ylim(len(slots) - .4, -.6)
        ax.set_xlim(-.5, 49.5)
        ax.set_title(title, fontsize=6, loc="left")

    def timing(self, setting, case, ego):
        cf = next(x for x in case["counterfactuals"] if x["ego"] == ego and x["sample"] == self.sample)
        fig = self.plt.figure(figsize=(10, 8.4))
        grid = fig.add_gridspec(5, 2, height_ratios=[1, .5, 1, .5, 1.9], hspace=.75, wspace=.25,
                                top=.93, bottom=.06)
        steps = 50
        agents = [f"A{i}" + (" (ego)" if i == ego else "") for i in range(N_AGENTS)]
        ax = fig.add_subplot(grid[0, :])
        events = [(k, s) for k, s in enumerate(case["fact_collect"]) if s]
        self.raster(ax, case["actions"], steps, agents,
                    blocked_moves(case["states"], case["final_state"], case["actions"]), events,
                    "Factual requested actions (× = requested move, realized position unchanged; dotted = collection)")
        self.alive(fig.add_subplot(grid[1, :]), case["states"], case["final_state"], case["slots"],
                   "Factual food alive")
        ax = fig.add_subplot(grid[2, :])
        steps_cf = collection_steps(cf["states"], cf["final_state"], case["slots"])
        self.raster(ax, cf["actions"], steps, agents, blocked_moves(cf["states"], cf["final_state"], cf["actions"]),
                    [(k, s) for k, s in enumerate(steps_cf) if s],
                    f"Native CF A{ego}, archived sample {self.sample} (deterministic representative; "
                    f"return {cf['env_return']:.3f}; teammates replay recorded requested actions)")
        self.alive(fig.add_subplot(grid[3, :]), cf["states"], cf["final_state"], case["slots"],
                   f"Native CF sample {self.sample} food alive")
        ax = fig.add_subplot(grid[4, 0])
        donor_actions = [[int(step[1]) for step in donor[ego][:steps]] for donor in setting.donors]
        acts = np.full((N_SAMPLES, steps), np.nan)
        for k, row in enumerate(donor_actions):
            acts[k, :len(row)] = row
        ax.imshow(np.ma.masked_invalid(acts), cmap=self.colors.ListedColormap(CATEGORICAL), vmin=-.5, vmax=5.5,
                  aspect="auto", interpolation="nearest")
        ax.set_yticks(range(N_SAMPLES))
        ax.set_yticklabels([f"d{k}" for k in range(N_SAMPLES)], fontsize=4.5)
        ax.set_title(f"Donor A{ego} requested actions — independent donor clocks, not aligned with the "
                     "factual episode\n(blank = beyond donor's valid length)", fontsize=6, loc="left")
        handles = [self.plt.Rectangle((0, 0), 1, 1, color=CATEGORICAL[i]) for i in range(6)]
        ax.legend(handles, self.actions, ncol=6, fontsize=5, frameon=False, loc="upper left",
                  bbox_to_anchor=(0, -.12))
        sub = grid[4, 1].subgridspec(1, 2, wspace=.45)
        ax = fig.add_subplot(sub[0])
        data = [case["splice_pred"][ego], case["native_pred"][ego]]
        for i, values in enumerate(data):
            jitter = np.random.default_rng(i).uniform(-.12, .12, len(values))
            ax.scatter(i + jitter, values, s=9, color=CATEGORICAL[i + 1], alpha=.85)
            ax.hlines(values.mean(), i - .25, i + .25, color=INK, lw=1.2)
        ax.axhline(case["fact_pred"], color=CATEGORICAL[0], lw=1.2, ls="--", label="factual")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Splice", "Native CF"])
        ax.set_ylabel("saved mixer score")
        ax.set_title("per-sample mixer score\n(bar = mean of scores)", fontsize=6)
        ax.legend(frameon=False, fontsize=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax = fig.add_subplot(sub[1])
        cross = pairwise_distances(case["donor_occ"][ego].reshape(N_SAMPLES, -1),
                                   case["native_occ"][ego, :, ego].reshape(N_SAMPLES, -1))["total_variation"].ravel()
        within = pairwise_distances(*(case["native_occ"][ego, :, ego].reshape(N_SAMPLES, -1),) * 2)[
            "total_variation"][np.triu_indices(N_SAMPLES, 1)]
        ax.boxplot([cross, within], widths=.5, medianprops=dict(color=INK), flierprops=dict(ms=2))
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["splice×native", "native×native"], fontsize=5)
        ax.set_ylabel(f"A{ego} occupancy TV distance")
        ax.set_title("pairwise TV, replaced agent\n(means can hide sample spread)", fontsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{LABELS[case['pattern']]} · seed {case['reset_seed']} · ego A{ego} · timing and ensemble "
                     "variability", fontsize=8)
        return self.save(fig, f"timing__{self.case_id(setting, case)}__ego{ego}")

    @staticmethod
    def case_id(setting, case):
        return f"{setting.spec['setting']}__{case['pattern']}__seed{case['reset_seed']}"


# --------------------------------------------------------------------------- report

CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df;--accent:#e34948}
body{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px 20px;}
main{max-width:1250px;margin:auto}h1{font-size:22px}h2{margin-top:32px;border-bottom:1px solid var(--line)}
img{max-width:100%;border:1px solid var(--line);margin:8px 0}table{border-collapse:collapse;font-size:12px}
td,th{border:1px solid var(--line);padding:3px 6px;text-align:right}th{background:#f3f2ee}
td:first-child,th:first-child{text-align:left}.wrap{overflow-x:auto}.note{color:var(--muted)}
nav a{margin-right:12px}code{background:#f3f2ee;padding:0 3px}
"""

GUIDE = """
<ul>
<li><b>Factual</b>: the scripted episode's per-agent pre-action visitation, normalized over its valid timesteps.</li>
<li><b>Splice Ai</b>: a <i>synthetic mixer input</i>. Agent i's block is replaced by one of 16 original donor
occupancies (maps show the donor mean); partner blocks and the whole food/level context stay factual. It has no
simulated return, collection events or joint path.</li>
<li><b>Native CF Ai</b>: archived native rollouts from the factual initial board with uniform-random agent i actions
and <i>recorded teammate requested actions replayed</i> (fixed teammate actions, not a reactive policy). Every
agent's realized path and the food outcome can change. Maps show the mean over 16 samples.</li>
<li>Scores are always <code>mean(mixer(sample))</code>, never <code>mixer(mean)</code>. Ensemble maps summarize
inputs; they are not themselves scored.</li>
<li>Board orientation is native: row 0 at the top, column 0 at the left, positions are <code>(row, col)</code>.
Food slot <code>F&lt;k&gt;</code> is the row-major initial food index used by the context vector; <code>L</code> is its
level. ○ marks the agent's start.</li>
<li>Occupancy colors use one setting-wide square-root scale; differences use one setting-wide symmetric linear
scale. The underlying exported values are unchanged.</li>
<li>The two settings use different saved mixers (8×8 with level inputs, 10×10 without), trained on different
tasks. Scores are in each setting's own units; compare within a setting only.</li>
<li>These figures do not show temporal order or synchronized LOAD; marginal occupancy discards both. They do not
explain why the mixer generalizes; that is the separate, future mechanism analysis in the plan.</li>
</ul>
"""


def fmt(value, digits=4):
    if value is None or value == "":
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{value:+.{digits}f}"
    return html.escape(str(value))


def table(rows, columns):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(r[c])}</td>" for c in columns) + "</tr>" for r in rows)
    return f"<div class='wrap'><table><tr>{head}</tr>{body}</table></div>"


def page(title, body):
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body><main>{body}</main></body></html>")


SCORE_COLUMNS = ["reset_seed", "control", "ego", "factual_return", "mixer_factual", "splice_cf_mean",
                 "splice_raw_credit", "native_mixer_cf_mean", "native_mixer_raw_credit", "teacher_factual",
                 "teacher_native_cf_mean", "teacher_raw_credit", "native_return_mean", "return_difference",
                 "applied_shaping"]
DIST_COLUMNS = ["reset_seed", "ego", "role", "total_variation_between_means",
                "total_variation_splice_native_pairwise", "total_variation_native_native_pairwise",
                "partner_position_divergence", "blocked_requested_moves_mean"]


def write_report(output, settings, figures, scores, distances, validation, command):
    index = [f"<h1>Mixer counterfactual occupancy</h1><p class='note'>Factual, donor-splice and native-CF "
             f"position–action occupancy for the eight walkthrough-93 scenario families. Reproduce with "
             f"<code>{html.escape(command)}</code>. Validation: {validation['passed']} of {validation['total']} checks "
             "passed.</p><h2>How to read this report</h2>" + GUIDE]
    for s in settings:
        key = s.spec["setting"]
        index.append(f"<h2>{html.escape(s.spec['title'])}</h2><p class='note'>Checkpoint "
                     f"<code>{html.escape(str(s.checkpoint.relative_to(ROOT)))}</code>; mixer input dimension "
                     f"{s.mixer.net[0].weight.shape[1]}; level inputs: {bool(s.config.occupancy_level_input)}.</p>")
        for ego in range(N_AGENTS):
            index.append(f"<h3>Spatial atlas, ego A{ego}</h3><img src='{figures[(key, 'atlas', ego)]}'>")
        index.append("<h3>Scenario detail pages</h3><ul>")
        for pattern in s.spec["patterns"]:
            index.append(f"<li><a href='{key}__{pattern}.html'>{html.escape(LABELS[pattern])}</a></li>")
        controls = sorted({c["pattern"] for c in s.cases if c["control"]})
        index.append("</ul><p class='note'>Controls (" + ", ".join(html.escape(LABELS[c]) for c in controls) +
                     ") appear in <code>scores.csv</code> and <code>distances.csv</code>.</p>")
        for pattern in s.spec["patterns"]:
            body = [f"<nav><a href='index.html'>← index</a></nav><h1>{html.escape(LABELS[pattern])}</h1>"
                    f"<p class='note'>{html.escape(s.spec['title'])}. Rendered board: first archived layout. "
                    f"Units: {key} saved negative-GAE mixer/teacher units. Raw credit = factual − mean CF; "
                    "applied shaping is the archived beta-scaled, gated episode reward and is shown separately. "
                    "There is no splice environment return.</p>"]
            rows = [r for r in scores if r["setting"] == key and r["pattern"] == pattern]
            body.append("<h2>Scores, all five layouts</h2>" + table(rows, SCORE_COLUMNS))
            rows = [r for r in distances if r["setting"] == key and r["pattern"] == pattern]
            body.append("<h2>Occupancy distances, all five layouts</h2><p class='note'>Total variation per agent "
                        "block, context excluded. Pairwise columns average over all 16×16 splice/native pairs and "
                        "the 120 native/native pairs; distance between means can hide sample differences.</p>"
                        + table(rows, DIST_COLUMNS))
            for case in [c for c in s.cases if c["pattern"] == pattern]:
                for ego in range(N_AGENTS):
                    names = [figures.get((key, kind, case["reset_seed"], pattern, ego))
                             for kind in ("diff", "matrix", "actions", "timing")]
                    if not names[0]:
                        continue
                    body.append(f"<h2>Seed {case['reset_seed']} · ego A{ego}</h2>" +
                                "".join(f"<img src='{n}'>" for n in names))
            (output / f"{key}__{pattern}.html").write_text(page(LABELS[pattern], "".join(body)))
    (output / "index.html").write_text(page("Mixer counterfactual occupancy", "".join(index)))
    guide = (GUIDE.replace("<li>", "- ").replace("</li>", "").replace("<ul>", "").replace("</ul>", "")
             .replace("<b>", "**").replace("</b>", "**").replace("<i>", "*").replace("</i>", "*")
             .replace("<code>", "`").replace("</code>", "`").replace("&lt;", "<").replace("&gt;", ">"))
    (output / "README.md").write_text("# How to read this report\n\nOpen `index.html`. Figures are in `figures/` "
                                      "(PNG and PDF); numbers are in `scores.csv`, `distances.csv`, `samples.csv` and "
                                      "`occupancy/*.npz`.\n" + guide)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-layouts", action="store_true",
                        help="Also render detail pages for the four non-representative boards per family")
    parser.add_argument("--native-sample", type=int, default=0, choices=range(N_SAMPLES),
                        help="Archived native CF sample shown in the timing rasters (default: first)")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    cli = parser.parse_args()
    torch.set_num_threads(1)
    command = "../.TPCA/bin/python scripts/visualize_mixer_counterfactuals.py" + "".join(
        f" {arg}" for arg in sys.argv[1:])
    jobs = [dict(method="mixer-cf-occupancy-visualization", seed=seed, budget_steps=step,
                 command=["--config=maca_mappo", "standardise_rewards=True"])
            for seed, step in ((2875, 1902154), (1587, 3805140))]
    output = cli.output or create_run_directory(ROOT / "results/mixer_cf_visualization",
                                                describe_jobs(jobs, [s["setting"] for s in SETTINGS]))
    output.mkdir(parents=True, exist_ok=True)

    settings = []
    for spec in SETTINGS:
        print("EXTRACT", spec["setting"], flush=True)
        settings.append(Setting(spec))
    scores = [r for s in settings for r in score_rows(s)]
    distances = [r for s in settings for r in distance_rows(s)]
    write_csv(output / "scores.csv", scores)
    write_csv(output / "distances.csv", distances)
    write_csv(output / "samples.csv", [r for s in settings for r in sample_rows(s)])
    for s in settings:
        export_arrays(s, output / "occupancy")
        # Acceptance: archived table identities for the main-board families.
        for case in s.main_cases():
            for ego in range(N_AGENTS):
                occ = case["fact_occ"][ego]
                s.check("marginal_identities", np.isclose(spatial(occ).sum(), occ.sum(axis=(0, 1)).sum())
                        and np.allclose(spatial(occ), occ.sum(-1)), case=f"{case['pattern']}/ego{ego}")
                np.testing.assert_allclose(case["fact_pred"] - case["splice_pred"][ego].mean(),
                                           case["saved"]["raw_credit"][ego], atol=TOL)
        s.check("eight_families_three_egos", len(s.main_cases()) == 4, families=s.spec["patterns"])

    renderer = Renderer(settings, output, cli.formats, cli.native_sample)
    figures = {}
    for s in settings:
        key = s.spec["setting"]
        for ego in range(N_AGENTS):
            print("ATLAS", key, ego, flush=True)
            figures[(key, "atlas", ego)] = renderer.atlas(s, ego)
        cases = [c for c in s.cases if not c["control"] and (cli.all_layouts or c["layout"] == 0)]
        for case in cases:
            print("DETAIL", key, case["pattern"], case["reset_seed"], flush=True)
            for ego in range(N_AGENTS):
                for kind, fn in (("diff", renderer.differences), ("matrix", renderer.matrix),
                                 ("actions", renderer.action_maps), ("timing", renderer.timing)):
                    figures[(key, kind, case["reset_seed"], case["pattern"], ego)] = fn(s, case, ego)

    for s in settings:
        for path in s.protected:
            s.check("source_checkpoint_unchanged", digest(path) == s.hashes[str(path)], path=str(path))
        s.check("archive_unchanged", digest(s.source / "trajectories.jsonl.gz") == s.archive_sha256)
    checks = [c for s in settings for c in s.checks]
    validation = dict(passed=sum(c["passed"] for c in checks), total=len(checks), tolerance=TOL, checks=checks)
    (output / "validation.json").write_text(json.dumps(validation, indent=2, default=float) + "\n")
    try:
        revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    manifest = dict(
        command=command, git_revision=revision, environment_rollouts=0, training=False,
        action_mapping=dict(enumerate(action_names())), coordinates="native (row, col); row 0 at top",
        native_sample_shown=cli.native_sample, all_layouts_rendered=cli.all_layouts,
        splice="16 original donor occupancy blocks, truncated to the factual length; partner blocks and the "
               "whole context factual; no simulated return",
        native_cf="archived uniform-random ego, recorded teammate requested actions, native dynamics; "
                  "context from each rollout's own states/final state",
        context="initial food (row, col)/(grid-1), terminal remaining food (row, col)/(grid-1), -1 if absent; "
                "8x8 adds initial agent and food levels",
        scoring="mean over samples of mixer(sample); teacher = negative mean GAE with saved reward moments",
        sources=[dict(setting=s.spec["setting"], archive=str(s.source.relative_to(ROOT)),
                      archive_sha256=s.archive_sha256, checkpoint=str(s.checkpoint.relative_to(ROOT)),
                      checkpoint_sha256=s.hashes, mixer_input_dim=int(s.mixer.net[0].weight.shape[1]),
                      occupancy_level_input=bool(s.config.occupancy_level_input),
                      donor_valid_lengths=[[len(d[a]) for a in range(N_AGENTS)] for d in s.donors],
                      cases=len(s.cases), native_rollouts=len(s.cases) * N_AGENTS * N_SAMPLES)
                 for s in settings])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_report(output, settings, figures, scores, distances, validation, command)
    print("VALIDATION", validation["passed"], "/", validation["total"], flush=True)
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
