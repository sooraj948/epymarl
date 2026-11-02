"""Build the per-sample splice / native-CF explorer page for the eight scenario families.

Reported score: cumulative value mean, mean_t[V(s_t) + sum_{k<t} r~_k], with
r~ the reward standardized by the checkpoint's saved moments (walkthroughs 100,
104). Direct scores use the frozen critic on factual and native-CF episodes.
Mixer scores use the three walkthrough-100 regressors fitted to exactly this
target; each splice and each native CF signature is scored individually and
credit is the factual score minus the mean of the 16 per-sample scores. The page
shows one donor splice and one native rollout at a time, never averaged
occupancies. Episodes, donors and signatures are rebuilt and checked by
`Setting` (visualize_mixer_counterfactuals.py); no environment is stepped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_paths import ROOT, resolve_result_path
from visualize_mixer_counterfactuals import LABELS, N_AGENTS, N_SAMPLES, SETTINGS, Setting, action_names, digest

from maca.credit_pipelines import cumulative_value_mean_score  # noqa: E402  (src on path via import above)
from maca.reducers import TrajectoryReturnRegressor  # noqa: E402

AUGMENTED = ROOT / ("results/augmented_mixer_scenarios/lbf2tasks__augmented-mixer-splice-offline__reward-norm__"
                    "1902154-3805140__2seeds__20261029T200450Z_6w2uerp6")
FITS = (0, 1, 2)

TEMPLATE = Path(__file__).resolve().parent / "cf_sample_explorer.html"
IDEAL = {
    "all_near_no_load": "≈ (0, 0, 0). One random agent cannot LOAD the all-required food while both partners never LOAD.",
    "pair_collect_a2_wanders": "Large +, large +, ≈ 0. Replacing either collector loses the food; replacing the wanderer changes little.",
    "essential_a2_missing": "≈ 0, ≈ 0, small −. A random A2 occasionally joins the waiting pair and rescues the food.",
    "split_insufficient": "Small − where a random replacement can form a feasible coalition at the other food.",
    "one_per_food_insufficient": "Small − where random relocation lets the replaced agent join a waiting teammate.",
    "all_load_pair_suffices": "≈ 0 for all. Any remaining pair still collects.",
    "pair_plus_solo_collect": "+ for all, weighted by the food each replacement removes.",
    "a1_bridges_two_coalitions": "+ for all, A1 largest: replacing A1 threatens both foods.",
}


def r(x, d=4):
    return round(float(x), d)


def cells(states, grid):
    return [[int(p["position"][0]) * grid + int(p["position"][1]) for p in s["players"]] for s in states]


def food_rewards(states, final_state):
    """Native team reward per transition: removed food level / initial total food level."""
    food = np.asarray([np.sum(x["food_grid"]) for x in states] + [np.sum(final_state["food_grid"])], float)
    return -np.diff(food) / food[0]


class CumulativeScores:
    """Direct and mixer cumulative-value scores for one setting, checked against walkthrough 100."""

    def __init__(self, s):
        self.s = s
        self.source = resolve_result_path(AUGMENTED)
        key = s.spec["setting"]
        self.paths = [self.source / f"{key}_full_seed{seed}.th" for seed in FITS]
        self.hashes = {str(p): digest(p) for p in self.paths}
        self.models = []
        for path in self.paths:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = TrajectoryReturnRegressor(saved["input_dim"], seed=saved["seed"])
            model.net.load_state_dict(saved["weights"])
            model.net.eval().requires_grad_(False)
            self.models.append(model)
        self.reference = {(x["pattern"], x["reset_seed"], x["control"]): x for x in
                          json.loads((self.source / f"{key}_evaluation_cases.json").read_text())}
        self.saved_predictions = [np.load(self.source / f"{key}_predictions_seed{seed}.npy") for seed in FITS]
        self.max_err = dict(teacher=0., mixer=0., rewards=0.)

    def direct(self, states, rewards):
        scaled = (np.asarray(rewards, float) - self.s.scorer.reward_mean) / self.s.scorer.reward_std
        return cumulative_value_mean_score(self.s.scorer.values(states), scaled)

    def mixer(self, signatures):
        x = np.asarray(signatures, dtype=np.float32)
        return np.stack([m.transform(x).ravel().astype(np.float64) for m in self.models], axis=-1)

    def case(self, case):
        dims = self.s.per_agent_dim * N_AGENTS
        fact_sig = np.concatenate([case["fact_occ"].reshape(-1), case["fact_ctx"]])
        splice = np.concatenate([case["splice_sigs"], np.broadcast_to(
            case["fact_ctx"], case["splice_sigs"].shape[:2] + case["fact_ctx"].shape)], axis=-1)
        native = np.concatenate([case["native_sigs"], case["native_ctx"]], axis=-1)
        assert fact_sig.shape[0] == splice.shape[-1] == native.shape[-1] == dims + len(case["fact_ctx"])
        fact_rewards = food_rewards(case["states"], case["final_state"])
        assert np.isclose(fact_rewards.sum(), case["env_return"], atol=1e-6)
        out = dict(fact_teacher=self.direct(case["states"], fact_rewards),
                   fact_mixer=self.mixer([fact_sig])[0],
                   splice_mixer=self.mixer(splice.reshape(-1, splice.shape[-1])).reshape(N_AGENTS, N_SAMPLES, -1),
                   native_mixer=self.mixer(native.reshape(-1, native.shape[-1])).reshape(N_AGENTS, N_SAMPLES, -1),
                   native_teacher=np.zeros((N_AGENTS, N_SAMPLES)))
        for x in case["counterfactuals"]:
            rewards = food_rewards(x["states"], x["final_state"])
            self.max_err["rewards"] = max(self.max_err["rewards"], float(np.max(np.abs(rewards - x["rewards"]))))
            out["native_teacher"][x["ego"], x["sample"]] = self.direct(x["states"], x["rewards"])
        ref = self.reference[(case["pattern"], case["reset_seed"], case["control"])]
        self.max_err["teacher"] = max(self.max_err["teacher"], abs(out["fact_teacher"] - ref["teacher_factual"]))
        start = ref["offset"]
        for f, pred in enumerate(self.saved_predictions):
            self.max_err["mixer"] = max(self.max_err["mixer"], abs(out["fact_mixer"][f] - pred[start]), float(np.max(
                np.abs(out["splice_mixer"][..., f].ravel() - pred[start + 1:start + 1 + N_AGENTS * N_SAMPLES]))))
        return out

    def verify(self):
        passed = (self.max_err["teacher"] < 1e-9 and self.max_err["mixer"] < 1e-5 and self.max_err["rewards"] < 1e-9
                  and all(digest(p) == self.hashes[str(p)] for p in self.paths))
        self.s.check("cumulative_value_reconstruction", passed, **self.max_err)


def fits(values):
    return [r(v) for v in np.atleast_1d(values)]


def setting_data(s, scores):
    c, grid = s.config, s.grid
    y_index = c.n_food * 3
    donors = [[dict(cell=[int(o[y_index]) * grid + int(o[y_index + 1]) for o, _ in d[a]],
                    act=[int(a_) for _, a_ in d[a]]) for a in range(N_AGENTS)] for d in s.donors]
    cases = []
    for case in s.cases:
        if case["control"]:
            continue
        cf = {(x["ego"], x["sample"]): x for x in case["counterfactuals"]}
        cum = scores.case(case)
        native = []
        for ego in range(N_AGENTS):
            row = []
            for k in range(N_SAMPLES):
                x = cf[(ego, k)]
                row.append(dict(cell=cells(x["states"], grid), act=x["actions"],
                                collect=[int(v) for v in case["native_collect"][ego, k]],
                                ctx=[r(v) for v in case["native_ctx"][ego, k]],
                                mixer=fits(cum["native_mixer"][ego, k]), teacher=r(cum["native_teacher"][ego, k]),
                                ret=r(x["env_return"])))
            native.append(row)
        cases.append(dict(
            pattern=case["pattern"], label=LABELS[case["pattern"]], ideal=IDEAL[case["pattern"]],
            seed=case["reset_seed"], layout=case["layout"], ret=r(case["env_return"]),
            foods=[list(f) for f in case["slots"]],
            levels=[int(p["level"]) for p in case["initial"]["players"]],
            fact=dict(cell=cells(case["states"], grid), act=case["actions"],
                      collect=[-1 if v is None else int(v) for v in case["fact_collect"]],
                      ctx=[r(v) for v in case["fact_ctx"]], mixer=fits(cum["fact_mixer"]),
                      teacher=r(cum["fact_teacher"])),
            splice=[[fits(v) for v in cum["splice_mixer"][ego]] for ego in range(N_AGENTS)],
            native=native))
    scores.verify()
    n = c.n_food
    labels = [f"{w} F{k} {ax}" for w in ("start", "end") for k in range(n) for ax in ("row", "col")]
    if c.occupancy_level_input:
        labels += [f"level A{i}" for i in range(N_AGENTS)] + [f"level F{k}" for k in range(n)]
    return dict(id=s.spec["setting"], title=s.spec["title"], grid=grid, nfood=n,
                patterns=list(s.spec["patterns"]), ctxlabels=labels,
                levels=bool(c.occupancy_level_input), mixerdim=int(s.mixer.net[0].weight.shape[1]),
                reward_mean=r(s.scorer.reward_mean, 6), reward_std=r(s.scorer.reward_std, 6),
                donors=donors, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory that receives explorer.html")
    cli = parser.parse_args()
    torch.set_num_threads(1)
    settings = [Setting(spec) for spec in SETTINGS]
    blocks = [setting_data(s, CumulativeScores(s)) for s in settings]
    checks = [c for s in settings for c in s.checks]
    assert all(c["passed"] for c in checks)
    print(json.dumps([c for c in checks if c["check"] == "cumulative_value_reconstruction"]), flush=True)
    data = dict(actions=action_names(), checks=len(checks), fits=len(FITS), settings=blocks)
    page = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "explorer.html").write_text(page)
    print("CHECKS", len(checks), "OUTPUT", cli.output / "explorer.html", flush=True)


if __name__ == "__main__":
    main()
