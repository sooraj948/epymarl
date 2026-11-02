"""Build the per-sample splice / native-CF explorer page for the eight scenario families.

The mixer scores every splice and every native CF signature individually; credit
is the factual score minus the mean of those 16 scores. This page therefore
shows one donor splice and one native rollout at a time, never averaged
occupancies. All scores are rebuilt and checked by `Setting` (see
visualize_mixer_counterfactuals.py); no environment is stepped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_paths import ROOT
from visualize_mixer_counterfactuals import LABELS, N_AGENTS, N_SAMPLES, SETTINGS, Setting, action_names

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


def setting_data(s):
    c, grid = s.config, s.grid
    y_index = c.n_food * 3
    donors = [[dict(cell=[int(o[y_index]) * grid + int(o[y_index + 1]) for o, _ in d[a]],
                    act=[int(a_) for _, a_ in d[a]]) for a in range(N_AGENTS)] for d in s.donors]
    cases = []
    for case in s.cases:
        if case["control"]:
            continue
        cf = {(x["ego"], x["sample"]): x for x in case["counterfactuals"]}
        native = []
        for ego in range(N_AGENTS):
            row = []
            for k in range(N_SAMPLES):
                x = cf[(ego, k)]
                row.append(dict(cell=cells(x["states"], grid), act=x["actions"],
                                collect=[int(v) for v in case["native_collect"][ego, k]],
                                ctx=[r(v) for v in case["native_ctx"][ego, k]],
                                mixer=r(case["native_pred"][ego, k]), teacher=r(case["native_teacher"][ego, k]),
                                ret=r(x["env_return"])))
            native.append(row)
        cases.append(dict(
            pattern=case["pattern"], label=LABELS[case["pattern"]], ideal=IDEAL[case["pattern"]],
            seed=case["reset_seed"], layout=case["layout"], ret=r(case["env_return"]),
            foods=[list(f) for f in case["slots"]],
            levels=[int(p["level"]) for p in case["initial"]["players"]],
            fact=dict(cell=cells(case["states"], grid), act=case["actions"],
                      collect=[-1 if v is None else int(v) for v in case["fact_collect"]],
                      ctx=[r(v) for v in case["fact_ctx"]], mixer=r(case["fact_pred"]),
                      teacher=r(case["teacher_factual"])),
            splice=[[r(v) for v in case["splice_pred"][ego]] for ego in range(N_AGENTS)],
            native=native,
            applied=[r(v) for v in case["saved"]["applied_credit"]]))
    n = c.n_food
    labels = [f"{w} F{k} {ax}" for w in ("start", "end") for k in range(n) for ax in ("row", "col")]
    if c.occupancy_level_input:
        labels += [f"level A{i}" for i in range(N_AGENTS)] + [f"level F{k}" for k in range(n)]
    return dict(id=s.spec["setting"], title=s.spec["title"], grid=grid, nfood=n,
                patterns=list(s.spec["patterns"]), ctxlabels=labels,
                levels=bool(c.occupancy_level_input), mixerdim=int(s.mixer.net[0].weight.shape[1]),
                donors=donors, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory that receives explorer.html")
    cli = parser.parse_args()
    torch.set_num_threads(1)
    settings = [Setting(spec) for spec in SETTINGS]
    checks = [c for s in settings for c in s.checks]
    assert all(c["passed"] for c in checks)
    data = dict(actions=action_names(), checks=len(checks), settings=[setting_data(s) for s in settings])
    page = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    cli.output.mkdir(parents=True, exist_ok=True)
    (cli.output / "explorer.html").write_text(page)
    print("CHECKS", len(checks), "OUTPUT", cli.output / "explorer.html", flush=True)


if __name__ == "__main__":
    main()
