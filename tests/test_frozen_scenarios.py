"""Scientific controls for the native three-player scenario probe."""

import importlib.util
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("probe_frozen_scenarios", SCRIPTS / "probe_frozen_scenarios.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_matched_controls_keep_board_and_expose_missing_cooperation():
    config = probe.MACAConfig.from_env_name(probe.TASKS[0])
    config.max_ep_len = 50
    env = gym.make(config.env_name)
    try:
        env.reset(seed=0)
        initial = probe.capture_lbf_state(env)
        order = probe.choose_foods(initial, "all_required")
        records = probe.build_family(env, config, 0, "all_required", order, initial)
        by_name = {r["pattern"]: r for r in records}
        assert by_name["all_near_no_load"]["env_return"] == 0
        assert by_name["essential_a2_missing"]["env_return"] == 0
        assert by_name["split_insufficient"]["env_return"] == 0
        assert by_name["all_join_load"]["env_return"] > 0
        assert np.isclose(by_name["split_reunite"]["env_return"], by_name["all_join_load"]["env_return"])
        for record in records:
            assert record["states"][0]["food_grid"] == initial["food_grid"]
            assert [p["level"] for p in record["states"][0]["players"]] == [p["level"] for p in initial["players"]]
            probe.verify_factual_replay(record, config)
    finally:
        env.close()


def test_bridge_collects_second_food_only_after_partner_handoff():
    config = probe.MACAConfig.from_env_name(probe.TASKS[1])
    config.max_ep_len = 50
    env = gym.make(config.env_name)
    try:
        env.reset(seed=2)
        initial = probe.capture_lbf_state(env)
        order = probe.choose_foods(initial, "bridge")
        records = probe.build_family(env, config, 2, "bridge", order, initial)
        bridge, missing = records
        assert bridge["env_return"] > missing["env_return"] > 0
        assert np.count_nonzero(bridge["final_state"]["food_grid"]) == 1
        assert np.count_nonzero(missing["final_state"]["food_grid"]) == 2
        for record in records:
            probe.verify_factual_replay(record, config)
    finally:
        env.close()
