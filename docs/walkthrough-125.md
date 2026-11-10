# Episodic Overcooked with observable soup quota

## Major design choices

- Registered `Overcooked-episodic`, configured through `--env-config=overcooked_episodic`. The subclass wraps the existing Overcooked adapter, counts simulator soup-delivery events, and terminates when `soups_to_win` (default 2) is reached. The default 500-step horizon is a truncation; a quota reached on the last allowed step takes priority as a true terminal win.
- Each agent receives one appended float32 scalar: `max(0, soups_to_win - delivered)`. The centralized state concatenates the augmented observations, including the same quota scalar once per agent. Cramped Room dimensions are 97 per-agent observation values and 194 state values. At reset, the value is 2; after one delivery, 1; on the successful transition, 0. The returned step observation is rebuilt after updating the counter to avoid a one-step delay.
- The new task returns a common team scalar of 20 per delivery plus the sum of both agents' intermediate shaping rewards. Environmental rewards are returned on the same transition as the event. Source sparse rewards and shaping components remain separately available in info. Soup counting uses actual delivery-event counts, not division of reward amounts.
- MACA now accepts the episodic registry entry and its observed dimensions, captures the explicit win flag in the episode scheme, and passes the real quota outcome into shaping eligibility. The proposed episodic experiment sets shape_wins=False: partial-reward and zero-reward losses are eligible, quota wins are excluded. Standard Overcooked retains its own eligibility behavior.

## Verification and takeover state

- `PYTHONPATH=src .venv-smac/bin/python -m pytest tests/test_overcooked_episodic.py tests/test_maca_overcooked.py tests/test_overcooked.py -q`: 17 passed. Tests cover observation/state dimensions, float32 representation, reset, one-by-one count decrement, terminal zero count, success at the time limit, truncation, and both standard and episodic MACA adapter construction.
- Standard Overcooked observations remain 96 per agent and 192 state values. Episodic models require fresh networks for the 97/194 schema.
- The user requested design review before launch. No episodic training has launched; the interrupted launch directory `results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95/` was empty at the last check.
- The draft launcher `scripts/run_overcooked_episodic_suite.py` is still pending final runner/learner validation before use. It proposes episodic runs first, then standard MACA continuation from its saved training state and fresh standard MAPPO/QMIX runs (their checkpoint loaders omit state required for equivalent continuation). It requests 5M steps and four parallel seeds per method. Full experiment launch and checkpoint-continuation validation remain outstanding.
