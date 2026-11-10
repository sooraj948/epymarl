# Disable QMIX previous-action inputs in the active partial reward suite

## Major design choices

- `scripts/run_overcooked_comparison.py` now passes `obs_last_action=False` for QMIX, matching MACA and MAPPO. QMIX retains its recurrent network, lr=0.0005, hidden_dim=64, and target-update interval 200.
- The active 3M partial-reward suite had not reached QMIX. Its four queued QMIX commands and identity labels were regenerated; the original manifest is preserved as `commands.before_qmix_action_correction.json`. Active MACA commands and identities are unchanged.
- Added `--wait-for-pids` to replace a coordinator without restarting active trainers. It checks that the specified PIDs belong to trainers for the suite and waits until they finish before using the existing completed-run reuse logic.

## Live handoff and verification

- Suite: `results/overcooked_comparison/cramped_room__maca-b0p1+mappo+qmix__reward-norm__3m-partial-ref-lr-ent__4seeds__20261110T155154Z_8zl3e0ke/`.
- Replacement tmux session: `overcooked-partial-3m-fair`. It is waiting for MACA trainer PIDs 1501751–1501754 to finish, then will reuse their completed Sacred records and continue MAPPO and corrected QMIX. The superseded coordinator alone was removed; all four trainer processes were verified alive afterward. Historical logs and artifacts remain in the same suite.
- Rebuilt and compared all 12 command/label pairs with the stored manifest: exact agreement. Each of the four queued QMIX commands explicitly disables previous-action inputs and enables recurrence.
- Existing documentation for the original launch is `walkthrough-122.md`; its QMIX previous-action description is superseded by this correction.
