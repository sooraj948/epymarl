# Optional tmux launch for the frozen-teacher campaign

Design choice: `scripts/run_frozen_true_cf.py --tmux` delegates the existing
sequential campaign to a detached window in the `epymarl-maca` session. The
foreground behavior is unchanged. Seed, smoke and absolute resume paths are
forwarded, and the child omits `--tmux` to avoid recursive launches.

The launcher creates the session if needed, prints its window ID, log path and
attach command, and uses shell quoting for command arguments and redirection.
Launch logs live under `results/lbf_frozen_true_cf/launch_*.log`. Dry run cannot
be combined with tmux. Existing campaign reuse and locking apply in the child.

```bash
/scratch/cluster/sooraj/.TPCA/bin/python /scratch/cluster/sooraj/epymarl-maca/scripts/run_frozen_true_cf.py --tmux
tmux attach -t epymarl-maca
```

Validation: CLI help and diff whitespace checks passed. Mocked tmux dispatch
checks covered existing/new sessions, seed/smoke/resume forwarding and omission
of the child tmux flag. No training or actual tmux session was launched.
