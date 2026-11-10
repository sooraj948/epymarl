When creating implmentation documentation, always include the major design choices made, at the very top of the document so I, as a user, don't have to go through any code line-by-line.
Reduce the use of hyperparamters, where possible. The architecture itself should ideally accomodate for most scenarios and we can always finetune if needed.
When making major design changes that are worthy of documentation, always update the documentation after making the changes. It should be the last thing that you do. Add new walkthrough-{number}.md to the docs folder. (where {number} is one greater than the previous walkthrough).
Every 5 walkthroughs, compress all five into a single walkthrough doc. Don't lose any information, but keep it succinct.
After every experiment run, automatically include plotting and auc table comparison generation at the end of the script. Write it into a common ouptu folder with an informative subdirectory name for each experiment. 
Never re-run an experiment if the results of a previously run experiment with exact same paramters and seeds are already present. 
Use git whenever major changes happen: commit the changes with a clear and descriptive commit message summarizing the major updates.

Repository organization conventions:
- Put operational shell scripts, launchers, plotting tools and analysis utilities in `scripts/`, never in the repository root. Resolve repository-relative paths from the script location so moved launchers work from other directories.
- Create experiment directories through `scripts/experiment_paths.py`. Names must identify the task or task group, methods/betas, reward-normalization mode, step budget and seed count, followed by a UTC timestamp and unique suffix. Dry runs must print the same descriptive naming scheme without creating experiment directories.
- Preserve historical Sacred run IDs, labels, configurations, command manifests and numerical artifacts when organizing results. Record relocations in `results/directory_index.json`; plotting and resume tools must resolve legacy paths and use the labels recorded in manifests, rather than assuming the directory basename is the original label.
- Preserve paths used by active trainers. Prefer an atomic rename with a compatibility link; if the filesystem does not support it, use a descriptive alias until the cohort finishes, then finalize with `scripts/rename_result_directories.py --apply`. Never interrupt training just to rename its output folder.
- Keep the operational script catalog in `scripts/README.md` and update README commands when moving entry points.

## Efficient Repository Exploration

- Prefer targeted file inspection over broad repository exploration.
- When a user provides an exact experiment path, start with that experiment's configuration and metadata.
- Never recursively inspect `results/`, `wandb/`, `logs/`, `checkpoints/`, or trajectory directories unless explicitly requested.
- For checkpoint discovery, inspect filenames and metadata first; load checkpoint contents only when necessary.
- When asked to reuse an existing implementation, locate the specific implementation and its call sites rather than reading the entire repository.
- Avoid rereading files or documentation already inspected in the current task.
- Do not launch experiments, modify files, or generate additional documentation unless explicitly requested.
- Provide concise answers with exact paths and commands.
