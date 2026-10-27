All launch, plot, analysis and maintenance entry points belong in this directory.
Use `experiment_paths.create_run_directory()` and `describe_jobs()` for new experiment output folders. Include meaningful task, method/beta, normalization, budget and seed information; do not introduce timestamp-only run directories.
Use `resolve_result_path()` when opening archived cohort paths and `suite_labels()` (or the labels in command manifests) when matching Sacred records. Folder renames must not change scientific run identity.
Retain shell executable permissions and test wrappers from outside the repository when changing path handling. Do not start full training as a launcher/path smoke test.
