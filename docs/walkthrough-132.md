# Verified lossless model folder archival

## Major design choices

1. Archive only this repository's `results/**/models` directories. Other folders,
   credit logs, metrics, source code and the JaxMARL repository are untouched.
2. Process one folder at a time, largest first, using gzip level 1. This releases
   useful space early while limiting temporary disk use and CPU contention.
3. Verify every archived regular file by SHA-256 and verify complete membership,
   sizes, modes and modification times before replacing originals. Drain the
   gzip stream to check its footer and CRC. Record a full archive checksum and
   per-file manifest beside it.
4. Check originals for changes and hash them again just before removal. Rename
   the source to `models.archive-original` as a recoverable stage. Preserve the
   original on validation failure; reject symlinks rather than following them.
5. Refuse replacement while an epymarl-maca trainer is detected. Keep a 1.5 GiB
   free-space reserve during archive writes. Use a process lock, atomic archive
   and manifest writes, and a progress journal for interrupted-run recovery.
6. Preserve checkpoint bytes and archive paths rather than pruning checkpoints.
   Checkpoints require extraction back to the original models path before use.

## Motivation and requested operation

The workspace had about 6.3 GiB free in a 200 GiB quota. The inventory identified
138 model folders totaling approximately 115 GiB. Sample MACA states compressed
by 81 to 90 percent with verified decompression hashes. Sooraj authorized
replacing verified model folders with archives, restricted to epymarl-maca,
while the prepared JaxMARL sparse campaign starts in tmux in parallel.

The campaign session waits for 15 GiB free before starting GPU jobs, preserving
its prepared source snapshot and at-most-three-worker limit. Compression runs
separately in tmux at reduced CPU priority. No training configuration changes
are required for archival.

## Implementation and recovery

The script is `scripts/archive_model_folders.py`. Dry-run lists the targets;
`--apply` performs replacement. Each original `models` folder becomes a sibling
`models.tar.gz` plus `models.tar.gz.manifest.json`. Verified archive mappings
are added under `archived_model_folders` in `results/directory_index.json`,
preserving existing index entries. Progress and cumulative saved bytes are
recorded in `results/model_archival_status.json`.

If interrupted before verification, the source remains. A remaining verified
archive and source/backup can be rechecked on the next invocation. A mismatched
source or unverified archive stops processing for manual inspection rather than
removing data. Already completed journal entries are skipped. Restored folders
have different filesystem identities and should not be confused with an
interrupted original; the script will conservatively reject that mismatch.

Run in tmux:

```bash
../.venv-jax/bin/python -u scripts/archive_model_folders.py --apply
```

Restore from the parent of an archived models folder:

```bash
tar -xzf models.tar.gz
```

Lossless here means model file contents are identical after extraction. Directory
storage layout and filesystem inode identities are not preserved, and paths
cannot be used for model loading until restored. Keep the archive manifest to
verify restored bytes.

## Verification

Five tests in `tests/test_archive_model_folders.py` cover archive/restore byte
identity and empty directories, failed archive verification retaining the
original, detection of source changes before replacement, recovery from the
renamed-original stage, and refusal of symbolic links. All five passed.
Generated archives, manifests and progress records remain outside Git. Unrelated
existing implementation changes in the repository are not part of this change.
