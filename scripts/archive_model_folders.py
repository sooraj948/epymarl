#!/usr/bin/env python3
"""Losslessly archive epymarl-maca/results/**/models, verifying before replacement.

Dry-run is the default. --apply replaces each verified folder with models.tar.gz
and a SHA-256 manifest. Extract from its parent with: tar -xzf models.tar.gz
Only model folders are touched; logs, metrics and other repositories stay intact.
"""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import time

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results'
CHUNK = 1024 * 1024


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''): h.update(chunk)
    return h.hexdigest()


def inventory(root):
    records = {}
    for dd, dirs, files in os.walk(root, followlinks=False):
        for p in [Path(dd)] + [Path(dd) / f for f in files]:
            s = p.lstat()
            if not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode)):
                raise RuntimeError(f'Unsupported file type: {p}')
            records[str(p.relative_to(root))] = dict(size=s.st_size if p.is_file() else 0,
                mode=stat.S_IMODE(s.st_mode), mtime_ns=s.st_mtime_ns,
                inode=s.st_ino, directory=p.is_dir())
        for name in dirs:
            if (Path(dd) / name).is_symlink():
                raise RuntimeError(f'Symlinked directory requires manual handling: {Path(dd)/name}')
    return records


class HashReader:
    def __init__(self, stream): self.stream = stream; self.hash = hashlib.sha256()
    def read(self, count):
        data = self.stream.read(count); self.hash.update(data); return data


class GuardWriter:
    def __init__(self, stream, directory, reserve_gib):
        self.stream = stream; self.directory = directory; self.reserve = reserve_gib * 1024**3; self.next_check = 0
    def write(self, data):
        if self.stream.tell() >= self.next_check:
            if shutil.disk_usage(self.directory).free < self.reserve:
                raise RuntimeError('Disk reserve reached; originals remain intact')
            self.next_check = self.stream.tell() + 16 * CHUNK
        return self.stream.write(data)
    def flush(self): return self.stream.flush()
    def tell(self): return self.stream.tell()


def verify_archive(path, records, root_name='models'):
    seen = set()
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = str(Path(member.name).relative_to(root_name))
            if name in seen or name not in records: raise RuntimeError(f'Unexpected archive entry: {member.name}')
            seen.add(name); r = records[name]
            if member.isdir() != r['directory'] or member.mode != r['mode'] or int(member.mtime) != r['mtime_ns'] // 10**9:
                raise RuntimeError(f'Archive metadata mismatch: {member.name}')
            if not r['directory']:
                if not member.isfile() or member.size != r['size']: raise RuntimeError(f'Archive size mismatch: {member.name}')
                h = hashlib.sha256()
                f = archive.extractfile(member)
                for block in iter(lambda: f.read(CHUNK), b''): h.update(block)
                if h.hexdigest() != r['sha256']: raise RuntimeError(f'Archive hash mismatch: {member.name}')
        # Drain gzip to verify its footer/CRC as well as every extracted byte.
        while archive.fileobj.read(CHUNK): pass
    if seen != set(records): raise RuntimeError('Archive is missing entries')


def check_original(root, expected, content=False):
    actual = inventory(root)
    stripped = {k: {a: b for a, b in v.items() if a != 'sha256'} for k, v in expected.items()}
    if actual != stripped: raise RuntimeError(f'Original files changed during archiving: {root}')
    if content:
        for name, r in expected.items():
            if not r['directory'] and digest_file(root / name) != r['sha256']:
                raise RuntimeError(f'Original content changed: {root / name}')


def active_trainers():
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid(): continue
        try:
            cmd = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            if 'main.py' not in cmd: continue
            cwd = (p / 'cwd').resolve()
            if str(REPO) in cmd or cwd == REPO or REPO in cwd.parents: found.append((p.name, cmd))
        except (OSError, PermissionError): pass
    return found


def archive_one(root, reserve_gib=1.5, before_replace=None):
    archive = root.with_name('models.tar.gz')
    sidecar = root.with_name('models.tar.gz.manifest.json')
    tmp = root.with_name('models.tar.gz.partial')
    backup = root.with_name('models.archive-original')
    started = time.time()
    # A verified archive plus a remaining source/backup is a recoverable interruption.
    if archive.exists() or sidecar.exists():
        if not archive.exists() or not sidecar.exists(): raise RuntimeError(f'Incomplete archival metadata; original retained: {root}')
        info = json.loads(sidecar.read_text()); records = info['files']
        if not info.get('verified') or digest_file(archive) != info['archive_sha256']:
            raise RuntimeError(f'Archive changed or is unverified: {archive}')
        verify_archive(archive, records)
        source = backup if backup.exists() else root
        if source.exists(): check_original(source, records, content=True)
    else:
        if backup.exists(): raise RuntimeError(f'Backup without verified archive: {backup}')
        records = inventory(root)
        try:
            with tmp.open('wb') as raw:
                guard = GuardWriter(raw, root.parent, reserve_gib)
                with tarfile.open(fileobj=guard, mode='w:gz', compresslevel=1, format=tarfile.PAX_FORMAT) as tar:
                    for name, r in sorted(records.items()):
                        path = root / name; info = tar.gettarinfo(str(path), arcname=str(Path('models') / name))
                        # Do not turn hardlinks into archive links: verify each path's bytes.
                        if not r['directory']:
                            info.type = tarfile.REGTYPE; info.linkname = ''; info.size = r['size']
                            with path.open('rb') as f:
                                reader = HashReader(f); tar.addfile(info, reader); r['sha256'] = reader.hash.hexdigest()
                        else: tar.addfile(info)
                raw.flush(); os.fsync(raw.fileno())
            verify_archive(tmp, records)
            check_original(root, records)
            info = dict(source=str(root), original_bytes=sum(r['size'] for r in records.values()),
                        archive_bytes=tmp.stat().st_size, archive_sha256=digest_file(tmp),
                        files=records, verified=True, verified_at=time.time())
            tmp.replace(archive); write_json(sidecar, info)
        except BaseException:
            if tmp.exists(): tmp.unlink()
            raise
    if before_replace: before_replace()
    if root.exists():
        check_original(root, records)
        if backup.exists(): raise RuntimeError(f'Both source and backup exist: {root}')
        root.rename(backup)
    if backup.exists():
        # Hash original bytes once more immediately before removal. On failure,
        # put the original directory back so its historical load path still works.
        try:
            check_original(backup, records, content=True)
            if before_replace: before_replace()
        except BaseException:
            if not root.exists(): backup.rename(root)
            raise
        shutil.rmtree(backup)
    return dict(source=str(root), archive=str(archive), manifest=str(sidecar),
                original_bytes=info['original_bytes'], archive_bytes=archive.stat().st_size,
                saved_bytes=info['original_bytes'] - archive.stat().st_size, seconds=time.time()-started)


def discover():
    roots = []
    for dd, dirs, files in os.walk(RESULTS, followlinks=False):
        p = Path(dd)
        if 'models.tar.gz.manifest.json' in files and (p / 'models.tar.gz').exists():
            roots.append(p / 'models')
        if p.name in ('models', 'models.archive-original'):
            if p.is_symlink(): raise RuntimeError(f'Refusing symlinked model folder: {p}')
            roots.append(p.with_name('models')); dirs[:] = []
    return sorted(set(roots))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--apply', action='store_true')
    args = p.parse_args(); roots = discover()
    if not args.apply:
        print(json.dumps(dict(model_folders=len(roots), paths=[str(p) for p in roots]), indent=2)); return
    def inactive():
        trainers = active_trainers()
        if trainers: raise RuntimeError(f'Active epymarl-maca trainers found: {trainers}')
    inactive()
    with (RESULTS / 'model_archival.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = RESULTS / 'model_archival_status.json'
        completed = json.loads(progress.read_text()).get('completed', []) if progress.exists() else []
        done_paths = {r['source'] for r in completed}
        roots = [r for r in roots if str(r) not in done_paths or r.exists() or r.with_name('models.archive-original').exists()]
        # Largest folders first to release useful space quickly; sequential archives.
        roots.sort(key=lambda r: -sum(v['size'] for v in inventory(r if r.exists() else r.with_name('models.archive-original')).values()))
        for i, root in enumerate(roots):
            inactive()
            print(f'Archiving {i+1}/{len(roots)} {root}', flush=True)
            write_json(progress, dict(complete=False, active=str(root), completed=completed, remaining=len(roots)-i))
            try:
                row = archive_one(root, before_replace=inactive)
            except BaseException as e:
                write_json(progress, dict(complete=False, failed=str(root), error=str(e), completed=completed)); raise
            if str(root) not in done_paths: completed.append(row); done_paths.add(str(root))
            write_json(progress, dict(complete=False, active=None, completed=completed, remaining=len(roots)-i-1))
            # Preserve all existing relocation metadata; add an explicit archive map.
            index_path = RESULTS / 'directory_index.json'
            index = json.loads(index_path.read_text()) if index_path.exists() else {}
            index.setdefault('archived_model_folders', {})[str(root.relative_to(RESULTS))] = dict(archive=str(Path(row['archive']).relative_to(RESULTS)),manifest=str(Path(row['manifest']).relative_to(RESULTS)))
            write_json(index_path, index)
            print(f'Verified and replaced: saved {row["saved_bytes"]/1024**3:.2f} GiB; free {shutil.disk_usage(RESULTS).free/1024**3:.2f} GiB', flush=True)
        write_json(progress, dict(complete=True, completed=completed, saved_bytes=sum(r['saved_bytes'] for r in completed)))
        print('Model archival complete', flush=True)


if __name__ == '__main__': main()
