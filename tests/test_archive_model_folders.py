import importlib.util
from pathlib import Path
import tarfile
import pytest


def tool():
    p=Path(__file__).resolve().parents[1]/'scripts/archive_model_folders.py'
    spec=importlib.util.spec_from_file_location('archive_models',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_archive_verify_replace_restore(tmp_path):
    m=tool();root=tmp_path/'models';(root/'run/100').mkdir(parents=True)
    content=b'checkpoint\x00\x01'*10000;(root/'run/100/agent.th').write_bytes(content)
    (root/'empty').mkdir()
    row=m.archive_one(root,reserve_gib=0)
    assert not root.exists() and Path(row['archive']).exists()
    m.archive_one(root,reserve_gib=0)  # Already archived: verify without deletion.
    with tarfile.open(row['archive'],'r:gz') as t:t.extractall(tmp_path,filter='data')
    assert (root/'run/100/agent.th').read_bytes()==content and (root/'empty').is_dir()


def test_verification_failure_retains_original(tmp_path,monkeypatch):
    m=tool();root=tmp_path/'models';root.mkdir();(root/'agent.th').write_bytes(b'keep me')
    def reject(*a,**k):raise RuntimeError('verification failed')
    monkeypatch.setattr(m,'verify_archive',reject)
    with pytest.raises(RuntimeError):m.archive_one(root,reserve_gib=0)
    assert (root/'agent.th').read_bytes()==b'keep me'
    assert not (tmp_path/'models.tar.gz').exists()


def test_source_change_retains_original(tmp_path):
    m=tool();root=tmp_path/'models';root.mkdir();(root/'agent.th').write_bytes(b'old')
    def mutate(): (root/'agent.th').write_bytes(b'new')
    with pytest.raises(RuntimeError):m.archive_one(root,reserve_gib=0,before_replace=mutate)
    assert (root/'agent.th').read_bytes()==b'new'


def test_backup_recovery(tmp_path):
    m=tool();root=tmp_path/'models';root.mkdir();(root/'agent.th').write_bytes(b'weights')
    def interrupt():raise RuntimeError('simulate interruption after verification')
    with pytest.raises(RuntimeError):m.archive_one(root,reserve_gib=0,before_replace=interrupt)
    root.rename(tmp_path/'models.archive-original')
    m.archive_one(root,reserve_gib=0)
    assert not root.exists() and not (tmp_path/'models.archive-original').exists()


def test_symlink_is_rejected(tmp_path):
    m=tool();root=tmp_path/'models';root.mkdir();(root/'link').symlink_to('/etc/passwd')
    with pytest.raises(RuntimeError):m.archive_one(root,reserve_gib=0)
    assert root.exists()
