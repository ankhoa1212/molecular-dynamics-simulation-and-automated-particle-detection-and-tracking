import os

import numpy as np
import pytest

from synthetic_data import files
from synthetic_data.files import atomic_savez, atomic_write_text, file_identity, fingerprint


def test_atomic_files_get_the_mode_a_plain_write_gives(tmp_path):
    (tmp_path / "plain.txt").write_text("x")
    atomic_write_text(tmp_path / "a.txt", "x")
    atomic_savez(tmp_path / "a.npz", v=np.arange(3))
    plain = (tmp_path / "plain.txt").stat().st_mode & 0o777
    assert (tmp_path / "a.txt").stat().st_mode & 0o777 == plain
    assert (tmp_path / "a.npz").stat().st_mode & 0o777 == plain


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary(tmp_path, monkeypatch):
    target = tmp_path / "run.json"
    atomic_write_text(target, "old")

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(files.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "new")
    with pytest.raises(OSError, match="disk full"):
        atomic_savez(tmp_path / "cache.npz", v=np.arange(3))
    assert target.read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.json"]


def test_atomic_savez_round_trips(tmp_path):
    atomic_savez(tmp_path / "c.npz", a=np.arange(4), b=np.eye(2))
    with np.load(tmp_path / "c.npz") as data:
        assert data["a"].tolist() == [0, 1, 2, 3] and data["b"].shape == (2, 2)


def test_fingerprint_ignores_key_order_and_sees_values():
    assert fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})


def test_file_identity_is_none_when_missing_and_changes_on_rewrite(tmp_path):
    path = tmp_path / "lib.npz"
    assert file_identity(path) is None
    path.write_text("one")
    first = file_identity(path)
    path.write_text("three")
    os.utime(path, ns=(first["mtime_ns"] + 1_000_000, first["mtime_ns"] + 1_000_000))
    assert file_identity(path) != first and file_identity(path)["name"] == "lib.npz"
