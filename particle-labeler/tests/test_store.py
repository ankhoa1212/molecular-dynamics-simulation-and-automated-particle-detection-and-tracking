import os

import pytest
from conftest import do, positions, spread_labels, write_png

from particle_labeler import store as store_module
from particle_labeler.errors import ConflictError, FrameError
from particle_labeler.session import Session


def reopened(session):
    return Session(session.spec)


def test_ten_saves_and_reopens_move_no_other_label(tmp_path, registry):
    """The old tool shifted every label in the frame by up to a pixel per save."""
    write_png(tmp_path / "big_dataset" / "images" / "a.png", shape=(2200, 3200))
    (tmp_path / "big_dataset" / "labels").mkdir()
    (tmp_path / "big_dataset" / "labels" / "a.txt").write_text(spread_labels(1694))
    session = Session(registry.add_path(tmp_path / "big_dataset"))
    before = positions(session, 0)
    for _ in range(10):
        do(session, 0, "move", ids=[7], dx=1, dy=0)
        session = reopened(session)
    after = positions(session, 0)
    assert len(before) == len(after) == 1694
    assert after[7][0] == pytest.approx(before[7][0] + 10)
    del before[7], after[7]
    assert after == before


def test_clearing_a_frame_keeps_it_as_an_empty_labelled_frame(training):
    do(training, 0, "delete", ids=[0, 1, 2, 3])
    answer = reopened(training).describe(0)
    assert answer["labels"] == [] and answer["edited"]


def test_an_unreadable_image_blocks_the_frame_and_shows_no_other_labels(training, labels_dir):
    """The old tool kept the previous frame's labels and saved them under this one."""
    (labels_dir.parent / "images" / "frame_00005.png").write_bytes(b"not a png")
    assert len(training.describe(0)["labels"]) == 4
    answer = training.describe(1)
    assert "frame_00005.png" in answer["error"] and answer["labels"] == []
    with pytest.raises(FrameError):
        do(training, 1, "add", x=5, y=5)
    assert not training.store.folder.exists()


def test_a_damaged_label_line_blocks_the_frame(training, labels_dir):
    path = labels_dir / "frame_00000.txt"
    path.write_text(path.read_text() + "0 0.5 bad 0.1 0.1\n")
    assert "damaged at line 5" in training.describe(0)["error"]
    with pytest.raises(FrameError):
        do(training, 0, "delete", ids=[0])


def test_a_crash_while_saving_leaves_the_last_version(training, monkeypatch):
    do(training, 0, "delete", ids=[0])
    folder = training.store.path("frame_00000").parent
    saved = training.store.path("frame_00000").read_bytes()

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    version = training.version
    with pytest.raises(OSError):
        do(training, 0, "delete", ids=[1])
    monkeypatch.undo()
    assert training.version == version
    assert training.store.path("frame_00000").read_bytes() == saved
    assert [p.name for p in folder.iterdir()] == ["frame_00000.jsonl"]
    assert set(positions(training, 0)) == {1, 2, 3}
    training.undo(training.version)
    assert set(positions(training, 0)) == {0, 1, 2, 3}


def test_a_second_copy_of_the_tool_cannot_overwrite_the_first(training):
    other = reopened(training)
    loaded = other.load(0)
    do(training, 0, "delete", ids=[0])
    with pytest.raises(ConflictError):
        other.store.save("frame_00000", loaded.frame, loaded.fingerprint, "", False)
    assert set(positions(training, 0)) == {1, 2, 3}


def test_changed_source_labels_are_reported_and_never_mixed_in(training, labels_dir):
    do(training, 0, "delete", ids=[0])
    do(training, 1, "delete", ids=[0])
    path = labels_dir / "frame_00000.txt"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    answer = training.describe(0)
    assert answer["choices"] == ["keep", "restart"] and answer["labels"] == []
    with pytest.raises(FrameError):
        do(training, 0, "add", x=5, y=5)
    assert training.describe(1)["error"] is None

    training.resolve(0, training.version, keep=True)
    assert set(positions(training, 0)) == {1, 2, 3}
    assert training.undo(training.version) == 1  # the step in frame 0 no longer applies


def test_starting_again_from_the_source_keeps_a_backup(training, labels_dir):
    do(training, 0, "delete", ids=[0])
    saved = training.store.path("frame_00000").read_bytes()
    path = labels_dir / "frame_00000.txt"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    training.resolve(0, training.version, keep=False)
    assert set(positions(training, 0)) == {0}
    (backup,) = (training.store.folder / "backups").iterdir()
    assert backup.read_bytes() == saved
    assert not training.describe(0)["edited"]


@pytest.mark.parametrize("damage", [b"", b"{}\n[]\n", b"garbage", None])
def test_damaged_corrections_block_the_frame_instead_of_vanishing(training, damage):
    do(training, 0, "delete", ids=[0])
    path = training.store.path("frame_00000")
    path.write_bytes(path.read_bytes()[:-40] if damage is None else damage)
    assert "corrections" in training.describe(0)["error"]
    with pytest.raises(FrameError):
        do(training, 0, "delete", ids=[1])


def test_overview_reports_progress(training):
    do(training, 0, "delete", ids=[0])
    do(training, 1, "review", reviewed=True)
    training.store.path("frame_00010").write_text("garbage")
    frames = training.overview()["frames"]
    assert [f["name"] for f in frames][:2] == ["frame_00000", "frame_00005"]
    assert (frames[0]["edited"], frames[0]["reviewed"]) == (True, False)
    assert (frames[1]["edited"], frames[1]["reviewed"]) == (False, True)
    assert frames[2]["error"] and not frames[3]["edited"]


def test_no_edit_ever_touches_a_source_file(data, training, verified):
    def state():
        files = [p for root in ("raw", "verified") for p in (data / root).rglob("*")]
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in files}

    before = state()
    do(training, 0, "add", x=250, y=100)
    do(training, 0, "move", ids=[0], dx=5, dy=5)
    do(training, 0, "resize", ids=[1], w=60, h=60)
    do(training, 0, "delete", ids=[2])
    do(training, 0, "review", reviewed=True)
    training.undo(training.version)
    training.redo(training.version)
    do(verified, 0, "delete", ids=[0])
    do(verified, 0, "judge", doubt="100.0,0.0", judgement="not a bead")
    assert state() == before


def test_format_of_a_newer_tool_is_refused(training, monkeypatch):
    monkeypatch.setattr(store_module, "FORMAT", 2)
    do(training, 0, "delete", ids=[0])
    monkeypatch.undo()
    assert "unknown format 2" in training.describe(0)["error"]


@pytest.mark.parametrize(
    "line, old, new",
    [
        (1, "33.25", "NaN"),
        (1, "33.25", "1" + "0" * 400),
        (1, "[4,250.0,100.0,null,null]", "[4,250.0,100.0,40,null]"),
        (1, "[4,250.0,100.0,null,null]", "[4,250.0,100.0,-1,40]"),
        (1, "[4,", "[99,"),
        (1, "[4,", "[true,"),
        (1, "[4,", "[" * 100_000),
        (0, '"judgements": {}', '"judgements": {"1.0,2.0": ["bead"]}'),
        (0, '"judgements": {}', '"judgements": {"here": "bead"}'),
        (0, '"judgements": {}', '"judgements": []'),
        (0, '"size": [320, 220]', '"size": 5'),
        (0, '"reviewed": false', '"reviewed": "no"'),
        (0, '"edited": true, ', ""),
        (0, '"format"', '["format"'),
    ],
)
def test_a_damaged_corrections_file_blocks_only_its_frame(training, line, old, new):
    """These files are sent between people, so one bad file must not hide the others."""
    do(training, 0, "add", x=250.0, y=100.0)
    do(training, 0, "move", ids=[0], dx=33.25 - positions(training, 0)[0][0], dy=0)
    do(training, 1, "review", reviewed=True)
    path = training.store.path("frame_00000")
    lines = path.read_text().splitlines()
    assert old in lines[line]
    lines[line] = lines[line].replace(old, new, 1)
    path.write_text("\n".join(lines) + "\n")

    session = reopened(training)
    frames = session.overview()["frames"]
    assert frames[1]["reviewed"]
    assert frames[0]["error"] == (line == 0)
    assert "can't be read" in session.describe(0)["error"]
    with pytest.raises(FrameError):
        do(session, 0, "delete", ids=[1])


def test_labels_changed_under_an_open_page_are_loaded_again_first(training, labels_dir):
    """The same label number can then mean another particle."""
    path = labels_dir / "frame_00000.txt"
    do(training, 1, "delete", ids=[0])
    training.describe(0)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
    with pytest.raises(ConflictError, match="frame_00000"):
        do(training, 0, "delete", ids=[0])
    assert not training.store.path("frame_00000").exists()
    assert len(training.describe(0)["labels"]) == 3
    do(training, 0, "delete", ids=[0])
    assert set(positions(training, 0)) == {1, 2}
    training.undo(training.version)
    training.undo(training.version)  # other frames keep their history
    assert len(positions(training, 1)) == 4


def test_corrections_replaced_under_an_open_page_are_not_edited_blindly(training):
    do(training, 0, "delete", ids=[0])
    other = reopened(training)
    do(other, 0, "delete", ids=[1])
    stale = training.version
    assert set(row[0] for row in training.describe(0)["labels"]) == {2, 3}
    with pytest.raises(ConflictError):  # a second tab that still shows the old labels
        training.act(0, stale, {"type": "delete", "ids": [2]})
    assert training.undo(training.version) is None
