import pytest
from conftest import do, positions

from particle_labeler.errors import ActionError, ConflictError


def test_undo_takes_back_the_right_label(training):
    """The old tool removed the restored label instead of the added one."""
    added = do(training, 0, "add", x=250, y=100)["selected"][0]
    do(training, 0, "delete", ids=[1])
    assert set(positions(training, 0)) == {0, 2, 3, added}
    training.undo(training.version)
    training.undo(training.version)
    assert set(positions(training, 0)) == {0, 1, 2, 3}
    training.redo(training.version)
    training.redo(training.version)
    assert set(positions(training, 0)) == {0, 2, 3, added}


@pytest.mark.parametrize(
    "kind, arguments",
    [
        ("add", {"x": 250, "y": 100}),
        ("add", {"x": 250, "y": 100, "w": 60, "h": 52}),
        ("move", {"ids": [0, 1], "dx": 12.5, "dy": -3}),
        ("resize", {"ids": [0, 1, 2], "w": 60, "h": 60}),
        ("resize", {"ids": [0, 1, 2], "w": None, "h": None}),
        ("reshape", {"id": 0, "x": 55, "y": 66, "w": 30, "h": 20}),
        ("delete", {"ids": [0, 1, 2, 3]}),
        ("review", {"reviewed": True}),
    ],
)
def test_every_edit_is_one_step_that_undo_and_redo_repeat_exactly(training, kind, arguments):
    before = training.load(0).frame
    do(training, 0, kind, **arguments)
    after = training.load(0).frame
    assert after != before
    assert training.undo(training.version) == 0
    undone = training.load(0).frame
    assert (undone.labels, undone.reviewed) == (before.labels, before.reviewed)
    assert training.undo(training.version) is None
    training.redo(training.version)
    assert training.load(0).frame == after


def test_undo_returns_to_the_frame_the_edit_was_in(training):
    do(training, 0, "delete", ids=[0])
    do(training, 1, "delete", ids=[1])
    assert training.undo(training.version) == 1
    assert training.undo(training.version) == 0


def test_a_new_edit_clears_redo(training):
    do(training, 0, "delete", ids=[0])
    training.undo(training.version)
    do(training, 0, "delete", ids=[1])
    assert training.redo(training.version) is None


def test_a_click_adds_a_dot_and_a_second_click_selects_it(training):
    first = do(training, 0, "add", x=250, y=100)
    again = do(training, 0, "add", x=255, y=104)
    assert again["selected"] == first["selected"]
    assert len(again["labels"]) == 5
    assert again["labels"][-1][1:] == [250, 100, None, None]


def test_moving_a_group_stops_at_the_edge_and_keeps_its_shape(training):
    do(training, 0, "move", ids=[0, 1], dx=-500, dy=0)
    now = positions(training, 0)
    assert now[0][0] == pytest.approx(0) and now[1][0] == pytest.approx(50, abs=0.01)


def test_a_particle_already_outside_the_image_does_not_jump_when_moved(training, labels_dir):
    (labels_dir / "frame_00000.txt").write_text("0 -0.01 0.5 0.125 0.18\n")
    do(training, 0, "move", ids=[0], dx=0, dy=10)
    assert positions(training, 0)[0] == pytest.approx((-3.2, 120))


@pytest.mark.parametrize(
    "kind, arguments",
    [
        ("add", {"x": 321, "y": 5}),
        ("add", {"x": "5", "y": 5}),
        ("add", {"x": float("nan"), "y": 5}),
        ("add", {"x": 5, "y": 5, "w": 20}),
        ("add", {"x": 5, "y": 5, "w": 1, "h": 1}),
        ("move", {"ids": [99], "dx": 1, "dy": 1}),
        ("move", {"ids": [], "dx": 1, "dy": 1}),
        ("resize", {"ids": [0], "w": -5, "h": 5}),
        ("delete", {"ids": None}),
        ("review", {"reviewed": "yes"}),
        ("explode", {}),
    ],
)
def test_senseless_edits_are_refused_and_save_nothing(training, kind, arguments):
    with pytest.raises(ActionError):
        do(training, 0, kind, **arguments)
    assert not training.store.folder.exists()


def test_an_edit_made_on_old_labels_is_refused(training):
    stale = training.version
    do(training, 0, "delete", ids=[0])
    saved = training.store.path("frame_00000").read_bytes()
    with pytest.raises(ConflictError):
        training.act(0, stale, {"type": "delete", "ids": [1]})
    for step in (training.undo, training.redo):
        with pytest.raises(ConflictError):
            step(stale)
    assert training.store.path("frame_00000").read_bytes() == saved
