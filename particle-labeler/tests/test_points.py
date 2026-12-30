import pytest
from conftest import do, positions

from particle_labeler.errors import ActionError, SetError
from particle_labeler.points import read_points
from particle_labeler.session import Session


def judgements(session):
    return [point["judgement"] for point in session.overview()["points"]]


def test_points_are_listed_in_frame_order_with_their_kind(verified):
    points = verified.overview()["points"]
    assert [(p["frame"], p["x"], p["kind"]) for p in points] == [
        (0, 100, "faint"),
        (1, 200, "faint"),
        (2, 170, "dark"),
    ]


def test_not_a_bead_removes_only_that_label_and_undo_brings_both_back(verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="not a bead")
    assert positions(verified, 0) == {0: (50, 60)}
    assert judgements(verified) == ["not a bead", None, None]
    verified.undo(verified.version)
    assert positions(verified, 0) == {0: (50, 60), 1: (100, 0)}
    assert judgements(verified) == [None, None, None]


@pytest.mark.parametrize("judgement", ["bead", "unsure"])
def test_bead_and_unsure_change_no_label(verified, judgement):
    do(verified, 0, "judge", point="100.0,0.0", judgement=judgement)
    assert len(positions(verified, 0)) == 2
    assert judgements(verified)[0] == judgement


def test_changing_not_a_bead_brings_the_label_back(verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="not a bead")
    do(verified, 0, "judge", point="100.0,0.0", judgement="bead")
    assert positions(verified, 0) == {0: (50, 60), 1: (100, 0)}


def test_a_point_without_a_label_deletes_nothing(verified):
    do(verified, 1, "judge", point="200.0,200.0", judgement="not a bead")
    assert len(positions(verified, 1)) == 1


def test_judgements_are_there_after_reopening(verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="unsure")
    assert judgements(Session(verified.spec)) == ["unsure", None, None]


def test_unknown_points_and_judgements_are_refused(verified):
    for arguments in (
        {"point": "1.0,1.0", "judgement": "bead"},
        {"point": "100.0,0.0", "judgement": "maybe"},
        {"point": None, "judgement": "bead"},
    ):
        with pytest.raises(ActionError):
            do(verified, 0, "judge", **arguments)


@pytest.mark.parametrize(
    "text, message",
    [
        ("frame,x\n0,1\n", "no column y"),
        ("frame,x,y\n0,1,z\n", "damaged at line 2"),
        ("frame,x,y\n9,1,1\n", "names frame 9"),
        ("frame,x,y\n0,1,1\n0,1.0,1\n", "names a point twice"),
    ],
)
def test_unusable_lists_are_refused(tmp_path, text, message):
    (tmp_path / "list.csv").write_text(text)
    with pytest.raises(SetError, match=message):
        read_points(tmp_path / "list.csv", 3)
