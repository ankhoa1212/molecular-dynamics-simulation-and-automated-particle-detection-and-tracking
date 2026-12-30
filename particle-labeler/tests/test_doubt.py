import pytest
from conftest import do, picture, positions, write_png

from particle_labeler.doubt import faint
from particle_labeler.errors import ActionError
from particle_labeler.labels import Label
from particle_labeler.session import Session, check_every


def judgements(session, index=2):
    return {d["key"]: d["judgement"] for d in session.describe(index)["doubtful"]}


def test_labels_hardly_brighter_than_the_background_are_doubtful(verified):
    assert judgements(verified, 0) == {"100.0,0.0": None}
    assert judgements(verified, 1) == {}
    assert list(judgements(verified, 2)) == ["170.0,80.0", "60.0,150.0"]  # from top to bottom


def test_labels_past_the_edge_are_measured_at_the_edge():
    places = [(0, 100), (319, 100), (150, 219), (100, 100)]
    pixels = picture(places)
    particles = [Label(-6, 100), Label(325, 100), Label(150, 226), Label(100, 100), Label(-6, 20)]
    assert faint(pixels, particles, 40) == {4}


def test_nothing_is_doubtful_where_particles_are_not_bright():
    dark = 5000 - picture([(50, 50), (200, 100)])
    assert faint(dark, [Label(50, 50), Label(200, 100), Label(120, 150)], 40) == set()


def test_labels_changed_by_hand_are_no_longer_doubtful(verified):
    do(verified, 2, "move", ids=[1], dx=3, dy=0)
    do(verified, 2, "delete", ids=[4])
    assert judgements(verified) == {}
    do(verified, 2, "add", x=170, y=120)  # on plain background, but put there by the user
    assert judgements(verified) == {}


def test_without_source_labels_only_judged_particles_are_listed(tmp_path, registry):
    write_png(tmp_path / "mine" / "a.png")
    session = Session(registry.add_path(tmp_path / "mine"))
    do(session, 0, "add", x=50, y=50)
    assert session.describe(0)["doubtful"] is None
    do(session, 0, "judge", id=0, judgement="unsure")
    assert judgements(session, 0) == {"50.0,50.0": "unsure"}


def test_an_unreadable_picture_does_not_hide_the_labels(training, labels_dir):
    path = labels_dir.parent / "images" / "frame_00005.png"
    path.write_bytes(path.read_bytes()[:2000])  # its size can still be read
    answer = training.describe(1)
    assert answer["doubtful"] is None and len(answer["labels"]) == 4 and not answer["error"]


def test_new_source_labels_are_checked_again(training, labels_dir):
    training.describe(0)
    (labels_dir / "frame_00000.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    answer = training.describe(0)
    assert len(answer["labels"]) == 1 and answer["doubtful"] == []


def test_not_a_particle_removes_only_that_label_and_undo_brings_both_back(verified):
    do(verified, 0, "judge", doubt="100.0,0.0", judgement="not a bead")
    assert positions(verified, 0) == {0: (50, 60)}
    assert judgements(verified, 0) == {"100.0,0.0": "not a bead"}
    verified.undo(verified.version)
    assert positions(verified, 0) == {0: (50, 60), 1: (100, 0)}
    assert judgements(verified, 0) == {"100.0,0.0": None}


@pytest.mark.parametrize("judgement", ["bead", "unsure"])
def test_particle_and_unsure_change_no_label(verified, judgement):
    do(verified, 0, "judge", doubt="100.0,0.0", judgement=judgement)
    assert len(positions(verified, 0)) == 2
    assert judgements(verified, 0) == {"100.0,0.0": judgement}


def test_changing_not_a_particle_brings_the_label_back(verified):
    do(verified, 0, "judge", doubt="100.0,0.0", judgement="not a bead")
    do(verified, 0, "judge", doubt="100.0,0.0", judgement="bead")
    assert positions(verified, 0) == {0: (50, 60), 1: (100, 0)}


def test_judgements_are_there_after_reopening(verified):
    do(verified, 0, "judge", doubt="100.0,0.0", judgement="unsure")
    assert judgements(Session(verified.spec), 0) == {"100.0,0.0": "unsure"}


def test_an_earlier_judgement_stands_for_the_label_beside_it(verified):
    loaded = verified.load(0)
    loaded.frame.judgements["102.0,1.0"] = "bead"
    verified._save(0, loaded)
    assert judgements(verified, 0) == {"102.0,1.0": "bead"}


def test_a_second_label_on_the_same_spot_is_judged_too(data, registry):
    with open(data / "verified" / "truth.csv", "a", encoding="utf-8") as file:
        file.write("2,171.0,80.0\n")
    session = Session(registry.specs["verified"])
    do(session, 2, "judge", doubt="170.0,80.0", judgement="not a bead")
    assert judgements(session)["171.0,80.0"] is None
    do(session, 2, "judge", doubt="171.0,80.0", judgement="not a bead")
    assert sorted(positions(session, 2)) == [0, 2, 3, 4]


def test_any_particle_can_be_unsure_and_changing_it_keeps_one_judgement(verified):
    do(verified, 2, "judge", id=2, judgement="unsure")
    do(verified, 2, "move", ids=[2], dx=4, dy=0)
    do(verified, 2, "judge", id=2, judgement="bead")
    assert verified.load(2).frame.judgements == {"250.0,40.0": "bead"}


def test_a_judged_particle_that_is_deleted_later_is_not_listed(verified):
    do(verified, 2, "judge", id=2, judgement="unsure")
    do(verified, 2, "delete", ids=[2])
    assert "250.0,40.0" not in judgements(verified)


def test_unknown_particles_and_judgements_are_refused(verified):
    for arguments in (
        {"doubt": "1.0,1.0", "judgement": "bead"},
        {"doubt": "100.0,0.0", "judgement": "maybe"},
        {"doubt": None, "judgement": "bead"},
        {"id": 99, "judgement": "bead"},
        {"id": [1], "judgement": "bead"},
    ):
        with pytest.raises(ActionError):
            do(verified, 0, "judge", **arguments)


@pytest.mark.parametrize(
    "frames, step", [(1, 1), (30, 1), (31, 2), (60, 2), (61, 5), (300, 10), (301, 20), (3001, 200)]
)
def test_at_most_30_frames_are_to_be_checked(frames, step):
    assert check_every(frames) == step
