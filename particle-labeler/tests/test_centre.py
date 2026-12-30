import numpy as np
import pytest
from conftest import do, positions

from particle_labeler.centre import centred
from particle_labeler.errors import ActionError
from particle_labeler.labels import Label


def scene(places, kind="blob", shape=(400, 500)):
    """Round particles at exact places, on grey with noise."""
    ys, xs = np.mgrid[: shape[0], : shape[1]].astype(float)
    pixels = np.random.default_rng(0).normal(1500, 15, shape)
    for x, y in places:
        far = np.hypot(xs - x, ys - y)
        if kind == "blob":
            pixels += 1200 * np.exp(-((far / 11) ** 2))
        else:  # as grey as the background, with a dark border
            pixels -= 600 * np.exp(-(((far - 18) / 3) ** 2))
    return pixels.clip(0, 65535).astype(np.uint16)


@pytest.mark.parametrize("kind", ["blob", "disc"])
def test_labels_move_to_the_centre_of_bright_and_of_grey_particles(kind):
    truth = [(100.3, 100.7), (250.0, 200.5), (400.6, 300.2)]
    shifts = [(8, -6), (-11, 2), (0, 0)]
    labels = {i: Label(x + a, y + b) for i, ((x, y), (a, b)) in enumerate(zip(truth, shifts))}
    found = centred(scene(truth, kind), labels, labels, 40)
    assert [found[i] for i in range(3)] == [pytest.approx(place, abs=0.5) for place in truth]


def test_crowded_edge_and_empty_places_are_left_alone():
    truth = [(100, 100), (130, 100), (250, 200), (5, 300)]
    labels = {i: Label(x + 4, y) for i, (x, y) in enumerate(truth)}
    labels[4] = Label(400, 100)  # nothing there
    assert list(centred(scene(truth), labels, labels, 40)) == [2]


def test_a_label_does_not_jump_to_a_particle_that_another_label_is_nearer_to():
    labels = {0: Label(200, 200), 1: Label(236, 200)}  # both near the only particle
    assert list(centred(scene([(214, 200)]), labels, labels, 40)) == [0]


def test_only_the_labels_asked_for_are_answered():
    truth = [(100, 100), (300, 200)]
    labels = {i: Label(x + 5, y) for i, (x, y) in enumerate(truth)}
    assert list(centred(scene(truth), labels, [1], 40)) == [1]


def test_centring_a_frame_is_one_undo_and_skips_doubtful_labels(verified):
    before = positions(verified, 2)
    do(verified, 2, "move", ids=[2, 3], dx=-6, dy=5)
    answer = do(verified, 2, "centre", ids=[])
    after = positions(verified, 2)
    assert after[2] == pytest.approx((250, 40), abs=0.5)
    assert after[3] == pytest.approx((250, 160), abs=0.5)
    assert after[1] == before[1] and after[4] == before[4]  # the doubtful ones
    assert (answer["centred"], answer["left"]) == (2, 2)
    verified.undo(verified.version)
    assert positions(verified, 2)[2] == (244, 45)


def test_centring_unknown_particles_is_refused(verified):
    for ids in (None, [99], "all"):
        with pytest.raises(ActionError):
            do(verified, 2, "centre", ids=ids)
