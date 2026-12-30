"""Labelling with the mouse and keyboard in a real browser."""

import pytest
from conftest import Page, do, positions


def saved(session, index=0):
    """{label id: Label} as saved on disk."""
    return session.load(index).frame.labels


@pytest.mark.parametrize("zoom", ["fit", 4])
def test_one_click_adds_one_dot_where_the_pointer_is(page, training, zoom):
    if zoom != "fit":
        page.tab.evaluate("labeler.view = {scale: 4, x: 300 - 250 * 4, y: 300 - 100 * 4}")
    page.click(250, 100)
    (particle,) = [b for key, b in saved(training).items() if key == 4]
    assert (particle.x, particle.y) == pytest.approx((250, 100), abs=1)
    assert particle.w is None
    assert page.text("#count") == "5 particles" and page.text("#saved") == "Saved"


def test_an_own_size_is_used_until_it_is_switched_off(page, training):
    page.tab.fill("#own-size", "60")
    page.click(250, 100)
    page.key("f")
    page.click(280, 30)
    particles = saved(training)
    assert (particles[4].w, particles[4].h) == (60, 60) and particles[5].w is None


def test_dragging_in_add_draws_a_box(page, training):
    page.drag((220, 70), (280, 122))
    particle = saved(training)[4]
    assert (particle.x, particle.y) == pytest.approx((250, 96), abs=1)
    assert (particle.w, particle.h) == pytest.approx((60, 52), abs=1)


def test_a_shaky_click_is_still_a_click(page, training):
    x, y = page.at(250, 100)
    page.tab.mouse.move(x, y)
    page.tab.mouse.down()
    page.tab.mouse.move(x + 3, y + 2)
    page.tab.mouse.up()
    page.settle()
    assert saved(training)[4].w is None


def test_moving_a_particle_when_zoomed_out_keeps_its_size(page, training):
    """The old tool squashed a 40 px box to 5 px here."""
    page.tab.evaluate("labeler.view = {scale: 0.4, x: 200, y: 200}")
    before = saved(training)[3]
    page.key("e")
    page.drag((200, 160), (230, 185))
    after = saved(training)[3]
    assert (after.x, after.y) == pytest.approx((230, 185), abs=1.5)
    assert (after.w, after.h) == (before.w, before.h)


def test_dragging_near_a_corner_resizes_only_when_zoomed_in(page, training):
    page.key("e")
    page.tab.evaluate("labeler.view = {scale: 4, x: -400, y: -300}")
    page.click(200, 160)
    page.drag((220, 180), (230, 186))
    particle = saved(training)[3]
    assert (particle.w, particle.h) == pytest.approx((50, 46), abs=1)
    assert (particle.x - particle.w / 2, particle.y - particle.h / 2) == pytest.approx(
        (180, 140), abs=0.5
    )


def test_a_rectangle_selects_and_delete_and_undo_act_on_all_of_it(page, training):
    before = positions(training, 0)
    page.drag((30, 40), (170, 80), shift=True)
    assert page.text("#selection-title") == "3 particles selected"
    page.key("Delete")
    assert set(positions(training, 0)) == {3}
    page.key("Control+z")
    assert positions(training, 0) == before
    page.key("Control+Shift+z")
    assert set(positions(training, 0)) == {3}


def test_resizing_the_selection_and_going_back_to_the_default(page, training):
    page.drag((30, 40), (120, 80), shift=True)
    page.tab.fill("#selected-w", "60")
    page.tab.press("#selected-w", "Enter")
    page.settle()
    particles = saved(training)
    assert [particles[key].w for key in (0, 1)] == [60, 60]
    assert particles[2].w == pytest.approx(40, abs=0.01)
    page.tab.click("#selected-default")
    page.settle()
    assert saved(training)[0].w is None


def test_a_click_on_a_labelled_particle_does_not_label_it_twice(page):
    page.click(102, 61)
    assert len(page.labels()) == 4
    assert "already a particle here" in page.text("#notice")
    assert page.text("#selection-title") == "1 particle selected"


def test_undo_goes_back_to_the_frame_of_the_edit(page, training):
    page.click(250, 100)
    page.key("ArrowRight")
    page.key("Control+z")
    assert page.state("index") == 0 and len(page.labels()) == 4


def test_quick_clicks_are_all_saved_in_order(page, training):
    places = [(20 + 25 * i, 200) for i in range(6)]
    for x, y in places:
        page.tab.mouse.click(*page.at(x, y))
    page.settle()
    added = [positions(training, 0)[key] for key in range(4, 10)]
    for wanted, found in zip(places, added):
        assert found == pytest.approx(wanted, abs=1)


def test_editing_stops_while_the_tool_is_closed_and_comes_back(page, running, training):
    running.stop()
    page.tab.mouse.click(*page.at(250, 100))
    page.tab.wait_for_function("labeler.offline")
    page.tab.wait_for_function("document.getElementById('saved').textContent.includes('Not saved')")
    page.tab.mouse.click(*page.at(280, 30))
    assert len(page.labels()) == 4
    running.start(running.port)
    page.tab.wait_for_function("!labeler.offline")
    page.settle()
    assert "Check your last edit" in page.text("#notice")
    assert page.text("#saved") == "Not saved"  # until something else is
    page.click(250, 100)
    assert len(positions(training, 0)) == 5 and page.text("#saved") == "Saved"


def test_a_second_tab_makes_the_first_reload_not_overwrite(page, new_page, training):
    other: Page = new_page().open("Video-20-A-1/frame_00000")
    other.click(250, 100)
    page.click(280, 30)
    assert "another tab" in page.text("#notice")
    assert len(page.labels()) == 5 and set(positions(training, 0)) == {0, 1, 2, 3, 4}
    page.click(280, 30)
    assert len(positions(training, 0)) == 6


def test_keys_typed_into_a_field_do_not_edit_particles(page, training):
    page.drag((30, 40), (170, 80), shift=True)
    page.tab.click("#own-size")
    page.tab.keyboard.press("Delete")
    page.settle()
    assert len(positions(training, 0)) == 4


def rings(page):
    """The places of the ringed particles on screen."""
    return page.tab.evaluate(
        "import('/web/view.js').then(({ hasRing }) =>"
        " labeler.frame.doubtful.filter(hasRing).map(({ x, y }) => [x, y]))"
    )


def test_doubtful_particles_are_ringed_and_judged_within_the_frame(new_page, verified):
    page = new_page().open("verified/frame_00002")
    assert page.text("#doubt-title") == "2 doubtful particles"
    assert rings(page) == [[170, 80], [60, 150]]
    page.tab.click("#doubt-start")
    page.settle()
    assert "Number 1. 2 left" in page.text("#doubt-text")
    page.key("2")
    assert sorted(positions(verified, 2)) == [0, 2, 3, 4]
    assert "Number 2. 1 left" in page.text("#doubt-text")
    page.key("3")
    assert page.state("index") == 2 and page.state("doubt") is None
    assert "Every doubtful particle here is checked" in page.text("#notice")
    assert page.text("#doubt-text") == "All checked." and rings(page) == [[60, 150]]
    page.key("Control+z")
    page.key("Control+z")
    assert page.state("doubt") == "170.0,80.0" and rings(page) == [[170, 80], [60, 150]]
    assert len(positions(verified, 2)) == 5


def test_judging_goes_on_with_what_is_left(new_page, verified):
    do(verified, 2, "judge", doubt="170.0,80.0", judgement="bead")
    page = new_page().open("verified/frame_00002")
    assert page.text("#doubt-start") == "Continue" and "1 left" in page.text("#doubt-text")
    page.key("]")
    assert page.state("doubt") == "60.0,150.0"
    page.key("[")
    assert page.state("doubt") == "170.0,80.0"


def test_a_click_chooses_the_ringed_particle_that_the_keys_judge(new_page, verified):
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.click(60, 150)
    assert page.state("doubt") == "60.0,150.0"
    page.click(250, 40)  # an ordinary particle, so 2 must not delete the one before it
    assert page.state("doubt") is None
    page.click(170, 80)
    page.key("2")
    assert sorted(positions(verified, 2)) == [0, 2, 3, 4]


def test_any_selected_particle_can_be_unsure(new_page, verified):
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.click(250, 40)
    page.key("3")
    assert [250, 40] in rings(page) and page.text("#doubt-title") == "3 doubtful particles"
    page.key("Escape")
    page.key("3")  # nothing is chosen
    page.click(70, 80)
    page.tab.click("#selected-unsure")
    page.settle()
    judged = verified.load(2).frame.judgements
    assert judged == {"250.0,40.0": "unsure", "70.0,80.0": "unsure"}


@pytest.mark.parametrize("key, there", [("2", [0, 1, 2, 3, 4]), ("3", [0, 1, 2, 3, 4, 5])])
def test_the_keys_judge_the_selected_particle_not_the_ringed_one_beside_it(
    new_page, verified, key, there
):
    do(verified, 2, "add", x=170, y=105)  # inside the ring around (170, 80)
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.click(170, 105)
    assert page.tab.locator("#doubt-controls").is_visible() is False
    page.key(key)
    assert sorted(positions(verified, 2)) == there
    judged = {"2": "not a bead", "3": "unsure"}[key]
    assert verified.load(2).frame.judgements == {"170.0,105.0": judged}


def test_a_selection_drawn_during_the_walk_takes_over_from_the_ringed_one(new_page, verified):
    page = new_page().open("verified/frame_00002")
    page.key("]")
    page.key("r")
    page.drag((235, 25), (265, 55), shift=True)
    page.key("3")
    assert verified.load(2).frame.judgements == {"250.0,40.0": "unsure"}
    page.key("]")
    page.drag((110, 120), (140, 150))  # a new box
    page.key("3")
    assert set(verified.load(2).frame.judgements.values()) == {"unsure"}
    assert not any(key.startswith(("170", "60")) for key in verified.load(2).frame.judgements)


def test_undoing_a_move_of_a_judged_particle_does_not_move_the_view(new_page, verified):
    do(verified, 2, "judge", id=2, judgement="unsure")
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.drag((250, 40), (240, 60))
    view = page.state("view")
    page.key("Control+z")
    assert page.state("view") == view and page.state("doubt") is None


def test_a_frame_without_doubtful_particles_says_what_to_do(new_page):
    page = new_page().open("verified/frame_00001")
    assert page.text("#doubt-title") == "No doubtful particles"
    assert "without a label" in page.text("#doubt-text")
    assert not page.tab.locator("#doubt-start").is_visible()


def test_marking_a_frame_as_done_mentions_unchecked_particles(new_page):
    page = new_page().open("verified/frame_00002")
    page.key("m")
    assert "2 doubtful particles are not checked yet" in page.text("#notice")


def test_centering_moves_all_labels_or_the_selected_ones(new_page, verified):
    do(verified, 2, "move", ids=[0, 2, 3], dx=6, dy=0)
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.click(256, 40)
    assert page.text("#center") == "Center the selected"
    page.key("a")
    assert "Moved 1 label to the center." in page.text("#notice")
    assert positions(verified, 2)[2] == pytest.approx((250, 40), abs=0.5)
    page.key("Escape")
    page.tab.click("#center")
    page.settle()
    assert "Moved 2 labels to the center. Left 2 labels alone" in page.text("#notice")
    assert positions(verified, 2)[0] == pytest.approx((70, 80), abs=0.5)
    page.key("a")
    assert "Nothing had to move." in page.text("#notice")


def test_crop_mode_cuts_patches_and_leaves_labels_alone(page, training):
    page.key("c")
    page.click(100, 100)
    page.tab.locator("#high").fill("60")  # contrast must not reach the saved patch
    page.drag((200, 50), (240, 80))
    names = sorted(p.name for p in training.crops.folder.iterdir())
    assert names == ["crop_frame_00000_y0050_x0200.png", "crop_frame_00000_y0068_x0068.png"]
    sizes = [(c["w"], c["h"]) for c in training.crops.listing("frame_00000")]
    assert sizes == [(40, 40), (64, 64)]
    page.key("Control+z")
    assert len(list(training.crops.folder.iterdir())) == 1
    page.tab.click("#crops button")
    page.settle()
    assert not list(training.crops.folder.iterdir())
    page.key("Control+z")
    assert len(page.state("frame.crops")) == 1
    assert not training.store.folder.exists() and len(page.labels()) == 4


def test_a_new_dot_can_be_nudged_without_leaving_add(page, training):
    page.click(250, 100)
    assert page.tab.locator("#canvas").get_attribute("data-grab") == "true"
    page.drag((250, 100), (262, 107))
    particles = saved(training)
    assert len(particles) == 5 and page.state("tool") == "add"
    assert (particles[4].x, particles[4].y) == pytest.approx((262, 107), abs=1)
    page.key("Control+z")
    assert positions(training, 0)[4] == pytest.approx((250, 100), abs=1)


def test_a_box_can_still_be_drawn_beside_or_over_other_particles(page, training):
    before = positions(training, 0)
    page.click(102, 61)  # selects the particle at (100, 60)
    page.drag((120, 80), (170, 120))  # starts on the corner of the selected particle
    page.drag((50, 60), (90, 110))  # starts on the middle of a particle that isn't selected
    particles = saved(training)
    assert len(particles) == 6
    assert (particles[4].w, particles[5].w) == pytest.approx((50, 40), abs=1)
    assert {key: positions(training, 0)[key] for key in before} == before


def test_a_click_near_the_selected_particle_still_adds_when_zoomed_out(page, training):
    page.tab.evaluate("labeler.view = {scale: 0.3, x: 200, y: 200}")
    page.click(100, 60)
    page.click(100, 74)
    assert len(positions(training, 0)) == 5
