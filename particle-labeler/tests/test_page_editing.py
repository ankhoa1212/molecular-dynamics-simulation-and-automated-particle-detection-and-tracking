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
    (bead,) = [b for key, b in saved(training).items() if key == 4]
    assert (bead.x, bead.y) == pytest.approx((250, 100), abs=1)
    assert bead.w is None
    assert page.text("#count") == "5 beads" and page.text("#saved") == "Saved"


def test_an_own_size_is_used_until_it_is_switched_off(page, training):
    page.tab.fill("#own-size", "60")
    page.click(250, 100)
    page.key("f")
    page.click(280, 30)
    beads = saved(training)
    assert (beads[4].w, beads[4].h) == (60, 60) and beads[5].w is None


def test_dragging_in_add_draws_a_box(page, training):
    page.drag((220, 70), (280, 122))
    bead = saved(training)[4]
    assert (bead.x, bead.y) == pytest.approx((250, 96), abs=1)
    assert (bead.w, bead.h) == pytest.approx((60, 52), abs=1)


def test_a_shaky_click_is_still_a_click(page, training):
    x, y = page.at(250, 100)
    page.tab.mouse.move(x, y)
    page.tab.mouse.down()
    page.tab.mouse.move(x + 3, y + 2)
    page.tab.mouse.up()
    page.settle()
    assert saved(training)[4].w is None


def test_moving_a_bead_when_zoomed_out_keeps_its_size(page, training):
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
    bead = saved(training)[3]
    assert (bead.w, bead.h) == pytest.approx((50, 46), abs=1)
    assert (bead.x - bead.w / 2, bead.y - bead.h / 2) == pytest.approx((180, 140), abs=0.5)


def test_a_rectangle_selects_and_delete_and_undo_act_on_all_of_it(page, training):
    before = positions(training, 0)
    page.drag((30, 40), (170, 80), shift=True)
    assert page.text("#selection-title") == "3 beads selected"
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
    beads = saved(training)
    assert [beads[key].w for key in (0, 1)] == [60, 60]
    assert beads[2].w == pytest.approx(40, abs=0.01)
    page.tab.click("#selected-default")
    page.settle()
    assert saved(training)[0].w is None


def test_a_click_on_a_labelled_bead_does_not_label_it_twice(page):
    page.click(102, 61)
    assert len(page.labels()) == 4
    assert "already a bead here" in page.text("#notice")
    assert page.text("#selection-title") == "1 bead selected"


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


def test_keys_typed_into_a_field_do_not_edit_beads(page, training):
    page.drag((30, 40), (170, 80), shift=True)
    page.tab.click("#own-size")
    page.tab.keyboard.press("Delete")
    page.settle()
    assert len(positions(training, 0)) == 4


def test_judging_points_steps_through_the_list_and_undo_steps_back(new_page, verified):
    page = new_page().open("verified/frame_00001")
    page.tab.click("#point-start")
    page.settle()
    assert page.state("index") == 0 and "Point 1 of 3, faint" in page.text("#point-text")
    page.key("2")
    page.settle()
    assert positions(verified, 0) == {0: (50, 60)}
    assert page.state("index") == 1 and "No label here" in page.text("#point-text")
    page.key("3")
    page.settle()
    assert page.state("index") == 2 and "Point 3 of 3, dark" in page.text("#point-text")
    page.key("Control+z")
    page.key("Control+z")
    page.tab.wait_for_function("labeler.point === 0 && labeler.index === 0")
    assert len(positions(verified, 0)) == 2
    assert "0 of 3 judged" in page.text("#point-text")


def test_judging_continues_after_reopening(new_page, verified):
    do(verified, 0, "judge", point="100.0,0.0", judgement="bead")
    page = new_page().open("verified/frame_00000")
    assert page.text("#point-start") == "Continue"
    page.tab.click("#point-start")
    page.settle()
    assert page.state("point") == 1
    page.key("1")
    page.key("1")
    page.tab.wait_for_function("labeler.set.points.every(p => p.judgement)")
    assert "Every point is judged" in page.text("#notice")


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
    beads = saved(training)
    assert len(beads) == 5 and page.state("tool") == "add"
    assert (beads[4].x, beads[4].y) == pytest.approx((262, 107), abs=1)
    page.key("Control+z")
    assert positions(training, 0)[4] == pytest.approx((250, 100), abs=1)


def test_a_box_can_still_be_drawn_beside_or_over_other_beads(page, training):
    before = positions(training, 0)
    page.click(102, 61)  # selects the bead at (100, 60)
    page.drag((120, 80), (170, 120))  # starts on the corner of the selected bead
    page.drag((50, 60), (90, 110))  # starts on the middle of a bead that isn't selected
    beads = saved(training)
    assert len(beads) == 6
    assert (beads[4].w, beads[5].w) == pytest.approx((50, 40), abs=1)
    assert {key: positions(training, 0)[key] for key in before} == before


def test_a_click_near_the_selected_bead_still_adds_when_zoomed_out(page, training):
    page.tab.evaluate("labeler.view = {scale: 0.3, x: 200, y: 200}")
    page.click(100, 60)
    page.click(100, 74)
    assert len(positions(training, 0)) == 5
