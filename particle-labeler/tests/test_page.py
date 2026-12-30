"""Viewing in a real browser."""

import re

import numpy as np
import pytest
import yaml
from conftest import do, write_png

from particle_labeler.crops import as_8_bit


def near(tab_pixels, x, y, colour, reach=3):
    """Whether a colour shows within a few screen pixels of a place."""
    x, y = round(x), round(y)
    patch = tab_pixels[y - reach : y + reach + 1, x - reach : x + reach + 1, :3].astype(int)
    return (np.abs(patch - colour).max(axis=2) < 40).any()


def screenshot(page):
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(page.tab.screenshot())).convert("RGB"))


@pytest.mark.parametrize("zoom", ["fit", 1, 4])
def test_dots_stay_on_their_particles_at_every_zoom(page, zoom):
    page.key("y")
    page.tab.click("[data-show=dots]")
    if zoom != "fit":
        page.tab.evaluate(
            "z => { labeler.view = {scale: z, x: 300 - 100 * z, y: 300 - 60 * z}; }", zoom
        )
        page.tab.mouse.move(700, 400)
        page.settle()
    assert near(screenshot(page), *page.at(100, 60), (53, 200, 255))


def test_the_picture_shows_the_frames_own_pixels(page, labels_dir):
    """Checks the image's place and orientation, not only that something is drawn."""
    pixels = np.zeros((220, 320), dtype=np.uint8)
    pixels[40:60, 200:230] = 255
    from PIL import Image

    Image.fromarray(pixels).save(labels_dir.parent / "images" / "frame_00000.png")
    page.tab.reload()
    page.settle()
    page.tab.click("[data-show=none]")
    page.settle()
    shown = screenshot(page)
    for (x, y), bright in (((215, 50), True), ((215, 70), False), ((190, 50), False)):
        sx, sy = page.at(x, y)
        assert (shown[round(sy), round(sx)].min() > 200) == bright


def test_y_cycles_through_the_ways_to_show_particles(page):
    seen = []
    for _ in range(4):
        page.key("y")
        seen.append(page.state("show"))
    assert seen == ["none", "dots", "boxes", "both"]


def test_a_slider_changes_the_picture_and_no_label_and_stays(page):
    page.tab.click("[data-show=none]")
    labels = page.labels()

    def picture():
        page.settle()
        return page.tab.locator("#canvas").screenshot()

    before = picture()
    assert picture() == before
    page.tab.locator("#high").fill("60")
    assert picture() != before
    assert page.labels() == labels
    page.key("Escape")
    page.tab.locator("#canvas").hover()
    page.tab.click("#next")
    page.settle()
    assert page.state("high") == 60
    assert page.text("#contrast-title") == "Contrast: changed"
    page.key("o")
    assert (page.state("low"), page.state("high")) == (0, 255)
    page.key("o")  # the user's own contrast comes back
    assert page.state("high") == 60


def test_zoom_and_place_stay_when_the_frame_changes(page):
    page.tab.mouse.move(*page.at(100, 60))
    page.tab.mouse.wheel(0, -300)
    page.settle()
    view = page.state("view")
    page.key("ArrowRight")
    assert (page.state("index"), page.state("view")) == (1, view)
    page.key("r")
    assert page.state("view") != view


def test_the_wheel_zooms_at_the_pointer_and_the_right_button_pans(page):
    place = page.at(200, 160)
    page.tab.mouse.move(*place)
    page.tab.mouse.wheel(0, -300)
    page.settle()
    assert page.at(200, 160) == pytest.approx(place, abs=0.5)
    page.drag((200, 160), (150, 130), button="right")
    assert page.at(200, 160) != pytest.approx(place, abs=5)
    assert len(page.labels()) == 4


def test_going_fast_ends_on_the_last_frame_with_its_own_labels(page, data, registry, labels_dir):
    for number in range(4, 14):
        write_png(labels_dir.parent / "images" / f"frame_{number * 5:05d}.png", seed=number)
        (labels_dir / f"frame_{number * 5:05d}.txt").write_text("0 0.5 0.5 0.1 0.1\n" * number)
    # The tool lists a folder's images when it opens the set, so open it under another name.
    config = data / "tool" / "label_sets.yaml"
    registry.add_path(write_all(labels_dir, data / "raw2" / "copy_dataset"))
    assert yaml.safe_load(config.read_text())
    ident = list(registry.specs)[-1]
    page.tab.goto(f"{page.address}/#{ident}/frame_00000")
    page.tab.wait_for_function("id => labeler.set?.id === id", arg=ident)
    page.settle()
    for _ in range(10):
        page.tab.keyboard.press("ArrowRight")
    page.settle()
    assert page.state("index") == 10
    assert page.text("#frame-name") == "frame_00050"
    assert len(page.labels()) == 10
    shown = page.tab.evaluate("Array.from(labeler.image.data.slice(0, 50))")
    expected = np.random.default_rng(10).integers(0, 200, (220, 320), dtype=np.uint8)
    assert shown == expected[0, :50].tolist()


def write_all(labels_dir, target):
    import shutil

    shutil.copytree(labels_dir.parent, target)
    return target


def test_go_to_uses_the_number_in_the_frames_name(page):
    page.tab.fill("#go-to", "10")
    page.tab.press("#go-to", "Enter")
    page.settle()
    assert page.state("index") == 2
    page.tab.fill("#go-to", "7")
    page.tab.press("#go-to", "Enter")
    page.settle()
    assert "no frame 7" in page.text("#notice") and page.state("index") == 2


def test_next_to_do_skips_finished_frames_and_says_when_done(page, training):
    for index in (1, 2):
        do(training, index, "review", reviewed=True)
    page.tab.reload()
    page.settle()
    assert page.text("#progress") == "2 of 4 done"
    page.key("n")
    assert page.state("index") == 3
    page.key("m")
    page.key("n")
    assert page.state("index") == 0
    page.key("m")
    assert page.text("#progress") == "4 of 4 done"
    page.key("n")
    assert page.text("#notice") == "Every frame is done."


def test_only_the_frames_to_check_count_and_are_visited(page, training):
    assert page.tab.locator("#every option").all_inner_texts() == ["Every frame", "Every 2nd frame"]
    page.tab.select_option("#every", "2")
    page.settle()
    assert page.text("#progress") == "0 of 2 done"
    page.key("n")
    assert page.state("index") == 2
    page.key("m")
    page.key("ArrowRight")
    page.key("m")  # done, but not one of those to check
    assert page.text("#progress") == "1 of 2 done"
    page.key("n")
    assert page.state("index") == 0
    page.key("m")
    page.key("n")
    assert page.text("#notice") == "Every frame to check is done."
    page.tab.reload()  # the choice is remembered
    page.settle()
    assert page.text("#progress") == "2 of 2 done" and page.tab.input_value("#every") == "2"


def test_a_damaged_frame_shows_why_and_takes_no_edits(page, labels_dir):
    (labels_dir / "frame_00005.txt").write_text("0 broken\n")
    (labels_dir.parent / "images" / "frame_00010.png").write_bytes(b"not a png")
    page.key("ArrowRight")
    assert "frame_00005.txt is damaged at line 1" in page.text("#problem")
    assert page.labels() == {}
    page.click(100, 100)
    page.key("ArrowRight")
    assert "frame_00010.png" in page.text("#problem")
    assert page.state("image") is None
    assert page.tab.locator("#reviewed").is_disabled()
    page.key("ArrowLeft")
    page.key("ArrowLeft")
    assert not page.tab.locator("#problem").is_visible() and len(page.labels()) == 4


def test_a_changed_source_offers_both_ways_out(page, training, labels_dir):
    do(training, 1, "delete", ids=[0])
    (labels_dir / "frame_00005.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    page.key("ArrowRight")
    assert "changed after it was corrected" in page.text("#problem")
    page.tab.click("#restart")
    page.settle()
    assert len(page.labels()) == 1 and not page.tab.locator("#problem").is_visible()


def test_the_start_page_lists_sets_and_says_why_one_is_missing(new_page, data):
    (data / "verified" / "truth.csv").unlink()
    page = new_page()
    page.tab.goto(page.address)
    button = page.tab.get_by_role("button", name=re.compile("Verified video"))
    assert button.is_disabled() and "truth.csv was not found" in button.inner_text()
    page.tab.get_by_role("button", name="Video 20% A_1").click()
    page.settle()
    assert page.text("#set-name") == "Video 20% A_1"


def test_the_help_states_the_labelling_rule(page):
    page.tab.keyboard.press("?")
    assert "its own round shape" in page.text("#help")


@pytest.mark.parametrize("size", [(1280, 640), (1920, 1080)])
def test_nothing_is_cut_off_at_common_window_sizes(new_page, size):
    page = new_page()
    page.tab.set_viewport_size({"width": size[0], "height": size[1]})
    page.open("verified/frame_00000")
    page.key("e")
    page.click(50, 60)  # so that the buttons for a selected particle show too
    wide = page.tab.evaluate("document.documentElement.scrollWidth > innerWidth")
    tall = page.tab.evaluate("document.documentElement.scrollHeight > innerHeight")
    assert not wide and not tall
    cut = page.tab.evaluate(
        "[...document.querySelectorAll('#editor button')].filter(b => b.offsetParent"
        " && b.scrollWidth > b.clientWidth + 1).map(b => b.id)"
    )
    assert cut == []


def test_odd_image_names_survive_a_reload(new_page, tmp_path, registry):
    for name in ("10% light.png", "50% light #2.png"):
        write_png(tmp_path / "odd" / name)
    spec = registry.add_path(tmp_path / "odd")
    page = new_page().open(spec.id)
    page.key("ArrowRight")
    page.tab.reload()
    page.settle()
    assert page.text("#frame-name") == "50% light #2"


def on_slider(page, index, frames=4):
    """Where a frame is on the timeline, in the browser window."""
    box = page.tab.locator("#time").bounding_box()
    return box["x"] + 8 + (box["width"] - 16) * index / (frames - 1), box["y"] + box["height"] / 2


def test_dragging_the_timeline_goes_through_the_frames(page):
    page.tab.mouse.move(*on_slider(page, 0))
    page.tab.mouse.down()
    page.tab.mouse.move(*on_slider(page, 2), steps=8)
    page.tab.wait_for_function("labeler.index === 2")  # shown while still dragging
    assert page.text("#hint") == "frame_00010"
    page.tab.mouse.move(*on_slider(page, 1), steps=4)
    page.tab.mouse.up()
    page.settle()
    assert page.state("index") == 1 and page.text("#frame-name") == "frame_00005"
    page.key("ArrowRight")  # one frame, not one for the slider and one for the page
    assert page.state("index") == 2 and page.tab.locator("#time").input_value() == "2"
    page.key("m")
    assert page.text("#progress") == "1 of 4 done"


def test_the_timeline_marks_done_edited_and_damaged_frames(page, training, labels_dir):
    do(training, 1, "delete", ids=[0])
    do(training, 2, "review", reviewed=True)
    (labels_dir / "frame_00015.txt").write_text("0 broken\n")
    page.tab.reload()
    page.settle()
    page.key("ArrowLeft")
    for _ in range(3):
        page.key("ArrowRight")
    shown = screenshot(page)
    top = page.tab.locator("#marks").bounding_box()["y"] + 2
    found = [shown[round(top), round(on_slider(page, i)[0])].tolist() for i in range(4)]
    assert found[1:] == [[255, 210, 63], [125, 220, 154], [255, 143, 125]]
    assert found[0] not in found[1:]
    page.tab.mouse.move(*on_slider(page, 1))
    assert page.text("#hint") == "frame_00005, Edited"


def test_help_opens_at_its_top(page):
    page.tab.set_viewport_size({"width": 900, "height": 520})
    page.key("?")
    assert page.tab.evaluate("document.getElementById('help').scrollTop") == 0


def test_the_timeline_lifts_out_the_frames_to_check(page, training):
    do(training, 1, "delete", ids=[0])
    do(training, 2, "review", reviewed=True)
    page.tab.reload()
    page.settle()
    page.tab.select_option("#every", "2")
    page.settle()
    shown = screenshot(page)
    strip = page.tab.locator("#marks").bounding_box()
    rows = round(strip["y"]) + 1, round(strip["y"] + strip["height"]) - 2
    upper, lower = (
        [shown[y, round(on_slider(page, i)[0])].tolist() for i in range(4)] for y in rows
    )
    white, yellow, green = [236, 236, 234], [255, 210, 63], [125, 220, 154]
    assert upper[0] == lower[0] == white and upper[2] == lower[2] == green
    assert lower[1] == yellow and yellow != upper[1] == upper[3] == lower[3]
    page.tab.mouse.move(*on_slider(page, 0))
    assert page.text("#hint") == "frame_00000, To check"


def test_change_video_goes_back_to_the_list(page):
    page.tab.get_by_role("button", name="Change video").click()
    page.tab.get_by_role("button", name="Verified video").click()
    page.tab.wait_for_function("labeler.set?.id === 'verified'")
    page.settle()
    assert page.text("#set-name") == "Verified video"


def test_frames_open_as_the_picture_that_detectors_are_given(new_page, verified):
    """A stronger contrast would make a faint smudge look like a particle."""
    page = new_page().open("verified/frame_00000")
    page.key("y")
    page.tab.click("[data-show=none]")
    page.tab.evaluate("labeler.view = {scale: 4, x: 0, y: 0}")
    for index in range(2):
        wanted = as_8_bit(verified.set.frames.read(index)).astype(int)
        assert page.text("#contrast-title") == "Contrast: original"
        page.tab.mouse.move(700, 400)
        page.settle()
        shown = screenshot(page).astype(int)
        for x, y in ((5, 5), (60, 20), (110, 90)):
            sx, sy = page.at(x + 0.5, y + 0.5)
            assert abs(shown[round(sy), round(sx), 0] - wanted[y, x]) <= 1
        page.key("ArrowRight")


def test_another_video_starts_from_the_original_again(page):
    page.key("o")
    assert page.state("changed")
    page.tab.get_by_role("button", name="Change video").click()
    page.tab.get_by_role("button", name="Verified video").click()
    page.tab.wait_for_function("labeler.set?.id === 'verified'")
    page.settle()
    assert not page.state("changed")


def test_the_menu_says_which_folder_it_looks_in(new_page, data):
    page = new_page()
    page.tab.goto(page.address)
    page.tab.wait_for_selector("#set-list button")
    assert page.text("#data-folder") == str(data)


def test_the_crops_tool_says_it_is_for_training_lodestar(page):
    page.tab.get_by_role("button", name="LodeSTAR crops").click()
    assert page.state("tool") == "crop"
    assert page.text("#crop-panel h2") == "Crops for training LodeSTAR"
