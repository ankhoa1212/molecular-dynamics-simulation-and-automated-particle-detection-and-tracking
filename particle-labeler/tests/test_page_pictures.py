"""The question about corrections made on other pictures, in a real browser."""

import re

import pytest
from conftest import do, positions, write_png

from particle_labeler.session import Session

QUESTION = "#pictures"


@pytest.fixture
def other(training, labels_dir, new_page):
    """The training video after its first corrected picture was replaced, just opened."""
    do(training, 0, "delete", ids=[0])
    write_png(labels_dir.parent / "images" / "frame_00000.png", seed=50)
    return new_page().open("Video-20-A-1/frame_00005")


def saved(training):
    return sorted(path.name for path in (training.store.folder / "frames").iterdir())


def edit(page):
    """Try to change something with every kind of key and with the mouse."""
    page.tab.mouse.click(700, 400)
    for key in ("Control+z", "Control+a", "Delete", "r", "m"):
        page.tab.keyboard.press(key)


def test_nothing_can_be_edited_until_it_is_answered(other, training):
    assert other.tab.locator(QUESTION).is_visible()
    edit(other)
    assert other.tab.locator(QUESTION).is_visible()
    # Without the dialog in the way, the page itself must still refuse.
    other.tab.evaluate("document.getElementById('pictures').onclose = null")
    other.tab.evaluate("document.getElementById('pictures').close()")
    edit(other)
    other.settle()
    assert len(other.labels()) == 4 and saved(training) == ["frame_00000.jsonl"]


@pytest.mark.parametrize("leave", ["button", "Enter", "Escape"])
def test_going_back_shows_the_start_page(other, training, leave):
    if leave == "button":
        other.tab.get_by_role("button", name="Go back").click()
    else:
        other.tab.keyboard.press(leave)
    edit(other)
    other.tab.wait_for_selector("#home", state="visible")
    assert saved(training) == ["frame_00000.jsonl"]
    other.tab.get_by_role("button", name=re.compile("Video 20% A_1")).click()
    other.settle()
    assert other.tab.locator(QUESTION).is_visible()  # it asks again


def test_continuing_allows_edits_and_leaves_a_mark(other, training):
    other.tab.get_by_role("button", name="Continue anyway").click()
    other.settle()
    assert other.text("#other-pictures") == "Different pictures"
    other.click(250, 100)
    assert len(other.labels()) == 5
    assert saved(training) == ["frame_00000.jsonl", "frame_00005.jsonl"]
    other.key("ArrowLeft")
    assert "different picture" in other.text("#problem")
    other.tab.click("#keep")
    other.settle()
    assert set(other.labels()) == {1, 2, 3} and set(positions(Session(training.spec), 0)) == {
        1,
        2,
        3,
    }
    assert not other.tab.locator("#problem").is_visible()


def test_the_browsers_own_way_to_another_set_closes_the_question(other):
    other.tab.evaluate("location.hash = 'verified'")
    other.tab.wait_for_function("labeler.set?.id === 'verified' && labeler.frame")
    other.settle()
    assert not other.tab.locator(QUESTION).is_visible()
    assert not other.tab.locator("#other-pictures").is_visible()
    other.click(200, 100)
    assert len(other.labels()) == 3


def test_a_set_that_fits_asks_nothing(page):
    assert not page.tab.locator(QUESTION).is_visible()
    assert not page.tab.locator("#other-pictures").is_visible()


def test_a_picture_of_another_size_offers_only_a_new_start(training, labels_dir, new_page):
    do(training, 0, "delete", ids=[0])
    write_png(labels_dir.parent / "images" / "frame_00000.png", shape=(200, 300))
    page = new_page().open("Video-20-A-1/frame_00000")
    page.tab.get_by_role("button", name="Continue anyway").click()
    page.settle()
    assert "another size" in page.text("#problem")
    assert not page.tab.locator("#keep").is_visible()
    page.tab.click("#restart")
    page.settle()
    assert len(page.labels()) == 4
