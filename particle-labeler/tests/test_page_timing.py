"""Answers that come late or not at all, and a tool that was started again, in a real browser."""

import re

import pytest
from conftest import do, positions, write_png

SET = "Video-20-A-1"


class Held:
    """Holds back the answers to some requests until ``release``."""

    def __init__(self, page, address):
        self.page, self.tab, self.routes = page, page.tab, []
        self.tab.route(address, self.routes.append)

    def wait(self, count=1):
        """Wait until that many requests are held, and the screen shows that they are."""
        for _ in range(200):
            if len(self.routes) >= count:
                return self.page.drawn()
            self.tab.wait_for_timeout(20)
        raise AssertionError(f"{len(self.routes)} requests came")

    def release(self, position=0):
        """Let one of them through."""
        self.routes[position].continue_()


def go(page, place):
    page.tab.evaluate(f"location.hash = '{place}'")


def test_nothing_can_be_edited_while_another_set_opens(page, training, verified):
    page.key("e")
    page.click(50, 60)  # a selected particle, which Delete would remove
    held = Held(page, "**/api/sets/verified")
    go(page, "verified")
    held.wait()
    assert not page.tab.locator("#canvas").is_visible() and page.text("#saved") == "Loading"
    page.tab.mouse.click(*page.at(250, 100))
    for key in ("m", "Delete", "Control+z", "ArrowRight"):
        page.tab.keyboard.press(key)
    held.release()
    page.tab.wait_for_function("labeler.set.id === 'verified'")
    page.settle()
    assert page.tab.locator("#canvas").is_visible() and page.text("#saved") == "Saved"
    assert not training.store.names() and not verified.store.names()
    page.key("e")
    page.click(200, 100)
    assert verified.store.names() == ["frame_00000"]


@pytest.mark.parametrize("then", [SET, ""])
def test_a_set_that_opens_late_does_not_replace_a_newer_choice(new_page, then):
    page = new_page()
    held = Held(page, "**/api/sets/verified")
    page.tab.goto(f"{page.address}/#verified")
    held.wait()
    go(page, then)
    if then:
        page.tab.wait_for_function(f"labeler.set?.id === '{then}'")
        page.settle()
    else:
        page.tab.wait_for_selector("#home", state="visible")
    with page.tab.expect_response("**/api/sets/verified"):
        held.release()
    page.tab.wait_for_timeout(100)
    if then:
        assert page.state("set.id") == then and len(page.labels()) == 4
        assert "Video 20% A_1" in page.text("#set-name")
        assert page.tab.evaluate("location.hash").startswith(f"#{then}/")
    else:
        assert page.tab.locator("#home").is_visible() and page.state("set") is None


def test_quick_undos_across_frames_all_count(page, training):
    page.click(250, 100)
    page.key("ArrowRight")
    page.click(250, 100)
    page.key("ArrowRight")
    held = Held(page, f"**/api/sets/{SET}/undo")
    page.tab.keyboard.press("Control+z")
    page.tab.keyboard.press("Control+z")
    held.wait()
    held.release()
    held.wait(2)
    held.release(1)
    page.settle()
    page.tab.wait_for_function("labeler.index === 0")
    assert len(positions(training, 0)) == len(positions(training, 1)) == 4
    assert page.text("#saved") == "Saved" and "Not saved" not in page.text("#saved")
    assert "not saved" not in page.text("#notice")


def test_undoing_a_judgement_shows_its_particle(new_page, verified):
    page = new_page().open("verified/frame_00000")
    page.key("]")
    page.key("1")  # the last one here, so the page shows the whole frame again
    page.key("Control+z")
    assert page.state("doubt") == "100.0,0.0"
    box = page.tab.locator("#canvas").bounding_box()
    middle = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert page.at(100, 0) == pytest.approx(middle, abs=1)


def test_a_late_answer_does_not_change_which_particle_is_dragged(page, training):
    page.key("e")
    held = Held(page, "**/frames/0/act")
    before = positions(training, 0)
    mouse = page.tab.mouse
    mouse.move(*page.at(50, 60))
    mouse.down()
    mouse.move(*page.at(50, 100), steps=3)
    mouse.up()
    held.wait()
    mouse.move(*page.at(150, 60))
    mouse.down()
    mouse.move(*page.at(150, 90), steps=3)
    held.release()
    page.tab.wait_for_function("!labeler.saving")
    mouse.move(*page.at(150, 110), steps=3)
    mouse.up()
    held.wait(2)
    held.release(1)
    page.settle()
    after = positions(training, 0)
    assert after[0] == pytest.approx((before[0][0], before[0][1] + 40), abs=1)
    assert after[2] == pytest.approx((before[2][0], before[2][1] + 50), abs=1)
    assert after[1] == before[1] and after[3] == before[3]


def test_nothing_is_edited_while_labels_are_being_centered(new_page, verified):
    do(verified, 2, "move", ids=[2], dx=-8, dy=0)
    page = new_page().open("verified/frame_00002")
    page.key("e")
    held = Held(page, "**/frames/2/act")
    page.tab.keyboard.press("a")
    held.wait()
    assert page.text("#saved") == "Centering" and page.tab.locator("#center").is_disabled()
    mouse = page.tab.mouse
    mouse.move(*page.at(242, 40))
    mouse.down()
    mouse.move(*page.at(242, 70), steps=3)
    mouse.up()
    page.tab.keyboard.press("a")
    held.release()
    page.settle()
    assert len(held.routes) == 1
    assert positions(verified, 2)[2] == pytest.approx((250, 40), abs=0.5)
    page.tab.unroute("**/frames/2/act")
    page.drag((250, 40), (250, 60))
    assert positions(verified, 2)[2] == pytest.approx((250, 60), abs=1)


def test_a_second_particle_can_be_judged_before_the_first_is_saved(new_page, verified):
    page = new_page().open("verified/frame_00002")
    held = Held(page, "**/frames/2/act")
    page.tab.keyboard.press("]")
    page.tab.keyboard.press("1")
    held.wait()
    page.tab.keyboard.press("]")
    page.tab.keyboard.press("3")
    held.release()
    held.wait(2)
    held.release(1)
    page.settle()
    assert verified.load(2).frame.judgements == {"170.0,80.0": "bead", "60.0,150.0": "unsure"}


def test_a_late_judgement_does_not_move_the_view_during_a_drag(new_page, verified):
    page = new_page().open("verified/frame_00002")
    page.key("e")
    page.key("]")
    held = Held(page, "**/frames/2/act")
    page.tab.keyboard.press("1")
    held.wait()
    view, mouse = page.state("view"), page.tab.mouse
    mouse.move(*page.at(170, 80))
    mouse.down()
    mouse.move(*page.at(170, 90), steps=3)
    held.release()
    page.tab.wait_for_function("!labeler.saving")
    assert page.state("view") == view
    mouse.move(*page.at(170, 95), steps=3)
    mouse.up()
    held.wait(2)
    held.release(1)
    page.settle()
    assert positions(verified, 2)[1] == pytest.approx((170, 95), abs=1)


def test_a_failed_save_says_so_and_drops_the_edits_behind_it(page, training, monkeypatch):
    def fail(*_):
        raise OSError("No space left on device")

    held = Held(page, "**/frames/0/act")
    page.tab.mouse.click(*page.at(250, 100))
    page.tab.mouse.click(*page.at(280, 30))
    held.wait()
    with monkeypatch.context() as patched:
        patched.setattr("particle_labeler.store.atomic_write", fail)
        held.release()
        page.tab.wait_for_function("!labeler.saving && !labeler.loading")
    page.settle()
    assert page.text("#saved") == "Not saved" and "No space left" in page.text("#notice")
    assert len(held.routes) == 1 and len(page.labels()) == 4 and not training.store.names()
    page.tab.unroute("**/frames/0/act")
    page.click(250, 100)
    assert page.text("#saved") == "Saved" and len(positions(training, 0)) == 5


@pytest.mark.parametrize("noticed", [True, False], ids=["page saw it close", "page was idle"])
def test_a_restart_shows_the_pictures_that_are_there_now(
    page, running, registry, training, labels_dir, noticed
):
    """The page kept old pictures by frame number, and edits went over the wrong one."""
    page.key("ArrowRight")
    page.tab.locator("#high").fill("90")
    page.tab.click("#zoom-in")
    page.settle()
    view, old = page.state("view"), page.state("image.data.slice(0, 500).join()")
    running.stop()
    write_png(labels_dir.parent / "images" / "frame_00002.png", seed=70)
    new = write_png(labels_dir.parent / "images" / "frame_00005.png", seed=71)
    if noticed:
        page.tab.mouse.click(*page.at(250, 100))
        page.tab.wait_for_function("labeler.offline")
    running.start(running.port)
    if noticed:
        page.tab.wait_for_function("!labeler.offline && !labeler.opening && labeler.frame")
        page.settle()
    else:
        page.tab.mouse.click(*page.at(250, 100))
        page.tab.wait_for_function("labeler.set.frames.length === 5")
        page.settle()
        assert not training.store.names()  # made over the old picture, so it doesn't count
    assert page.state("index") == 2 and page.state("frame.name") == "frame_00005"
    shown = page.state("image.data.slice(0, 500).join()")
    assert shown != old and shown == ",".join(map(str, new.flat[:500]))
    assert page.state("view") == view and page.state("high") == 90
    page.click(250, 100)
    assert training.store.names() == ["frame_00005"]


def test_a_restart_while_the_start_page_is_open_changes_nothing(page, running):
    page.tab.click("#back")
    page.tab.wait_for_selector("#home", state="visible")
    running.stop()
    running.start(running.port)
    page.tab.get_by_role("button", name=re.compile("Video 20% A_1")).click()
    page.tab.wait_for_function("!labeler.opening")
    page.settle()
    page.click(250, 100)
    assert len(page.labels()) == 5


def test_holding_a_key_judges_or_marks_only_once(new_page, verified):
    page = new_page().open("verified/frame_00002")
    page.key("]")
    page.tab.keyboard.down("1")
    page.tab.wait_for_function("labeler.doubt === '60.0,150.0' && !labeler.loading")
    page.settle()
    for _ in range(3):
        page.tab.keyboard.down("1")  # what a held key sends again
        page.tab.wait_for_timeout(60)
    page.tab.keyboard.up("1")
    page.settle()
    assert [doubt["judgement"] for doubt in page.state("frame.doubtful")] == ["bead", None]


def test_the_page_says_what_is_missing(new_page, data, training, labels_dir):
    do(training, 1, "delete", ids=[0])
    folder = data / "corrections" / "opened-by-path-12345678" / "frames"
    folder.mkdir(parents=True)
    (folder / "a.jsonl").write_text("")
    (labels_dir.parent / "images" / "frame_00005.png").unlink()
    page = new_page()
    page.tab.goto(page.address)
    page.tab.wait_for_selector("#set-list button")
    assert "opened-by-path-12345678" in page.text("#unused")
    page.tab.get_by_role("button", name=re.compile("Video 20% A_1")).click()
    page.settle()
    assert "frame_00005" in page.text("#notes")
    page.tab.evaluate("location.hash = 'verified'")
    page.tab.wait_for_function("labeler.set.id === 'verified'")
    page.settle()
    assert not page.tab.locator("#notes").is_visible()
