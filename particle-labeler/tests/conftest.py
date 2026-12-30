"""A small data folder laid out like the real one."""

import threading
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from PIL import Image
from playwright.sync_api import sync_playwright

from particle_labeler.server import start
from particle_labeler.session import Session
from particle_labeler.sets import Registry

WIDTH, HEIGHT = 320, 220


def spread_labels(count, box=(40, 40)):
    """YOLO lines for ``count`` particles spread over a 3200x2200 frame, some past the edges."""
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(-5, 3205, count), rng.uniform(-5, 2205, count)
    size = f"{box[0] / 3200:.6f} {box[1] / 2200:.6f}"
    return "".join(f"0 {x / 3200:.6f} {y / 2200:.6f} {size}\n" for x, y in zip(xs, ys))


def picture(particles, faint=()):
    """A 16-bit frame with a bright disc for each particle, and a dim one for each faint one."""
    pixels = np.random.default_rng(3).integers(950, 1050, (HEIGHT, WIDTH), dtype=np.uint16)
    ys, xs = np.mgrid[:HEIGHT, :WIDTH]
    for light, places in ((3000, particles), (200, faint)):
        for x, y in places:
            pixels[np.hypot(xs - x, ys - y) <= 9] += light
    return pixels


def write_png(path: Path, shape=(HEIGHT, WIDTH), seed=0):
    """A random 8-bit grey image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 200, shape, dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return pixels


@pytest.fixture
def data(tmp_path):
    """Config file, one training video of 4 frames, and one verified video of 3 frames."""
    dataset = tmp_path / "raw" / "high" / "Video 20% A_1_MMStack_Default.ome_dataset"
    for number in range(4):
        write_png(dataset / "images" / f"frame_{number * 5:05d}.png", seed=number)
    labels = dataset / "labels"
    labels.mkdir()
    size = f"{40 / WIDTH:.6f} {40 / HEIGHT:.6f}"
    particles = [(50, 60), (100, 60), (150, 60), (200, 160)]
    text = "".join(f"0 {x / WIDTH:.6f} {y / HEIGHT:.6f} {size}\n" for x, y in particles)
    for number in range(3):  # the fourth frame has no label file
        (labels / f"frame_{number * 5:05d}.txt").write_text(text if number < 2 else "")

    verified = tmp_path / "verified"
    verified.mkdir()
    pages = [
        picture([(50, 60)], faint=[(100, 0)]),
        picture([(30, 40)]),
        picture([(70, 80), (250, 40), (250, 160)], faint=[(170, 80), (60, 150)]),
    ]
    tifffile.imwrite(verified / "video one.tif", np.stack(pages), photometric="minisblack")
    rows = ["0,50.0,60.0", "0,100.0,0.0", "1,30.5,40.25", "2,70.0,80.0", "2,170.0,80.0"]
    rows += ["2,250.0,40.0", "2,250.0,160.0", "2,60.0,150.0"]
    (verified / "truth.csv").write_text("frame,x,y\n" + "\n".join(rows) + "\n")

    config = tmp_path / "tool" / "label_sets.yaml"
    config.parent.mkdir()
    entry = {
        "id": "verified",
        "name": "Verified video",
        "video": "../verified/video*.tif",
        "labels": "../verified/truth.csv",
    }
    settings = {
        "corrections_dir": "../corrections",
        "box_size_px": 40,
        "verified": [entry],
        "training": ["../raw"],
    }
    config.write_text(yaml.safe_dump(settings))
    return tmp_path


@pytest.fixture
def registry(data):
    """The sets of the small data folder."""
    return Registry(data / "tool" / "label_sets.yaml")


@pytest.fixture
def training(registry):
    """The training video, open."""
    return Session(registry.specs["Video-20-A-1"])


@pytest.fixture
def verified(registry):
    """The verified video, open."""
    return Session(registry.specs["verified"])


@pytest.fixture
def labels_dir(data):
    """The training video's source label folder."""
    return next(data.glob("raw/*/*_dataset/labels"))


def do(session, index, kind, **arguments):
    """Make one edit with the session's current version."""
    return session.act(index, session.version, {"type": kind, **arguments})


def positions(session, index):
    """{label id: (x, y)} of a frame as it is on disk now."""
    return {key: (b.x, b.y) for key, b in session.load(index).frame.labels.items()}


class Page:
    """The tool in a real browser, with helpers in image pixels."""

    def __init__(self, tab, address):
        self.tab = tab
        self.address = address

    def open(self, place):
        """Open "set/frame" and wait until it is shown."""
        self.tab.goto(f"{self.address}/#{place}")
        self.settle()
        return self

    def settle(self):
        """Wait until nothing is loading or being saved, and the screen shows it."""
        self.tab.wait_for_function(
            "window.labeler?.frame && !labeler.opening && !labeler.loading && !labeler.saving"
            " && !labeler.drag"
        )
        self.drawn()

    def drawn(self):
        """Wait until the screen shows the page's state, which is drawn just before a refresh."""
        self.tab.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")

    def state(self, code):
        """A value from the page's state, such as ``state("index")``."""
        return self.tab.evaluate(f"(state => state.{code})(labeler)")

    def labels(self):
        """{label id: [x, y, width, height]} as the page holds them."""
        return {row[0]: row[1:] for row in self.state("frame.labels")}

    def at(self, x, y):
        """Where an image position is in the browser window."""
        box = self.tab.locator("#canvas").bounding_box()
        view = self.state("view")
        return box["x"] + view["x"] + x * view["scale"], box["y"] + view["y"] + y * view["scale"]

    def click(self, x, y, **options):
        """Click on an image position."""
        self.tab.mouse.click(*self.at(x, y), **options)
        self.settle()

    def drag(self, start, end, shift=False, button="left"):
        """Drag from one image position to another."""
        first, last = self.at(*start), self.at(*end)
        if shift:
            self.tab.keyboard.down("Shift")
        self.tab.mouse.move(*first)
        self.tab.mouse.down(button=button)
        self.tab.mouse.move(*last, steps=4)
        self.tab.mouse.up(button=button)
        if shift:
            self.tab.keyboard.up("Shift")
        self.settle()

    def key(self, keys):
        """Press a key and wait for what it does."""
        self.tab.keyboard.press(keys)
        self.settle()

    def text(self, selector):
        """The text shown in an element."""
        return self.tab.locator(selector).inner_text()


@pytest.fixture(scope="session")
def browser():
    """One headless browser for all page tests."""
    with sync_playwright() as playwright:
        running = playwright.chromium.launch()
        yield running
        running.close()


@pytest.fixture
def running(registry):
    """A running tool: call ``stop`` and ``start`` to restart it on the same port."""

    class Running:
        def start(self, port=0):
            self.server = start(registry, port)
            self.port = self.server.server_port
            threading.Thread(target=self.server.serve_forever, daemon=True).start()

        def stop(self):
            self.server.shutdown()
            self.server.server_close()

    tool = Running()
    tool.start()
    yield tool
    tool.stop()


@pytest.fixture
def new_page(running, browser):
    """Makes tabs of the running tool. A script error in any of them fails the test."""
    # The tests' own scripts need to get past the page's security policy.
    context = browser.new_context(viewport={"width": 1366, "height": 768}, bypass_csp=True)
    errors = []

    def make():
        tab = context.new_page()
        tab.set_default_timeout(10_000)
        tab.on("pageerror", lambda error: errors.append(str(error)))
        return Page(tab, f"http://localhost:{running.port}")

    yield make
    context.close()
    assert errors == []


@pytest.fixture
def page(new_page):
    """The training video's first frame, open in the browser."""
    return new_page().open("Video-20-A-1/frame_00000")
