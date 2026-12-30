import socket

import numpy as np
import pytest

from particle_labeler import server

FRAME = "/api/sets/Video-20-A-1/frames/0"


@pytest.fixture
def client(registry):
    return server.create_app(registry).test_client()


def act(client, version, action, frame=FRAME, **kwargs):
    return client.post(f"{frame}/act", json={"version": version, "action": action}, **kwargs)


def test_sets_frames_labels_and_pixels_come_back(client, registry):
    assert [s["problem"] for s in client.get("/api/sets").json["sets"]] == [None, None]
    assert len(client.get("/api/sets/verified").json["frames"]) == 3
    assert len(client.get(FRAME).json["labels"]) == 4
    answer = client.get("/api/sets/verified/frames/2/pixels")
    assert (answer.headers["X-Width"], answer.headers["X-Height"]) == ("320", "220")
    assert answer.headers["X-Bits"] == "16"
    values = np.frombuffer(answer.data, "<u2").reshape(220, 320)
    video = server.Session(registry.specs["verified"])
    assert (values == video.set.frames.read(2)).all()


def test_edits_return_the_new_labels_and_version(client):
    version = client.get(FRAME).json["version"]
    answer = act(client, version, {"type": "add", "x": 250, "y": 100})
    assert answer.status_code == 200
    assert answer.json["version"] != version
    assert len(answer.json["labels"]) == 5 and answer.json["can_undo"]
    undone = client.post("/api/sets/Video-20-A-1/undo", json={"version": answer.json["version"]})
    assert undone.json["frame"] == 0 and len(undone.json["labels"]) == 4


def test_a_stale_version_is_a_conflict_and_saves_nothing(client):
    version = client.get(FRAME).json["version"]
    act(client, version, {"type": "delete", "ids": [0]})
    assert act(client, version, {"type": "delete", "ids": [1]}).status_code == 409
    assert len(client.get(FRAME).json["labels"]) == 3


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://example.com"},
        {"Origin": "http://localhost:1"},
        {"Origin": "null"},
        {"Host": "example.com"},
        {"Host": "example.com:80"},
    ],
)
def test_other_websites_can_neither_read_nor_edit(client, headers):
    version = client.get(FRAME).json["version"]
    assert client.get(FRAME, headers=headers).status_code == 403
    answer = act(client, version, {"type": "delete", "ids": [0]}, headers=headers)
    assert answer.status_code == 403
    assert client.get(FRAME).json["version"] == version


def test_a_browser_asking_for_another_website_is_told_no(client):
    asks = {"Origin": "https://example.com", "Access-Control-Request-Method": "POST"}
    answer = client.options(f"{FRAME}/act", headers=asks)
    assert answer.status_code == 403
    assert "Access-Control-Allow-Origin" not in answer.headers


def test_every_answer_limits_what_a_browser_does_with_it(client):
    for address in ("/", FRAME, "/nothing-here"):
        headers = client.get(address).headers
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"], address
        assert headers["X-Content-Type-Options"] == "nosniff", address


def test_a_plain_form_post_is_refused(client):
    assert client.post(f"{FRAME}/act", data="{}", content_type="text/plain").status_code == 400
    assert client.post(f"{FRAME}/act", json=[1]).status_code == 400
    assert client.post(f"{FRAME}/act", json={"version": "x"}).status_code == 400


@pytest.mark.parametrize(
    "address",
    [
        "/api/sets/none",
        "/api/sets/..%2f..%2fraw",
        "/api/sets/Video-20-A-1/frames/4",
        "/api/sets/Video-20-A-1/frames/-1",
        "/api/sets/Video-20-A-1/frames/4/pixels",
        "/web/../server.py",
    ],
)
def test_unknown_sets_frames_and_files_are_refused(client, address):
    assert client.get(address).status_code in (404, 422)


def test_a_damaged_frame_says_why_and_refuses_edits(client, labels_dir):
    (labels_dir / "frame_00000.txt").write_text("0 broken\n")
    answer = client.get(FRAME)
    assert answer.status_code == 200 and "damaged at line 1" in answer.json["error"]
    refused = act(client, answer.json["version"], {"type": "add", "x": 5, "y": 5})
    assert refused.status_code == 422 and "damaged" in refused.json["error"]


def test_a_failed_save_is_reported(client, monkeypatch):
    version = client.get(FRAME).json["version"]

    def fail(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr("particle_labeler.store.atomic_write", fail)
    answer = act(client, version, {"type": "delete", "ids": [0]})
    assert answer.status_code == 500 and "No space left" in answer.json["error"]
    monkeypatch.undo()
    assert len(client.get(FRAME).json["labels"]) == 4


def test_crops_are_saved_listed_deleted_and_undone(client):
    version = {"version": client.get(FRAME).json["version"]}
    square = {"x": 10, "y": 10, "side": 40}
    saved = client.post(f"{FRAME}/crops", json={**square, **version}).json
    assert [c["file"] for c in saved["crops"]] == [saved["saved"]]
    assert len(client.get(FRAME).json["crops"]) == 1
    gone = client.delete(f"{FRAME}/crops", json={"file": saved["saved"], **version}).json
    assert gone["crops"] == []
    assert len(client.post(f"{FRAME}/crops/undo", json=version).json["crops"]) == 1
    # A page from before a restart may show another picture than the one that would be cut.
    assert client.post(f"{FRAME}/crops", json={**square, "version": "x.0"}).status_code == 409
    assert client.post(f"{FRAME}/crops/undo", json={}).status_code == 409


@pytest.mark.parametrize("number", ["1" + "0" * 400, "NaN", "Infinity", "true", '"5"'])
def test_numbers_that_are_none_are_refused(client, number):
    version = client.get(FRAME).json["version"]
    body = f'{{"version": "{version}", "action": {{"type": "add", "x": {number}, "y": 5}}}}'
    answer = client.post(f"{FRAME}/act", data=body, content_type="application/json")
    assert answer.status_code == 422 and "must be a number" in answer.json["error"]


def test_a_busy_port_is_replaced_by_a_free_one(registry, capsys):
    with socket.create_server(("127.0.0.1", 0)) as busy:
        port = busy.getsockname()[1]
        running = server.start(registry, port)
    try:
        assert running.server_port != port and running.host == "127.0.0.1"
        assert "in use" in capsys.readouterr().err
    finally:
        running.server_close()
