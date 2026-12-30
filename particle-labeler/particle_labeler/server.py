"""The local web server behind the page. It owns no labels itself: sessions do."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException
from werkzeug.serving import WSGIRequestHandler, make_server

from particle_labeler.errors import ConflictError, LabelerError
from particle_labeler.session import Session
from particle_labeler.sets import Registry, problem_with

HOST = "127.0.0.1"  # this PC only
WEB = Path(__file__).parent / "web"


class Sessions:
    """The sets opened so far. Each keeps its undo history until the tool closes."""

    def __init__(self, registry: Registry):
        self.registry = registry
        self._open: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> Session | None:
        """The session of the set called ``name``, opened on first use. ``None`` if unknown."""
        if name not in self.registry.specs:
            return None
        with self._lock:
            if name not in self._open:
                self._open[name] = Session(self.registry.specs[name])
            return self._open[name]


def _refuse(message: str, status: int):
    return jsonify(error=message), status


def _from_this_page() -> bool:
    """Whether a request comes from the tool's own page, not from another website."""
    names = {HOST, "localhost"}
    if urlsplit(f"//{request.host}").hostname not in names:
        return False
    origin = request.headers.get("Origin")
    return origin is None or origin == f"http://{request.host}"


def create_app(registry: Registry) -> Flask:
    """The web app serving the sets in ``registry``."""
    app = Flask(__name__, static_folder=str(WEB), static_url_path="/web")
    app.json.sort_keys = False
    sessions = Sessions(registry)

    @app.before_request
    def guard():
        if not _from_this_page():
            return _refuse("Only the particle labeler's own page may use this address.", 403)
        # Another website can't send JSON here without the browser asking first.
        if request.method != "GET" and not isinstance(request.get_json(silent=True), dict):
            return _refuse("The request must be a JSON object.", 400)
        return None

    @app.after_request
    def headers(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(ConflictError)
    def conflict(exc):
        return _refuse(str(exc), 409)

    @app.errorhandler(LabelerError)
    def refused(exc):
        return _refuse(str(exc), 422)

    @app.errorhandler(OSError)
    def disk(exc):
        return _refuse(f"The disk refused: {exc}", 500)

    @app.errorhandler(HTTPException)
    def http(exc):
        return _refuse(exc.description, exc.code)

    @app.get("/")
    def page():
        return app.send_static_file("index.html")

    @app.get("/api/sets")
    def list_sets():
        sets = [
            {
                "id": s.id,
                "name": s.name,
                "kind": s.kind,
                "testing_only": s.testing_only,
                "problem": problem_with(s),
                "folder": str(s.folder.resolve()),
            }
            for s in registry.specs.values()
        ]
        return jsonify(sets=sets, unused=[str(path) for path in registry.unused_corrections()])

    def with_session(name: str) -> Session:
        session = sessions.get(name)
        if session is None:
            raise LabelerError("There is no such label set.")
        return session

    def frame_answer(session: Session, index: int, **extra):
        answer = session.describe(index)
        answer["crops"] = session.crops.listing(answer["name"])
        return jsonify({**answer, **extra})

    @app.get("/api/sets/<name>")
    def overview(name):
        return jsonify(with_session(name).overview())

    @app.get("/api/sets/<name>/frames/<int:index>")
    def frame(name, index):
        return frame_answer(with_session(name), index)

    @app.get("/api/sets/<name>/frames/<int:index>/pixels")
    def pixels(name, index):
        session = with_session(name)
        values = session.read_pixels(index)
        response = Response(
            values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes(),
            mimetype="application/octet-stream",
        )
        response.headers["X-Width"] = values.shape[1]
        response.headers["X-Height"] = values.shape[0]
        response.headers["X-Bits"] = 8 * np.dtype(values.dtype).itemsize
        return response

    @app.post("/api/sets/<name>/frames/<int:index>/act")
    def act(name, index):
        body = request.get_json()
        action = body.get("action")
        if not isinstance(action, dict):
            return _refuse("The request names no edit.", 400)
        return jsonify(with_session(name).act(index, body.get("version"), action))

    @app.post("/api/sets/<name>/<any(undo, redo):step>")
    def undo(name, step):
        session = with_session(name)
        index = getattr(session, step)(request.get_json().get("version"))
        if index is None:
            return jsonify(frame=None)
        return frame_answer(session, index)

    @app.post("/api/sets/<name>/frames/<int:index>/resolve")
    def resolve(name, index):
        body = request.get_json()
        if not isinstance(body.get("keep"), bool):
            return _refuse("Say whether to keep the corrections.", 400)
        session = with_session(name)
        session.resolve(index, body.get("version"), body["keep"])
        return frame_answer(session, index)

    @app.post("/api/sets/<name>/frames/<int:index>/crops")
    def save_crop(name, index):
        body = request.get_json()
        session = with_session(name)
        square = (body.get("x"), body.get("y"), body.get("side"))
        file = session.save_crop(index, body.get("version"), *square)
        return frame_answer(session, index, saved=file)

    @app.delete("/api/sets/<name>/frames/<int:index>/crops")
    def delete_crop(name, index):
        session = with_session(name)
        body = request.get_json()
        session.delete_crop(index, body.get("version"), body.get("file"))
        return frame_answer(session, index)

    @app.post("/api/sets/<name>/frames/<int:index>/crops/<any(undo, redo):step>")
    def undo_crop(name, index, step):
        session = with_session(name)
        file = session.step_crops(step, request.get_json().get("version"))
        return frame_answer(session, index, stepped=file)

    return app


class _QuietHandler(WSGIRequestHandler):
    """Prints nothing for each request, so the address stays visible in the terminal."""

    def log_request(self, code="-", size="-"):
        """Ignore it."""


def start(registry: Registry, port: int):
    """A server ready to run on ``port``, or on a free port if that one is taken."""
    app = create_app(registry)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    try:
        return make_server(HOST, port, app, threaded=True, request_handler=_QuietHandler)
    except (OSError, SystemExit):  # werkzeug exits when a port is taken
        print(f"Port {port} is in use, so another one was chosen.", file=sys.stderr)
        return make_server(HOST, 0, app, threaded=True, request_handler=_QuietHandler)
