"""Local status page for staff: one page, a few buttons, no internet needed.

    GET  /             the page
    GET  /osc          every OSC address in and out, with its last value
    GET  /api/osc      the same as JSON
    GET  /diagram      the engine's state diagram, current state highlighted live; its command
                       tags send POST /api/engine/<command> after a confirm on the page
    GET  /heart        heart rate: raw PPG, the estimator's window and autocorrelation, history
                       (heart_rate.enabled, muse_direct)
    GET  /api/heart?since=<seq>&session=<n>&state=<k>   new PPG samples since seq, the live
                       reading, and the latest attempt with the history (null when still k)
    POST /api/heart/channel  {"channel": "red"}   estimate from another channel (null: the
                       config's) until the headset changes; for testing
    GET  /eeg          EEG: live traces, quality, spectrum, bands, blinks (eeg.enabled, muse_direct)
    GET  /api/eeg?since=<seq>&session=<n>&state=<k>   new samples since seq, and the
                       latest EEG state (null when it is still state k)
    POST /api/eeg/electrode  {"electrode": "TP9", "enabled": false}   leave an electrode out (or back in)
    GET  /api/engine   the engine's state, calibration and "put down" numbers (JSON)
    POST /api/engine/<command>  {"args": [...]} (optional): the engine command
                       /cmd/<command> args, exactly as TouchDesigner would send it:
         recalibrate     calibrate now (visitor looks at the middle screen); from
                         active this ends the visitor's session
         handover        end the visitor's session: the headset changes hands (in_hands)
         idle            the headset is off (on its stand)
         reset           re-centre yaw (visitor faces the middle)
         auto_calibrate  {"args": [1]} calibrate on pickup, [0] wait for TouchDesigner
         shake_recentre  {"args": [1]} a head shake re-centres yaw, [0] off (default)
    GET  /api/status   the headset manager's snapshot, or {"managed": false}
    POST /api/select   {"label": "B"}   use headset B (staff then lift it)
    POST /api/release  stop using the current headset
    POST /api/reconnect
    GET  /api/version  {"version": "0.12.3"}: neurocinema.__version__ of this engine
    GET  /api/notify   staff alerts (ntfy): on or off, server, topic, queued, last result
    POST /api/notify/test  {"message": "..."}   send a test message (1-500 characters;
                       409 when [notify] is off, 429 if the last test was under 5 s ago)

The headset routes need source.kind = "muse_direct". Runs on its own thread;
commands are queued to the main loop. The pages show the engine's version in
their top bar: VERSION_MARK in the HTML is replaced when the page is loaded.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .app import PAGE_COMMANDS, PageLink
from .eeg import EegFeed
from .headsets import HeadsetManager
from .heartrate import HeartFeed
from .notify import Notifier
from .oscwatch import OscWatch

log = logging.getLogger(__name__)

MAX_BODY = 4096  # a 500-character test message, in UTF-8 and JSON escapes
TEST_MAX_CHARS = 500
TEST_EVERY_S = 5.0
VERSION_MARK = b"{{NC_VERSION}}"


def _page(static, name: str) -> bytes:
    return static.joinpath(name).read_bytes().replace(VERSION_MARK, __version__.encode())


class StatusPage:
    def __init__(self, manager: HeadsetManager | None, host: str, port: int, engine: PageLink | None = None,
                 osc: OscWatch | None = None, eeg: EegFeed | None = None, notify: Notifier | None = None,
                 heart: HeartFeed | None = None):
        self.manager = manager
        static = files("neurocinema").joinpath("static")
        page = _page(static, "status.html")
        osc_page = _page(static, "osc.html")
        eeg_page = _page(static, "eeg.html")
        diagram_page = _page(static, "diagram.html")
        heart_page = _page(static, "heart.html")
        handler = _make_handler(manager, engine, page, osc, osc_page, eeg, eeg_page, notify, diagram_page,
                                heart, heart_page)
        self.server = ThreadingHTTPServer((host, port), handler)
        self.server.daemon_threads = True
        self.address = f"http://{host}:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, name="status-page", daemon=True)

    def start(self) -> None:
        self._thread.start()
        log.info("status page on %s", self.address)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_handler(manager: HeadsetManager | None, engine: PageLink | None, page: bytes,
                  osc: OscWatch | None = None, osc_page: bytes = b"", eeg: EegFeed | None = None,
                  eeg_page: bytes = b"", notify: Notifier | None = None, diagram_page: bytes = b"",
                  heart: HeartFeed | None = None, heart_page: bytes = b""):
    last_test = [float("-inf")]  # monotonic time of the last test message
    test_lock = threading.Lock()

    def notify_test(body) -> tuple[int, dict]:
        if notify is None or not notify.enabled:
            return 409, {"error": "notify is off"}
        if not notify.wants("test"):
            return 409, {"error": "test messages are off ([notify.messages] test = false)"}
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, str) or not message.strip():
            return 400, {"error": "empty message"}
        if len(message) > TEST_MAX_CHARS:
            return 400, {"error": f"longer than {TEST_MAX_CHARS} characters"}
        with test_lock:
            now = time.monotonic()
            if now - last_test[0] < TEST_EVERY_S:
                return 429, {"error": f"wait {TEST_EVERY_S - (now - last_test[0]):.0f} s between tests"}
            last_test[0] = now
        notify.test(message.strip())
        return 200, {"ok": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the engine log clean
            log.debug("%s " + fmt, self.address_string(), *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            url = urlsplit(self.path)
            feed = {"/api/eeg": eeg, "/api/heart": heart}.get(url.path)
            if feed is not None:
                query = parse_qs(url.query)
                try:
                    since = int(query.get("since", ["-1"])[0])
                    session = int(query["session"][0]) if "session" in query else None
                    state_seq = int(query["state"][0]) if "state" in query else None
                except ValueError:
                    self._json(400, {"error": "since, session and state must be integers"})
                    return
                self._json(200, feed.since(since, session, state_seq))
            elif self.path in ("/heart", "/heart/") and heart is not None:
                self._send(200, heart_page, "text/html; charset=utf-8")
            elif self.path in ("/eeg", "/eeg/") and eeg is not None:
                self._send(200, eeg_page, "text/html; charset=utf-8")
            elif self.path in ("/diagram", "/diagram/") and diagram_page:
                self._send(200, diagram_page, "text/html; charset=utf-8")
            elif self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(200, {**manager.snapshot(), "managed": True} if manager else {"managed": False})
            elif self.path in ("/osc", "/osc/") and osc is not None:
                self._send(200, osc_page, "text/html; charset=utf-8")
            elif self.path == "/api/osc" and osc is not None:
                self._json(200, osc.snapshot())
            elif self.path == "/api/engine" and engine is not None:
                self._json(200, engine.status())
            elif self.path == "/api/version":
                self._json(200, {"version": __version__})
            elif self.path == "/api/notify" and notify is not None:
                self._json(200, notify.status())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._json(413, {"error": "too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json(400, {"error": "bad json"})
                return
            if self.path == "/api/eeg/electrode" and eeg is not None:
                if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
                    self._json(400, {"error": "expected {\"electrode\": \"TP9\", \"enabled\": true|false}"})
                    return
                try:
                    disabled = eeg.set_enabled(body.get("electrode"), body["enabled"])
                except ValueError as e:
                    self._json(400, {"error": str(e)})
                    return
                self._json(200, {"ok": True, "disabled": list(disabled)})
                return
            if self.path == "/api/heart/channel" and heart is not None:
                channel = body.get("channel", "missing") if isinstance(body, dict) else "missing"
                try:
                    heart.set_channel(channel)
                except ValueError:
                    self._json(400, {"error": "expected {\"channel\": \"ambient\" | \"infrared\" | \"red\" | null}"})
                    return
                self._json(200, {"ok": True, "channel": channel})
                return
            if self.path == "/api/notify/test" and notify is not None:
                self._json(*notify_test(body))
                return
            command = self.path.removeprefix("/api/engine/")
            if engine is not None and command != self.path and command in PAGE_COMMANDS:
                args = body.get("args", []) if isinstance(body, dict) else []
                try:
                    engine.submit(command, *(args if isinstance(args, list) else [args]))
                except ValueError as e:
                    self._json(400, {"error": str(e)})
                    return
                self._json(200, {"ok": True})
                return
            if manager is None:
                self._json(404, {"error": "not found"})
                return
            if self.path == "/api/select":
                label = body.get("label") if isinstance(body, dict) else None
                if label not in {h["label"] for h in manager.snapshot().get("headsets", [])}:
                    self._json(400, {"error": "unknown headset"})
                    return
                manager.submit("select", label)
            elif self.path == "/api/release":
                manager.submit("release")
            elif self.path == "/api/reconnect":
                manager.submit("reconnect")
            else:
                self._json(404, {"error": "not found"})
                return
            self._json(200, {"ok": True})

    return Handler
