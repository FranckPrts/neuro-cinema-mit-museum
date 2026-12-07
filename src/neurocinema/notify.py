"""Staff alerts through ntfy (https://ntfy.sh): phone and desktop notifications.

`Notifier` queues messages and sends them from its own daemon thread, so a
slow or absent network never touches the 200 Hz main loop. It sends:

- the headset manager's alert on each change (`check`, muse_direct only):
  swap soon, offline, and "all good again" once ok has held for 30 s;
- the engine's lifecycle: started, restarted after an unexpected stop (the
  marker file `run/engine.running` was still there), stopped;
- test messages from the status page.

Every message is listed once, in `MESSAGES` below: its text, ntfy priority,
tags and when it goes out. Each one can be switched off per machine in
`[notify.messages]` (config). The README's table is printed from `MESSAGES`
(`python -m neurocinema.notify`), and a test fails if the two drift apart.

Messages go through ntfy's JSON publishing (POST to the server root), which
carries any Unicode, unlike its header-based publishing (latin-1 only). A
failed message is retried with backoff (2, 4, 8 ... 60 s) for
`notify.retry_for_s`, then dropped. Off by default ([notify] enabled = false).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import NotifyConfig, repo_path

log = logging.getLogger(__name__)

QUEUE_MAX = 50
OK_HOLD_S = 30.0  # "all good again" only once ok has held this long (no flapping)
REPEAT_AFTER_S = 600.0  # the same alert is not sent again sooner than this
BACKOFF_FIRST_S = 2.0
BACKOFF_MAX_S = 60.0
MARKER = "run/engine.running"
MARKER_EVERY_S = 60.0
CHECK_EVERY_S = 1.0


@dataclass(frozen=True)
class Message:
    key: str  # also its on/off switch: [notify.messages] <key> = true | false
    text: str  # str.format() template
    priority: int  # ntfy: 1 min, 2 low, 3 default, 4 high, 5 max (urgent)
    tags: tuple[str, ...]  # ntfy tags; emoji names show as icons
    when: str  # for the README table
    title_suffix: str = ""  # after [notify] title


# THE list of staff alerts. Add a message here, a switch of the same name in
# config.NotifyMessagesConfig and config/installation.toml, then paste
# `python -m neurocinema.notify` into the README (tests/test_notify.py checks all three).
MESSAGES: dict[str, Message] = {m.key: m for m in (
    Message("swap_soon", "{headline}", 4, ("battery",),
            "headset alert turns `swap_soon` (battery or time left low); muse_direct only"),
    Message("offline", "{headline}", 5, ("warning",),
            "headset alert turns `offline` (no headset in use for a while); muse_direct only"),
    Message("all_good", "All good again: {headline}", 3, ("white_check_mark",),
            "back to `ok` for 30 s, after a swap_soon or offline that was sent"),
    Message("engine_started", "Engine v{version} started", 2, (),
            "the engine starts, after a clean stop last time"),
    Message("engine_restarted", "Engine v{version} restarted after an unexpected stop (last running {last_running})", 5,
            ("rotating_light",), "the engine starts and `run/engine.running` is still there (crash, "
                                 "power cut, killed)"),
    Message("engine_stopped", "Engine stopped", 3, (),
            "clean stop: Ctrl+C, Ctrl+Break, SIGTERM, `run/engine.stop`"),
    Message("engine_error", "Engine stopped after an error ({error})", 5, ("rotating_light",),
            "the main loop raised an error"),
    Message("test", "{text}", 3, ("speech_balloon",),
            "Send on the status page (off = the page cannot send tests)", title_suffix=" test"),
)}
PROBLEMS = ("swap_soon", "offline")  # headset alerts that "all_good" takes back

PRIORITY_NAMES = {1: "min", 2: "low", 3: "default", 4: "high", 5: "max"}


def messages_table() -> str:
    """The README's table of staff alerts, from MESSAGES."""
    rows = ["| `[notify.messages]` switch | Text | Sent when | Priority | Tags |",
            "| --- | --- | --- | --- | --- |"]
    for m in MESSAGES.values():
        text = f"`{m.text}`"  # {placeholders} filled when sent
        title = f" (title: `{{title}}{m.title_suffix}`)" if m.title_suffix else ""
        tags = ", ".join(f"`{t}`" for t in m.tags) or "none"
        rows.append(f"| `{m.key}` | {text}{title} | {m.when} | {m.priority} ({PRIORITY_NAMES[m.priority]}) "
                    f"| {tags} |")
    return "\n".join(rows)

Post = Callable[[str, bytes, dict, float], None]


def http_post(url: str, body: bytes, headers: dict, timeout: float) -> None:
    """POST with urllib; raises on a network error or HTTP >= 400."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace").strip()
        raise RuntimeError(f"HTTP {e.code} {e.reason}" + (f": {detail}" if detail else "")) from None


@dataclass
class _Message:
    payload: dict
    queued_at: float
    attempts: int = 0


class Notifier:
    def __init__(self, cfg: NotifyConfig, clock: Callable[[], float] = time.time, post: Post | None = None,
                 marker: Path | None = None):
        self.cfg = cfg
        self.enabled = cfg.enabled
        self.clock = clock
        self.post = post or http_post
        self.marker = marker if marker is not None else repo_path(MARKER)
        self._queue: deque[_Message] = deque()
        self._cond = threading.Condition()
        self._closing = False
        self._flush_until: float | None = None  # monotonic
        self._dropped_logged = False
        self._last: dict | None = None
        self._thread: threading.Thread | None = None
        # check(): the alert last seen, the last one actually sent, when each was sent
        self._seen: str | None = None
        self._announced: str | None = None
        self._sent_at: dict[str, float] = {}
        self._ok_since: float | None = None
        self._next_marker = 0.0

    # --- sending ---------------------------------------------------------------------------

    def send(self, message: str, *, title: str | None = None, priority: int = 3,
             tags: Iterable[str] = ()) -> None:
        if not self.enabled:
            return
        payload = {
            "topic": self.cfg.topic,
            "message": message,
            "title": title or self.cfg.title,
            "priority": priority,
            "tags": list(tags),
        }
        if self.cfg.status_url:
            payload["click"] = self.cfg.status_url
        with self._cond:
            if len(self._queue) >= QUEUE_MAX:
                old = self._queue.popleft()
                if not self._dropped_logged:
                    log.warning("ntfy: queue full (%d), dropping the oldest messages (first: %r)",
                                QUEUE_MAX, old.payload["message"][:80])
                    self._dropped_logged = True
            self._queue.append(_Message(payload, self.clock()))
            self._cond.notify()

    def wants(self, key: str) -> bool:
        """On, and this message not switched off in [notify.messages]."""
        return self.enabled and getattr(self.cfg.messages, key)

    def emit(self, key: str, **fields: str) -> bool:
        """Send the MESSAGES entry `key`, filled with `fields`. False when it is
        switched off (or notify is off)."""
        m = MESSAGES[key]
        if not self.wants(key):
            return False
        self.send(m.text.format(**fields), title=self.cfg.title + m.title_suffix, priority=m.priority,
                  tags=m.tags)
        return True

    def test(self, message: str) -> bool:
        return self.emit("test", text=message)

    def deliver_one(self) -> float | None:
        """Try the oldest queued message once. Returns None when it went out, was
        dropped or the queue is empty; else the seconds to wait before retrying."""
        with self._cond:
            if not self._queue:
                return None
            msg = self._queue[0]
        msg.attempts += 1
        url = self.cfg.server.rstrip("/") + "/"
        headers = {"Content-Type": "application/json"}
        if self.cfg.token:
            headers["Authorization"] = f"Bearer {self.cfg.token}"
        body = json.dumps(msg.payload, ensure_ascii=False).encode("utf-8")
        text = msg.payload["message"]
        try:
            self.post(url, body, headers, self.cfg.timeout_s)
        except Exception as e:  # noqa: BLE001 - any failure: retry, never crash the thread
            error = f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
            now = self.clock()
            give_up = now - msg.queued_at >= self.cfg.retry_for_s
            self._last = self._result(now, False, text, error, retrying=not give_up)
            if give_up:
                self._pop(msg)
                log.warning("ntfy: dropped a message after %.0f s of failures (%s): %r",
                            now - msg.queued_at, error, text[:80])
                return None
            # The same line each time, so LogThrottle (on the log handlers) holds repeats back.
            log.warning("ntfy: cannot reach %s (%s); retrying", self.cfg.server, error)
            return min(BACKOFF_MAX_S, BACKOFF_FIRST_S * 2 ** (msg.attempts - 1))
        self._pop(msg)
        self._last = self._result(self.clock(), True, text, None)
        with self._cond:
            self._dropped_logged = False
        return None

    def _pop(self, msg: _Message) -> None:
        with self._cond:
            if self._queue and self._queue[0] is msg:
                self._queue.popleft()

    def _result(self, at: float, ok: bool, message: str, error: str | None, retrying: bool = False) -> dict:
        return {"at": datetime.fromtimestamp(at).astimezone().isoformat(timespec="seconds"),
                "ok": ok, "message": message, "error": error, "retrying": retrying}

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closing:
                    self._cond.wait()
                if self._closing and (not self._queue or time.monotonic() >= self._flush_until):
                    return
            delay = self.deliver_one()
            if delay:
                with self._cond:
                    if self._closing:
                        delay = min(delay, max(0.0, self._flush_until - time.monotonic()))
                    self._cond.wait(delay)  # close() wakes it early

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        log.info("staff alerts: ntfy %s/%s", self.cfg.server.rstrip("/"), self.cfg.topic)
        self._thread = threading.Thread(target=self._run, name="ntfy", daemon=True)
        self._thread.start()

    def close(self, flush_s: float = 3.0) -> None:
        with self._cond:
            self._closing = True
            self._flush_until = time.monotonic() + flush_s
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(flush_s + 0.5)
            with self._cond:
                left = len(self._queue)
            if left:
                log.warning("ntfy: %d message(s) not sent before exit", left)

    def status(self) -> dict:
        with self._cond:
            pending = len(self._queue)
        return {
            "enabled": self.enabled,
            "server": self.cfg.server.rstrip("/"),
            "topic": self.cfg.topic,
            "pending": pending,
            "last": self._last,
            "messages": {key: bool(getattr(self.cfg.messages, key)) for key in MESSAGES},
        }

    # --- headset alerts --------------------------------------------------------------------

    def check(self, snapshot: dict) -> None:
        """The headset manager's snapshot: send on alert changes only."""
        alert = snapshot.get("alert")
        headline = snapshot.get("headline") or ""
        now = self.clock()
        first = self._seen is None
        self._seen = alert
        if alert in PROBLEMS:
            self._ok_since = None
            if alert == self._announced:
                return
            if now - self._sent_at.get(alert, float("-inf")) < REPEAT_AFTER_S:
                return  # flickering: already said within the last 10 min
            if self.emit(alert, headline=headline):  # switched off: nothing for all_good to take back
                self._sent_at[alert] = now
                self._announced = alert
        elif alert == "ok":
            if first or self._announced not in PROBLEMS:
                return  # nothing to take back
            if self._ok_since is None:
                self._ok_since = now
            elif now - self._ok_since >= OK_HOLD_S:
                self.emit("all_good", headline=headline)
                self._announced = "ok"
                self._ok_since = None

    # --- engine lifecycle ------------------------------------------------------------------

    def engine_started(self) -> None:
        if not self.enabled:
            return
        try:
            last = self.marker.stat().st_mtime
        except OSError:
            self.emit("engine_started", version=__version__)
        else:
            self.emit("engine_restarted", version=__version__,
                      last_running=datetime.fromtimestamp(last).strftime("%a %d %b %H:%M"))
        self.touch_marker(force=True)

    def touch_marker(self, force: bool = False) -> None:
        """(Re)write the marker; its mtime says when the engine was last alive.
        At most once a minute unless forced. Never raises."""
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now < self._next_marker:
            return
        self._next_marker = now + MARKER_EVERY_S
        try:
            self.marker.parent.mkdir(parents=True, exist_ok=True)
            self.marker.write_text(f"{os.getpid()}\n")
        except OSError as e:
            log.warning("ntfy: cannot write %s: %s", self.marker, e)

    def engine_stopped(self, error: BaseException | None = None, flush_s: float = 3.0) -> None:
        """Clean shutdown (or one after an error): say so, flush, delete the marker."""
        if error is None:
            self.emit("engine_stopped")
        else:
            self.emit("engine_error", error=f"{type(error).__name__}: {error}")
        if self.enabled:  # first: a stop script may force-kill us while we flush
            try:
                self.marker.unlink(missing_ok=True)
            except OSError as e:
                log.warning("ntfy: cannot delete %s: %s", self.marker, e)
        self.close(flush_s)

    def hook(self, snapshot: Callable[[], dict] | None = None) -> Callable[[float], None]:
        """An App hook: keeps the marker fresh and, given the headset manager's
        snapshot, checks it at most once a second. Never raises."""
        next_check = [0.0]

        def tick(_now: float) -> None:
            if not self.enabled:
                return
            try:
                self.touch_marker()
                mono = time.monotonic()
                if snapshot is not None and mono >= next_check[0]:
                    next_check[0] = mono + CHECK_EVERY_S
                    self.check(snapshot())
            except Exception:  # noqa: BLE001 - alerts must never stop the engine
                log.exception("ntfy: alert check failed")

        return tick


if __name__ == "__main__":  # print the README table
    print(messages_table())
