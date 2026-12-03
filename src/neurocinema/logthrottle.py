"""Keeps a repeating fault from filling the log.

An error that comes back with every Bluetooth packet or every scan would
otherwise rewrite the whole rotated log within minutes, and take the history
of what led to it along. `LogThrottle` sits on the log handlers:

- A warning or error that repeats: a traceback is written in full once, any
  other identical line three times; after that, one line every 10 minutes with
  the number held back. After 10 quiet minutes it counts as new again.
  Tracebacks are the same fault when raised at the same place with the same
  exception type, whatever the message says (asyncio puts the packet's bytes
  in it).
- Any one log statement: at most 30 lines a minute.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType


@dataclass
class _Fault:
    seen: float
    written: float = 0.0
    shown: int = 0
    held: int = 0


@dataclass
class _Site:
    since: float
    shown: int = 0
    held: int = 0


class LogThrottle(logging.Filter):
    """One instance for all handlers: they then write the same lines."""

    REPEAT_EVERY_S = 600.0
    TRACEBACKS_SHOWN = 1
    LINES_SHOWN = 3
    SITE_WINDOW_S = 60.0
    SITE_LINES = 30
    MAX_FAULTS = 500

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock
        self._lock = threading.Lock()
        self._faults: dict[tuple, _Fault] = {}
        self._sites: dict[tuple, _Site] = {}

    def filter(self, record: logging.LogRecord) -> bool:
        verdict = getattr(record, "_throttle_pass", None)
        if verdict is None:  # decided once per record, by the first handler
            try:
                with self._lock:
                    verdict = self._decide(record, self.clock())
            except Exception:  # noqa: BLE001 - never lose a line, or break the caller
                verdict = True
            record._throttle_pass = verdict
        return verdict

    def _decide(self, record: logging.LogRecord, now: float) -> bool:
        site = (record.pathname, record.lineno)
        notes = []
        if record.levelno >= logging.WARNING:
            exc = record.exc_info if record.exc_info and record.exc_info[0] else None
            if exc:
                key = (*site, exc[0], _raised_at(exc[2]))
                limit = self.TRACEBACKS_SHOWN
            else:
                key = (*site, record.getMessage())
                limit = self.LINES_SHOWN
            fault = self._fault(key, now)
            if fault.shown < limit:
                fault.shown += 1
                if fault.held:
                    notes.append(f"{fault.held} earlier repeats not shown")
            elif now - fault.written < self.REPEAT_EVERY_S:
                fault.held += 1
                return False
            else:  # still going: one line, without the traceback
                if exc:
                    record.msg = f"{_first_line(record.getMessage())} ({exc[0].__name__}: {_first_line(exc[1])})"
                    record.args, record.exc_info, record.exc_text = (), None, None
                notes.append(f"still repeating, {fault.held} not shown in the last "
                             f"{(now - fault.written) / 60:.0f} min")
            fault.written, fault.held = now, 0

        window = self._sites.get(site)
        if window is None or now - window.since >= self.SITE_WINDOW_S:
            if window is not None and window.held:
                notes.append(f"{window.held} more lines from here not shown")
            window = self._sites[site] = _Site(now)
        if window.shown >= self.SITE_LINES:
            window.held += 1
            return False
        window.shown += 1
        if notes:
            record.msg, record.args = f"{record.getMessage()} [{'; '.join(notes)}]", ()
        return True

    def _fault(self, key: tuple, now: float) -> _Fault:
        fault = self._faults.get(key)
        if fault is None:
            if len(self._faults) >= self.MAX_FAULTS:  # forget the longest unseen half
                old = sorted(self._faults, key=lambda k: self._faults[k].seen)
                for k in old[: self.MAX_FAULTS // 2]:
                    del self._faults[k]
            fault = self._faults[key] = _Fault(now)
        elif now - fault.seen >= self.REPEAT_EVERY_S:  # back after a quiet spell: show it again
            fault.shown = 0
        fault.seen = now
        return fault


def _raised_at(tb: TracebackType | None) -> tuple | None:
    if tb is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame.f_code.co_filename, tb.tb_lineno


def _first_line(value: object) -> str:
    lines = str(value).splitlines()
    return lines[0][:200] if lines else ""
