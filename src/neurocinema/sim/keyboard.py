"""Drive the virtual head from the keyboard (macOS, Linux and Windows terminals)."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..ble import FakeDriver
    from ..engine import Engine
    from ..sources.sim import SimSource

HELP = """\
simulator keys:
  arrows / a d w x   turn left/right, look up/down
  1 2 3              face left / middle / right column (active setup's centres)
  s                  next selection setup
  t b                look up / down (top / bottom half with targets.areas = "split")
  0                  look straight ahead (calibration pose)
  o                  take headset off / put it on (also: pick it up to confirm)
  c                  drop / restore the Bluetooth connection (out of range)
  k                  calibrate now (as TouchDesigner's /cmd/recalibrate)
  v                  hand over (as /cmd/handover: the session ends, in_hands)
  r                  zero yaw (as /cmd/reset)
  h                  head shake (re-centres when shake re-centre is on)
  ?                  this help
  q                  quit
"""


class KeyReader:
    """Non-blocking single-key reads. Returns names like 'a', 'up', 'left'."""

    def __init__(self) -> None:
        self._old = None
        if os.name != "nt" and sys.stdin.isatty():
            import termios
            import tty

            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())

    def read(self) -> list[str]:
        if os.name == "nt":
            return self._read_windows()
        return self._read_posix()

    def _read_posix(self) -> list[str]:
        import select

        keys: list[str] = []
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = os.read(sys.stdin.fileno(), 1).decode(errors="ignore")
            if ch == "\x1b":
                seq = os.read(sys.stdin.fileno(), 2).decode(errors="ignore")
                keys.append({"[A": "up", "[B": "down", "[C": "right", "[D": "left"}.get(seq, "esc"))
            elif ch:
                keys.append(ch)
        return keys

    def _read_windows(self) -> list[str]:
        import msvcrt

        keys: list[str] = []
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                keys.append({"H": "up", "P": "down", "M": "right", "K": "left"}.get(code, "?"))
            else:
                keys.append(ch)
        return keys

    def close(self) -> None:
        if self._old is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)
            self._old = None


HEADSETS_HINT = """\
simulated headsets: choose one on the status page, then press o to pick it up
(that confirms it, as staff lifting a real one). Keys act on the headset in use.
"""

# Keys that need a connected headset to act on.
HEAD_KEYS = frozenset(("left", "right", "up", "down", "a", "d", "w", "x", "1", "2", "3",
                       "t", "b", "0", "h", "o"))


class SimKeyboard:
    """An App hook: reads keys each loop and moves the virtual head.

    `source` is the simulator source (`--sim`, one head, always there) or the
    fake Bluetooth driver (`--sim-headsets`), whose head is the connected
    headset's and None while no headset is connected.
    """

    COLUMN_KEYS = {"1": "left", "2": "middle", "3": "right"}

    def __init__(self, source: SimSource | FakeDriver, engine: Engine, quit_: Callable[[], None],
                 hint: str = ""):
        self.source = source
        self.engine = engine
        self.quit = quit_
        self.reader = KeyReader()
        print(HELP + hint, file=sys.stderr)

    @property
    def head(self):
        return self.source.head

    def __call__(self, now: float) -> None:
        for key in self.reader.read():
            self._handle(key, now)

    def _say(self, text: str) -> None:
        print(f"[sim] {text}", file=sys.stderr)

    def _handle(self, key: str, now: float) -> None:
        if key in HEAD_KEYS and self.head is None:
            self._say("no headset connected: choose one on the status page")
            return
        with getattr(self.source, "lock", None) or nullcontext():
            self._handle_locked(key, now)

    def _handle_locked(self, key: str, now: float) -> None:
        h = self.head
        if key in ("left", "a"):
            h.look(yaw=h.target_yaw - 10)
        elif key in ("right", "d"):
            h.look(yaw=h.target_yaw + 10)
        elif key in ("up", "w"):
            h.look(pitch=h.target_pitch + 6)
        elif key in ("down", "x"):
            h.look(pitch=h.target_pitch - 6)
        elif key in self.COLUMN_KEYS:
            h.look(yaw=self.engine.targets.column_centre(self.COLUMN_KEYS[key]))
        elif key == "s":
            names = list(self.engine.setups)
            i = names.index(self.engine.setup_name) if self.engine.setup_name in names else -1
            self.engine.command("setup", (names[(i + 1) % len(names)],), now)
            self._say(f"setup {self.engine.setup_name}: {self.engine.targets.setup.describe()}")
            return
        elif key == "t":
            h.look(pitch=12)
        elif key == "b":
            h.look(pitch=-12)
        elif key == "0":
            h.look(yaw=0, pitch=0)
        elif key == "h":
            h.shake(now)
            on = self.engine.shake_recentre
            self._say("head shake" + ("" if on else " (shake re-centre is off: status page to switch it on)"))
            return
        elif key == "o":
            h.set_worn(not h.worn, now)
            self._say("headset on" if h.worn else "headset off")
            return
        elif key == "c":
            if h is None and self.source.streaming:
                self._say("no headset connected")
                return
            self.source.streaming = not self.source.streaming
            self._say("connection restored" if self.source.streaming else "connection dropped")
            return
        elif key in ("k", "v", "r"):
            name = {"k": "recalibrate", "v": "handover", "r": "reset"}[key]
            self.engine.command(name, (), now)
            self._say(f"{name}: {self.engine.state.value}")
            return
        elif key == "?":
            print(HELP, file=sys.stderr)
            return
        elif key == "q":
            self.quit()
            return
        else:
            return
        self._say(f"looking at yaw {h.target_yaw:+.0f}, pitch {h.target_pitch:+.0f}")

    def close(self) -> None:
        self.reader.close()
