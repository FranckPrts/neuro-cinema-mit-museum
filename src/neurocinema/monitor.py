"""`nc-monitor`: print what the engine sends, without TouchDesigner.

Discrete messages (state, target, events, errors) are printed as lines;
continuous ones (pose, aim, progress, status, heart rate, EEG) are folded into
a live status at the bottom (one line, more if the window is narrow). Messages the engine repeats (state, headset,
calibration) are printed only when they change. The EEG signal addresses
(/nc/eeg/tp9 ...) show as their rate; /nc/eeg/blink prints a line per blink.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

from .room import WALL_INDEX

EEG_BANDS = ("delta", "theta", "alpha", "beta", "gamma")
EEG_SIGNALS = ("eeg/tp9", "eeg/af7", "eeg/af8", "eeg/tp10", "eeg/aux")
QUALITY = {0: "off", 1: "bad", 2: "ok", 3: "good", -1: "--"}
CONTINUOUS = ("pose", "aimTile", "aimUv", "progress/calibration", "progress/dwell", "progress/putdown",
              "status", "engineHeartbeat", "heart",
              *(f"eeg/{b}" for b in EEG_BANDS))
# Re-sent by the engine (every second or so); only print them when they change.
SNAPSHOT = ("state", "phase", "auto_calibrate", "worn", "state/target", "setup", "headset",
            "calib/imu", "calib/room")
# /worn values.
WORN_WORDS = {-1: "no data", 0: "not worn", 1: "on a head", 2: "in hands"}
# /worn 0 or -1: EEG and heart rate still stream by default (stand noise, or
# unknown with no data: signal 0.0, bands 0, heart 60 with age_s -1); with
# osc.mute_when_not_worn they send those once
# and stop. Either way they are not from a head: receivers gate on /worn.
NOT_WORN_NOTE = "EEG and heart rate not from a head (gate on /worn)"
# /aimTile tile -> name.
WALLS = tuple(sorted(WALL_INDEX, key=WALL_INDEX.get))


class Monitor:
    def __init__(self, prefix: str, raw: bool):
        self.prefix = prefix.rstrip("/") + "/"
        self.raw = raw
        self.tty = sys.stdout.isatty()
        self.live: dict[str, tuple] = {}
        self.last: dict[str, tuple] = {}
        self._calib_since = -1.0
        self._rows = 0  # terminal rows the live status takes
        self._last_draw = 0.0
        self._signal_counts: dict[str, int] = {}
        self._signal_since = time.monotonic()
        self.signal_rates: dict[str, float] = {}  # samples per second per EEG electrode

    def handle(self, address: str, *args: object) -> None:
        if self.raw:
            self._line(f"{address} {' '.join(map(str, args))}")
            return
        name = address[len(self.prefix):] if address.startswith(self.prefix) else address
        if name in EEG_SIGNALS:  # 256 a second each: counted, never printed
            self._signal_counts[name] = self._signal_counts.get(name, 0) + 1
            now = time.monotonic()
            if now - self._signal_since >= 1.0:
                self.signal_rates = {k: v / (now - self._signal_since) for k, v in self._signal_counts.items()}
                self._signal_counts, self._signal_since = {}, now
            self._draw()
            return
        if name in CONTINUOUS or (name.startswith("eeg/") and name != "eeg/blink"):
            self.live[name] = args
            self._draw()
            return
        if name in SNAPSHOT:
            if name in ("headset", "worn"):
                self.live[name] = args  # battery and time left, or "not worn", show in the live line
            key = self._change_key(name, args)
            if self.last.get(name) == key:
                self._draw()
                return
            self.last[name] = key
        if name == "worn" and args:
            w = int(float(args[0]))
            text = f"{w} {WORN_WORDS.get(w, '?')} ({' '.join(map(str, args[1:]))})"
            self._line(f"{name:<14} {text}" + (f": {NOT_WORN_NOTE}" if w in (-1, 0) else ""))
            return
        self._line(f"{name:<14} {' '.join(map(str, args))}")

    def _change_key(self, name: str, args: tuple) -> tuple:
        """The part of a repeated message that makes it worth printing again."""
        if name == "worn":
            return args[:1]  # not the worn reason
        if name == "headset" and len(args) >= 5:
            return args[0], args[3], args[4]  # label, phase, alert; not battery or time left
        if name == "calib/imu" and len(args) >= 6:
            backend, bias_source, _bias, since, _yaw, clipped = args[:6]
            since = float(since)
            restarted = since < self._calib_since  # calibrated again, or calibration cleared
            self._calib_since = since
            if restarted:
                self.last.pop(name, None)
            return backend, bias_source, since >= 0, clipped
        return args

    def _line(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        if self.tty:
            sys.stdout.write(self._erase())
            self._rows = 0
        print(f"{stamp}  {text}", flush=True)
        self._draw(force=True)

    def _draw(self, force: bool = False) -> None:
        if not self.tty:
            return
        now = time.monotonic()
        if not force and now - self._last_draw < 0.05:
            return
        self._last_draw = now
        parts = []
        worn = self.live.get("worn")
        unworn = bool(worn) and float(worn[0]) in (-1, 0)
        if unworn:  # EEG and heart rate below are stand noise, unknown (bands 0, heart age_s -1) or muted: say so
            parts.append(f"NOT WORN ({' '.join(map(str, worn[1:]))}): {NOT_WORN_NOTE}")
        if "pose" in self.live:
            y, p, r = self.live["pose"]
            parts.append(f"yaw {y:+6.1f}  pitch {p:+6.1f}  roll {r:+5.1f}")
        if "aimUv" in self.live:
            tile = self.live.get("aimTile", (-1,))[0]
            u, v = self.live["aimUv"][:2]
            name = WALLS[int(tile)] if 0 <= int(tile) < len(WALLS) else "off"
            parts.append(f"{name} u {float(u):.2f} v {float(v):.2f}")
        for prog in ("calibration", "dwell", "putdown"):
            d = float(self.live.get(f"progress/{prog}", (0.0,))[0])
            if d > 0:
                parts.append(f"{prog} " + "#" * int(d * 10) + "." * (10 - int(d * 10)))
        if "status" in self.live:
            c, age, rate, motion = self.live["status"]
            parts.append(f"{'link ok' if c else 'NO LINK'} {rate:4.1f} Hz age {age} ms motion {motion}")
        if "headset" in self.live and len(self.live["headset"]) >= 5 and self.live["headset"][0]:
            label, battery = self.live["headset"][:2]
            parts.append(f"headset {label} " + ("--" if float(battery) < 0 else f"{float(battery):.0f} %"))
        if "heart" in self.live:
            heart = self.live["heart"]
            bpm, age = float(heart[0]), float(heart[2]) if len(heart) > 2 else -1.0
            parts.append("heart " + ("--" if bpm < 0 or age < 0 else f"{bpm:.0f} bpm"))  # age_s -1: placeholder
        if any(f"eeg/{b}" in self.live for b in EEG_BANDS):
            vals = [float(self.live[f"eeg/{b}"][0]) if f"eeg/{b}" in self.live else None for b in EEG_BANDS]
            unknown = not any(vals)  # all 0 (or not received): nothing computed
            parts.append("eeg " + " ".join(f"{b[0]} {'--' if unknown or v is None else f'{v:.2f}'}"
                                           for b, v in zip(EEG_BANDS, vals)))
        if "eeg/quality" in self.live:
            parts.append("quality " + " ".join(QUALITY.get(int(v), "?") for v in self.live["eeg/quality"]))
        if self.signal_rates:
            parts.append("signal " + " ".join(f"{k[4:]} {v:.0f}/s" for k, v in sorted(self.signal_rates.items())))
        rows = _rows(parts, _terminal_width())
        sys.stdout.write(self._erase() + "\n".join(rows))
        self._rows = len(rows)
        sys.stdout.flush()

    def _erase(self) -> str:
        """Back to where the live status starts, and clear from there down."""
        up = f"\x1b[{self._rows - 1}A" if self._rows > 1 else ""
        return "\r" + up + "\x1b[J"


def _terminal_width() -> int | None:
    try:
        return os.get_terminal_size(sys.stdout.fileno()).columns
    except (OSError, ValueError):
        return None


def _rows(parts: list[str], width: int | None) -> list[str]:
    """The live status packed into rows narrower than the terminal. A line the
    terminal wraps by itself cannot be redrawn: it would scroll at 20 Hz."""
    if not width:
        return ["  |  ".join(parts)]
    rows: list[str] = []
    for part in parts:
        part = part[:width - 1]
        if rows and len(rows[-1]) + 5 + len(part) < width:
            rows[-1] += "  |  " + part
        else:
            rows.append(part)
    return rows or [""]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nc-monitor", description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7000, help="port the engine sends to (default 7000)")
    p.add_argument("--prefix", default="/nc")
    p.add_argument("--raw", action="store_true", help="print every message")
    args = p.parse_args(argv)

    mon = Monitor(args.prefix, args.raw)
    dispatcher = Dispatcher()
    dispatcher.set_default_handler(mon.handle)
    try:
        server = BlockingOSCUDPServer((args.host, args.port), dispatcher)
    except OSError as e:
        print(f"cannot listen on {args.host}:{args.port}: {e}\n"
              "If TouchDesigner already uses this port, add another destination in the "
              "config (osc.destinations) and pass --port.", file=sys.stderr)
        return 1
    print(f"listening on {args.host}:{args.port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
