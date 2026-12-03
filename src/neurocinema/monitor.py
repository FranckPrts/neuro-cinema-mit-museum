"""`nc-monitor`: print what the engine sends, without TouchDesigner.

Discrete messages (state, target, events, errors) are printed as lines;
continuous ones (pose, aim, progress, status, EEG) are folded into one live
status line. The EEG signal addresses (/nc/eeg/tp9 ...) show as their rate;
/nc/eeg/blink prints a line per blink.
"""

from __future__ import annotations

import argparse
import sys
import time

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

from .room import WALL_INDEX

EEG_BANDS = ("delta", "theta", "alpha", "beta", "gamma")
EEG_SIGNALS = ("eeg/tp9", "eeg/af7", "eeg/af8", "eeg/tp10", "eeg/aux")
QUALITY = {0: "off", 1: "bad", 2: "ok", 3: "good", -1: "--"}
CONTINUOUS = ("pose", "aimTile", "aimUv", "progress/calibration", "progress/dwell", "progress/putdown",
              "progress/recentre", "progress/hold", "status", "status/stream", "heartbeat",
              *(f"eeg/{b}" for b in EEG_BANDS))
# Re-sent every second by the snapshot; only print them when they change
# (the ages in state/target and state/selected are left out of the comparison).
SNAPSHOT = ("state", "phase", "state/target", "state/selected", "setup")
AGED = ("state/target", "state/selected")
# /aimTile tile -> name.
WALLS = tuple(sorted(WALL_INDEX, key=WALL_INDEX.get))


class Monitor:
    def __init__(self, prefix: str, raw: bool):
        self.prefix = prefix.rstrip("/") + "/"
        self.raw = raw
        self.tty = sys.stdout.isatty()
        self.live: dict[str, tuple] = {}
        self.last: dict[str, tuple] = {}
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
            key = args[:1] if name in AGED else args
            if self.last.get(name) == key:
                return
            self.last[name] = key
        self._line(f"{name:<14} {' '.join(map(str, args))}")

    def _line(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        if self.tty:
            sys.stdout.write("\r\x1b[2K")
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
        if "pose" in self.live:
            y, p, r = self.live["pose"]
            parts.append(f"yaw {y:+6.1f}  pitch {p:+6.1f}  roll {r:+5.1f}")
        if "aimUv" in self.live:
            tile = self.live.get("aimTile", (-1,))[0]
            u, v = self.live["aimUv"][:2]
            name = WALLS[int(tile)] if 0 <= int(tile) < len(WALLS) else "off"
            parts.append(f"{name} u {float(u):.2f} v {float(v):.2f}")
        for prog in ("calibration", "dwell", "putdown", "recentre", "hold"):
            d = float(self.live.get(f"progress/{prog}", (0.0,))[0])
            if d > 0:
                parts.append(f"{prog} " + "#" * int(d * 10) + "." * (10 - int(d * 10)))
        if "status" in self.live:
            c, age, rate, motion = self.live["status"]
            parts.append(f"{'link ok' if c else 'NO LINK'} {rate:4.1f} Hz age {age} ms motion {motion}")
        if "status/stream" in self.live:
            st, fails = self.live["status/stream"]
            parts.append(f"muselsl {st} ({fails} fail)")
        if any(f"eeg/{b}" in self.live for b in EEG_BANDS):
            vals = [float(self.live.get(f"eeg/{b}", (-1.0,))[0]) for b in EEG_BANDS]
            parts.append("eeg " + " ".join(f"{b[0]} {'--' if v < 0 else f'{v:.2f}'}"
                                           for b, v in zip(EEG_BANDS, vals)))
        if "eeg/quality" in self.live:
            parts.append("quality " + " ".join(QUALITY.get(int(v), "?") for v in self.live["eeg/quality"]))
        if self.signal_rates:
            parts.append("signal " + " ".join(f"{k[4:]} {v:.0f}/s" for k, v in sorted(self.signal_rates.items())))
        sys.stdout.write("\r\x1b[2K" + "  |  ".join(parts))
        sys.stdout.flush()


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
