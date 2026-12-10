"""Last value of every OSC address the engine sends and receives, for the /osc page.

The engine's OSC output, its command port and the camera port each call
`OscWatch.record()`; the status page serves `snapshot()` at /api/osc. Known
addresses (the OSC reference in the README) are listed from the start, so one
that never arrived shows as "never" instead of being missing.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

RATE_WINDOW_S = 3.0
# Arrival times kept per address, for the rate. At 128 Hz and above (EEG signal) this
# covers less than RATE_WINDOW_S; the rate is then taken over what is kept.
TIMES_KEPT = 256

EEG_ELECTRODES = ("tp9", "af7", "af8", "tp10")
EEG_BANDS = ("delta", "theta", "alpha", "beta", "gamma")
EEG_VERDICTS = {0: "off", 1: "bad", 2: "ok", 3: "good"}
# The EEG signal: nothing to send while /worn is -1 (no data), whatever the
# switch; 0.0 once, then quiet.
SIGNAL = frozenset(("/eeg/aux", *(f"/eeg/{el}" for el in EEG_ELECTRODES)))
# What the engine stops sending while /worn is 0 (on its stand) or -1 (no
# data), with osc.mute_when_not_worn: shown as "not worn" instead of stale.
MUTED_WHEN_NOT_WORN = SIGNAL | frozenset((
    "/heart", "/eeg/blink", "/eeg/bands",
    *(f"/eeg/bands/{el}" for el in EEG_ELECTRODES),
    *(f"/eeg/bands/{el}/db" for el in EEG_ELECTRODES),
    *(f"/eeg/{band}" for band in EEG_BANDS),
))
STALE_S = 2.0  # the page shows a row as live up to this age
# Gating notes. By default everything streams whatever /worn says.
STAND = "on its stand (/worn 0) noise: gate on /worn"
MUTED = "osc.mute_when_not_worn: {} once, then nothing, while /worn is 0 or -1"
SIGNAL_NOTE = f"{STAND}; /worn -1: 0.0 once, then nothing; " + MUTED.format("0.0")
BANDS_NOTE = ("all 0 = unknown; on its stand they look like real data (sum to 1): gate on /worn and "
              "/eeg/quality; " + MUTED.format("0"))

# (address after the prefix, argument names, what it is). Argument names label
# the values on the page; extra values are shown unlabelled.
OUT = "out"
CMD = "cmd"
CAM = "cam"

CATALOG: dict[str, list[tuple[str, list[str], str]]] = {
    OUT: [
        ("/engineHeartbeat", ["uptime_s"], "1 Hz, always; engine alive (not the heart rate)"),
        ("/status", ["connected", "packet_age_ms", "rate_hz", "motion_dps"], "2 Hz"),
        ("/headset", ["label", "battery_pct", "minutes_left", "phase", "alert"], "2 Hz, muse_direct"),
        ("/worn", ["worn", "reason"],
         "on change + every second: -1 no data, 0 on its stand, 1 on a head, 2 in hands"),
        ("/heart", ["bpm", "quality", "age_s", "moving"],
         "2 Hz, muse_direct + heart_rate; age_s -1 = unknown: bpm is then the placeholder (heart_rate.unknown_bpm, 60) (also with no data); "
         + MUTED.format("bpm 60, age_s -1")),
        *((f"/eeg/{el}", ["uV"], "64 Hz (eeg.raw_decimate), muse_direct + eeg; " + SIGNAL_NOTE)
          for el in EEG_ELECTRODES),
        ("/eeg/aux", ["uV"], "64 Hz, eeg.aux = true only; " + SIGNAL_NOTE),
        ("/eeg/quality", list(EEG_ELECTRODES), "4 Hz; 0 off, 1 bad, 2 ok, 3 good, -1 = no headset (or switched off on /eeg)"),
        *((f"/eeg/bands/{el}", list(EEG_BANDS), "4 Hz, relative 0..1; " + BANDS_NOTE)
          for el in EEG_ELECTRODES),
        *((f"/eeg/bands/{el}/db", list(EEG_BANDS), "4 Hz, absolute dB; " + BANDS_NOTE)
          for el in EEG_ELECTRODES),
        ("/eeg/bands", list(EEG_BANDS),
         "4 Hz, relative, mean of ok/good electrodes (all when none is); all 0 = unknown (no data, filling); " + MUTED.format("0")),
        *((f"/eeg/{band}", ["relative"], "4 Hz, head average; all five 0 = unknown (no data, filling); "
           + MUTED.format("0"))
          for band in EEG_BANDS),
        ("/eeg/blink", ["amplitude_uv"], "each detected blink, eeg.blink.enabled; only meaningful while /worn is 1 "
         "(handling can fake one); none while muted (osc.mute_when_not_worn)"),
        ("/eeg/status", ["streaming", "rate_hz", "packet_age_ms", "good_count", "moving", "label"], "2 Hz"),
        ("/state", ["state"], "on change + every second: disconnected idle in_hands calibrating active"),
        ("/phase", ["phase"], "on change + every second"),
        ("/auto_calibrate", ["on"], "on change + every second: 1 = calibrate on pickup, 0 = wait for TouchDesigner"),
        ("/state/target", ["surface"], "on change + every second; -1 = none"),
        ("/progress/calibration", ["progress"], "30 Hz, 0 unless calibrating"),
        ("/progress/dwell", ["progress"], "30 Hz, time on the target / min_dwell_s, held at 1; 0 unless active"),
        ("/progress/putdown", ["progress"], "30 Hz, 0 unless still as the stand (active or in_hands)"),
        ("/pose", ["yaw", "pitch", "roll"], "30 Hz whenever connected; calibrated only while /state is active"),
        ("/aimTile", ["tile"], "30 Hz whenever connected; calibrated only while /state is active"),
        ("/aimUv", ["u", "v"], "30 Hz whenever connected; calibrated only while /state is active"),
        ("/event", ["name"], "events"),
        ("/calib/imu", ["backend", "bias_source", "bias_dps", "since_s", "yaw_corrected_deg", "clipped"],
         "every 5 s"),
        ("/calib/room", ["from_room", "room_hash", "left", "middle", "right", "lo", "l|m", "m|r", "hi"],
         "every 5 s"),
        ("/setup", ["name", "left_lo", "left_hi", "mid_lo", "mid_hi", "right_lo", "right_hi",
                    "left_c", "mid_c", "right_c", "split_pitch", "max_pitch", "areas"], "every second"),
        ("/pong", [], "reply to /cmd/ping"),
        ("/cam/state", ["state"], "camera, on change + every second"),
        ("/cam/state/target", ["surface", "age_s"], "camera, on change + every second"),
        ("/cam/state/selected", ["surface", "age_s"], "camera dwell selection"),
        ("/cam/progress/dwell", ["progress"], "camera, every frame"),
        ("/cam/pose", ["yaw", "pitch", "roll"], "camera, every frame"),
        ("/cam/aimTile", ["tile"], "camera, every frame"),
        ("/cam/aimUv", ["u", "v"], "camera, every frame"),
        ("/cam/event", ["name"], "camera events"),
        ("/cam/calib", ["x", "y", "z", "aim_x", "aim_y", "aim_z", "bearing", "tilt", "eye_height",
                        "split", "pitch_offset"], "camera, every 5 s"),
    ],
    CMD: [
        ("/cmd/start", [], "start calibration (from active: ends the session)"),
        ("/cmd/recalibrate", [], "start calibration (from active: ends the session)"),
        ("/cmd/handover", [], "end the session: active -> in_hands"),
        ("/cmd/auto_calibrate", ["on"], "1 = calibrate on pickup, 0 = wait for /cmd/recalibrate"),
        ("/cmd/reset", [], "zero yaw"),
        ("/cmd/idle", [], "back to attract mode"),
        ("/cmd/phase", ["phase"], "choosing | watching"),
        ("/cmd/restart_stream", [], "reconnect the current headset"),
        ("/cmd/ping", [], "replies /pong"),
        ("/cmd/snapshot", [], "re-send state, phase, target, setup"),
        ("/cmd/setup", ["name"], "switch selection setup"),
    ],
    CAM: [
        ("/cam/heartbeat", [], "from the camera bench"),
        ("/cam/state", ["state"], "from the camera bench"),
        ("/cam/target", ["column", "row"], "from the camera bench"),
        ("/cam/selected", ["column", "row"], "from the camera bench"),
        ("/cam/dwell", ["dwell"], "from the camera bench"),
        ("/cam/pose", ["yaw", "pitch", "roll"], "from the camera bench"),
        ("/cam/event", ["name"], "from the camera bench"),
        ("/cam/calib", ["x", "y", "z", "aim_x", "aim_y", "aim_z", "bearing", "tilt", "eye_height",
                        "split", "pitch_offset"], "from the camera bench"),
    ],
}


# Value health: what a message *says*, separate from how recently it arrived.
BAD = "bad"
WARN = "warn"


def _num(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def health(suffix: str, args: tuple) -> dict | None:
    """{"level": "bad"|"warn", "why": str, "args": [indexes]} when the values report
    a problem, else None. `suffix` is the address after the prefix (e.g. "/status")."""
    a = list(args)
    issues: list[tuple[str, str, int]] = []  # (level, why, arg index)

    def at(i: int) -> object:
        return a[i] if i < len(a) else None

    def unknown(i: int, what: str) -> None:
        if _num(at(i)) == -1:
            issues.append((WARN, f"{what} unknown", i))

    if suffix == "/status":
        if _num(at(0)) == 0:
            issues.append((BAD, "headset not connected", 0))
        if _num(at(1)) == -1:
            issues.append((WARN, "no packet ever received", 1))
    elif suffix == "/headset":
        phase, alert = at(3), at(4)
        if phase == "no_headset":
            issues.append((BAD, "no headset in use", 3))
        elif phase == "reconnecting":
            issues.append((BAD, "headset lost, reconnecting", 3))
        elif phase in ("connecting", "confirming"):
            issues.append((WARN, f"headset {phase}", 3))
        if alert == "offline":
            issues.append((BAD, "offline", 4))
        elif alert == "swap_soon":
            issues.append((WARN, "swap soon", 4))
        if phase != "no_headset":
            unknown(1, "battery")
            unknown(2, "time left")
    elif suffix == "/heart":
        unknown(2, "heart rate")  # age_s -1: the bpm is the placeholder (heart_rate.unknown_bpm)
        if _num(at(3)) == 1:
            issues.append((WARN, "head moving, paused", 3))
    elif suffix == "/eeg/quality":
        verdicts = [_num(at(i)) for i in range(len(EEG_ELECTRODES))]
        if all(v == -1 for v in verdicts):
            issues.append((BAD, "no headset", 0))
        for i, v in enumerate(verdicts):
            if v in (0, 1):
                issues.append((WARN, f"{EEG_ELECTRODES[i].upper()} {EEG_VERDICTS[int(v)]}", i))
            elif v == -1 and not all(x == -1 for x in verdicts):
                issues.append((WARN, f"{EEG_ELECTRODES[i].upper()} not used (switched off on /eeg)", i))
    elif suffix == "/eeg/status":
        if _num(at(0)) == 0:
            issues.append((BAD, "no EEG arriving", 0))
        elif (_num(at(3)) or 0) < len(EEG_ELECTRODES):
            issues.append((WARN, f"{int(_num(at(3)) or 0)} of {len(EEG_ELECTRODES)} electrodes ok", 3))
        if _num(at(4)) == 1:
            issues.append((WARN, "head moving", 4))
    elif suffix.startswith("/eeg/bands") or suffix.removeprefix("/eeg/") in EEG_BANDS:
        if a and all(_num(v) == 0 for v in a):  # unknown bands are all 0 (a known row sums to 1)
            issues.append((WARN, "EEG " + suffix.removeprefix("/eeg/") + " unknown", 0))
    elif suffix == "/state":
        if at(0) == "disconnected":
            issues.append((BAD, "disconnected", 0))
    elif suffix == "/calib/imu":
        if _num(at(3)) == -1:
            issues.append((WARN, "not calibrated", 3))
        if (_num(at(5)) or 0) > 0:
            issues.append((WARN, "gyro clipped since calibration", 5))
    elif suffix == "/cam/event":
        if at(0) == "camera_lost":
            issues.append((BAD, "camera lost", 0))

    if not issues:
        return None
    level = BAD if any(lv == BAD for lv, _, _ in issues) else WARN
    return {"level": level, "why": ", ".join(w for _, w, _ in issues), "args": sorted({i for _, _, i in issues})}


@dataclass
class _Entry:
    args_names: list[str]
    note: str
    known: bool
    count: int = 0
    last: tuple = ()
    last_t: float | None = None
    times: deque = field(default_factory=lambda: deque(maxlen=TIMES_KEPT))


def _plain(v: object) -> object:
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    return str(v)


class OscWatch:
    """Thread-safe: OSC threads record, the status page thread reads."""

    def __init__(self, prefix: str = "/nc", ports: dict[str, str] | None = None,
                 clock: Callable[[], float] = time.monotonic, mute_when_not_worn: bool = False):
        self.prefix = prefix.rstrip("/")
        self.mute_when_not_worn = mute_when_not_worn
        self.ports = ports or {}
        self.clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, _Entry]] = {d: {} for d in CATALOG}
        for direction, rows in CATALOG.items():
            for suffix, names, note in rows:
                self._entries[direction][self.prefix + suffix] = _Entry(names, note, known=True)

    def record(self, direction: str, address: str, args: tuple) -> None:
        now = self.clock()
        with self._lock:
            entries = self._entries.setdefault(direction, {})
            e = entries.get(address)
            if e is None:
                e = entries[address] = _Entry([], "", known=False)
            e.count += 1
            e.last = args
            e.last_t = now
            e.times.append(now)

    def snapshot(self) -> dict:
        now = self.clock()
        out = {}
        with self._lock:
            worn = self._entries.get(OUT, {}).get(self.prefix + "/worn")
            worn_value = _num(worn.last[0]) if worn is not None and worn.count > 0 and worn.last else None
            # Quiet on purpose: everything muted while not worn (osc.mute_when_not_worn),
            # else only the signal while there is no data.
            if worn_value in (0, -1) and self.mute_when_not_worn:
                quiet = MUTED_WHEN_NOT_WORN
            elif worn_value == -1:
                quiet = SIGNAL
            else:
                quiet = frozenset()
            for direction, entries in self._entries.items():
                rows = []
                for address, e in entries.items():
                    recent = [t for t in e.times if now - t <= RATE_WINDOW_S]
                    window = RATE_WINDOW_S
                    if len(recent) == TIMES_KEPT:  # faster than we keep: rate over what is kept
                        window = max(now - recent[0], 1e-3)
                    suffix = address[len(self.prefix):] if address.startswith(self.prefix + "/") else address
                    # Gone quiet because the headset is not worn (or no data), not because
                    # something broke; its last value (0.0, -1) is the "not worn" one: no warning.
                    paused = (direction == OUT and suffix in quiet
                              and e.last_t is not None and now - e.last_t > STALE_S)
                    rows.append({
                        "address": address,
                        "args": [_plain(a) for a in e.last],
                        "names": e.args_names,
                        "note": e.note,
                        "known": e.known,
                        "count": e.count,
                        "age_s": None if e.last_t is None else round(now - e.last_t, 2),
                        "rate_hz": round(len(recent) / window, 1),
                        "health": health(suffix, e.last) if direction == OUT and e.count and not paused else None,
                        "paused": paused,
                    })
                out[direction] = {"port": self.ports.get(direction, ""), "rows": rows}
        return out
