"""The main loop: source -> engine -> OSC, plus the camera relay, status, commands and supervision."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np

from . import __version__
from .ble import EEG_RATE_HZ
from .camera import CameraRelay
from .config import Config
from .eeg import (
    AUX,
    CHANNELS,
    OSC_NAMES,
    STALE_S,
    VERDICT_WORDS,
    EegFeed,
    EegProcessor,
    EegState,
)
from .engine import Engine, Output, State
from .heartrate import (
    ACCEPTED,
    MOVING,
    NO_DATA,
    SHORT,
    STALE,
    HeartFeed,
    HeartRate,
    HeartReading,
)
from .heartrate import CHANNELS as PPG_CHANNELS
from .osc import OscCommandServer
from .oscwatch import CMD, OscWatch
from .setups import SelectionSetup
from .sources.base import ImuSource

log = logging.getLogger(__name__)

LOOP_HZ = 200.0
# The EEG rate on /nc/eeg/status is measured over this much arrival time.
EEG_RATE_WINDOW_S = 2.0

# Engine commands the status page may send (see Engine.command). Each button is
# the OSC command of the same name, /<prefix>/cmd/<name> [args]: it goes through
# the same handler, with the same arguments, as one from TouchDesigner.
PAGE_COMMANDS = ("recalibrate", "handover", "idle", "reset", "auto_calibrate")
# Arguments a page command may carry: a few plain OSC values.
PAGE_MAX_ARGS = 4

# /worn values.
WORN_NO_DATA, WORN_OFF, WORN_ON, WORN_IN_HANDS = -1, 0, 1, 2
# In IN_HANDS, this many electrodes reading ok or good count as "on a head"
# (one alone can be a floating electrode that happens to read well).
WORN_EEG_MIN_GOOD = 2


def worn_verdict(state: State, connected: bool, pulse: bool | None, eeg_good: int | None,
                 awaiting_stand: bool = False) -> tuple[int, str]:
    """/worn worn reason: is the headset on a head?

    The engine state decides; in IN_HANDS (picked up, not calibrated) the
    pulse sensor or EEG contact tell a head from hands. `pulse` is the PPG's
    on-a-head check (None = no PPG or cannot tell yet), `eeg_good` the
    electrodes reading ok or good (None = no EEG).
    """
    if not connected or state == State.DISCONNECTED:
        return WORN_NO_DATA, "no data"
    if state == State.IDLE:
        return WORN_OFF, "waiting for its stand after a swap" if awaiting_stand else "on its stand"
    if state == State.IN_HANDS:
        if pulse:
            return WORN_ON, "pulse"
        if eeg_good is not None and eeg_good >= WORN_EEG_MIN_GOOD:
            return WORN_ON, "eeg contact"
        return WORN_IN_HANDS, "in hands"
    return WORN_ON, "calibrating" if state == State.CALIBRATING else "tracking"


# What the band addresses send when nothing can be computed (no data, window
# filling, flat line): 0, not -1, which receivers would take as a real value.
# A known relative row sums to 1, so all zeros is unmistakable.
BAND_UNKNOWN = 0.0


def _values(row, n: int, digits: int) -> list[float]:
    """n floats for the band addresses, BAND_UNKNOWN for unknown (None or not finite)."""
    if row is None:
        return [BAND_UNKNOWN] * n
    return [round(float(v), digits) if math.isfinite(v) else BAND_UNKNOWN for v in row]


class PageLink:
    """Between the status page's thread and the main loop: the engine's status
    goes out (copied a few times a second), staff commands come in."""

    def __init__(self):
        self._lock = threading.Lock()
        self._status: dict = {}
        self._commands: queue.SimpleQueue[tuple[str, tuple]] = queue.SimpleQueue()

    def publish(self, status: dict) -> None:
        with self._lock:
            self._status = status

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def submit(self, command: str, *args: object) -> None:
        if command not in PAGE_COMMANDS:
            raise ValueError(f"unknown engine command {command!r}")
        if len(args) > PAGE_MAX_ARGS or not all(
                isinstance(a, (str, int, float, bool)) for a in args):
            raise ValueError(f"bad arguments for {command!r}: {args!r}")
        self._commands.put((command, tuple(args)))

    def drain(self) -> list[tuple[str, tuple]]:
        out = []
        while True:
            try:
                out.append(self._commands.get_nowait())
            except queue.Empty:
                return out


class App:
    def __init__(
        self,
        cfg: Config,
        source: ImuSource,
        out: Output,
        commands: OscCommandServer | None = None,
        hooks: list[Callable[[float], None]] | None = None,
        setups: dict[str, SelectionSetup] | None = None,
        camera: CameraRelay | None = None,
        watch: OscWatch | None = None,
    ):
        self.cfg = cfg
        self.source = source
        self.out = out
        self.commands = commands
        self.camera = camera
        self.watch = watch  # the /osc page: status page presses show as their /cmd address
        self.hooks = hooks or []
        self.engine = Engine(cfg, out, setups)
        self.page = PageLink()
        self.p = cfg.osc.prefix
        self.stop_event = threading.Event()
        self._started = time.monotonic()
        self._next_status = 0.0
        self._next_heartbeat = 0.0
        # Heart rate from the headset PPG (muse_direct only: the source has poll_ppg).
        # The /heart page gets the raw PPG and every attempt through heart_feed.
        self.heart: HeartRate | None = None
        self.heart_feed: HeartFeed | None = None
        if cfg.heart_rate.enabled and hasattr(source, "poll_ppg"):
            self.heart = HeartRate(cfg.heart_rate)
            self.heart_feed = HeartFeed(self.heart.rate_hz)
        self._heart_headset: str | None = None
        self._heart_reading: HeartReading | None = None
        self._heart_attempts = 0
        self._heart_last_arrival: float | None = None
        self._heart_arrivals: deque[tuple[float, int]] = deque()  # (arrival, samples), last EEG_RATE_WINDOW_S
        self._next_heart_live = 0.0
        # EEG (muse_direct only: the source has poll_eeg): signal, quality,
        # bands and blinks on /nc/eeg/*, and the /eeg page. Never logged or
        # written anywhere.
        self.eeg: EegProcessor | None = None
        self.eeg_feed: EegFeed | None = None
        if cfg.eeg.enabled and hasattr(source, "poll_eeg"):
            self.eeg = EegProcessor(cfg.eeg)
            self.eeg_feed = EegFeed(cfg.eeg)
        self._eeg_headset: str | None = None
        self._eeg_state: EegState | None = None
        self._next_eeg: float | None = None
        self._eeg_last_arrival: float | None = None
        self._eeg_arrivals: deque[tuple[float, int]] = deque()  # (arrival, samples), last EEG_RATE_WINDOW_S
        self._eeg_blinks: deque[tuple[float, float, float]] = deque()  # (start, end, amplitude), last minute
        names = OSC_NAMES + ((AUX.lower(),) if cfg.eeg.aux else ())
        self._eeg_addresses = [f"{self.p}/eeg/{n}" for n in names]
        # /worn: (value, reason); None until the first loop. Everything streams
        # whatever /worn says, unless osc.mute_when_not_worn: then EEG and
        # /heart stay quiet while it is 0 or -1.
        self._worn: tuple[int, str] | None = None
        self._worn_was: int | None = None
        self._muted = False
        self._sessions_ended = self.engine.sessions_ended

    def run(self) -> None:
        log.info("engine v%s running (source=%s)", __version__, self.cfg.source.kind)
        self.out.send(f"{self.p}/event", "engine_started", __version__)
        if self.commands:
            self.commands.start()
        period = 1.0 / LOOP_HZ
        try:
            while not self.stop_event.is_set():
                started = time.monotonic()
                self.step()
                time.sleep(max(0.0, period - (time.monotonic() - started)))
        finally:
            self.shutdown()

    def step(self) -> None:
        source = self.source
        for sample in source.poll():
            self.engine.process(sample)
        now = source.now()
        connected = source.connected()
        if connected != self.engine.connected:
            self.engine.on_connection(connected, now, headset=source.headset_id() if connected else None)
        self._step_worn(connected)
        if self.heart:
            self._step_heart(now, connected)
        if self.eeg:
            self._step_eeg(now, connected)
        if self.commands:
            for name, args in self.commands.drain():
                self.handle_command(name, args, now)
        page_commands = self.page.drain()
        for name, args in page_commands:
            log.info("status page: /cmd/%s %s", name, " ".join(map(str, args)))
            if self.watch is not None:
                self.watch.record(CMD, f"{self.p}/cmd/{name}", args)
            self.handle_command(name, args, now)
        if self.camera:
            self.camera.poll(self.engine.phase.value)
        for hook in self.hooks:
            hook(now)
        self.engine.tick(now)
        self._emit_status(now)
        if page_commands:
            self.page.publish(self._page_status(now))  # show the result at once

    def _page_status(self, now: float) -> dict:
        """Engine status for the staff page, plus the PPG on-a-head check and EEG contact.

        `pulse`: "worn", "not_worn", "waiting" (not enough signal yet), or None
        when there is no PPG. Only this word goes to the page, never the heart rate.
        `eeg_contact`: {"TP9": "good" | "ok" | "bad" | "off" | "waiting", ...}
        per electrode, or None when EEG is off; `eeg_signal` the pooled SD
        behind each verdict, in microvolts, for tuning. The rest is on /eeg.
        """
        status = self.engine.status(now)
        pulse = None
        if self.heart is not None:
            worn = self._heart_reading.worn if self._heart_reading is not None else None
            pulse = "waiting" if worn is None else ("worn" if worn else "not_worn")
        status["pulse"] = pulse
        eeg_contact = eeg_signal = None
        if self.eeg is not None:
            r = self._eeg_state
            verdict = r.verdict if r is not None else (-1,) * len(CHANNELS)
            disabled = r.disabled if r is not None else (False,) * len(CHANNELS)
            eeg_contact = {c: "disabled" if off else VERDICT_WORDS[v] for c, v, off in zip(CHANNELS, verdict, disabled)}
            if r is not None:
                eeg_signal = {c: {"sd_uv": None if math.isnan(sd) else round(sd, 1)}
                              for c, sd in zip(CHANNELS, r.pooled_sd)}
        status["eeg_contact"] = eeg_contact
        status["eeg_signal"] = eeg_signal
        status["worn"] = self._worn_status()
        return status

    def _worn_status(self) -> dict | None:
        """/worn for the pages: value, reason, and whether EEG and /heart are muted."""
        if self._worn is None:
            return None
        return {"value": self._worn[0], "reason": self._worn[1], "muted": self._muted}

    def _step_worn(self, connected: bool) -> None:
        """Work out /worn; on a change send it, and mute or unmute EEG and
        /heart. A visitor's session that ended (idle, or handed over) clears
        the EEG and heart history: the next head starts afresh."""
        if self.engine.sessions_ended != self._sessions_ended:
            self._sessions_ended = self.engine.sessions_ended
            self._clear_body_history()
        pulse = self._heart_reading.worn if self.heart is not None and self._heart_reading is not None else None
        eeg_good = None
        if self.eeg is not None:
            eeg_good = self._eeg_state.good_count if self._eeg_state is not None else 0
        worn = worn_verdict(self.engine.state, connected, pulse, eeg_good,
                            awaiting_stand=self.engine.awaiting_stand)
        if worn == self._worn:
            return
        first = self._worn is None
        if first or worn[0] != self._worn[0]:
            log.info("worn %d (%s)", *worn)
        self._worn = worn
        self.out.send(f"{self.p}/worn", *worn)
        muted = self.cfg.osc.mute_when_not_worn and worn[0] in (WORN_NO_DATA, WORN_OFF)
        if muted and (first or not self._muted):
            self._send_unworn()
        elif not muted and worn[0] == WORN_NO_DATA and (first or self._worn_was != WORN_NO_DATA):
            self._send_disconnected()
        self._muted = muted
        self._worn_was = worn[0]

    def _send_unworn(self) -> None:
        """Once, as EEG and /heart go quiet: TouchDesigner's CHOPs keep the last
        value they got, so leave them on 0.0 (signal and bands) and the
        placeholder bpm with age_s -1 (heart rate unknown) rather than on
        whatever came last. /worn says what the flat line means."""
        p = self.p
        if self.eeg is not None:
            n_bands = len(self.eeg.band_names)
            disabled = self.eeg.disabled
            if self.cfg.eeg.send_raw:
                for r, address in enumerate(self._eeg_addresses):
                    if r >= len(CHANNELS) or not disabled[r]:
                        self.out.send(address, 0.0)
            for i, name in enumerate(OSC_NAMES):
                if not disabled[i]:
                    self.out.send(f"{p}/eeg/bands/{name}", *_values(None, n_bands, 4))
                    self.out.send(f"{p}/eeg/bands/{name}/db", *_values(None, n_bands, 2))
            self.out.send(f"{p}/eeg/bands", *_values(None, n_bands, 4))
            for band in self.eeg.band_names:
                self.out.send(f"{p}/eeg/{band}", BAND_UNKNOWN)
        if self.heart is not None:
            self.out.send(f"{p}/heart", self.cfg.heart_rate.unknown_bpm, 0.0, -1.0, 0)

    def _send_disconnected(self) -> None:
        """Once, as /worn goes to -1 with nothing muted: no samples arrive
        while disconnected, so leave the signal on 0.0 rather than frozen on
        the last real value. The bands (0) and /heart (placeholder bpm, age_s -1) carry on by
        themselves (their windows are cleared when the headset goes)."""
        if self.eeg is not None and self.cfg.eeg.send_raw:
            disabled = self.eeg.disabled
            for r, address in enumerate(self._eeg_addresses):
                if r >= len(CHANNELS) or not disabled[r]:
                    self.out.send(address, 0.0)

    def _clear_body_history(self) -> None:
        """Forget the EEG and pulse windows (a visitor's session ended)."""
        if self.heart is not None:
            self.heart.reset()
            self.heart_feed.reset()
            self._heart_reading = None
        if self.eeg is not None:
            self.eeg.reset()
            self.eeg_feed.reset()
            self._eeg_blinks.clear()
            self._eeg_state = None

    def _send_worn(self) -> None:
        if self._worn is not None:
            self.out.send(f"{self.p}/worn", *self._worn)

    def _step_heart(self, now: float, connected: bool) -> None:
        cfg = self.cfg.heart_rate
        feed = self.heart_feed
        headset = self.source.headset_id() if connected else None
        if headset != self._heart_headset:
            self._heart_headset = headset
            self.heart.reset()  # never mix two heads (or a gap) in one window
            feed.reset()
            feed.clear_channel()  # a channel switched on the page was for the last headset
            self._heart_arrivals.clear()
            self._heart_last_arrival = None
        switched = feed.channel()
        want = switched or cfg.channel
        if want != self.heart.channel:
            log.info("heart rate from the %s channel (%s)", want,
                     "switched on the /heart page" if switched else "config")
            self.heart.set_channel(want)
        motion = self.engine.fusion.stillness.gyro_range()
        gyro = -1.0 if motion is None else float(motion)
        readings = self.source.poll_ppg()
        if readings:
            self._heart_last_arrival = now
            self._heart_arrivals.append((now, len(readings)))
        while self._heart_arrivals and now - self._heart_arrivals[0][0] > EEG_RATE_WINDOW_S:
            self._heart_arrivals.popleft()
        for r in readings:
            self.heart.add(r.t, r.ambient, r.infrared, r.red)
            feed.push(r.t, r.ambient, r.infrared, r.red, gyro)
        self.heart.motion(now, motion)
        self._heart_reading = self.heart.update(now)
        if self.heart.attempts != self._heart_attempts:
            self._heart_attempts = self.heart.attempts
            a = self.heart.last_attempt
            feed.add_attempt(self._heart_history_entry(a))
            feed.publish(self._heart_page_state(a))
        if now >= self._next_heart_live:
            self._next_heart_live = now + 1.0 / HeartFeed.LIVE_HZ
            feed.publish_live(self._heart_live(now))

    def _heart_values(self, h: HeartReading) -> tuple:
        """/heart: bpm, quality, age_s, moving. Unknown: a placeholder bpm, never -1; age_s -1 marks it."""
        if h.bpm is None:
            return self.cfg.heart_rate.unknown_bpm, 0.0, -1.0, int(h.moving)
        age = -1.0 if h.age_s is None else round(h.age_s, 1)
        return round(h.bpm, 1), round(h.quality, 2), age, int(h.moving)

    @staticmethod
    def _pulse_word(worn: bool | None) -> str:
        return "waiting" if worn is None else ("worn" if worn else "not_worn")

    def _heart_history_entry(self, a) -> dict:
        h = self._heart_reading
        return {
            "t": round(a.t, 2),
            "outcome": a.outcome,
            "bpm": None if a.bpm is None else round(a.bpm, 1),
            "quality": round(a.quality, 3),
            "sent": None if h is None or h.bpm is None else round(h.bpm, 1),  # the heart rate reported after it
            "pulse": self._pulse_word(a.worn),
        }

    def _heart_page_state(self, a) -> dict:
        """The latest attempt in full, for the /heart page (once per attempt)."""
        cfg = self.cfg.heart_rate
        attempt = None
        if a is not None:
            an = a.analysis

            def r(x, digits):
                return [round(float(v), digits) for v in x]

            attempt = {
                "t": round(a.t, 3), "outcome": a.outcome, "channel": a.channel,
                "bpm": None if a.bpm is None else round(a.bpm, 1), "quality": round(a.quality, 3),
                "pulse": self._pulse_word(a.worn),
                "filtered": r(an.filtered, 1) if an is not None else None,
                "lags_s": r(an.lags_s, 4) if an is not None else None,
                "corr": r(an.corr, 3) if an is not None else None,
                "peak_lag_s": None if an is None or an.peak_lag_s is None else round(an.peak_lag_s, 4),
                "highest_lag_s": None if an is None or an.highest_lag_s is None else round(an.highest_lag_s, 4),
            }
        return {
            "channels": list(PPG_CHANNELS),
            "rate_hz": self.heart.rate_hz,
            "plot_s": HeartFeed.PLOT_S,
            "history_s": HeartFeed.HISTORY_S,
            "config": {"channel": cfg.channel, "window_s": cfg.window_s, "update_every_s": cfg.update_every_s,
                       "min_bpm": cfg.min_bpm, "max_bpm": cfg.max_bpm, "min_quality": cfg.min_quality,
                       "motion_dps": cfg.motion_dps, "hold_s": cfg.hold_s, "unknown_bpm": cfg.unknown_bpm},
            "attempt": attempt,
        }

    def _heart_live(self, now: float) -> dict:
        """The fast-changing part of the /heart page: link, reading, what /heart sends."""
        cfg = self.cfg.heart_rate
        h = self._heart_reading
        last = self._heart_last_arrival
        streaming = last is not None and now - last <= STALE_S
        samples = sum(k for _, k in list(self._heart_arrivals)[1:])
        span = self._heart_arrivals[-1][0] - self._heart_arrivals[0][0] if len(self._heart_arrivals) > 1 else 0.0
        rate = samples / span if streaming and span >= EEG_RATE_WINDOW_S / 2 else 0.0
        motion = self.engine.fusion.stillness.gyro_range()
        a = self.heart.last_attempt
        if h is None or not streaming:
            phase = "no_data"
        elif h.moving:
            phase = "paused"
        elif a is not None and a.outcome == ACCEPTED and h.age_s is not None and h.age_s < 1.5 * cfg.update_every_s:
            phase = "measuring"
        elif h.bpm is not None:
            phase = "held"
        elif a is None or a.outcome in (SHORT, NO_DATA, MOVING):
            phase = "filling"
        elif a.outcome == STALE:
            phase = "no_data"
        else:
            phase = "rejected"
        return {
            "now": round(now, 3),
            "address": f"{self.p}/heart",
            "label": self._heart_headset or "",
            "streaming": int(streaming),
            "rate_hz": round(rate, 1),
            "packet_age_ms": -1 if last is None else int((now - last) * 1000),
            "gyro_dps": None if motion is None else round(motion, 1),
            "moving": bool(h and h.moving),
            "resume_in_s": round(self.heart.resume_in(now), 1),
            "channel": self.heart.channel,
            "channel_switched": self.heart_feed.channel() is not None,
            "phase": phase,
            "bpm": None if h is None or h.bpm is None else round(h.bpm, 1),
            "quality": 0.0 if h is None else round(h.quality, 3),
            "age_s": None if h is None or h.age_s is None else round(h.age_s, 1),
            "osc": None if h is None else list(self._heart_values(h)),
            "osc_sent": h is not None and not self._muted,
            "pulse": None if h is None else self._pulse_word(h.worn),
            "worn": self._worn_status(),
        }

    def _step_eeg(self, now: float, connected: bool) -> None:
        cfg = self.cfg.eeg
        headset = self.source.headset_id() if connected else None
        if headset != self._eeg_headset:
            self._eeg_headset = headset
            self.eeg.reset()  # never mix two heads (or a gap) in one window
            self.eeg_feed.reset()
            self.eeg_feed.clear_disabled()  # electrodes switched off were for the last headset / wearer
            self._eeg_arrivals.clear()
            self._eeg_last_arrival = None
        disabled = self.eeg_feed.disabled()
        if disabled != self.eeg.disabled:
            for c, now_off, was_off in zip(CHANNELS, disabled, self.eeg.disabled):
                if now_off != was_off:
                    log.info("EEG %s switched %s on the /eeg page", c, "off" if now_off else "on")
            self.eeg.set_disabled(disabled)
        chunks = self.source.poll_eeg()
        if chunks:
            self._eeg_last_arrival = now
            self._eeg_arrivals.append((now, sum(c.data.shape[1] for c in chunks)))
        while self._eeg_arrivals and now - self._eeg_arrivals[0][0] > EEG_RATE_WINDOW_S:
            self._eeg_arrivals.popleft()
        sig = self.eeg.add(chunks)
        if sig is not None:
            if self.eeg.last_filtered is not None:
                self.eeg_feed.push(self.eeg.last_filtered)
            if cfg.send_raw and not self._muted:  # every sample, in time order: TD sees bursts at the loop rate
                send = self.out.send
                rows = [r for r in range(sig.data.shape[0]) if r >= len(CHANNELS) or not disabled[r]]
                addresses = [self._eeg_addresses[r] for r in rows]
                for column in sig.data[rows].T:
                    for address, value in zip(addresses, column):
                        send(address, float(value))
        for b in self.eeg.blinks():
            self._eeg_blinks.append((b.t_start, b.t_end, b.amplitude_uv))
            if not self._muted:
                self.out.send(f"{self.p}/eeg/blink", round(b.amplitude_uv, 1))
        while self._eeg_blinks and now - self._eeg_blinks[0][0] > 60.0:
            self._eeg_blinks.popleft()
        if self._next_eeg is not None and now < self._next_eeg:
            return
        period = 1.0 / cfg.update_hz
        # Keep the rate steady (the loop ticks at its own pace); after a stall, start over.
        late = self._next_eeg is None or now - self._next_eeg > period
        self._next_eeg = now + period if late else self._next_eeg + period
        self._eeg_state = r = self.eeg.update(now)
        self._send_eeg(r)
        self.eeg_feed.publish(self._eeg_page_state(now, r))

    def _send_eeg(self, r: EegState) -> None:
        """Quality and bands; unknown: -1 in quality, 0 in the bands (no headset, filling).
        Quality goes out even while muted: staff need contact while putting it on."""
        p = self.p
        n_bands = len(self.eeg.band_names)
        # A switched-off electrode: -1 in quality, its own addresses not sent.
        self.out.send(f"{p}/eeg/quality", *(-1 if off else int(v) for v, off in zip(r.verdict, r.disabled)))
        if self._muted:
            return
        for i, name in enumerate(OSC_NAMES):
            if r.disabled[i]:
                continue
            rel = r.relative[i] if r.relative is not None else None
            db = r.db[i] if r.db is not None else None
            self.out.send(f"{p}/eeg/bands/{name}", *_values(rel, n_bands, 4))
            self.out.send(f"{p}/eeg/bands/{name}/db", *_values(db, n_bands, 2))
        head = _values(r.head, n_bands, 4)
        self.out.send(f"{p}/eeg/bands", *head)
        for band, value in zip(self.eeg.band_names, head):
            self.out.send(f"{p}/eeg/{band}", value)

    def _eeg_status(self, now: float) -> tuple:
        """streaming, rate_hz, packet_age_ms, good_count, moving, label."""
        last = self._eeg_last_arrival
        streaming = last is not None and now - last <= STALE_S
        # Samples that arrived after the first kept arrival, over the time from it to the last.
        samples = sum(k for _, k in list(self._eeg_arrivals)[1:])
        span = self._eeg_arrivals[-1][0] - self._eeg_arrivals[0][0] if len(self._eeg_arrivals) > 1 else 0.0
        rate = samples / span if streaming and span >= EEG_RATE_WINDOW_S / 2 else 0.0
        age_ms = -1 if last is None else int((now - last) * 1000)
        good = self._eeg_state.good_count if self._eeg_state is not None else 0
        motion = self.engine.fusion.stillness.gyro_range()
        moving = int(motion is not None and motion > self.cfg.eeg.motion_dps)
        return int(streaming), round(rate, 1), age_ms, good, moving, self._eeg_headset or ""

    def _eeg_page_state(self, now: float, r: EegState) -> dict:
        cfg = self.cfg.eeg
        streaming, rate, age_ms, good, moving, label = self._eeg_status(now)

        def rows(a, digits):
            return None if a is None else [[None if not math.isfinite(v) else round(float(v), digits) for v in row]
                                           for row in a]

        head_db = None
        if r.db is not None:
            usable = [i for i, v in enumerate(r.verdict)
                      if v >= 2 and not r.disabled[i] and all(math.isfinite(x) for x in r.db[i])]
            if usable:
                head_db = [round(float(sum(r.db[i][b] for i in usable) / len(usable)), 2)
                           for b in range(len(self.eeg.band_names))]
        psd_db = None
        if r.psd is not None:
            with np.errstate(divide="ignore"):
                psd_db = rows(10.0 * np.log10(r.psd), 1)
        return {
            "channels": list(CHANNELS) + ([AUX] if cfg.aux else []),
            "rate_hz": EEG_RATE_HZ,
            "now": round(now, 4),
            "status": {"streaming": streaming, "rate_hz": rate, "packet_age_ms": age_ms, "good_count": good,
                       "moving": moving, "label": label},
            "verdict": list(r.verdict),
            "verdict_words": [VERDICT_WORDS[v] for v in r.verdict],
            "disabled": list(r.disabled),
            "pooled_sd": [None if math.isnan(v) else round(v, 1) for v in r.pooled_sd],
            "thresholds": {"off_below_uv": cfg.quality.off_below_uv, "ok_from_uv": cfg.quality.ok_from_uv,
                           "bad_from_uv": cfg.quality.bad_from_uv},
            "bands": [[name, lo, hi] for name, lo, hi in self.eeg.bands],
            "relative": rows(r.relative, 4),
            "db": rows(r.db, 2),
            "head": None if r.head is None else [round(v, 4) for v in r.head],
            "head_db": head_db,
            "why": r.why,
            "freqs": None if r.freqs is None else [round(float(f), 2) for f in r.freqs],
            "psd_db": psd_db,
            "line_hz": cfg.line_hz,
            "plot_window_s": cfg.plot_window_s,
            "blink_enabled": cfg.blink.enabled,
            "worn": self._worn_status(),
            "blinks": [[round(t0, 3), round(t1, 3), round(a, 1)] for t0, t1, a in self._eeg_blinks],
        }

    def handle_command(self, name: str, args: tuple, now: float) -> None:
        log.info("command %s %s", name, " ".join(map(str, args)))
        if name == "restart_stream":  # muse_direct: reconnect the current headset
            self.source.reset()
        else:
            self.engine.command(name, args, now)
            if name == "snapshot":
                self._send_worn()
                if self.camera:
                    self.camera.snapshot()

    def _emit_status(self, now: float) -> None:
        mono = time.monotonic()
        if mono >= self._next_heartbeat:
            self._next_heartbeat = mono + 1.0
            self.out.send(f"{self.p}/engineHeartbeat", round(mono - self._started, 1))
            self._send_worn()  # on change (_step_worn) and every second
        if mono >= self._next_status:
            self._next_status = mono + 1.0 / self.cfg.osc.status_rate_hz
            self.page.publish(self._page_status(now))
            last = self.source.last_receive()
            age_ms = -1 if last is None else int((now - last) * 1000)
            motion = self.engine.fusion.stillness.gyro_range()
            self.out.send(
                f"{self.p}/status",
                int(self.source.connected()),
                age_ms,
                round(self.source.rate_hz(), 1),
                -1.0 if motion is None else round(motion, 2),
            )
            if self._heart_reading is not None and not self._muted:
                self.out.send(f"{self.p}/heart", *self._heart_values(self._heart_reading))
            if self.eeg is not None:
                self.out.send(f"{self.p}/eeg/status", *self._eeg_status(now))
            snapshot = getattr(self.source, "snapshot", None)
            if snapshot is not None:  # headset manager (muse_direct)
                self._emit_headset(snapshot())

    def _emit_headset(self, snap: dict) -> None:
        """/nc/headset label battery minutes_left phase alert (-1 = unknown)."""
        label = snap.get("current") or ""
        h = next((h for h in snap.get("headsets", []) if h["label"] == label), None)
        battery = h["battery"] if h and h["battery"] is not None else -1
        left = h["minutes_left"] if h and h["minutes_left"] is not None else -1
        self.out.send(
            f"{self.p}/headset",
            label,
            float(battery),
            float(left),
            snap.get("phase", ""),
            snap.get("alert", ""),
        )

    def shutdown(self) -> None:
        log.info("shutting down")
        if self.commands:
            self.commands.close()
        if self.camera:
            self.camera.close()
        self.source.close()
        self.out.send(f"{self.p}/event", "engine_stopped")
