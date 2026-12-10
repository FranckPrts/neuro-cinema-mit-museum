"""Heart rate from the Muse 2 forehead PPG.

The headset only sends raw light levels (ambient, infrared, red at 64 Hz).
Every `update_every_s` the last `window_s` of one channel is band-passed and
autocorrelated; the beat period is the autocorrelation peak between
60/`max_bpm` and 60/`min_bpm` seconds. `quality` is the correlation at that
lag (0..1); below `min_quality` the estimate is not trusted.

Head movement wrecks forehead PPG. While the head moves (gyro range above
`motion_dps`) and for one window after, no new estimate is made and the last
good one is held, so its age grows. After `hold_s` without a good estimate
the heart rate is reported as unknown.

`worn` is the staff page's on-a-head check, from the same estimates: True once
a pulse is found, False after `NOT_WORN_AFTER` clear windows in a row
without one (on the stand, or not touching the skin), None while there is
not enough signal to tell. Head movement freezes it like the heart rate.

Every estimate is kept as an `Attempt` (outcome, and the band-passed window
and autocorrelation behind it) for the /heart staff page. While the head
moves the window is still analysed, for the page only ("would-be" estimates):
nothing sent or decided changes. `HeartFeed` carries the raw PPG, the attempts
and the page's state across to the status page's thread.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import HeartRateConfig

CHANNELS = ("ambient", "infrared", "red")
# Estimates in a row that find no pulse before the headset counts as not worn
# (one estimate per update_every_s): one bad window on a head is not enough.
NOT_WORN_AFTER = 3


@dataclass(frozen=True)
class HeartReading:
    bpm: float | None  # None = unknown
    quality: float  # of the last estimate attempt, 0..1
    age_s: float | None  # since `bpm` was measured; None when unknown
    moving: bool  # estimates are paused by head movement
    worn: bool | None = None  # pulse found / clearly none / cannot tell yet


@dataclass(frozen=True)
class Analysis:
    """What `estimate_bpm` saw: for the /heart page."""

    bpm: float | None
    quality: float
    filtered: np.ndarray = field(repr=False)  # the window, band-passed 0.6-4 Hz
    lags_s: np.ndarray = field(repr=False)  # beat periods searched, 60/max_bpm .. 60/min_bpm
    corr: np.ndarray = field(repr=False)  # lag-corrected autocorrelation there (the quality scale)
    peak_lag_s: float | None = None  # the chosen beat period
    highest_lag_s: float | None = None  # the highest peak (differs when it is two beats)


# Attempt outcomes. Only "accepted" changes the heart rate.
ACCEPTED, LOW_QUALITY, NO_PULSE, SHORT, NO_DATA, STALE, MOVING = (
    "accepted", "low_quality", "no_pulse", "short", "no_data", "stale", "moving")


@dataclass(frozen=True)
class Attempt:
    """One scheduled estimate (every update_every_s)."""

    t: float
    outcome: str  # one of the names above
    channel: str
    bpm: float | None  # what the window gave (also while moving, never used then)
    quality: float
    analysis: Analysis | None
    worn: bool | None  # the on-a-head check after this attempt


class HeartRate:
    def __init__(self, cfg: HeartRateConfig, rate_hz: float = 64.0):
        if cfg.channel not in CHANNELS:
            raise ValueError(f"heart_rate.channel must be one of {CHANNELS}, got {cfg.channel!r}")
        self.cfg = cfg
        self.rate_hz = rate_hz
        self._channel = CHANNELS.index(cfg.channel)
        self._t: deque[float] = deque(maxlen=int(cfg.window_s * rate_hz * 1.5))
        self._v: deque[tuple[float, float, float]] = deque(maxlen=self._t.maxlen)  # all three channels
        self.attempts = 0  # attempts made since start (never reset): a new one is one more
        self.last_attempt: Attempt | None = None
        self.reset()

    @property
    def channel(self) -> str:
        return CHANNELS[self._channel]

    def set_channel(self, name: str) -> None:
        """Estimate from another channel from the next attempt on (the /heart page's test switch)."""
        if name not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {name!r}")
        self._channel = CHANNELS.index(name)

    def reset(self) -> None:
        """Forget everything (headset changed or link lost)."""
        self._t.clear()
        self._v.clear()
        self._bpm: float | None = None
        self._bpm_at: float | None = None
        self._quality = 0.0
        self._last_motion: float | None = None
        self._next_update: float | None = None
        self._worn: bool | None = None
        self._misses = 0
        self.last_attempt = None

    def add(self, t: float, ambient: float, infrared: float, red: float) -> None:
        self._t.append(t)
        self._v.append((ambient, infrared, red))

    def motion(self, now: float, gyro_range_dps: float | None) -> None:
        """Called every loop with the engine's recent gyro range (None = unknown)."""
        if gyro_range_dps is not None and gyro_range_dps > self.cfg.motion_dps:
            self._last_motion = now

    def moving(self, now: float) -> bool:
        return self._last_motion is not None and now - self._last_motion < self.cfg.window_s

    def resume_in(self, now: float) -> float:
        """Seconds until estimates start again after head movement (0 when not paused)."""
        return max(0.0, self.cfg.window_s - (now - self._last_motion)) if self.moving(now) else 0.0

    def update(self, now: float) -> HeartReading:
        if self._next_update is None or now >= self._next_update:
            self._next_update = now + self.cfg.update_every_s
            self._estimate(now, self.moving(now))
        if self._bpm_at is not None and now - self._bpm_at > self.cfg.hold_s:
            self._bpm = self._bpm_at = None
        age = None if self._bpm_at is None else max(0.0, now - self._bpm_at)
        return HeartReading(self._bpm, self._quality, age, self.moving(now), self._worn)

    def _estimate(self, now: float, moving: bool) -> None:
        """One attempt. While moving the window is analysed for the page only."""
        outcome, analysis = self._attempt(now, moving)
        if moving:
            outcome = MOVING
        elif outcome in (NO_DATA, SHORT):
            self._quality = 0.0
        elif outcome == STALE:  # no PPG coming in: cannot tell
            self._quality, self._worn, self._misses = 0.0, None, 0
        else:
            self._quality = analysis.quality
            if outcome == ACCEPTED:
                self._bpm, self._bpm_at = analysis.bpm, now
                self._worn, self._misses = True, 0
            else:
                self._misses += 1
                if self._misses >= NOT_WORN_AFTER:
                    self._worn = False
        self.attempts += 1
        self.last_attempt = Attempt(now, outcome, self.channel,
                                    analysis.bpm if analysis else None,
                                    analysis.quality if analysis else 0.0, analysis, self._worn)

    def _attempt(self, now: float, moving: bool) -> tuple[str, Analysis | None]:
        if len(self._t) < 2:
            return NO_DATA, None
        t = np.fromiter(self._t, float)
        keep = t >= t[-1] - self.cfg.window_s
        t, v = t[keep], np.array(self._v, float)[keep, self._channel]
        if now - t[-1] > 1.0:
            return STALE, None
        # Need (nearly) a full window without a gap in it.
        if t[-1] - t[0] < 0.9 * self.cfg.window_s or np.max(np.diff(t)) > 0.5:
            return SHORT, None
        a = analyse(v, self.rate_hz, self.cfg.min_bpm, self.cfg.max_bpm)
        if a.bpm is None:
            return NO_PULSE, a
        return (ACCEPTED if a.quality >= self.cfg.min_quality else LOW_QUALITY), a


def estimate_bpm(values: np.ndarray, rate_hz: float, min_bpm: float, max_bpm: float
                 ) -> tuple[float | None, float]:
    """Pulse rate of one PPG channel: (bpm or None, quality 0..1). See `analyse`."""
    a = analyse(values, rate_hz, min_bpm, max_bpm)
    return a.bpm, a.quality


def analyse(values: np.ndarray, rate_hz: float, min_bpm: float, max_bpm: float) -> Analysis:
    """Pulse rate of one PPG channel, with what it was found from.

    Band-pass (0.6-4 Hz) by FFT mask, then autocorrelation. The beat period
    is the shortest-lag autocorrelation peak within 85 % of the highest one
    in the [60/max_bpm, 60/min_bpm] s range (picking the highest outright
    often lands on two beats). Quality is the lag-corrected correlation there:
    about 0.9 for a clean pulse; noise alone rarely gets past 0.65.
    """
    empty = np.zeros(0)
    n = len(values)
    if n < 16:
        return Analysis(None, 0.0, empty, empty, empty)
    x = values - np.mean(values)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))  # zero-pad: no circular wrap
    spec = np.fft.rfft(x, nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / rate_hz)
    spec[(freqs < 0.6) | (freqs > 4.0)] = 0.0
    y = np.fft.irfft(spec, nfft)[:n]
    ac = np.fft.irfft(np.abs(np.fft.rfft(y, nfft)) ** 2, nfft)[:n]
    if ac[0] <= 0.0:
        return Analysis(None, 0.0, y, empty, empty)
    biased = ac / ac[0]
    lo = int(np.floor(rate_hz * 60.0 / max_bpm))
    hi = min(n - 2, int(np.ceil(rate_hz * 60.0 / min_bpm)))
    if hi - lo < 3:
        return Analysis(None, 0.0, y, empty, empty)
    seg = biased[lo:hi + 1]
    lags = np.arange(lo, hi + 1)
    corr = np.clip(seg * n / (n - lags), -1.0, 1.0)
    lags_s = lags / rate_hz
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks:
        return Analysis(None, 0.0, y, lags_s, corr)
    top = max(peaks, key=lambda i: seg[i])
    best = seg[top]
    if best <= 0.0:
        return Analysis(None, 0.0, y, lags_s, corr)
    i = next(i for i in peaks if seg[i] >= 0.85 * best)
    a, b, c = seg[i - 1:i + 2]
    denom = a - 2 * b + c
    offset = 0.5 * (a - c) / denom if denom != 0 else 0.0  # parabolic interpolation
    lag = lo + i + offset
    quality = float(np.clip(seg[i] * n / (n - (lo + i)), 0.0, 1.0))
    return Analysis(float(60.0 * rate_hz / lag), quality, y, lags_s, corr,
                    peak_lag_s=lag / rate_hz, highest_lag_s=(lo + top) / rate_hz)


class HeartFeed:
    """Between the main loop and the /heart page's thread. Thread-safe.

    - the raw PPG of the last PLOT_S (plus a margin), three channels and the
      gyro range at each sample (-1 = unknown), with a running sample number;
    - the attempts of the last HISTORY_S, as small JSON-ready dicts;
    - `state`: the latest attempt in full (published once per attempt);
    - `live`: the small, fast-changing part (published at LIVE_HZ);
    - the channel switched on the page, until the headset changes.
    """

    PLOT_S = 10.0
    MARGIN_S = 2.0
    HISTORY_S = 300.0
    LIVE_HZ = 10.0
    ROWS = len(CHANNELS) + 1  # + gyro range

    def __init__(self, rate_hz: float = 64.0):
        self.rate_hz = rate_hz
        self.n = round((self.PLOT_S + self.MARGIN_S) * rate_hz)
        self._lock = threading.Lock()
        self._t = np.zeros(self.n)
        self._x = np.zeros((self.ROWS, self.n))
        self._seq = 0  # samples written since start; the newest is seq - 1
        self._session = 0  # bumped on reset: the page drops what it has
        self._history: deque[dict] = deque()
        self._state: dict = {}
        self._state_seq = 0
        self._live: dict = {}
        self._channel: str | None = None  # switched on the page; None = the config's

    def set_channel(self, name: str | None) -> None:
        """From the page: estimate from `name`, or None for the config's channel."""
        if name is not None and name not in CHANNELS:
            raise ValueError(f"unknown channel {name!r}")
        with self._lock:
            self._channel = name

    def channel(self) -> str | None:
        with self._lock:
            return self._channel

    def reset(self) -> None:
        """New head: the page starts afresh (the switched channel stays; see clear_channel)."""
        with self._lock:
            self._session += 1
            self._seq = 0
            self._history.clear()
            self._state = {}
            self._state_seq += 1

    def clear_channel(self) -> None:
        with self._lock:
            self._channel = None

    def push(self, t: float, ambient: float, infrared: float, red: float, gyro: float) -> None:
        with self._lock:
            i = self._seq % self.n
            self._t[i] = t
            self._x[:, i] = (ambient, infrared, red, gyro)
            self._seq += 1

    def add_attempt(self, entry: dict) -> None:
        with self._lock:
            self._history.append(entry)
            while self._history and entry["t"] - self._history[0]["t"] > self.HISTORY_S:
                self._history.popleft()

    def publish(self, state: dict) -> None:
        with self._lock:
            self._state = state
            self._state_seq += 1

    def publish_live(self, live: dict) -> None:
        with self._lock:
            self._live = live

    def since(self, seq: int, session: int | None = None, state_seq: int | None = None) -> dict:
        """Samples after `seq` (all that are kept if `seq` is unknown or from an
        earlier session), the live part, and the state with the history unless
        the caller already has `state_seq`."""
        with self._lock:
            oldest = max(0, self._seq - self.n)
            restart = session != self._session or not oldest <= seq <= self._seq
            start = oldest if restart else seq
            idx = np.arange(start, self._seq) % self.n
            send_state = restart or state_seq != self._state_seq
            return {
                "session": self._session,
                "seq": self._seq,
                "restart": restart,
                "t": np.round(self._t[idx], 4).tolist(),
                "x": np.round(self._x[:, idx], 1).tolist(),
                "live": self._live,
                "state_seq": self._state_seq,
                "state": {**self._state, "history": list(self._history)} if send_state else None,
            }
