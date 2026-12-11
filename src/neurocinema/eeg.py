"""EEG from the Muse 2: signal, quality verdict, spectrum, band powers, blinks (Layer C).

Input: `ble.EegChunk`s, 12 samples of TP9, AF7, AF8, TP10 (+ the right AUX
input when `eeg.aux` is on) at 256 Hz, stamped by arrival. `EegProcessor`
turns them into:

- **Signal** for TouchDesigner and the /eeg page: each electrode through one
  causal Butterworth band-pass, `band_lo_hz`..`band_hi_hz` (1-45 Hz), plus a
  notch at the mains (`line_hz`: 60 Hz Americas, 50 Hz Europe), its state
  carried from chunk to chunk. It removes the ~800 uV offset, slow drift,
  mains and its harmonics; the highest band stops at 44 Hz, so nothing of
  interest is lost. High-pass order 4, low-pass order 8: a 4th-order low-pass
  only takes 14 dB off 60 Hz, the 8th-order one 27 dB, but only 10 dB off
  50 Hz, hence the notch. With
  `raw_filter = "none"` the true raw microvolts go out instead (quality and
  blinks still use the band-passed signal). On OSC it is thinned by
  `raw_decimate` (default 4: 64 Hz, behind a 28 Hz anti-alias low-pass; 2:
  128 Hz); the processing here always uses every sample.
- **Quality verdict** per electrode, the BrainWaves method
  (github.com/makebrainwaves/BrainWaves @ 2085710, src/renderer/utils/eeg/pipes.ts
  parseMuseSignalQuality, thresholds in src/renderer/constants/constants.ts):
  the standard deviation of the band-passed signal over each `epoch_s`
  (250 ms) epoch, the median of the last `window_s` (3 s) of them (one blink
  or electrode pop is a minority of epochs, so it does not flip the verdict),
  classed 0 off (flat), 1 bad (noisy), 2 ok, 3 good, with hysteresis: a worse
  class must hold `worsen_s`, a better one `improve_s`; to or from off at once.
  An epoch spent mostly at the ends of the converter's range (railed) counts
  as flat (our addition).
- **Spectrum** (Welch) of the unfiltered signal, linearly detrended, Hann
  window of `psd_window_s` (512 samples, 0.5 Hz bins), 50 % overlap, over the
  last `psd_span_s`. Kept up to 64 Hz so mains (50 or 60 Hz) shows on the /eeg page.
- **Band powers** per electrode: sum of the spectrum bins in [lo, hi) times
  the bin width, in uV^2 and dB, and relative to the bands' total (1-44 Hz).
  The head average is the mean of the relative powers over the electrodes
  rated ok or good; with none of them, over every electrode that is on (so
  it keeps streaming off a head: noise, gate on /worn).
- **Blinks** on AF7 + AF8 (`BlinkDetector`).

No artifact gating: blinks and eye movements mostly raise delta, jaw and
forehead muscles gamma (docs/layer-c-design-notes.md). Nothing here is written
to disk.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .ble import EEG_CHANNELS, EEG_RATE_HZ
from .config import EegBlinkConfig, EegConfig, EegQualityConfig

CHANNELS = EEG_CHANNELS  # TP9, AF7, AF8, TP10
AUX = "AUX"
OSC_NAMES = tuple(c.lower() for c in CHANNELS)  # /nc/eeg/tp9 ...
AF7, AF8 = CHANNELS.index("AF7"), CHANNELS.index("AF8")

# Verdicts, as sent on /nc/eeg/quality.
UNKNOWN, OFF, BAD, OK, GOOD = -1, 0, 1, 2, 3
VERDICT_WORDS = {UNKNOWN: "waiting", OFF: "off", BAD: "bad", OK: "ok", GOOD: "good"}

PSD_MAX_HZ = 64.0  # spectrum kept up to here (mains at 50 or 60 Hz stays visible)
# No EEG this long: everything is unknown.
STALE_S = 1.0
# More than this between two chunks' arrival: treated as a long loss. Bluetooth
# delivers in bursts with pauses of a few hundred ms, so this is well above that.
MAX_ARRIVAL_GAP_S = 1.0
# Band total below this (uV^2) is a flat line: no relative powers (NaN, -1 on OSC),
# not ratios of rounding noise. Any real electrode, even off a head, is far above.
MIN_POWER_UV2 = 1e-12
# muselsl's 12-bit EEG spans -1000..+999.5 uV; this close to either end is railed.
RAIL_UV = 995.0
# Anti-alias low-pass before keeping every 4th sample (64 Hz, Nyquist 32 Hz).
DECIMATE_4_LOWPASS_HZ = 28.0
# Mains notch quality factor: -3 dB width line_hz / Q (1.7 Hz at 50 Hz).
LINE_NOTCH_Q = 30.0


def display_filter(cfg: EegConfig, rate_hz: float = EEG_RATE_HZ) -> np.ndarray:
    """The band-pass for the signal, quality and the /eeg traces, as SOS:
    high-pass order 4 at band_lo_hz, low-pass order 8 at band_hi_hz, and a
    notch at the mains (line_hz). The low-pass alone takes 27 dB off 60 Hz
    but only 10 dB off 50 Hz (Europe); the notch takes either well past that."""
    hp = signal.butter(4, cfg.band_lo_hz, btype="highpass", fs=rate_hz, output="sos")
    lp = signal.butter(8, cfg.band_hi_hz, btype="lowpass", fs=rate_hz, output="sos")
    notch = signal.tf2sos(*signal.iirnotch(cfg.line_hz, LINE_NOTCH_Q, fs=rate_hz))
    return np.vstack([hp, lp, notch])


class Sos:
    """A causal SOS filter over rows, its state carried between calls. The
    first call starts it in the steady state for its first sample, so a
    constant offset gives no start-up transient."""

    def __init__(self, sos: np.ndarray):
        self.sos = sos
        self.zi: np.ndarray | None = None

    def reset(self) -> None:
        self.zi = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] == 0:
            return x
        if self.zi is None:
            self.zi = signal.sosfilt_zi(self.sos)[:, None, :] * x[None, :, 0, None]
        y, self.zi = signal.sosfilt(self.sos, x, axis=1, zi=self.zi)
        return y


@dataclass
class Quality:
    """Per-electrode verdict from epoch SDs (BrainWaves parseMuseSignalQuality)."""

    cfg: EegQualityConfig
    n_channels: int
    rate_hz: float = EEG_RATE_HZ

    def __post_init__(self):
        q = self.cfg
        self.epoch_n = max(1, round(q.epoch_s * self.rate_hz))
        self.window_epochs = max(1, round(q.window_s / q.epoch_s))
        self.worsen_epochs = max(1, round(q.worsen_s / q.epoch_s))
        self.improve_epochs = max(1, round(q.improve_s / q.epoch_s))
        self.reset()

    def reset(self) -> None:
        self._epoch: list[np.ndarray] = []
        self._epoch_raw: list[np.ndarray] = []
        self._epoch_len = 0
        self._sds: list[deque] = [deque(maxlen=self.window_epochs) for _ in range(self.n_channels)]
        self.pooled = np.full(self.n_channels, np.nan)
        self.verdict = [UNKNOWN] * self.n_channels
        self._candidate = [UNKNOWN] * self.n_channels
        self._count = [0] * self.n_channels

    def classify(self, sd: float) -> int:
        q = self.cfg
        if not np.isfinite(sd) or sd < q.off_below_uv:
            return OFF
        if sd >= q.bad_from_uv:
            return BAD
        if sd >= q.ok_from_uv:
            return OK
        return GOOD

    def add(self, filtered: np.ndarray, raw: np.ndarray | None = None) -> None:
        """Band-passed samples (n_channels, k), and the same unfiltered (for the
        rail check)."""
        i = 0
        k = filtered.shape[1]
        if raw is None:
            raw = np.zeros_like(filtered)
        while i < k:
            take = min(k - i, self.epoch_n - self._epoch_len)
            self._epoch.append(filtered[:, i:i + take])
            self._epoch_raw.append(raw[:, i:i + take])
            self._epoch_len += take
            i += take
            if self._epoch_len == self.epoch_n:
                sds = np.std(np.hstack(self._epoch), axis=1)
                # Railed (at the ends of the converter's range for most of the
                # epoch): no contact, whatever the filter's ringing says.
                railed = np.mean(np.abs(np.hstack(self._epoch_raw)) >= RAIL_UV, axis=1) > 0.5
                self._close_epoch(np.where(railed, 0.0, sds))
                self._epoch, self._epoch_raw, self._epoch_len = [], [], 0

    def _close_epoch(self, sds: np.ndarray) -> None:
        for c in range(self.n_channels):
            if np.isfinite(sds[c]):
                self._sds[c].append(float(sds[c]))
            pooled = float(np.median(self._sds[c])) if self._sds[c] else np.nan
            self.pooled[c] = pooled
            self._persist(c, self.classify(pooled))

    def _persist(self, c: int, raw: int) -> None:
        current = self.verdict[c]
        if current == UNKNOWN or raw == current or OFF in (raw, current):
            self.verdict[c] = raw
            self._candidate[c], self._count[c] = UNKNOWN, 0
            return
        if raw == self._candidate[c]:
            self._count[c] += 1
        else:
            self._candidate[c], self._count[c] = raw, 1
        required = self.worsen_epochs if raw < current else self.improve_epochs
        if self._count[c] >= required:
            self.verdict[c] = raw
            self._candidate[c], self._count[c] = UNKNOWN, 0


@dataclass(frozen=True)
class Blink:
    t_start: float
    t_end: float
    amplitude_uv: float  # larger raw peak-to-peak of AF7 / AF8 during the blink


class _Moments:
    """Population variance over the last n values, kept with running sums."""

    def __init__(self, n: int):
        self.buf = np.zeros(n)
        self.n = n
        self.reset()

    def reset(self) -> None:
        self.buf[:] = 0.0
        self.pos = 0
        self.filled = 0
        self.s = 0.0
        self.s2 = 0.0

    def push(self, x: float) -> None:
        old = self.buf[self.pos]
        if self.filled == self.n:
            self.s -= old
            self.s2 -= old * old
        else:
            self.filled += 1
        self.buf[self.pos] = x
        self.s += x
        self.s2 += x * x
        self.pos = (self.pos + 1) % self.n

    def variance(self) -> float:
        if not self.filled:
            return 0.0
        m = self.s / self.filled
        return max(0.0, self.s2 / self.filled - m * m)


@dataclass
class _Candidate:
    start: float
    sign: float
    peaks: list = field(default_factory=lambda: [0.0, 0.0])
    energy: list = field(default_factory=lambda: [0.0, 0.0])
    high_energy: float = 0.0
    cross: float = 0.0
    lo: list = field(default_factory=lambda: [np.inf, np.inf])
    hi: list = field(default_factory=lambda: [-np.inf, -np.inf])


class BlinkDetector:
    """Blinks on AF7 + AF8, ported from BrainWaves
    (src/renderer/utils/eeg/exploreSignal.ts, ExploreSession.detect). Their
    note: an MNE-style 1-10 Hz EOG heuristic, not a validated classifier.

    Per electrode, the raw signal minus its first sample goes through a 1 Hz
    high-pass and a 10 Hz low-pass (2nd-order Butterworth each: the blink
    trace) and a 20 Hz high-pass (the muscle trace). A threshold per electrode,
    max(6 x SD of the blink trace, 3 x SD of the raw signal) over the last 2 s,
    is relearned on every sample while both electrodes are rated ok/good and
    quiet (raw variance below bad_from_uv^2, muscle variance below 0.35 x raw
    variance), once 3 s of data have arrived. Not quiet for 0.75 s: detection
    stops until it is again. An electrode off: everything stops for 2 s.

    A blink starts when both blink traces pass their thresholds with the same
    sign, and ends when both fall back below max(0.4 x threshold, 0.2 x its
    peak), or after 400 ms. It is accepted if it lasted 100-400 ms, the two
    traces correlate >= 0.8, their peaks are within 3x of each other, and the
    muscle energy is below 0.3 x the blink energy; and (our addition, not in
    BrainWaves) the raw peak-to-peak is at least `min_amplitude_ratio` x the
    larger threshold. After every candidate,
    250 ms without detection and 750 ms without relearning.
    """

    def __init__(self, cfg: EegBlinkConfig, quality: EegQualityConfig, rate_hz: float = EEG_RATE_HZ):
        self.cfg = cfg
        self.quality = quality
        self.rate_hz = rate_hz
        self.dt = 1.0 / rate_hz
        self.learn_n = round(cfg.learn_s * rate_hz)
        self.warmup_n = round(cfg.warmup_s * rate_hz)
        hp1 = signal.butter(2, 1.0, btype="highpass", fs=rate_hz, output="sos")
        lp10 = signal.butter(2, 10.0, btype="lowpass", fs=rate_hz, output="sos")
        self._blink_sos = np.vstack([hp1, lp10])
        self._muscle_sos = signal.butter(2, 20.0, btype="highpass", fs=rate_hz, output="sos")
        self._raw = [_Moments(self.learn_n) for _ in range(2)]
        self._low = [_Moments(self.learn_n) for _ in range(2)]
        self._high = [_Moments(self.learn_n) for _ in range(2)]
        self.reset()

    def reset(self) -> None:
        self._offset: np.ndarray | None = None
        self._zi_blink = np.zeros((self._blink_sos.shape[0], 2, 2))
        self._zi_muscle = np.zeros((self._muscle_sos.shape[0], 2, 2))
        for m in (*self._raw, *self._low, *self._high):
            m.reset()
        self.size = 0
        self.thresholds = [np.inf, np.inf]
        self.stable = False
        self._unstable_since: float | None = None
        self._calibrate_after = -np.inf
        self._refractory_until = -np.inf
        self._candidate: _Candidate | None = None

    def add(self, t: np.ndarray, raw: np.ndarray, verdict: tuple[int, int],
            pooled: tuple[float, float]) -> list[Blink]:
        """AF7 and AF8 raw microvolts (2, k) at times t, with their current
        verdicts and pooled SDs. Returns the blinks that ended in these samples."""
        if self._offset is None:
            self._offset = raw[:, 0].copy()
        centred = raw - self._offset[:, None]
        low, self._zi_blink = signal.sosfilt(self._blink_sos, centred, axis=1, zi=self._zi_blink)
        high, self._zi_muscle = signal.sosfilt(self._muscle_sos, centred, axis=1, zi=self._zi_muscle)
        q = self.quality
        usable = all(np.isfinite(p) and v not in (OFF, UNKNOWN) for v, p in zip(verdict, pooled))
        quality_good = all(v in (OK, GOOD) and q.off_below_uv <= p < q.bad_from_uv
                           for v, p in zip(verdict, pooled))
        out = []
        for j in range(raw.shape[1]):
            blink = self._sample(float(t[j]), raw[:, j], centred[:, j], low[:, j], high[:, j], usable, quality_good)
            if blink is not None:
                out.append(blink)
        return out

    def _sample(self, t, raw, centred, low, high, usable, quality_good) -> Blink | None:
        c = self.cfg
        for i in range(2):
            self._raw[i].push(float(centred[i]))
            self._low[i].push(float(low[i]))
            self._high[i].push(float(high[i]))
        self.size += 1
        if not usable:
            self.stable = False
            self._candidate = None
            self._calibrate_after = t + 2.0
            return None
        if self._candidate is None and t >= self._calibrate_after and self.size >= self.warmup_n:
            quiet = True
            for i in range(2):
                var = self._raw[i].variance()
                if not (1e-12 < var < self.quality.bad_from_uv ** 2
                        and self._high[i].variance() < var * c.quiet_muscle_ratio):
                    quiet = False
            if quiet and quality_good:
                self.stable = True
                self._unstable_since = None
                self.thresholds = [max(c.blink_sd_factor * np.sqrt(self._low[i].variance()),
                                       c.raw_sd_factor * np.sqrt(self._raw[i].variance())) for i in range(2)]
            else:
                if self._unstable_since is None:
                    self._unstable_since = t
                if t - self._unstable_since >= c.unstable_after_s - 1e-9:
                    self.stable = False
        if not self.stable or t < self._refractory_until:
            return None
        th = self.thresholds
        cand = self._candidate
        if cand is None:
            if abs(low[0]) >= th[0] and abs(low[1]) >= th[1] and low[0] * low[1] > 0:
                cand = self._candidate = _Candidate(start=t, sign=float(np.sign(low[0])))
            else:
                return None
        for i in range(2):
            cand.peaks[i] = max(cand.peaks[i], cand.sign * low[i])
            cand.energy[i] += low[i] * low[i]
            cand.high_energy += high[i] * high[i]
            cand.lo[i] = min(cand.lo[i], raw[i])
            cand.hi[i] = max(cand.hi[i], raw[i])
        cand.cross += low[0] * low[1]
        duration = t - cand.start
        returned = all(cand.sign * low[i] < max(th[i] * c.end_threshold_ratio, cand.peaks[i] * c.end_peak_ratio)
                       for i in range(2))
        if not returned and duration <= c.max_s + 1e-9:
            return None
        self._candidate = None
        self._refractory_until = t + c.refractory_s
        self._calibrate_after = t + c.unstable_after_s
        denom = np.sqrt(cand.energy[0] * cand.energy[1])
        correlation = cand.cross / denom if denom > 0 else 0.0
        ratio = cand.peaks[0] / cand.peaks[1] if cand.peaks[1] > 0 else np.inf
        if (c.min_s - 1e-9 <= duration <= c.max_s + 1e-9
                and correlation >= c.min_correlation
                and 1.0 / c.max_peak_ratio <= ratio <= c.max_peak_ratio
                and cand.high_energy < c.max_muscle_ratio * (cand.energy[0] + cand.energy[1])):
            amplitude = max(cand.hi[i] - cand.lo[i] for i in range(2))
            # Our addition: the raw signal must really move by a threshold. The
            # 1-10 Hz trace of a slow eye movement undershoots on its way back,
            # which can pass every test above with only a few tens of uV raw.
            if amplitude >= c.min_amplitude_ratio * max(th):
                return Blink(cand.start, t, float(amplitude))
        return None


@dataclass(frozen=True)
class Signal:
    """What goes out on /nc/eeg/<electrode>: times (k,) and microvolts (rows, k),
    rows CHANNELS then AUX if on, after `raw_filter` and `raw_decimate`."""

    t: np.ndarray
    data: np.ndarray


@dataclass(frozen=True)
class EegState:
    """One `update()`: everything per electrode is in CHANNELS order."""

    verdict: tuple[int, ...]  # UNKNOWN, OFF, BAD, OK, GOOD
    pooled_sd: tuple[float, ...]  # uV, NaN = unknown
    relative: np.ndarray | None = None  # (4, bands) 0..1, NaN = no power
    db: np.ndarray | None = None  # (4, bands) 10*log10(uV^2)
    head: tuple[float, ...] | None = None  # relative, mean over ok/good electrodes (all on ones if none); None = unknown
    head_db: tuple[float, ...] | None = None  # dB, mean over the same electrodes as `head`; None = unknown
    freqs: np.ndarray | None = None  # spectrum, up to PSD_MAX_HZ
    psd: np.ndarray | None = None  # (4, freqs) uV^2/Hz
    # Why the bands are None: "no_data", "filling", "lost_chunk".
    why: str | None = None
    # Per electrode: switched off by staff on the /eeg page (left out of the head
    # average, the blinks and the OSC output; its verdict is still worked out).
    disabled: tuple[bool, ...] = (False,) * len(CHANNELS)

    @property
    def good_count(self) -> int:
        return sum(v >= OK and not off for v, off in zip(self.verdict, self.disabled))


class EegProcessor:
    """Turns `ble.EegChunk`s into signal, verdicts, spectrum, bands and blinks.

    `add(chunks)` once per loop returns the signal to send; `update(now)` a
    few times a second returns an `EegState`; `blinks()` drains the blinks
    found since the last call. `reset()` on a headset change or a lost link.
    """

    def __init__(self, cfg: EegConfig, rate_hz: float = EEG_RATE_HZ):
        self.cfg = cfg
        self.rate_hz = rate_hz
        self.aux = cfg.aux
        self.rows = len(CHANNELS) + (1 if self.aux else 0)
        self.bands = cfg.bands.table()
        self.band_names = tuple(name for name, _, _ in self.bands)
        self.nperseg = round(cfg.psd_window_s * rate_hz)
        self.span_n = max(self.nperseg, round(cfg.psd_span_s * rate_hz))
        self._display = Sos(display_filter(cfg, rate_hz))
        self._antialias: Sos | None = None
        if cfg.raw_decimate == 4:
            self._antialias = Sos(signal.butter(8, DECIMATE_4_LOWPASS_HZ, fs=rate_hz, output="sos"))
        elif cfg.raw_decimate == 2 and cfg.raw_filter == "none":
            self._antialias = Sos(signal.butter(8, cfg.band_hi_hz, fs=rate_hz, output="sos"))
        self.quality = Quality(cfg.quality, len(CHANNELS), rate_hz)
        self.blink = BlinkDetector(cfg.blink, cfg.quality, rate_hz) if cfg.blink.enabled else None
        self._buf = np.zeros((len(CHANNELS), self.span_n))  # unfiltered, for the spectrum
        self.disabled: tuple[bool, ...] = (False,) * len(CHANNELS)
        self.reset()

    def set_disabled(self, disabled: tuple[bool, ...]) -> None:
        """Electrodes staff switched off: out of the head average and blinks
        (blinks need both AF7 and AF8)."""
        disabled = tuple(bool(d) for d in disabled)
        if self.blink is not None and (disabled[AF7] or disabled[AF8]) and disabled != self.disabled:
            self.blink.reset()
        self.disabled = disabled

    def reset(self) -> None:
        """Forget everything (headset changed or link lost)."""
        self._display.reset()
        if self._antialias is not None:
            self._antialias.reset()
        self.quality.reset()
        if self.blink is not None:
            self.blink.reset()
        self._pos = 0
        self._filled = 0
        self._last_t: float | None = None
        self._after_loss = False
        self.filled_chunks = 0  # lost chunks bridged in the spectrum since the last reset
        self._decimate_phase = 0
        self._blinks: list[Blink] = []
        self.last_filtered: Signal | None = None  # band-passed, full rate: the /eeg page

    def add(self, chunks) -> Signal | None:
        """Chunks (`ble.EegChunk`) in arrival order. Returns the signal to send,
        or None if there was none."""
        ts, outs, filt_ts, filts = [], [], [], []
        for c in chunks:
            t, data, filtered = self._add_chunk(c)
            filt_ts.append(t)
            filts.append(filtered)
            out = data if self.cfg.raw_filter == "none" else filtered
            t, out = self._decimate(t, out)
            ts.append(t)
            outs.append(out)
        if not filts:
            self.last_filtered = None
            return None
        self.last_filtered = Signal(np.concatenate(filt_ts), np.hstack(filts))
        return Signal(np.concatenate(ts), np.hstack(outs))

    def _add_chunk(self, c) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data = np.asarray(c.data, dtype=float)
        k = data.shape[1]
        t = c.t - (k - 1 - np.arange(k)) / self.rate_hz
        if self._last_t is not None:
            gap = c.t - self._last_t > MAX_ARRIVAL_GAP_S
            if not gap and 0 < c.lost_before <= self.cfg.max_fill_chunks and self._filled > 0:
                # A short hole: bridge it in the spectrum buffer with a straight
                # line, so the spectrum and bands carry on through a lossy link.
                self._fill(c.lost_before * k, data[:len(CHANNELS), 0])
                self.filled_chunks += c.lost_before
            elif gap or c.lost_before > 0:
                # A long hole on every electrode: never splice the two sides into one spectrum.
                self._filled = 0
                self._after_loss = True
                if self.blink is not None:
                    self.blink.reset()
        self._last_t = c.t
        if self.aux:
            aux = c.aux if c.aux is not None else np.zeros(k)
            data = np.vstack([data, np.asarray(aux, dtype=float)[None, :]])
        filtered = self._display(data)
        n_ch = len(CHANNELS)
        idx = (self._pos + np.arange(k)) % self.span_n
        self._buf[:, idx] = data[:n_ch]
        self._pos = (self._pos + k) % self.span_n
        self._filled = min(self.span_n, self._filled + k)
        self.quality.add(filtered[:n_ch], data[:n_ch])
        if self.blink is not None and not (self.disabled[AF7] or self.disabled[AF8]):
            q = self.quality
            self._blinks += self.blink.add(t, data[[AF7, AF8]], (q.verdict[AF7], q.verdict[AF8]),
                                           (q.pooled[AF7], q.pooled[AF8]))
        return t, data, filtered

    def _fill(self, n: int, nxt: np.ndarray) -> None:
        """`n` samples per electrode in the spectrum buffer, on a straight line
        from the last stored sample to `nxt` (the next chunk's first sample).
        Only the spectrum sees them: the signal, quality and blinks don't."""
        prev = self._buf[:, (self._pos - 1) % self.span_n]
        frac = np.arange(1, n + 1) / (n + 1)
        idx = (self._pos + np.arange(n)) % self.span_n
        self._buf[:, idx] = prev[:, None] + (nxt - prev)[:, None] * frac[None, :]
        self._pos = (self._pos + n) % self.span_n
        self._filled = min(self.span_n, self._filled + n)

    def _decimate(self, t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.cfg.raw_decimate
        if self._antialias is not None:
            x = self._antialias(x)
        if d == 1:
            return t, x
        keep = (self._decimate_phase + np.arange(len(t))) % d == 0
        self._decimate_phase = (self._decimate_phase + len(t)) % d
        return t[keep], x[:, keep]

    def blinks(self) -> list[Blink]:
        out, self._blinks = self._blinks, []
        return out

    def update(self, now: float) -> EegState:
        n_ch = len(CHANNELS)
        unknown = (UNKNOWN,) * n_ch
        nan = (float("nan"),) * n_ch
        if self._last_t is None or now - self._last_t > STALE_S:
            return EegState(unknown, nan, why="no_data", disabled=self.disabled)
        q = self.quality
        verdict = tuple(q.verdict)
        pooled = tuple(float(v) for v in q.pooled)
        if self._filled < self.nperseg:
            return EegState(verdict, pooled, why="lost_chunk" if self._after_loss else "filling",
                            disabled=self.disabled)
        self._after_loss = False
        x = np.roll(self._buf, -self._pos, axis=1)[:, self.span_n - self._filled:]  # oldest first
        freqs, psd = signal.welch(x, fs=self.rate_hz, window="hann", nperseg=self.nperseg,
                                  noverlap=self.nperseg // 2, detrend="linear", axis=1)
        df = freqs[1] - freqs[0]
        bp = np.stack([psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) * df for _, lo, hi in self.bands], axis=1)
        total = bp.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(total > MIN_POWER_UV2, bp / total, np.nan)
            db = 10.0 * np.log10(bp)
        # Head average over the ok and good electrodes; with none of them, over
        # every electrode that is on and has power (bad, off), so the bands
        # keep streaming instead of going to -1. /worn and /quality say whether
        # to trust them.
        present = ~np.array(self.disabled) & np.all(np.isfinite(rel), axis=1)
        usable = np.array([v >= OK for v in verdict]) & present
        if not usable.any():
            usable = present
        head = tuple(float(v) for v in rel[usable].mean(axis=0)) if usable.any() else None
        head_db = tuple(float(v) for v in db[usable].mean(axis=0)) if usable.any() else None
        keep = freqs <= PSD_MAX_HZ
        return EegState(verdict, pooled, rel, db, head, head_db, freqs[keep], psd[:, keep], disabled=self.disabled)


class EegFeed:
    """Between the main loop and the /eeg page's thread: the band-passed
    signal of the last `plot_window_s` (plus a margin) with a running sample
    number, and the latest state as a JSON-ready dict. Thread-safe."""

    MARGIN_S = 2.0

    def __init__(self, cfg: EegConfig, rate_hz: float = EEG_RATE_HZ):
        self.rate_hz = rate_hz
        self.rows = len(CHANNELS) + (1 if cfg.aux else 0)
        self.n = round((cfg.plot_window_s + self.MARGIN_S) * rate_hz)
        self._lock = threading.Lock()
        self._t = np.zeros(self.n)
        self._x = np.zeros((self.rows, self.n))
        self._seq = 0  # samples written since start; the newest is seq - 1
        self._session = 0  # bumped on reset: the page drops its buffer
        self._state: dict = {}
        self._state_seq = 0  # bumped on publish: a page that has this state is not sent it again
        self._disabled: set[str] = set()  # electrodes switched off on the page (CHANNELS names)

    def set_enabled(self, electrode: str, enabled: bool) -> tuple[bool, ...]:
        """From the page: switch an electrode (TP9, AF7, AF8, TP10) on or off."""
        if electrode not in CHANNELS:
            raise ValueError(f"unknown electrode {electrode!r}")
        with self._lock:
            (self._disabled.discard if enabled else self._disabled.add)(electrode)
            return tuple(c in self._disabled for c in CHANNELS)

    def disabled(self) -> tuple[bool, ...]:
        with self._lock:
            return tuple(c in self._disabled for c in CHANNELS)

    def clear_disabled(self) -> None:
        with self._lock:
            self._disabled.clear()

    def reset(self) -> None:
        with self._lock:
            self._session += 1
            self._seq = 0

    def push(self, sig: Signal) -> None:
        k = sig.t.size
        if k == 0:
            return
        if k > self.n:
            sig = Signal(sig.t[-self.n:], sig.data[:, -self.n:])
            k = self.n
        with self._lock:
            idx = (self._seq + np.arange(k)) % self.n
            self._t[idx] = sig.t
            self._x[:, idx] = sig.data[:self.rows]
            self._seq += k

    def publish(self, state: dict) -> None:
        with self._lock:
            self._state = state
            self._state_seq += 1

    def since(self, seq: int, session: int | None = None, state_seq: int | None = None) -> dict:
        """Samples after `seq` (all that are kept if `seq` is unknown or from an
        earlier session), and the latest state unless the caller already has
        `state_seq` (the state, with its spectrum, changes at update_hz, while
        the page polls faster)."""
        with self._lock:
            oldest = max(0, self._seq - self.n)
            restart = session != self._session or not oldest <= seq <= self._seq
            start = oldest if restart else seq
            idx = np.arange(start, self._seq) % self.n
            return {
                "session": self._session,
                "seq": self._seq,
                "restart": restart,
                "t": np.round(self._t[idx], 4).tolist(),
                "x": np.round(self._x[:, idx], 1).tolist(),
                "state_seq": self._state_seq,
                "state": None if state_seq == self._state_seq and not restart else self._state,
            }
