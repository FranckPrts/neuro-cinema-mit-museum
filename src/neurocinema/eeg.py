"""Relative EEG band powers and electrode contact from the Muse 2 (Layer C).

Input: the four electrodes TP9, AF7, AF8, TP10 at 256 Hz, in 12-sample chunks
(`ble.EegChunk`). Every update looks at the last `window_s` of signal,
counted in samples (default 2 s = 512 samples):

1. Welch spectrum per electrode: 1 s segments (256 samples, 1 Hz bins), 50 %
   overlap, ending at the newest sample; mean removed and a Hann window per
   segment; the segments' spectra averaged. No filters, no notch: mains (50 or
   60 Hz) is outside the bands.
2. Band power = sum of the spectrum bins in the band, lower edge included,
   upper excluded: delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz.
3. Relative power = band power / the 1-45 Hz total, per electrode; the five
   sum to 1.
4. The relative powers are averaged over the usable electrodes: good contact
   and no lost packet (a chunk of exact zeros) in the window.

No artifact gating: blinks, eye movement and head movement mostly raise delta,
jaw and forehead muscles mostly raise gamma, and those are left in on purpose
(docs/layer-c-design-notes.md). The bands are unknown (`bands` is None) only
when no electrode is usable, the window is not full yet, or nothing has
arrived for `STALE_S`. A chunk lost on all electrodes (headset packet counter,
or more than `MAX_ARRIVAL_GAP_S` without data) starts the window over, so it
is unknown until a full window has arrived after the gap.

Contact, per electrode, from the same window: "off" when the (linearly
detrended) signal is flat, swings like a floating electrode, or sits at the
ends of the converter's range (railed), "poor" when
mains pickup is large next to the 1-45 Hz power (a high-impedance contact
picks up mains), "good" otherwise, "waiting" while the window fills.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ble import EEG_CHANNELS, EEG_RATE_HZ
from .config import EegConfig

BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0),
         ("gamma", 30.0, 45.0))
BAND_NAMES = tuple(name for name, _, _ in BANDS)
CHANNELS = EEG_CHANNELS
SEGMENT_S = 1.0  # Welch segment: 1 Hz bins
LINE_HALF_WIDTH_HZ = 2.0  # mains band for the contact check: line_hz +- this
# No EEG this long: the bands are unknown.
STALE_S = 1.0
# More than this between two chunks' arrival: treated as lost chunks. Bluetooth
# delivers in bursts with pauses of a few hundred ms, so this is well above that.
MAX_ARRIVAL_GAP_S = 1.0

# muselsl's 12-bit EEG spans -1000..+999.5 uV. More than RAIL_FRACTION of the
# window this close to either end: the electrode is railed (no contact).
RAIL_UV = 995.0
RAIL_FRACTION = 0.05

GOOD, POOR, OFF, WAITING = "good", "poor", "off", "waiting"


@dataclass(frozen=True)
class EegReading:
    bands: tuple[float, ...] | None  # relative power per BAND_NAMES, averaged; None = unknown
    contact: tuple[str, ...]  # per CHANNELS: "good" | "poor" | "off" | "waiting"
    used: tuple[bool, ...]  # per CHANNELS: went into `bands`
    # Why `bands` is None: "no_data", "filling", "lost_chunk", "no_good_electrode".
    why: str | None = None
    # What the contact verdict was made from, per CHANNELS (empty while waiting):
    # detrended std in microvolts, mains power / 1-45 Hz power, share of samples railed.
    std_uv: tuple[float, ...] = ()
    line_ratio: tuple[float, ...] = ()
    railed: tuple[float, ...] = ()


def welch(x: np.ndarray, rate_hz: float, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density of each row of x: (freqs, psd[rows, freqs]).

    Segments of `nperseg` with 50 % overlap, aligned to the end of x (newest
    sample), mean removed, periodic Hann window, one-sided density.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[1]
    if n < nperseg:
        raise ValueError(f"need at least {nperseg} samples, got {n}")
    step = nperseg // 2
    starts = range(n - nperseg, -1, -step)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nperseg) / nperseg)
    scale = 1.0 / (rate_hz * np.sum(window ** 2))
    psd = np.zeros((x.shape[0], nperseg // 2 + 1))
    count = 0
    for s in starts:
        seg = x[:, s:s + nperseg]
        seg = (seg - seg.mean(axis=1, keepdims=True)) * window
        psd += np.abs(np.fft.rfft(seg, axis=1)) ** 2
        count += 1
    psd *= scale / count
    psd[:, 1:-1] *= 2.0  # one-sided: fold the negative frequencies in (not DC / Nyquist)
    return np.fft.rfftfreq(nperseg, 1.0 / rate_hz), psd


def band_powers(freqs: np.ndarray, psd: np.ndarray) -> np.ndarray:
    """Power per band (rows of psd x BANDS): sum of the bins with lo <= f < hi."""
    return np.stack([psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for _, lo, hi in BANDS], axis=1)


def relative_band_powers(x: np.ndarray, rate_hz: float = EEG_RATE_HZ) -> np.ndarray:
    """Relative band powers of each row of x (rows x BANDS), each row summing to 1.

    NaN for a row with no power in 1-45 Hz."""
    freqs, psd = welch(x, rate_hz, int(round(rate_hz * SEGMENT_S)))
    bp = band_powers(freqs, psd)
    total = bp.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, bp / total, np.nan)


def contact(std_uv: float, line_ratio: float, cfg: EegConfig, railed: bool = False) -> str:
    if railed or not cfg.contact_min_std_uv <= std_uv <= cfg.contact_max_std_uv:
        return OFF
    if line_ratio > cfg.contact_max_line_ratio:
        return POOR
    return GOOD


def detrended_std(x: np.ndarray) -> np.ndarray:
    """Std of each row after removing its least-squares straight line."""
    n = x.shape[1]
    t = np.arange(n) - (n - 1) / 2.0
    centred = x - x.mean(axis=1, keepdims=True)
    slope = centred @ t / np.dot(t, t)
    return np.std(centred - slope[:, None] * t, axis=1)


class EegBands:
    """Keeps the last window of the four electrodes and turns it into an `EegReading`."""

    def __init__(self, cfg: EegConfig, rate_hz: float = EEG_RATE_HZ):
        self.cfg = cfg
        self.rate_hz = rate_hz
        self.n = int(round(cfg.window_s * rate_hz))  # window, in samples
        self.nperseg = int(round(rate_hz * SEGMENT_S))
        if self.n < self.nperseg:
            raise ValueError("eeg.window_s must be at least one Welch segment (1 s)")
        n_ch = len(CHANNELS)
        self._buf = np.zeros((n_ch, self.n))
        self._zero = np.zeros((n_ch, self.n), dtype=bool)  # sample came from a lost (zeroed) packet
        self.reset()

    def reset(self) -> None:
        """Forget everything (headset changed or link lost)."""
        self._pos = 0  # next write index in the ring buffers
        self._filled = 0  # samples in the window since the last (re)start
        self._last_t: float | None = None
        self._after_loss = False
        self._zero[:] = False

    def add(self, t: float, data: np.ndarray, lost_before: int = 0) -> None:
        """One chunk: `data` is (4, k) microvolts, rows CHANNELS; `t` the arrival
        time of its last sample; `lost_before` whole chunks missing before it."""
        data = np.asarray(data, dtype=float)
        if self._last_t is not None and (lost_before > 0 or t - self._last_t > MAX_ARRIVAL_GAP_S):
            # A hole on every electrode: never splice the two sides into one window.
            self._filled = 0
            self._zero[:] = False
            self._after_loss = True
        k = data.shape[1]
        idx = (self._pos + np.arange(k)) % self.n
        self._buf[:, idx] = data
        self._zero[:, idx] = np.all(data == 0.0, axis=1)[:, None]
        self._pos = (self._pos + k) % self.n
        self._filled = min(self.n, self._filled + k)
        self._last_t = t

    def update(self, now: float) -> EegReading:
        n_ch = len(CHANNELS)
        waiting = (WAITING,) * n_ch
        unused = (False,) * n_ch
        if self._last_t is None or now - self._last_t > STALE_S:
            return EegReading(None, waiting, unused, "no_data")
        if self._filled < self.n:
            return EegReading(None, waiting, unused, "lost_chunk" if self._after_loss else "filling")
        self._after_loss = False
        x = np.roll(self._buf, -self._pos, axis=1)  # oldest sample first
        freqs, psd = welch(x, self.rate_hz, self.nperseg)
        bp = band_powers(freqs, psd)
        total = bp.sum(axis=1)
        line = psd[:, np.abs(freqs - self.cfg.line_hz) <= LINE_HALF_WIDTH_HZ].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            line_ratio = np.where(total > 0, line / total, np.inf)
        std = detrended_std(x)
        railed = np.mean(np.abs(x) >= RAIL_UV, axis=1)
        quality = tuple(contact(float(std[i]), float(line_ratio[i]), self.cfg, bool(railed[i] > RAIL_FRACTION))
                        for i in range(n_ch))
        why = {"std_uv": tuple(float(v) for v in std), "line_ratio": tuple(float(v) for v in line_ratio),
               "railed": tuple(float(v) for v in railed)}
        lost_packet = self._zero.any(axis=1)
        used = np.array([quality[i] == GOOD and not lost_packet[i] and total[i] > 0 for i in range(n_ch)])
        if not used.any():
            return EegReading(None, quality, unused, "no_good_electrode", **why)
        rel = bp[used] / total[used, None]
        bands = tuple(float(v) for v in rel.mean(axis=0))
        return EegReading(bands, quality, tuple(bool(u) for u in used), **why)
