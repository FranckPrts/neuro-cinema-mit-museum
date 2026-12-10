"""What the EEG and heart streams carry, per phase and per /nc/worn value: the stand check.

    python bench/eeg/analyse.py SESSION --streams         # any session; stand-check sessions print it anyway

Since 0.17.0 EEG (raw signal, quality, head-average bands) and /nc/heart
stream whatever /nc/worn says, and TouchDesigner gates on /nc/worn. Since
0.22.0 the per-electrode bands and the blinks are no longer sent over OSC (they
are on the /eeg page only); the report still shows them, read from the App's
own state during the replay, and labels them so.
This replays a bench session through the engine's own `App` (engine state,
/worn, heart rate, EEG), with the recorded IMU, EEG and PPG standing in for the
headset, and reports per phase:

  /worn      share of time at each value (-1 no data, 0 stand, 1 head, 2 hands)
  raw        the signal sent on /nc/eeg/tp9 ... (uV): range (min, 1st and 99th
             percentile, max) and RMS
  quality    /nc/eeg/quality per electrode: good, ok, bad, off, waiting
  bands      per-electrode bands (not sent over OSC, the /eeg page only): share of
             updates unknown (all 0), the median of each band otherwise, and the
             median sum (1 when it is real)
  head       /nc/eeg/delta ... /nc/eeg/gamma (head average, one band per address):
             share unknown (all 0), median bands otherwise
  blinks     blinks the detector found, per minute (not sent over OSC, the /eeg page only)
  heart      /nc/heart bpm: share at -1, and the bpm it sends otherwise; off a
             head, the ones measured there (false) apart from a head's last
             bpm still held after the put-down (heart_rate.hold_s)

then the same streams grouped by /worn value, which is what a receiver gating
on /worn sees.

The replay runs as the installation does: `osc.mute_when_not_worn` off (the
0.17.0 default), `interaction.auto_calibrate` off, and /cmd/recalibrate sent,
as TouchDesigner would, when a "put_on" phase ends (the wearer is settled and
still). The headset counts as already known to the engine (no swap wait). The
engine reads the stand noise file (run/stand-noise.json) as nc-engine does: its
stand floor is how ACTIVE and IN_HANDS go back to IDLE (/worn 0) once the
headset lies on its stand, so without one /worn never returns to 0. The replay
reads a copy and never writes the file itself. /worn, quality, the per-electrode
bands and the heart rate are sampled `SAMPLE_HZ` times a second of session time,
with the OSC rules for unknown; the head average is the last row of
/nc/eeg/<band> the engine sent; the raw signal is every message the engine
sent; blinks are every one the detector found (App._eeg_blinks). /nc/eeg/status
(parked, osc.send_status) is not used.
"""

from __future__ import annotations

import contextlib
import copy
import math
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from protocol import NOT_WORN, SKIPPED
from session import Session

from neurocinema.app import App, _values
from neurocinema.config import Config, ConfigError, EegConfig, _coerce, repo_path
from neurocinema.eeg import CHANNELS, OSC_NAMES, VERDICT_WORDS

STEP_S = 0.01  # the replay's loop period (nc-engine loops at 200 Hz; 100 Hz is plenty here)
FRESH_S = 2.0  # a /nc/heart bpm younger than this was just measured (one per update_every_s, 1 s)
SAMPLE_HZ = 4.0  # /worn, quality, bands, heart sampled this often (EEG updates at 4 Hz by default)
SETTLE_S = 5.0  # skipped at the start of each phase: the change-over, and windows filling
WORN_WORDS = {-1: "no data", 0: "stand", 1: "head", 2: "hands"}
QUALITY_ORDER = ("good", "ok", "bad", "off", "waiting")


@dataclass(frozen=True)
class _Ppg:
    t: float
    ambient: float
    infrared: float
    red: float


class ReplaySource:
    """The recorded headset, as the App sees a `muse_direct` headset manager."""

    def __init__(self, session: Session, headset: str, stale_after_s: float):
        self.imu = sorted(session.imu, key=lambda s: s.t)
        self.chunks = list(session.chunks)
        ppg = session.ppg if session.ppg is not None else np.zeros((0, 4))
        self.ppg = [_Ppg(*map(float, row)) for row in ppg]
        self.headset = headset
        self.stale = stale_after_s
        self.t = 0.0
        self._i = {"imu": 0, "eeg": 0, "ppg": 0}
        self._last: float | None = None

    def start_t(self) -> float:
        return min(x[0].t for x in (self.imu, self.chunks, self.ppg) if x)

    def end_t(self) -> float:
        return max(x[-1].t for x in (self.imu, self.chunks, self.ppg) if x)

    def _take(self, key: str, items: list) -> list:
        i = j = self._i[key]
        while j < len(items) and items[j].t <= self.t:
            j += 1
        self._i[key] = j
        if j > i:
            self._last = max(self._last or -math.inf, items[j - 1].t)
        return items[i:j]

    # --- what App calls -------------------------------------------------------------------
    def poll(self) -> list:
        return self._take("imu", self.imu)

    def poll_eeg(self) -> list:
        return self._take("eeg", self.chunks)

    def poll_ppg(self) -> list:
        return self._take("ppg", self.ppg)

    def now(self) -> float:
        return self.t

    def connected(self) -> bool:
        return self._last is not None and self.t - self._last <= self.stale

    def headset_id(self) -> str | None:
        return self.headset if self.connected() else None

    def last_receive(self) -> float | None:
        return self._last

    def rate_hz(self) -> float:
        return 52.0

    def reset(self) -> None:
        pass


class Collector:
    """Stub OSC output: keeps the raw signal, with the replay time, and the head
    average as rows of /nc/eeg/<band> (sent back to back, in band order)."""

    def __init__(self, prefix: str):
        self.now = 0.0
        self.prefix = prefix
        self.raw_addr = {f"{prefix}/eeg/{n}": i for i, n in enumerate(OSC_NAMES)}
        self.band_addr: dict[str, int] = {}  # set_bands, once the App knows its bands
        self.raw: list[list[tuple[float, float]]] = [[] for _ in OSC_NAMES]
        self.head: list[float] | None = None  # the last complete head-average row sent
        self._row: list[float] = []

    def set_bands(self, band_names: list[str]) -> None:
        self.band_addr = {f"{self.prefix}/eeg/{b}": i for i, b in enumerate(band_names)}

    def send(self, address: str, *args: object) -> None:
        i = self.raw_addr.get(address)
        if i is not None:
            self.raw[i].append((self.now, float(args[0])))
            return
        b = self.band_addr.get(address)
        if b is None:
            return
        if b == 0:
            self._row = []
        if b == len(self._row):  # in order; anything else is a partial row, dropped
            self._row.append(float(args[0]))
            if len(self._row) == len(self.band_addr):
                self.head = self._row
                self._row = []
        else:
            self._row = []


@dataclass
class Sample:
    t: float
    worn: int
    reason: str
    state: str
    quality: tuple[str, ...]  # per electrode, VERDICT_WORDS
    bands: list[list[float]]  # per electrode, from the App's state (not OSC; all 0 = unknown)
    head: list[float]  # the last /nc/eeg/<band> row sent (all 0 = unknown)
    bpm: float  # as /nc/heart (-1 = unknown)
    heart_quality: float
    heart_age: float  # as /nc/heart: seconds since the bpm was measured (-1 = unknown)


@dataclass
class Replayed:
    samples: list[Sample]
    raw: list[np.ndarray]  # per electrode: (n, 2) t, value as sent
    blinks: np.ndarray  # (n, 2) t_start, amplitude: the detector's (App._eeg_blinks), not OSC
    band_names: list[str]
    calibrate_at: list[float]
    has_ppg: bool
    stand_floor_dps: float | None = None  # the stand noise floor the engine started with
    headset: str = ""


def stream_config(base: Config, session: Session, eeg: EegConfig) -> Config:
    """The engine config for the replay: `base`, the session's [eeg] (already with --set),
    its [heart_rate] if recorded, and the installation's streaming rules."""
    cfg = copy.deepcopy(base)
    cfg.eeg = copy.deepcopy(eeg)
    cfg.eeg.enabled = True
    cfg.eeg.aux = False  # bench sessions keep the four electrodes
    for key, value in (session.meta.get("heart_rate_config") or {}).items():
        if hasattr(cfg.heart_rate, key):
            with contextlib.suppress(ConfigError):  # a setting from an older engine
                setattr(cfg.heart_rate, key, _coerce(getattr(cfg.heart_rate, key), value, f"heart_rate.{key}"))
    cfg.heart_rate.enabled = session.ppg is not None
    cfg.osc.mute_when_not_worn = False  # the 0.17.0 default: everything streams
    cfg.interaction.auto_calibrate = False  # TouchDesigner asks (below)
    # The engine needs the stand floor to see a put-down: read the real file,
    # through a throw-away copy, so the replay never writes run/stand-noise.json.
    src = repo_path(base.interaction.stand_noise_file) if base.interaction.stand_noise_file else None
    copy_path = Path(tempfile.mkdtemp(prefix="nc-stand-noise-")) / "stand-noise.json"
    if src is not None and src.exists():
        shutil.copyfile(src, copy_path)
    cfg.interaction.stand_noise_file = str(copy_path)
    return cfg


def recalibrate_times(session: Session) -> list[float]:
    """When TouchDesigner would send /cmd/recalibrate: as each put_on phase ends."""
    return [end for name, _, end in session.phases() if name == "put_on"]


def replay(session: Session, cfg: Config, calibrate: bool = True) -> Replayed:
    # The Bluetooth name first: the stand noise file is keyed by it (as without a registry entry).
    headset = str(session.meta.get("headset_name") or session.meta.get("headset") or "recorded")
    source = ReplaySource(session, headset, cfg.headsets.stale_after_s)
    out = Collector(cfg.osc.prefix)
    app = App(cfg, source, out)
    band_names = list(app.eeg.band_names)
    out.set_bands(band_names)
    app.engine.headset = headset  # already known: not a swapped-in headset waiting for its stand
    floor = app.engine.floor.value()
    blinks: dict[float, float] = {}  # t_start -> amplitude, each blink once
    n_bands = len(band_names)
    commands = recalibrate_times(session) if calibrate else []
    pending = list(commands)
    samples: list[Sample] = []
    t, end = source.start_t(), source.end_t()
    next_sample = t
    while t <= end:
        source.t = out.now = t
        while pending and pending[0] <= t:
            pending.pop(0)
            app.handle_command("recalibrate", (), t)
        app.step()
        for t0, _t1, amp in app._eeg_blinks:  # the last minute: dedupe on t_start
            blinks.setdefault(t0, amp)
        if t >= next_sample:
            next_sample += 1.0 / SAMPLE_HZ
            worn = app._worn or (-1, "no data")
            r = app._eeg_state
            h = app._heart_reading
            quality = tuple(VERDICT_WORDS[v] for v in r.verdict) if r is not None else ("waiting",) * len(CHANNELS)
            bands = [_values(r.relative[i] if r is not None and r.relative is not None else None, n_bands, 4)
                     for i in range(len(CHANNELS))]
            head = list(out.head) if out.head is not None else [0.0] * n_bands
            bpm = -1.0 if h is None or h.bpm is None else round(h.bpm, 1)
            age = -1.0 if h is None or h.age_s is None else h.age_s
            samples.append(Sample(t, worn[0], worn[1], app.engine.state.value, quality, bands, head, bpm,
                                  0.0 if h is None else h.quality, age))
        t += STEP_S
    raw = [np.array(r, dtype=float).reshape(-1, 2) for r in out.raw]
    blink_rows = np.array(sorted(blinks.items()), dtype=float).reshape(-1, 2)
    return Replayed(samples, raw, blink_rows, band_names, commands,
                    session.ppg is not None, floor, headset)


# --- statistics ---------------------------------------------------------------------------------


@dataclass
class StreamStats:
    label: str
    seconds: float = 0.0
    worn: dict[str, float] = field(default_factory=dict)  # share per /worn word
    reasons: dict[str, float] = field(default_factory=dict)
    raw: dict[str, dict[str, float]] = field(default_factory=dict)  # electrode -> min p1 p99 max rms
    quality: dict[str, dict[str, float]] = field(default_factory=dict)  # electrode -> word -> share
    bands_unknown: dict[str, float] = field(default_factory=dict)  # electrode -> share unknown (all 0)
    bands_med: dict[str, dict[str, float]] = field(default_factory=dict)  # electrode -> band -> median
    bands_sum: dict[str, float] = field(default_factory=dict)  # electrode -> median sum when known
    head_unknown: float = float("nan")
    head_med: dict[str, float] = field(default_factory=dict)
    blinks: int = 0
    blinks_per_min: float = float("nan")
    heart_unknown: float = float("nan")  # nan = no PPG recorded
    # The bpm sent (not -1): n, min, median, max, and `fresh`, how many of them
    # were measured in this phase (age under FRESH_S). Off a head, fresh ones
    # are false; the others are a head's last bpm still held (hold_s).
    bpm: dict[str, float] = field(default_factory=dict)
    expect_head: bool | None = None  # True: a head (bpm is real); False: off a head (any bpm is false)


def _share(values: list, keys) -> dict:
    c = Counter(values)
    return {k: c[k] / len(values) for k in keys} if values else {}


def _stats(label: str, samples: list[Sample], spans: list[tuple[float, float]], rep: Replayed,
           expect_head: bool | None) -> StreamStats:
    st = StreamStats(label, expect_head=expect_head)
    st.seconds = len(samples) / SAMPLE_HZ
    if not samples:
        return st
    st.worn = {WORN_WORDS[k]: v for k, v in _share([s.worn for s in samples], WORN_WORDS).items() if v}
    reasons = Counter(s.reason for s in samples)
    st.reasons = {k: v / len(samples) for k, v in reasons.most_common()}
    names = rep.band_names
    for i, ch in enumerate(CHANNELS):
        r = rep.raw[i]
        sel = np.zeros(len(r), bool)
        for a, b in spans:
            sel |= (r[:, 0] >= a) & (r[:, 0] < b)
        v = r[sel, 1]
        if len(v):
            st.raw[ch] = {"min": float(v.min()), "p1": float(np.percentile(v, 1)),
                          "p99": float(np.percentile(v, 99)), "max": float(v.max()),
                          "rms": float(np.sqrt(np.mean(v ** 2)))}
        st.quality[ch] = _share([s.quality[i] for s in samples], QUALITY_ORDER)
        rows = np.array([s.bands[i] for s in samples])
        known = rows[rows.sum(axis=1) > 0]  # unknown: all 0
        st.bands_unknown[ch] = 1.0 - len(known) / len(rows)
        if len(known):
            st.bands_med[ch] = dict(zip(names, map(float, np.median(known, axis=0))))
            st.bands_sum[ch] = float(np.median(known.sum(axis=1)))
    head = np.array([s.head for s in samples])
    known = head[head.sum(axis=1) > 0]
    st.head_unknown = 1.0 - len(known) / len(head)
    if len(known):
        st.head_med = dict(zip(names, map(float, np.median(known, axis=0))))
    b = rep.blinks
    st.blinks = int(sum(((b[:, 0] >= a) & (b[:, 0] < e)).sum() for a, e in spans)) if len(b) else 0
    span_s = sum(e - a for a, e in spans)
    st.blinks_per_min = st.blinks / span_s * 60.0 if span_s > 0 else float("nan")
    if rep.has_ppg:
        bpm = np.array([s.bpm for s in samples])
        st.heart_unknown = float(np.mean(bpm < 0))
        age = np.array([s.heart_age for s in samples])
        sent = bpm[bpm >= 0]
        if len(sent):
            st.bpm = {"n": float(len(sent)), "min": float(sent.min()), "median": float(np.median(sent)),
                      "max": float(sent.max()), "fresh": float(np.sum((bpm >= 0) & (age < FRESH_S)))}
    return st


def phase_stats(session: Session, rep: Replayed) -> list[StreamStats]:
    out = []
    for name, start, end in session.phases():
        if name in SKIPPED:
            continue
        a = start + SETTLE_S
        samples = [s for s in rep.samples if a <= s.t < end]
        expect = not (name in NOT_WORN or name == "in_hands")
        out.append(_stats(name, samples, [(a, end)], rep, expect))
    return out


def worn_stats(session: Session, rep: Replayed) -> list[StreamStats]:
    """The streams grouped by /worn value: what a receiver gating on /worn sees.
    put_on phases and the first SETTLE_S of each phase are left out."""
    keep = []
    for name, start, end in session.phases():
        if name not in SKIPPED:
            keep += [s for s in rep.samples if start + SETTLE_S <= s.t < end]
    out = []
    for value, word in WORN_WORDS.items():
        samples = [s for s in keep if s.worn == value]
        if not samples:
            continue
        half = 0.5 / SAMPLE_HZ
        spans = [(s.t - half, s.t + half) for s in samples]
        out.append(_stats(f"worn {value} ({word})", samples, spans, rep, None))
    return out


# --- report ---------------------------------------------------------------------------------------


def _f(v: float, fmt: str) -> str:
    return "-" if v is None or not np.isfinite(v) else format(v, fmt)


def _pct(v: float) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.0%}"


def report(stats: list[StreamStats], rep: Replayed, title: str) -> str:
    names = rep.band_names
    lines = [f"== streams {title}"]
    lines.append(f"{'':12s} {'secs':>5s}  /worn")
    for s in stats:
        worn = ", ".join(f"{k} {v:.0%}" for k, v in s.worn.items()) or "-"
        reasons = ", ".join(f"{k} {v:.0%}" for k, v in list(s.reasons.items())[:3])
        lines.append(f"{s.label:12s} {s.seconds:5.0f}  {worn}   ({reasons})")
    lines.append("")
    lines.append("raw signal sent (uV)   " + f"{'min':>8s} {'p1':>8s} {'p99':>8s} {'max':>8s} {'RMS':>7s}")
    for s in stats:
        for ch in CHANNELS:
            r = s.raw.get(ch)
            if r is None:
                lines.append(f"{s.label:12s} {ch:5s}      -")
                continue
            lines.append(f"{s.label:12s} {ch:5s}     {r['min']:8.1f} {r['p1']:8.1f} {r['p99']:8.1f} "
                         f"{r['max']:8.1f} {r['rms']:7.1f}")
    lines.append("")
    lines.append("quality              " + " ".join(f"{q:>7s}" for q in QUALITY_ORDER))
    for s in stats:
        for ch in CHANNELS:
            q = s.quality.get(ch, {})
            lines.append(f"{s.label:12s} {ch:5s}   " + " ".join(f"{_pct(q.get(w, float('nan'))):>7s}"
                                                             for w in QUALITY_ORDER))
    lines.append("")
    lines.append("bands per electrode (not sent over OSC, the /eeg page only)")
    lines.append("                      " + f"{'unk':>5s} " + " ".join(f"{b:>6s}" for b in names) + f" {'sum':>5s}")
    for s in stats:
        for ch in CHANNELS:
            med = s.bands_med.get(ch, {})
            vals = " ".join(f"{_f(med.get(b, float('nan')), '6.2f'):>6s}" for b in names)
            lines.append(f"{s.label:12s} {ch:5s}  {_pct(s.bands_unknown.get(ch, float('nan'))):>5s} {vals} "
                         f"{_f(s.bands_sum.get(ch, float('nan')), '5.2f'):>5s}")
    lines.append("")
    lines.append("head average (/nc/eeg/<band>)")
    lines.append("                      " + f"{'unk':>5s} " + " ".join(f"{b:>6s}" for b in names))
    for s in stats:
        vals = " ".join(f"{_f(s.head_med.get(b, float('nan')), '6.2f'):>6s}" for b in names)
        lines.append(f"{s.label:12s}        {_pct(s.head_unknown):>5s} {vals}")
    lines.append("")
    lines.append("blinks (detector, not sent over OSC) and heart (/nc/heart)")
    lines.append("                      " + f"{'blinks':>6s} {'/min':>6s}   {'bpm -1':>6s}  bpm sent (n, min / median / max)")
    for s in stats:
        if not rep.has_ppg:
            heart = "  no PPG recorded"
        elif s.bpm:
            b = s.bpm
            note = ""
            if s.expect_head is False:
                held = b["n"] - b["fresh"]
                note = (f"  FALSE: {b['fresh']:.0f} measured off a head" if b["fresh"] else "") + \
                       (f"  ({held:.0f} held from the head)" if held else "")
            heart = (f"  {_pct(s.heart_unknown):>6s}  {b['n']:.0f} x, {b['min']:.0f} / {b['median']:.0f} / "
                     f"{b['max']:.0f}{note}")
        else:
            heart = f"  {_pct(s.heart_unknown):>6s}  none"
        lines.append(f"{s.label:12s}        {s.blinks:6d} {_f(s.blinks_per_min, '6.1f')} {heart}")
    return "\n".join(lines)


def summary(phases: list[StreamStats], rep: Replayed) -> str:
    """A few lines answering: what does a receiver get off a head?"""
    lines = ["== off a head (stand and in-hands phases) against on a head"]
    off = [s for s in phases if s.expect_head is False and s.seconds]
    on = [s for s in phases if s.expect_head and s.seconds]
    for group, label in ((off, "off a head"), (on, "on a head")):
        if not group:
            continue
        for s in group:
            raw = [r["rms"] for r in s.raw.values()]
            parts = [f"raw RMS {min(raw):.0f}-{max(raw):.0f} uV" if raw else "no raw",
                     f"head avg unknown {_pct(s.head_unknown)}",
                     "electrode bands (not OSC) unknown " + "/".join(_pct(s.bands_unknown.get(ch, float("nan"))) for ch in CHANNELS),
                     f"blinks (not OSC) {_f(s.blinks_per_min, '.1f')}/min"]
            if rep.has_ppg:
                parts.append(f"heart -1 {_pct(s.heart_unknown)}" + (
                    f", bpm {s.bpm['median']:.0f} sent {s.bpm['n']:.0f}x ({s.bpm['fresh']:.0f} measured here)"
                    if s.bpm else ""))
            lines.append(f"  {label:10s} {s.label:12s} " + "; ".join(parts))
    return "\n".join(lines)


def run(session: Session, base: Config, eeg: EegConfig) -> tuple[str, dict]:
    """The stream report as text, and its numbers (for --json)."""
    from dataclasses import asdict

    cfg = stream_config(base, session, eeg)
    rep = replay(session, cfg)
    phases = phase_stats(session, rep)
    by_worn = worn_stats(session, rep)
    head = (f"(replayed through the App; /cmd/recalibrate at "
            f"{', '.join(f'{t - session.phases()[0][1]:.0f} s' for t in rep.calibrate_at) or 'never'}; "
            f"PPG {'recorded' if rep.has_ppg else 'not recorded'}; first {SETTLE_S:g} s of each phase skipped)")
    if rep.stand_floor_dps is not None:
        head += f"\nstand noise floor for {rep.headset}: {rep.stand_floor_dps:.3f} deg/s (from the stand noise file)"
    else:
        head += (f"\nWARNING no stand noise floor for {rep.headset} in the stand noise file: /worn cannot go back "
                 "to 0 until the engine learns one on the stand (idle). Run nc-engine with this headset on its "
                 "stand first, or the /worn rows are not what the museum would see")
    text = "\n\n".join([report(phases, rep, "per phase " + head), report(by_worn, rep, "per /worn value"),
                        summary(phases, rep)])
    return text, {"phases": [asdict(s) for s in phases], "by_worn": [asdict(s) for s in by_worn]}
