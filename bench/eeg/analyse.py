"""Replay an EEG bench session through the engine's EEG code; tune the contact thresholds.

    python bench/eeg/analyse.py bench/eeg/recordings/P01_20261202-091500
    python bench/eeg/analyse.py SESSION --set contact_max_std_uv=400 --set contact_max_line_ratio=3
    python bench/eeg/analyse.py SESSION --json out.json

For each protocol phase (protocol.py) and electrode it prints what the engine
would have decided (good / poor / off), and the numbers it decided from: the
detrended std (uV), mains pickup (x the 1-45 Hz power) and the share of
railed samples. Then the band powers per phase (alpha should rise with eyes
closed), and suggested thresholds: wide enough that every worn phase reads
"good", checked against the stand. The suggestion is replayed too, so you
see what it would change. Thresholds come from the session's config
(meta.json) unless --set overrides them.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from protocol import NOT_WORN, WORN  # noqa: E402
from session import Session, load_session  # noqa: E402

from neurocinema.config import EegConfig  # noqa: E402
from neurocinema.eeg import BAND_NAMES, CHANNELS, GOOD, OFF, POOR, EegBands, EegReading  # noqa: E402

UPDATE_HZ = 10.0
STILL = ("open", "closed", "watch")
# Margins on top of what the worn phases showed, for the suggestion.
STD_MARGIN = 1.2
LINE_MARGIN = 1.3
# Never suggest tighter than this: one calm session must not shut out the next
# visitor who blinks or clenches more.
STD_FLOOR_UV = 100.0
LINE_FLOOR = 0.5


def replay(session: Session, cfg: EegConfig, rate_hz: float = UPDATE_HZ) -> list[tuple[float, EegReading]]:
    """What the engine would have computed, `rate_hz` times a second of session time."""
    bands = EegBands(cfg)
    out = []
    next_t = None
    for c in session.chunks:
        bands.add(c.t, c.data, c.lost_before)
        if next_t is None:
            next_t = c.t
        while c.t >= next_t:
            out.append((c.t, bands.update(c.t)))
            next_t += 1.0 / rate_hz
    return out


@dataclass
class ElectrodeStats:
    n: int = 0
    good: float = 0.0  # share of windows
    poor: float = 0.0
    off: float = 0.0
    std_med: float = float("nan")
    std_p95: float = float("nan")
    std_p99: float = float("nan")
    std_p5: float = float("nan")
    line_med: float = float("nan")
    line_p95: float = float("nan")
    railed: float = float("nan")  # mean share of railed samples


@dataclass
class PhaseStats:
    name: str
    seconds: float
    electrodes: dict[str, ElectrodeStats] = field(default_factory=dict)
    bands_med: dict[str, float] = field(default_factory=dict)
    unknown: float = 0.0  # share of windows with no bands
    gyro_dps: float = float("nan")  # median head turn rate


def phase_stats(session: Session, readings: list[tuple[float, EegReading]], cfg: EegConfig) -> list[PhaseStats]:
    settle = cfg.window_s + 1.0  # skip the change-over at the start of each phase
    out = []
    for name, start, end in session.phases():
        rs = [r for t, r in readings if start + settle <= t < end]
        ps = PhaseStats(name, round(end - start, 1))
        for i, ch in enumerate(CHANNELS):
            known = [r for r in rs if r.std_uv]
            es = ElectrodeStats(n=len(known))
            if known:
                verdict = [r.contact[i] for r in known]
                es.good, es.poor, es.off = (verdict.count(v) / len(known) for v in (GOOD, POOR, OFF))
                std = np.array([r.std_uv[i] for r in known])
                line = np.array([r.line_ratio[i] for r in known])
                line = line[np.isfinite(line)]
                es.std_med, es.std_p5, es.std_p95, es.std_p99 = (float(np.percentile(std, q)) for q in (50, 5, 95, 99))
                if len(line):
                    es.line_med, es.line_p95 = float(np.median(line)), float(np.percentile(line, 95))
                es.railed = float(np.mean([r.railed[i] for r in known]))
            ps.electrodes[ch] = es
        with_bands = [r.bands for r in rs if r.bands is not None]
        ps.unknown = 1.0 - len(with_bands) / len(rs) if rs else 1.0
        if with_bands:
            med = np.median(np.array(with_bands), axis=0)
            ps.bands_med = {b: float(v) for b, v in zip(BAND_NAMES, med)}
        g = session.gyro
        sel = (g[:, 0] >= start + settle) & (g[:, 0] < end) if len(g) else np.zeros(0, bool)
        if sel.any():
            ps.gyro_dps = float(np.median(np.linalg.norm(g[sel, 1:], axis=1)))
        out.append(ps)
    return out


def suggest(stats: list[PhaseStats], cfg: EegConfig) -> tuple[EegConfig, list[str]]:
    """Thresholds that let every worn phase read good, and notes on how well they separate the stand."""
    notes = []
    worn = [p for p in stats if p.name in WORN]
    stand = [p for p in stats if p.name in NOT_WORN]
    worn_std = [e.std_p99 for p in worn for e in p.electrodes.values() if np.isfinite(e.std_p99)]
    worn_line = [e.line_p95 for p in worn for e in p.electrodes.values() if np.isfinite(e.line_p95)]
    if not worn_std:
        return cfg, ["no worn phase with data: nothing to suggest"]
    max_std = float(np.ceil(max(worn_std) * STD_MARGIN / 10.0) * 10.0)
    max_line = float(np.ceil(max(worn_line, default=cfg.contact_max_line_ratio) * LINE_MARGIN * 10.0) / 10.0)
    new = replace(cfg, contact_max_std_uv=max(max_std, STD_FLOOR_UV, cfg.contact_min_std_uv + 1.0),
                  contact_max_line_ratio=max(max_line, LINE_FLOOR))
    worst_std = max(((p.name, ch, e.std_p99) for p in worn for ch, e in p.electrodes.items()
                     if np.isfinite(e.std_p99)), key=lambda x: x[2])
    notes.append(f"largest worn std (99th pct): {worst_std[2]:.0f} uV ({worst_std[1]} in {worst_std[0]})")
    worst_line = max(((p.name, ch, e.line_p95) for p in worn for ch, e in p.electrodes.items()
                      if np.isfinite(e.line_p95)), key=lambda x: x[2], default=None)
    if worst_line:
        notes.append(f"largest worn mains ratio (95th pct): {worst_line[2]:.2f}x ({worst_line[1]} in {worst_line[0]})")
    for p in stand:
        for ch, e in p.electrodes.items():
            if not e.n:
                continue
            caught = (e.railed > 0.05 or e.std_p5 > new.contact_max_std_uv or e.std_p5 < new.contact_min_std_uv
                      or e.line_med > new.contact_max_line_ratio)
            if not caught:
                notes.append(f"WARNING {p.name}/{ch}: on the stand it looks like a worn electrode "
                             f"(std {e.std_med:.0f} uV, mains {e.line_med:.2f}x, railed {e.railed:.0%}); "
                             "these thresholds would call it good")
    return new, notes


def _f(v: float, fmt: str) -> str:
    if not np.isfinite(v):
        return "-"
    width = int(fmt.split(".")[0] or 0)
    if not fmt.endswith("%") and v >= 1000:
        return f"{'>999':>{width}s}"  # mains with nothing in 1-45 Hz: a floating electrode
    return format(v, fmt)


def report(stats: list[PhaseStats], cfg: EegConfig, title: str) -> str:
    lines = [f"== {title}: contact_min_std_uv {cfg.contact_min_std_uv:g}, contact_max_std_uv "
             f"{cfg.contact_max_std_uv:g}, contact_max_line_ratio {cfg.contact_max_line_ratio:g}, "
             f"line_hz {cfg.line_hz:g}, window_s {cfg.window_s:g}"]
    lines.append(f"{'phase':8s} {'elec':5s} {'good':>5s} {'poor':>5s} {'off':>5s}  {'std med':>8s} {'p95':>6s} "
                 f"{'p99':>6s}  {'mains med':>9s} {'p95':>6s}  {'railed':>6s}")
    for p in stats:
        for ch, e in p.electrodes.items():
            lines.append(f"{p.name:8s} {ch:5s} {e.good:5.0%} {e.poor:5.0%} {e.off:5.0%}  {_f(e.std_med, '8.1f')} "
                         f"{_f(e.std_p95, '6.0f')} {_f(e.std_p99, '6.0f')}  {_f(e.line_med, '9.2f')} "
                         f"{_f(e.line_p95, '6.2f')}  {_f(e.railed, '6.0%')}")
    return "\n".join(lines)


def bands_report(stats: list[PhaseStats]) -> str:
    lines = ["== band powers (median share per phase; unknown = no usable electrode)",
             f"{'phase':8s} " + " ".join(f"{b:>6s}" for b in BAND_NAMES) + f" {'unknown':>8s} {'gyro':>8s}"]
    for p in stats:
        vals = " ".join(f"{p.bands_med[b]:6.2f}" if b in p.bands_med else f"{'-':>6s}" for b in BAND_NAMES)
        lines.append(f"{p.name:8s} {vals} {p.unknown:8.0%} {_f(p.gyro_dps, '6.1f')}/s")
    by = {p.name: p for p in stats}
    if "alpha" in by.get("open", PhaseStats("", 0)).bands_med and "alpha" in by.get("closed", PhaseStats("", 0)).bands_med:
        ratio = by["closed"].bands_med["alpha"] / max(by["open"].bands_med["alpha"], 1e-9)
        lines.append(f"alpha eyes closed / open: {ratio:.2f}x "
                     f"({'as expected' if ratio > 1.2 else 'no clear rise: check contact on TP9 / TP10'})")
    return "\n".join(lines)


def session_config(session: Session, overrides: list[str]) -> EegConfig:
    known = {f for f in asdict(EegConfig())}
    saved = {k: v for k, v in session.meta.get("eeg_config", {}).items() if k in known}
    cfg = EegConfig(**saved)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or key not in known:
            raise SystemExit(f"--set expects one of {sorted(known)} as key=value, got {item!r}")
        current = getattr(cfg, key)
        cfg = replace(cfg, **{key: type(current)(value) if not isinstance(current, bool)
                              else value.lower() in ("1", "true", "yes")})
    return cfg


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="a recording folder (bench/eeg/recordings/...)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override an [eeg] setting, e.g. contact_max_std_uv=400 (repeatable)")
    p.add_argument("--json", type=Path, help="also write the numbers as JSON")
    args = p.parse_args(argv)

    session = load_session(args.session)
    if not session.chunks:
        print("no EEG in this session", file=sys.stderr)
        return 1
    cfg = session_config(session, args.set)
    meta = session.meta
    print(f"session {session.folder.name}: headset {meta.get('headset')} ({meta.get('headset_name')}), "
          f"preset {meta.get('preset')}, {len(session.chunks)} chunks, "
          f"{sum(c.lost_before for c in session.chunks)} lost\n")
    stats = phase_stats(session, replay(session, cfg), cfg)
    print(report(stats, cfg, "as configured"))
    print()
    print(bands_report(stats))
    new, notes = suggest(stats, cfg)
    print("\n== suggestion")
    for n in notes:
        print("  " + n)
    print(f"  [eeg] contact_max_std_uv = {new.contact_max_std_uv:g}   (now {cfg.contact_max_std_uv:g})")
    print(f"  [eeg] contact_max_line_ratio = {new.contact_max_line_ratio:g}   (now {cfg.contact_max_line_ratio:g})")
    new_stats = phase_stats(session, replay(session, new), new)
    print()
    print(report(new_stats, new, "with the suggestion"))
    if args.json:
        args.json.write_text(json.dumps({
            "config": asdict(cfg), "suggested": asdict(new), "notes": notes,
            "phases": [asdict(s) for s in stats], "phases_suggested": [asdict(s) for s in new_stats],
        }, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
