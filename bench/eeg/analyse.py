"""Replay an EEG bench session through the engine's EEG code; tune the quality thresholds.

    python bench/eeg/analyse.py bench/eeg/recordings/P01_20261202-091500
    python bench/eeg/analyse.py SESSION --set quality.ok_from_uv=20 --set quality.bad_from_uv=30
    python bench/eeg/analyse.py SESSION --json out.json
    python bench/eeg/analyse.py SESSION --streams          # what EEG and /heart carry off a head

For each protocol phase (protocol.py) and electrode it prints what the engine
would have shown (share of time good / ok / bad / off) and the number it
decided from: the pooled SD (median of 250 ms standard deviations of the
band-passed signal over 3 s, microvolts). Then the band powers per phase
(alpha should rise with eyes closed), the blinks found (one per prompt in
"blinks", few elsewhere), and suggested thresholds: high enough that the still
worn phases read "good", checked against the stand. The suggestion is replayed
too, so you see what it would change. Settings come from the session's config
(meta.json) unless --set overrides them. One session is one head: retune with
several people before changing config/installation.toml.

`--streams` (always on for a stand-check session, `record.py --stand-check`)
adds the stream report (streams.py): the session replayed through the whole
engine, with per phase and per /nc/worn value the raw signal's range and RMS,
quality, head average (/nc/eeg/<band>) and per-electrode bands (how often unknown,
all 0), blinks per minute and /nc/heart (how often -1, and any bpm sent off a
head). Since 0.22.0 the per-electrode bands and blinks are not sent over OSC
(the /eeg page only): the report reads them from the engine's state.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from protocol import NOT_WORN, WORN  # noqa: E402
from session import Session, load_session  # noqa: E402

from neurocinema.config import ConfigError, EegConfig, _coerce  # noqa: E402
from neurocinema.eeg import (  # noqa: E402
    BAD,
    CHANNELS,
    GOOD,
    OFF,
    OK,
    UNKNOWN,
    Blink,
    EegProcessor,
    EegState,
)

UPDATE_HZ = 4.0
STILL = ("open", "closed", "watch", "on_head")
ROOT = HERE.parents[1]
# The suggestion: the still worn phases' 95th-percentile pooled SD, times this...
SD_MARGIN = 1.2
# ...never below the BrainWaves defaults (one calm session must not shut out
# the next visitor), and bad keeps BrainWaves' 1.5x ratio over ok.
OK_FLOOR_UV = 15.0
BAD_OVER_OK = 1.5


def replay(session: Session, cfg: EegConfig, rate_hz: float = UPDATE_HZ) -> tuple[list[tuple[float, EegState]],
                                                                                   list[Blink]]:
    """What the engine would have computed, `rate_hz` times a second of session time, and its blinks."""
    cfg = copy.deepcopy(cfg)
    cfg.aux = False  # bench sessions keep the four electrodes only
    proc = EegProcessor(cfg)
    out, blinks = [], []
    next_t = None
    for c in session.chunks:
        proc.add([c])
        blinks += proc.blinks()
        if next_t is None:
            next_t = c.t
        while c.t >= next_t:
            out.append((c.t, proc.update(c.t)))
            next_t += 1.0 / rate_hz
    return out, blinks


@dataclass
class ElectrodeStats:
    n: int = 0
    good: float = 0.0  # share of updates
    ok: float = 0.0
    bad: float = 0.0
    off: float = 0.0
    sd_med: float = float("nan")  # pooled SD, uV
    sd_p5: float = float("nan")
    sd_p95: float = float("nan")
    sd_p99: float = float("nan")


@dataclass
class PhaseStats:
    name: str
    seconds: float
    electrodes: dict[str, ElectrodeStats] = field(default_factory=dict)
    bands_med: dict[str, float] = field(default_factory=dict)
    unknown: float = 0.0  # share of updates with no head-average bands
    blinks: int = 0
    blink_prompts: int = 0
    gyro_dps: float = float("nan")  # median head turn rate


def phase_stats(session: Session, replayed: tuple[list[tuple[float, EegState]], list[Blink]],
                cfg: EegConfig) -> list[PhaseStats]:
    readings, blinks = replayed
    settle = cfg.quality.window_s + 1.0  # skip the change-over at the start of each phase
    names = [name for name, _, _ in cfg.bands.table()]
    out = []
    for name, start, end in session.phases():
        rs = [r for t, r in readings if start + settle <= t < end]
        ps = PhaseStats(name, round(end - start, 1))
        for i, ch in enumerate(CHANNELS):
            known = [r for r in rs if r.verdict[i] != UNKNOWN]
            es = ElectrodeStats(n=len(known))
            if known:
                verdict = [r.verdict[i] for r in known]
                es.good, es.ok, es.bad, es.off = (verdict.count(v) / len(known) for v in (GOOD, OK, BAD, OFF))
                sd = np.array([r.pooled_sd[i] for r in known])
                sd = sd[np.isfinite(sd)]
                if len(sd):
                    es.sd_med, es.sd_p5, es.sd_p95, es.sd_p99 = (float(np.percentile(sd, q)) for q in (50, 5, 95, 99))
            ps.electrodes[ch] = es
        with_bands = [r.head for r in rs if r.head is not None]
        ps.unknown = 1.0 - len(with_bands) / len(rs) if rs else 1.0
        if with_bands:
            med = np.median(np.array(with_bands), axis=0)
            ps.bands_med = {b: float(v) for b, v in zip(names, med)}
        ps.blinks = sum(start <= b.t_start < end for b in blinks)
        ps.blink_prompts = sum(e.kind == "prompt" and e.name == "blink" and start <= e.t < end for e in session.events)
        g = session.gyro
        sel = (g[:, 0] >= start + settle) & (g[:, 0] < end) if len(g) else np.zeros(0, bool)
        if sel.any():
            ps.gyro_dps = float(np.median(np.linalg.norm(g[sel, 1:], axis=1)))
        out.append(ps)
    return out


def suggest(stats: list[PhaseStats], cfg: EegConfig) -> tuple[EegConfig, list[str]]:
    """ok / bad thresholds that let the still worn phases read good, and notes on the stand."""
    notes = []
    still = [p for p in stats if p.name in STILL]
    stand = [p for p in stats if p.name in NOT_WORN]
    worn_sd = [(p.name, ch, e.sd_p95) for p in still for ch, e in p.electrodes.items() if np.isfinite(e.sd_p95)]
    if not worn_sd:
        return cfg, ["no still worn phase with data: nothing to suggest"]
    worst = max(worn_sd, key=lambda x: x[2])
    notes.append(f"largest still worn pooled SD (95th pct): {worst[2]:.1f} uV ({worst[1]} in {worst[0]})")
    ok_from = max(float(np.ceil(worst[2] * SD_MARGIN)), OK_FLOOR_UV)
    new = copy.deepcopy(cfg)
    new.quality.ok_from_uv = ok_from
    new.quality.bad_from_uv = float(np.ceil(ok_from * BAD_OVER_OK * 2) / 2)
    worn_low = [e.sd_p5 for p in stats if p.name in WORN for e in p.electrodes.values() if np.isfinite(e.sd_p5)]
    if worn_low and min(worn_low) < new.quality.off_below_uv * 2:
        notes.append(f"WARNING a worn electrode came within 2x of off_below_uv (pooled SD {min(worn_low):.1f} uV)")
    for p in stand:
        for ch, e in p.electrodes.items():
            if e.n and np.isfinite(e.sd_p5) and new.quality.off_below_uv <= e.sd_p5 < new.quality.ok_from_uv:
                notes.append(f"WARNING {p.name}/{ch}: on the stand it looks like a worn electrode "
                             f"(pooled SD {e.sd_med:.1f} uV); these thresholds would call it good")
    return new, notes


def _f(v: float, fmt: str) -> str:
    return "-" if not np.isfinite(v) else format(v, fmt)


def report(stats: list[PhaseStats], cfg: EegConfig, title: str) -> str:
    q = cfg.quality
    lines = [f"== {title}: off_below_uv {q.off_below_uv:g}, ok_from_uv {q.ok_from_uv:g}, "
             f"bad_from_uv {q.bad_from_uv:g}, window_s {q.window_s:g}, band {cfg.band_lo_hz:g}-{cfg.band_hi_hz:g} Hz"]
    lines.append(f"{'phase':8s} {'elec':5s} {'good':>5s} {'ok':>5s} {'bad':>5s} {'off':>5s}  "
                 f"{'SD med':>7s} {'p5':>6s} {'p95':>6s} {'p99':>6s}")
    for p in stats:
        for ch, e in p.electrodes.items():
            lines.append(f"{p.name:8s} {ch:5s} {e.good:5.0%} {e.ok:5.0%} {e.bad:5.0%} {e.off:5.0%}  "
                         f"{_f(e.sd_med, '7.1f')} {_f(e.sd_p5, '6.1f')} {_f(e.sd_p95, '6.1f')} {_f(e.sd_p99, '6.1f')}")
    return "\n".join(lines)


def bands_report(stats: list[PhaseStats], cfg: EegConfig) -> str:
    names = [name for name, _, _ in cfg.bands.table()]
    lines = [("== band powers (median head-average share per phase; unknown = no ok/good electrode)"),
             f"{'phase':8s} " + " ".join(f"{b:>6s}" for b in names) + f" {'unknown':>8s} {'gyro':>8s}"]
    for p in stats:
        vals = " ".join(f"{p.bands_med[b]:6.2f}" if b in p.bands_med else f"{'-':>6s}" for b in names)
        lines.append(f"{p.name:8s} {vals} {p.unknown:8.0%} {_f(p.gyro_dps, '6.1f')}/s")
    by = {p.name: p for p in stats}
    if "alpha" in by.get("open", PhaseStats("", 0)).bands_med and "alpha" in by.get("closed", PhaseStats("", 0)).bands_med:
        ratio = by["closed"].bands_med["alpha"] / max(by["open"].bands_med["alpha"], 1e-9)
        lines.append(f"alpha eyes closed / open: {ratio:.2f}x "
                     f"({'as expected' if ratio > 1.2 else 'no clear rise: check contact on TP9 / TP10'})")
    return "\n".join(lines)


def blinks_report(stats: list[PhaseStats], cfg: EegConfig) -> str:
    if not cfg.blink.enabled:
        return "== blinks: eeg.blink.enabled = false"
    lines = [("== blinks found per phase (the blinks phase prompts one every 2.5 s; elsewhere they are "
              "natural blinks or false alarms)")]
    for p in stats:
        prompted = f" of {p.blink_prompts} prompted" if p.blink_prompts else ""
        lines.append(f"{p.name:8s} {p.blinks:4d}{prompted}")
    return "\n".join(lines)


def _set(cfg: EegConfig, key: str, value) -> None:
    """Set a dotted [eeg] key (e.g. quality.ok_from_uv) with the config file's type rules."""
    obj = cfg
    *parents, name = key.split(".")
    for part in parents:
        obj = getattr(obj, part, None)
        if obj is None or not is_dataclass(obj):
            raise KeyError(key)
    if name not in {f.name for f in fields(obj)} or is_dataclass(getattr(obj, name)):
        raise KeyError(key)
    setattr(obj, name, _coerce(getattr(obj, name), value, f"eeg.{key}"))


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def session_config(session: Session, overrides: list[str]) -> EegConfig:
    """The session's saved [eeg] settings (keys it no longer has are skipped), then --set."""
    cfg = EegConfig()
    for key, value in _flatten(session.meta.get("eeg_config", {})).items():
        try:
            _set(cfg, key, value)
        except (KeyError, ConfigError):
            pass  # a setting from an older engine
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        if isinstance(parsed, int) and isinstance(_get(cfg, key), float):
            parsed = float(parsed)
        try:
            _set(cfg, key, parsed)
        except (KeyError, ConfigError) as e:
            raise SystemExit(f"--set {item!r}: not an [eeg] setting or a wrong type ({e})") from e
    return cfg


def _get(cfg: EegConfig, key: str):
    obj = cfg
    for part in key.split("."):
        obj = getattr(obj, part, None)
    return obj


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="a recording folder (bench/eeg/recordings/...)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override an [eeg] setting, e.g. quality.ok_from_uv=20 (repeatable)")
    p.add_argument("--json", type=Path, help="also write the numbers as JSON")
    p.add_argument("--streams", action="store_true",
                   help="also replay through the whole engine: /worn, raw, bands, head average, blinks, "
                        "heart per phase (always on for a stand-check session)")
    p.add_argument("-c", "--config", type=Path, action="append",
                   help="engine config for --streams (default config/installation.toml, then config/local.toml); "
                        "the session's own [eeg] and [heart_rate] settings still apply")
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
    print(bands_report(stats, cfg))
    print()
    print(blinks_report(stats, cfg))
    new, notes = suggest(stats, cfg)
    print("\n== suggestion")
    for n in notes:
        print("  " + n)
    print(f"  [eeg.quality] ok_from_uv = {new.quality.ok_from_uv:g}   (now {cfg.quality.ok_from_uv:g})")
    print(f"  [eeg.quality] bad_from_uv = {new.quality.bad_from_uv:g}   (now {cfg.quality.bad_from_uv:g})")
    new_stats = phase_stats(session, replay(session, new), new)
    print()
    print(report(new_stats, new, "with the suggestion"))
    streams_numbers = None
    if args.streams or (meta.get("protocol") or {}).get("kind") == "stand":
        import streams

        from neurocinema.config import load_config

        paths = args.config or [q for q in (ROOT / "config/installation.toml", ROOT / "config/local.toml")
                                if q.exists()]
        text, streams_numbers = streams.run(session, load_config(paths), cfg)
        print()
        print(text)
    if args.json:
        args.json.write_text(json.dumps({
            "config": asdict(cfg), "suggested": asdict(new), "notes": notes,
            "phases": [asdict(s) for s in stats], "phases_suggested": [asdict(s) for s in new_stats],
            "streams": streams_numbers,
        }, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
