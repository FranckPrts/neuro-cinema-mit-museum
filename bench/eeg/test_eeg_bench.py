"""EEG bench: protocol, recording format, and the analyser on a synthetic session.

    python -m pytest bench/eeg
"""

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse  # noqa: E402
import protocol  # noqa: E402
from session import EegWriter, EventWriter, ImuWriter, load_session, write_meta  # noqa: E402

from neurocinema.ble import EEG_CHUNK, EEG_RATE_HZ  # noqa: E402
from neurocinema.config import EegConfig  # noqa: E402


def test_protocol_covers_every_condition_in_order():
    for quick, expected in ((False, 324.0), (True, 126.0)):
        steps = protocol.build(quick=quick)
        phases = [s.name for s in steps if s.kind == "phase"]
        assert phases == [p[0] for p in protocol.PHASES] + ["end"]
        assert protocol.duration_s(steps) == expected
        assert [s.t for s in steps] == sorted(s.t for s in steps)
    prompts = [s.name for s in protocol.build() if s.kind == "prompt"]
    assert prompts.count("blink") == 7
    assert prompts.count("clench") == prompts.count("relax") == 3  # every clench is followed by a relax
    assert set(protocol.WORN) | set(protocol.NOT_WORN) | {"put_on"} == {p[0] for p in protocol.PHASES}


def synthetic_session(folder: Path, seed: int = 0) -> None:
    """Stand: railed and floating electrodes. Worn: EEG-like signal; eyes closed: more alpha;
    TP9 noisier (as a behind-the-ear electrode under hair)."""
    rng = np.random.default_rng(seed)
    eeg, events, imu = EegWriter(folder / "eeg.csv"), EventWriter(folder / "events.csv"), ImuWriter(folder / "imu.csv")
    t0 = 1000.0
    lengths = {"stand": 12, "put_on": 6, "open": 12, "closed": 12, "blinks": 8, "clench": 8, "look": 8,
               "watch": 12, "off": 12}
    start = t0
    drift = np.zeros((4, 1))
    n_total = 0
    for name, secs in lengths.items():
        events.event(start, "phase", name)
        n = int(secs * EEG_RATE_HZ) // EEG_CHUNK * EEG_CHUNK
        t = (n_total + np.arange(n)) / EEG_RATE_HZ
        if name in protocol.NOT_WORN:
            # TP9, AF7 railed (flat at full scale); AF8, TP10 floating, wandering widely.
            from scipy.signal import lfilter

            x, drift = lfilter([1.0], [1.0, -0.99], rng.normal(0, 60, (4, n)), axis=1, zi=drift)
            x = np.clip(x, -1000, 999.5)
            x[:2] = 999.5 - rng.uniform(0, 0.3, (2, n))
        else:
            alpha = 25.0 if name == "closed" else 10.0
            x = (15 * np.sin(2 * np.pi * 2 * t) + alpha * np.sin(2 * np.pi * 10 * t)
                 + 5 * np.sin(2 * np.pi * 20 * t)) + rng.normal(0, 4, (4, n))
            x[0] += 25 * rng.normal(0, 1, n) + 30 * np.sin(2 * np.pi * 60 * t)  # TP9: under hair
        for i in range(0, n, EEG_CHUNK):
            eeg.chunk(t0 + (n_total + i + EEG_CHUNK - 1) / EEG_RATE_HZ, x[:, i:i + EEG_CHUNK], 0)
        n_total += n
        start = t0 + n_total / EEG_RATE_HZ
    events.event(start, "phase", "end")

    class S:  # an ImuSample stand-in
        def __init__(self, t):
            self.t, self.kind, self.x, self.y, self.z = t, "gyro", 1.0, 0.0, 0.0

    for k in range(10):
        imu.sample(S(t0 + k))
    for w in (eeg, events, imu):
        w.close()
    saved = asdict(EegConfig())
    saved["window_s"] = 2.0  # a key from an older engine: skipped
    write_meta(folder / "meta.json", {"eeg_config": saved, "headset": "T", "headset_name": "Muse-TEST"})


def test_recording_round_trips(tmp_path):
    synthetic_session(tmp_path)
    s = load_session(tmp_path)
    assert all(c.data.shape == (4, EEG_CHUNK) for c in s.chunks)
    assert all(b.t > a.t for a, b in zip(s.chunks, s.chunks[1:]))
    assert [p[0] for p in s.phases()] == list(protocol.WORN[:0]) + [
        "stand", "put_on", "open", "closed", "blinks", "clench", "look", "watch", "off"]
    assert s.gyro.shape == (10, 4)


def test_analyser_finds_verdicts_bands_and_a_looser_threshold(tmp_path):
    synthetic_session(tmp_path)
    s = load_session(tmp_path)
    cfg = analyse.session_config(s, [])
    stats = {p.name: p for p in analyse.phase_stats(s, analyse.replay(s, cfg), cfg)}
    # On the stand: a floating electrode is never good (BrainWaves' method calls it bad).
    assert all(e.good == 0.0 for e in stats["stand"].electrodes.values())
    # Worn: the forehead is good; TP9's extra noise makes it bad as configured.
    for name in ("open", "watch"):
        assert stats[name].electrodes["AF7"].good == pytest.approx(1.0)
    for name in ("open", "closed", "watch"):
        assert stats[name].electrodes["TP9"].good == 0.0
    # Eyes closed: alpha up.
    assert stats["closed"].bands_med["alpha"] > 1.5 * stats["open"].bands_med["alpha"]
    # The suggestion lets TP9 in while worn, and still catches the stand.
    new, notes = analyse.suggest(list(stats.values()), cfg)
    assert new.quality.ok_from_uv > cfg.quality.ok_from_uv
    assert new.quality.bad_from_uv == pytest.approx(1.5 * new.quality.ok_from_uv, abs=0.5)
    assert not any(n.startswith("WARNING") for n in notes)
    again = {p.name: p for p in analyse.phase_stats(s, analyse.replay(s, new), new)}
    assert again["open"].electrodes["TP9"].good == pytest.approx(1.0)
    assert all(e.good == 0.0 for e in again["stand"].electrodes.values())


def test_set_overrides_a_threshold(tmp_path):
    synthetic_session(tmp_path)
    s = load_session(tmp_path)
    cfg = analyse.session_config(s, ["quality.ok_from_uv=20", "quality.bad_from_uv=30.5", "blink.enabled=false"])
    assert (cfg.quality.ok_from_uv, cfg.quality.bad_from_uv, cfg.blink.enabled) == (20.0, 30.5, False)
    for bad in ("nonsense=1", "quality=1", "quality.ok_from_uv=high"):
        with pytest.raises(SystemExit):
            analyse.session_config(s, [bad])


def test_main_prints_a_report(tmp_path, capsys):
    synthetic_session(tmp_path)
    assert analyse.main([str(tmp_path), "--json", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    assert "== suggestion" in out and "alpha eyes closed / open" in out and "== blinks" in out
    assert (tmp_path / "out.json").exists()
