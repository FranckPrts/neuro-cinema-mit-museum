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
from session import (  # noqa: E402
    EegWriter,
    EventWriter,
    ImuWriter,
    PpgWriter,
    load_session,
    write_meta,
)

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
    for phases in protocol.PROTOCOLS.values():
        assert {p[0] for p in phases} <= set(protocol.WORN) | set(protocol.NOT_WORN) | set(protocol.SKIPPED) | {"in_hands"}


def test_stand_check_protocol():
    for quick, expected in ((False, 360.0), (True, 115.0)):
        steps = protocol.build(quick=quick, kind="stand")
        assert [s.name for s in steps if s.kind == "phase"] == [
            "stand", "in_hands", "put_on", "on_head", "stand_after", "end"]
        assert protocol.duration_s(steps) == expected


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


# --- the stand check (streams.py) ------------------------------------------------------------------


def synthetic_stand_check(folder: Path, seed: int = 1) -> None:
    """A quick stand-check session: IMU from the engine's virtual head, EEG with floating
    electrodes off the head and EEG-like signal on it, PPG with a 72 bpm pulse on the head only."""
    from scipy.signal import lfilter

    from neurocinema.samples import ImuSample
    from neurocinema.sim.head import VirtualHead

    rng = np.random.default_rng(seed)
    steps = [s for s in protocol.build(quick=True, kind="stand")]
    marks = {s.name: s.t for s in steps if s.kind == "phase"}
    end = marks["end"]
    t0 = 5000.0
    eeg, events = EegWriter(folder / "eeg.csv"), EventWriter(folder / "events.csv")
    imu, ppg = ImuWriter(folder / "imu.csv"), PpgWriter(folder / "ppg.csv")
    for s in steps:
        if s.kind == "phase":
            events.event(t0 + s.t, "phase", s.name, s.text)

    def phase_at(rel: float) -> str:
        return max((n for n in marks if marks[n] <= rel), key=lambda n: marks[n])

    # IMU, 52 Hz: on the stand, turned over in the hands, still on the head, back on the stand.
    head = VirtualHead(seed=seed, worn=False)
    next_look = 0.0
    for k in range(int(end * 52)):
        rel = k / 52
        name = phase_at(rel)
        if name == "in_hands" and not head.worn:
            head.set_worn(True, t0 + rel)
        if name == "in_hands" and rel >= next_look:
            head.look(yaw=rng.uniform(-80, 80), pitch=rng.uniform(-50, 50))
            next_look = rel + 0.8
        if name == "put_on" and rel >= next_look:
            head.look(yaw=0.0, pitch=0.0)
            next_look = end
        if name == "stand_after" and head.worn and rel >= marks["stand_after"] + 2:
            head.set_worn(False, t0 + rel)
        acc, gyro = head.step(t0 + rel)
        imu.sample(ImuSample(t0 + rel, "acc", *map(float, acc)))
        imu.sample(ImuSample(t0 + rel, "gyro", *map(float, gyro)))

    # EEG, 256 Hz in 12-sample chunks.
    n = int(end * EEG_RATE_HZ) // EEG_CHUNK * EEG_CHUNK
    t = np.arange(n) / EEG_RATE_HZ
    worn = np.array([phase_at(x) in ("put_on", "on_head") for x in t])
    floating = lfilter([1.0], [1.0, -0.99], rng.normal(0, 60, (4, n)), axis=1)
    floating = np.clip(floating, -1000, 999.5)
    floating[0] = 999.5 - rng.uniform(0, 0.3, n)  # TP9 railed
    brain = (15 * np.sin(2 * np.pi * 2 * t) + 10 * np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 20 * t)
             + rng.normal(0, 4, (4, n)))
    x = np.where(worn, brain, floating)
    for i in range(0, n, EEG_CHUNK):
        eeg.chunk(t0 + t[i + EEG_CHUNK - 1], x[:, i:i + EEG_CHUNK], 0)

    # PPG, 64 Hz: a pulse on the head, light leaking around otherwise.
    class R:
        def __init__(self, t, a, ir, red):
            self.t, self.ambient, self.infrared, self.red = t, a, ir, red

    for k in range(int(end * 64)):
        rel = k / 64
        on = phase_at(rel) in ("put_on", "on_head")
        ir = 2e5 + (300 * np.sin(2 * np.pi * 1.2 * rel) if on else 0.0) + rng.normal(0, 40 if on else 400)
        ppg.reading(R(t0 + rel, 1e4 + rng.normal(0, 50), ir, 1.5e5 + rng.normal(0, 50)))
    for w in (eeg, events, imu, ppg):
        w.close()
    write_meta(folder / "meta.json", {"eeg_config": asdict(EegConfig()), "headset": "T", "headset_name": "Muse-TEST",
                                      "protocol": {"version": 1, "kind": "stand", "quick": True}})


@pytest.fixture(scope="module")
def stand_check(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stand")
    synthetic_stand_check(folder)
    s = load_session(folder)
    import streams

    from neurocinema.config import Config

    cfg = streams.stream_config(Config(), s, analyse.session_config(s, []))
    rep = streams.replay(s, cfg)
    return s, rep


def test_stand_check_round_trips(stand_check):
    s, _ = stand_check
    assert s.ppg is not None and s.ppg.shape[1] == 4 and len(s.ppg) > 60 * 64
    assert {x.kind for x in s.imu} == {"acc", "gyro"}


def test_streams_on_the_stand_and_on_a_head(stand_check):
    import streams

    s, rep = stand_check
    assert len(rep.calibrate_at) == 1  # /cmd/recalibrate as put_on ends
    by = {p.label: p for p in streams.phase_stats(s, rep)}
    assert "put_on" not in by
    stand, hands, on = by["stand"], by["in_hands"], by["on_head"]
    # /worn tells them apart.
    assert stand.worn.get("stand", 0) > 0.9
    assert hands.worn.get("hands", 0) > 0.9
    assert on.worn.get("head", 0) > 0.9
    # On the stand: floating electrodes still give per-electrode bands that sum to 1...
    assert stand.bands_unknown["AF8"] < 0.2 and stand.bands_sum["AF8"] == pytest.approx(1.0, abs=0.01)
    # ...and no electrode reads ok or good: the head average falls back to all
    # of them, so it streams (noise) instead of -1. Gate on /worn.
    assert stand.head_unknown < 0.2 and sum(stand.head_med.values()) == pytest.approx(1.0, abs=0.05)
    assert stand.raw["AF8"]["rms"] > 3 * on.raw["AF8"]["rms"]  # floating: wide noise
    assert stand.quality["AF8"].get("good", 0) == 0.0
    # Heart: unknown off the head, 72 bpm on it.
    assert stand.heart_unknown > 0.9 and hands.heart_unknown > 0.9
    assert not stand.bpm and not hands.bpm  # no false bpm in the simulation
    after = by["stand_after"]
    if after.bpm:  # the head's last bpm, held for a while after the put-down: not measured off the head
        assert after.bpm["fresh"] == 0
    assert on.head_unknown < 0.1
    assert on.bpm and on.bpm["median"] == pytest.approx(72, abs=3)
    groups = {g.label: g for g in streams.worn_stats(s, rep)}
    assert "worn 0 (stand)" in groups and "worn 1 (head)" in groups


def test_analyse_prints_the_stream_report(tmp_path, capsys):
    synthetic_stand_check(tmp_path)
    assert analyse.main([str(tmp_path), "-c", str(Path(__file__).resolve().parents[2] / "config/installation.toml"),
                         "--json", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    for section in ("== streams per phase", "== streams per /worn value", "raw signal sent",
                    "bands per electrode (not sent over OSC", "head average (/nc/eeg/<band>)",
                    "blinks (detector, not sent over OSC) and heart", "== off a head"):
        assert section in out
    import json

    assert json.loads((tmp_path / "out.json").read_text())["streams"]["phases"]


def test_collector_reads_the_head_average_from_the_band_addresses():
    import streams

    out = streams.Collector("/nc")
    out.set_bands(["delta", "theta", "alpha", "beta", "gamma"])
    out.send("/nc/eeg/af7", 3.5)
    for band, v in zip(("delta", "theta", "alpha", "beta"), (0.4, 0.2, 0.2, 0.1)):
        out.send(f"/nc/eeg/{band}", v)
    assert out.head is None  # not a whole row yet
    out.send("/nc/eeg/gamma", 0.1)
    assert out.head == [0.4, 0.2, 0.2, 0.1, 0.1]
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        out.send(f"/nc/eeg/{band}", 0.0)  # unknown
    assert out.head == [0.0] * 5
    assert out.raw[1] == [(0.0, 3.5)]
    # Removed in 0.22.0: never read, even if something sent them.
    out.send("/nc/eeg/bands", 1, 2, 3, 4, 5)
    out.send("/nc/eeg/blink", 120.0)
    assert out.head == [0.0] * 5


def test_streams_count_blinks_from_the_detector_once(stand_check):
    _, rep = stand_check
    t = rep.blinks[:, 0]
    assert len(np.unique(t)) == len(t)  # each blink once, though App keeps a minute of them


def test_streams_read_the_stand_floor_and_never_write_it(tmp_path):
    import json

    import streams

    from neurocinema.config import Config

    folder = tmp_path / "s"
    folder.mkdir()
    synthetic_stand_check(folder)
    s = load_session(folder)
    noise = tmp_path / "stand-noise.json"
    noise.write_text(json.dumps({"Muse-TEST": {"dps": 0.26, "at": "2026-12-08T14:50:06", "learned_s": 18}}))
    before = noise.read_text()
    base = Config()
    base.interaction.stand_noise_file = str(noise)
    rep = streams.replay(s, streams.stream_config(base, s, analyse.session_config(s, [])))
    assert rep.headset == "Muse-TEST" and rep.stand_floor_dps == pytest.approx(0.26)
    assert noise.read_text() == before  # the replay wrote to its own copy
