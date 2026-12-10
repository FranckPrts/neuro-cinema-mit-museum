"""Heart rate from the headset PPG: estimator, PPG stream, engine output."""

import numpy as np
import pytest

from neurocinema.app import App
from neurocinema.ble import PPG_PRESET, BleWorker, FakeDriver
from neurocinema.config import Config, ConfigError, HeartRateConfig, HeadsetsConfig
from neurocinema.headsets import HeadsetManager, Phase
from neurocinema.heartrate import HeartRate, analyse, estimate_bpm

from helpers import RecordingOutput

RATE = 64.0


def pulse(bpm, seconds=8.0, noise=150.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, seconds, 1.0 / RATE)
    phase = (t * bpm / 60.0) % 1.0
    beat = np.exp(-((phase - 0.15) ** 2) / 0.004) + 0.4 * np.exp(-((phase - 0.45) ** 2) / 0.01)
    drift = 300.0 * np.sin(2 * np.pi * 0.1 * t)
    return t, 120_000.0 + drift - 2_000.0 * beat + rng.normal(0.0, noise, len(t))


@pytest.mark.parametrize("bpm", [45, 60, 72, 95, 130, 170])
def test_estimate_finds_the_pulse_rate(bpm):
    _, v = pulse(bpm)
    got, quality = estimate_bpm(v, RATE, 40.0, 180.0)
    assert got == pytest.approx(bpm, abs=2.0)
    assert quality >= 0.8


@pytest.mark.parametrize("seed", range(5))
def test_noise_alone_is_not_trusted(seed):
    rng = np.random.default_rng(seed)
    for v in (rng.normal(0, 1, 512), rng.normal(0, 1, 512).cumsum()):
        _, quality = estimate_bpm(v, RATE, 40.0, 180.0)
        assert quality < HeartRateConfig().min_quality


def feed(hr, t, v, start=0.0):
    for ti, vi in zip(t, v):
        hr.add(start + ti, 0.0, vi, 0.0)
    return start + t[-1]


def test_heart_rate_waits_for_a_full_window_then_reports():
    hr = HeartRate(HeartRateConfig())
    t, v = pulse(72, seconds=4.0)
    now = feed(hr, t, v)
    assert hr.update(now).bpm is None
    t, v = pulse(72, seconds=10.0)
    now = feed(hr, t, v, start=now + 1.0 / RATE)
    reading = hr.update(now + 1.0)  # past the next scheduled update
    assert reading.bpm == pytest.approx(72, abs=2.0)
    assert reading.age_s == pytest.approx(0.0)
    assert not reading.moving


def test_head_movement_holds_the_last_value_then_drops_it():
    cfg = HeartRateConfig(hold_s=5.0)
    hr = HeartRate(cfg)
    t, v = pulse(80, seconds=10.0)
    now = feed(hr, t, v)
    assert hr.update(now).bpm == pytest.approx(80, abs=2.0)
    # The head turns; the signal turns to junk, but the last estimate is held.
    rng = np.random.default_rng(3)
    for k in range(1, 5):
        hr.motion(now + k, 90.0)
        for i in range(int(RATE)):
            hr.add(now + k - 1 + i / RATE, 0.0, 120_000 + rng.normal(0, 5_000), 0.0)
        reading = hr.update(now + k)
        assert reading.moving
        assert reading.bpm == pytest.approx(80, abs=2.0)
        assert reading.age_s == pytest.approx(k)
    assert hr.update(now + 6.0).bpm is None  # held longer than hold_s


def test_heart_rate_config_is_checked():
    cfg = Config()
    cfg.heart_rate.channel = "green"
    with pytest.raises(ConfigError):
        cfg.validate()
    cfg = Config()
    cfg.heart_rate.min_bpm = 200.0
    with pytest.raises(ConfigError):
        cfg.validate()


# --- PPG stream through the headset manager --------------------------------------------------


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def harness(ppg=True):
    clock = Clock()
    driver = FakeDriver({"Muse-AAAA": 90.0}, clock=clock, realtime=False, lifted_after_s=1.0)
    worker = BleWorker(driver, start_thread=False, ppg=ppg)
    manager = HeadsetManager(HeadsetsConfig(registry=["A=Muse-AAAA"]), worker, clock=clock)
    return clock, driver, worker, manager


def run(clock, worker, manager, seconds, dt=0.05, ppg=None):
    end = clock.t + seconds
    while clock.t < end:
        clock.t += dt
        for _ in range(4):
            worker.step()
        manager.poll()
        readings = manager.poll_ppg()
        if ppg is not None:
            ppg += readings


def test_ppg_is_its_own_stream_from_the_headset_in_use():
    clock, driver, worker, manager = harness()
    manager.submit("select", "A")
    run(clock, worker, manager, 3.0)
    assert manager.phase == Phase.ACTIVE
    got = []
    run(clock, worker, manager, 2.0, ppg=got)
    assert len(got) == pytest.approx(2.0 * RATE, abs=4)
    assert {r.label for r in got} == {"A"}
    assert all(b.t > a.t for a, b in zip(got, got[1:]))


def test_ppg_off_streams_nothing():
    clock, driver, worker, manager = harness(ppg=False)
    manager.submit("select", "A")
    got = []
    run(clock, worker, manager, 4.0, ppg=got)
    assert manager.phase == Phase.ACTIVE
    assert got == []


def test_ppg_preset_switches_the_sensor_on():
    assert PPG_PRESET == "p50"


def test_engine_sends_heart_rate_from_the_simulated_headset():
    clock, driver, worker, manager = harness()
    cfg = Config()
    out = RecordingOutput()
    app = App(cfg, manager, out)
    manager.submit("select", "A")
    end = clock.t + 15.0
    while clock.t < end:
        clock.t += 0.02
        for _ in range(2):
            worker.step()
        app.step()
    app._next_status = 0.0
    app._emit_status(clock.t)
    bpm, quality, age, moving = out.last("/heart")
    expected = driver.heart_bpm["Muse-AAAA"]
    assert bpm == pytest.approx(expected, abs=3.0)
    assert quality >= cfg.heart_rate.min_quality
    assert 0.0 <= age <= 2.0
    assert moving == 0


# --- on-a-head check for the staff page --------------------------------------------------------


def test_worn_when_a_pulse_is_found_and_not_worn_after_a_few_clear_misses():
    hr = HeartRate(HeartRateConfig())
    assert hr.update(0.0).worn is None
    t, v = pulse(70, seconds=10.0)
    now = feed(hr, t, v)
    assert hr.update(now).worn is True
    # Put on the stand (still): the sensor only sees noise.
    rng = np.random.default_rng(4)
    worn = []
    for k in range(1, 15):
        for i in range(int(RATE)):
            hr.add(now + k - 1 + (i + 1) / RATE, 0.0, 120_000 + rng.normal(0, 150), 0.0)
        worn.append(hr.update(now + k).worn)
    assert worn[0] is True  # one bad window is not enough
    assert worn[-1] is False


def test_worn_unknown_when_ppg_stops():
    hr = HeartRate(HeartRateConfig())
    t, v = pulse(70, seconds=10.0)
    now = feed(hr, t, v)
    assert hr.update(now).worn is True
    assert hr.update(now + 3.0).worn is None


def test_page_status_carries_only_the_worn_state():
    clock, driver, worker, manager = harness()
    app = App(Config(), manager, RecordingOutput())
    assert app._page_status(clock.t)["pulse"] == "waiting"
    manager.submit("select", "A")
    end = clock.t + 15.0
    while clock.t < end:
        clock.t += 0.02
        for _ in range(2):
            worker.step()
        app.step()
    status = app._page_status(clock.t)
    assert status["pulse"] == "worn"
    assert not any("bpm" in k or "heart" in k for k in status)


def test_page_status_without_ppg_has_no_pulse():
    clock, driver, worker, manager = harness(ppg=False)
    cfg = Config()
    cfg.heart_rate.enabled = False
    app = App(cfg, manager, RecordingOutput())
    assert app._page_status(clock.t)["pulse"] is None


# --- the /heart page: attempts, would-be estimates, channel switch, feed -----------------------


def test_each_attempt_is_kept_with_what_it_was_found_from():
    hr = HeartRate(HeartRateConfig())
    t, v = pulse(72, seconds=4.0)
    now = feed(hr, t, v)
    hr.update(now)
    assert hr.attempts == 1 and hr.last_attempt.outcome == "short"
    assert hr.last_attempt.analysis is None
    t, v = pulse(72, seconds=10.0)
    now = feed(hr, t, v, start=now + 1.0 / RATE)
    hr.update(now + 1.0)
    a = hr.last_attempt
    assert hr.attempts == 2 and a.outcome == "accepted" and a.channel == "infrared"
    assert a.bpm == pytest.approx(72, abs=2.0) and a.worn is True
    an = a.analysis
    assert len(an.filtered) == pytest.approx(8.0 * RATE, abs=2)
    assert len(an.lags_s) == len(an.corr) > 10
    assert 60.0 / an.peak_lag_s == pytest.approx(an.bpm)
    assert an.corr.max() == pytest.approx(a.quality, abs=0.05)


def test_noise_is_rejected_and_two_beats_are_not_chosen():
    rng = np.random.default_rng(0)
    a = analyse(rng.normal(0, 1, 512), RATE, 40.0, 180.0)
    assert a.quality < HeartRateConfig().min_quality
    _, v = pulse(60)
    a = analyse(v, RATE, 40.0, 180.0)
    assert 60.0 / a.peak_lag_s == pytest.approx(60, abs=2.0)  # not 30 (two beats, out of range anyway)


def test_moving_attempts_are_worked_out_but_never_used():
    cfg = HeartRateConfig(hold_s=30.0)
    hr = HeartRate(cfg)
    t, v = pulse(80, seconds=10.0)
    now = feed(hr, t, v)
    hr.update(now)
    quality = hr.update(now).quality
    t, v = pulse(110, seconds=3.0, seed=2)
    hr.motion(now + 0.5, 90.0)
    now2 = feed(hr, t, v, start=now + 1.0 / RATE)
    reading = hr.update(now2)
    a = hr.last_attempt
    assert a.outcome == "moving" and a.analysis is not None and a.bpm is not None
    assert reading.moving and reading.bpm == pytest.approx(80, abs=2.0)  # held, the would-be not used
    assert reading.quality == quality and reading.worn is True
    assert 0.0 < hr.resume_in(now2) <= cfg.window_s


def test_the_channel_can_be_switched_for_the_next_attempt():
    hr = HeartRate(HeartRateConfig())
    t, v = pulse(72, seconds=10.0)
    for ti, vi in zip(t, v):
        hr.add(ti, 0.0, 120_000.0, vi)  # the pulse is on red only
    now = t[-1]
    assert hr.update(now).bpm is None and hr.last_attempt.channel == "infrared"
    hr.set_channel("red")
    reading = hr.update(now + 1.0)
    assert hr.last_attempt.channel == "red" and reading.bpm == pytest.approx(72, abs=2.0)
    with pytest.raises(ValueError):
        hr.set_channel("green")


def test_heart_feed_sends_new_samples_and_the_state_once():
    from neurocinema.heartrate import HeartFeed

    f = HeartFeed()
    for i in range(10):
        f.push(i / RATE, 1.0, 2.0, 3.0, -1.0)
    f.add_attempt({"t": 0.0, "outcome": "short"})
    f.publish({"attempt": None})
    f.publish_live({"phase": "filling"})
    first = f.since(-1)
    assert first["restart"] and first["seq"] == 10 and first["x"][1][0] == 2.0 and first["x"][3][0] == -1.0
    assert first["state"]["history"] == [{"t": 0.0, "outcome": "short"}] and first["live"]["phase"] == "filling"
    f.push(10 / RATE, 1.0, 2.0, 3.0, 4.0)
    nxt = f.since(first["seq"], first["session"], first["state_seq"])
    assert not nxt["restart"] and len(nxt["t"]) == 1 and nxt["state"] is None
    f.add_attempt({"t": 400.0, "outcome": "accepted"})  # 400 s later: the first falls out of the history
    f.publish({"attempt": None})
    assert f.since(nxt["seq"], nxt["session"], nxt["state_seq"])["state"]["history"] == [
        {"t": 400.0, "outcome": "accepted"}]
    f.set_channel("red")
    f.reset()
    after = f.since(nxt["seq"], nxt["session"], nxt["state_seq"])
    assert after["restart"] and after["seq"] == 0 and after["state"] == {"history": []}
    assert f.channel() == "red"  # kept over a session reset; the headset changing clears it
    f.clear_channel()
    assert f.channel() is None
    with pytest.raises(ValueError):
        f.set_channel("green")


def test_engine_publishes_the_heart_page_and_follows_the_channel_switch():
    clock, driver, worker, manager = harness()
    app = App(Config(), manager, RecordingOutput())
    manager.submit("select", "A")
    end = clock.t + 12.0
    while clock.t < end:
        clock.t += 0.02
        for _ in range(2):
            worker.step()
        app.step()
    got = app.heart_feed.since(-1)
    assert got["seq"] > 8 * RATE and len(got["x"]) == 4
    live, state = got["live"], got["state"]
    assert live["streaming"] == 1 and live["phase"] in ("measuring", "held")
    assert live["bpm"] == pytest.approx(driver.heart_bpm["Muse-AAAA"], abs=3.0)
    assert live["osc"][0] == live["bpm"] and live["address"] == "/nc/heart" and live["channel"] == "infrared"
    assert state["attempt"]["outcome"] == "accepted" and len(state["attempt"]["corr"]) > 10
    assert state["config"]["min_quality"] == Config().heart_rate.min_quality
    assert any(e["outcome"] == "accepted" for e in state["history"])
    app.heart_feed.set_channel("red")
    clock.t += 0.02
    app.step()
    assert app.heart.channel == "red"
    manager.submit("release")
    for _ in range(20):
        clock.t += 0.02
        worker.step()
        app.step()
    assert app.heart_feed.channel() is None and app.heart.channel == "infrared"
