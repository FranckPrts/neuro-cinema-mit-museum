"""EEG band powers (Layer C): band maths, window rules, contact, the EEG stream, engine output."""

import numpy as np
import pytest
from helpers import RecordingOutput

from neurocinema.app import App
from neurocinema.ble import (
    EEG_CHUNK,
    EEG_QUEUE_CHUNKS,
    EEG_RATE_HZ,
    BleWorker,
    FakeDriver,
    zero_rows,
)
from neurocinema.config import Config, ConfigError, EegConfig, HeadsetsConfig
from neurocinema.eeg import (
    BAND_NAMES,
    CHANNELS,
    GOOD,
    OFF,
    POOR,
    WAITING,
    EegBands,
    relative_band_powers,
    welch,
)
from neurocinema.engine import Phase as FilmPhase
from neurocinema.headsets import HeadsetManager, Phase

RATE = EEG_RATE_HZ
WINDOW = int(EegConfig().window_s * RATE)  # 512 samples
CHUNKS_PER_WINDOW = -(-WINDOW // EEG_CHUNK)  # 43 chunks of 12 cover a 512-sample window


def sines(freqs_amps, n, start=0, n_ch=4, noise=1.0, seed=0):
    """(n_ch, n) microvolts: sum of sines (freq Hz, amplitude uV) plus white noise."""
    rng = np.random.default_rng(seed)
    t = (start + np.arange(n)) / RATE
    x = sum(a * np.sin(2 * np.pi * f * t) for f, a in freqs_amps)
    return np.broadcast_to(x, (n_ch, n)) + rng.normal(0.0, noise, (n_ch, n))


def feed(bands, x, t0=100.0, start_sample=0, lost=0):
    """Feed (4, n) samples as 12-sample chunks, stamped as if sample 0 of the
    stream arrived at t0 (x starts at `start_sample`); `lost` flags the first
    chunk as following lost ones. Returns the last chunk's time."""
    t = t0
    for i in range(0, x.shape[1] - EEG_CHUNK + 1, EEG_CHUNK):
        t = t0 + (start_sample + i + EEG_CHUNK - 1) / RATE
        bands.add(t, x[:, i:i + EEG_CHUNK], lost if i == 0 else 0)
    return t


def band(name):
    return BAND_NAMES.index(name)


# --- band maths -----------------------------------------------------------------------------


@pytest.mark.parametrize("freq,name", [(2.0, "delta"), (6.0, "theta"), (10.0, "alpha"),
                                       (20.0, "beta"), (38.0, "gamma")])
def test_a_sine_lands_in_its_band(freq, name):
    rel = relative_band_powers(sines([(freq, 20.0)], WINDOW, n_ch=1, noise=0.5))[0]
    assert rel[band(name)] > 0.95
    assert rel.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("freq,below,above", [(4.0, "delta", "theta"), (8.0, "theta", "alpha"),
                                              (13.0, "alpha", "beta"), (30.0, "beta", "gamma")])
def test_lower_band_edge_is_included_upper_excluded(freq, below, above):
    # A sine on an edge lands mostly in the band that starts there (the Hann window
    # spreads a little into the bin below).
    rel = relative_band_powers(sines([(freq, 20.0)], WINDOW, n_ch=1, noise=0.0))[0]
    assert rel[band(above)] > 0.75
    assert rel[band(below)] < 0.25


def test_shares_are_power_not_amplitude():
    # Alpha at twice the amplitude of beta carries four times the power: 0.8 / 0.2.
    rel = relative_band_powers(sines([(10.0, 20.0), (20.0, 10.0)], WINDOW, n_ch=1, noise=0.0))[0]
    assert rel[band("alpha")] == pytest.approx(0.8, abs=0.01)
    assert rel[band("beta")] == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize("seed", range(3))
def test_shares_sum_to_one_for_any_signal(seed):
    x = np.random.default_rng(seed).normal(0, 20, (4, WINDOW)).cumsum(axis=1)  # brown noise
    rel = relative_band_powers(x)
    assert rel.sum(axis=1) == pytest.approx(np.ones(4))
    assert (rel >= 0).all()


def test_mains_is_outside_the_bands():
    # Strong 60 Hz (and 50 Hz) pickup does not move the shares.
    for line in (50.0, 60.0):
        rel = relative_band_powers(sines([(10.0, 10.0), (line, 100.0)], WINDOW, n_ch=1, noise=0.0))[0]
        assert rel[band("alpha")] > 0.99


def test_welch_density_integrates_to_the_signal_power():
    x = sines([(10.0, 20.0)], WINDOW, n_ch=1, noise=0.0)
    freqs, psd = welch(x, RATE, 256)
    df = freqs[1] - freqs[0]
    assert psd[0].sum() * df == pytest.approx(20.0 ** 2 / 2, rel=0.02)  # a sine's mean square


# --- window rules ---------------------------------------------------------------------------


def test_waits_for_a_full_window_counted_in_samples():
    eb = EegBands(EegConfig())
    x = sines([(10.0, 20.0)], WINDOW + EEG_CHUNK)
    t = feed(eb, x[:, :(CHUNKS_PER_WINDOW - 1) * EEG_CHUNK])  # 504 samples
    r = eb.update(t)
    assert r.bands is None and r.why == "filling"
    assert r.contact == (WAITING,) * 4
    t = feed(eb, x[:, (CHUNKS_PER_WINDOW - 1) * EEG_CHUNK:CHUNKS_PER_WINDOW * EEG_CHUNK],
             start_sample=(CHUNKS_PER_WINDOW - 1) * EEG_CHUNK)
    r = eb.update(t)
    assert r.why is None
    assert r.bands[band("alpha")] > 0.95
    assert sum(r.bands) == pytest.approx(1.0)
    assert r.contact == (GOOD,) * 4 and r.used == (True,) * 4


def test_window_length_is_a_setting():
    eb = EegBands(EegConfig(window_s=1.0))
    assert eb.n == 256
    t = feed(eb, sines([(6.0, 20.0)], 22 * EEG_CHUNK))  # 264 samples
    assert eb.update(t).bands[band("theta")] > 0.9


def test_bands_average_the_usable_electrodes():
    eb = EegBands(EegConfig())
    x = np.vstack([sines([(10.0, 20.0)], WINDOW + 24, n_ch=2, seed=1),   # TP9, AF7: alpha
                   sines([(20.0, 20.0)], WINDOW + 24, n_ch=2, seed=2)])  # AF8, TP10: beta
    r = eb.update(feed(eb, x))
    assert r.bands[band("alpha")] == pytest.approx(0.5, abs=0.03)
    assert r.bands[band("beta")] == pytest.approx(0.5, abs=0.03)


def test_a_lost_packet_leaves_that_electrode_out_until_it_leaves_the_window():
    eb = EegBands(EegConfig())
    x = np.vstack([sines([(10.0, 20.0)], 4 * WINDOW, n_ch=1, seed=1),   # TP9: alpha
                   sines([(20.0, 20.0)], 4 * WINDOW, n_ch=3, seed=2)])  # others: beta
    n0 = CHUNKS_PER_WINDOW * EEG_CHUNK
    t = feed(eb, x[:, :n0])
    assert eb.update(t).bands[band("alpha")] == pytest.approx(0.25, abs=0.03)
    # TP9's packet lost once: muselsl hands over 12 exact zeros for it.
    chunk = x[:, n0:n0 + EEG_CHUNK].copy()
    chunk[0] = 0.0
    assert zero_rows(chunk) == (True, False, False, False)
    t += EEG_CHUNK / RATE
    eb.add(t, chunk)
    r = eb.update(t)
    assert r.used == (False, True, True, True)
    assert r.bands[band("beta")] > 0.95  # TP9's alpha is out of the average
    assert r.contact[0] == GOOD  # a lost packet is not bad contact
    # Still out while any of its 12 zeros are in the 512-sample window...
    start = n0 + EEG_CHUNK
    t = feed(eb, x[:, start:start + (CHUNKS_PER_WINDOW - 1) * EEG_CHUNK], start_sample=start)
    assert eb.update(t).used[0] is False
    # ...and back once they have left it.
    start += (CHUNKS_PER_WINDOW - 1) * EEG_CHUNK
    t = feed(eb, x[:, start:start + EEG_CHUNK], start_sample=start)
    r = eb.update(t)
    assert r.used == (True,) * 4
    assert r.bands[band("alpha")] == pytest.approx(0.25, abs=0.03)


def test_a_chunk_lost_on_all_electrodes_gives_unknown_until_a_full_window_follows():
    eb = EegBands(EegConfig())
    x = sines([(10.0, 20.0)], 4 * WINDOW)
    n0 = CHUNKS_PER_WINDOW * EEG_CHUNK
    t = feed(eb, x[:, :n0])
    assert eb.update(t).bands is not None
    # The chunk at n0 never arrived; the next one comes flagged.
    start = n0 + EEG_CHUNK
    t = feed(eb, x[:, start:start + EEG_CHUNK], start_sample=start, lost=1)
    r = eb.update(t)
    assert r.bands is None and r.why == "lost_chunk"
    start += EEG_CHUNK
    t = feed(eb, x[:, start:start + (CHUNKS_PER_WINDOW - 2) * EEG_CHUNK], start_sample=start)
    assert eb.update(t).why == "lost_chunk"  # 42 chunks since the loss: 504 samples
    start += (CHUNKS_PER_WINDOW - 2) * EEG_CHUNK
    t = feed(eb, x[:, start:start + EEG_CHUNK], start_sample=start)
    r = eb.update(t)  # 43 chunks: a full window after the hole
    assert r.why is None and r.bands[band("alpha")] > 0.95


def test_a_long_pause_in_arrival_counts_as_lost():
    eb = EegBands(EegConfig())
    x = sines([(10.0, 20.0)], 2 * WINDOW)
    t = feed(eb, x[:, :CHUNKS_PER_WINDOW * EEG_CHUNK])
    assert eb.update(t).bands is not None
    eb.add(t + 1.5, x[:, :EEG_CHUNK])  # 1.5 s with nothing, then data again
    assert eb.update(t + 1.5).why == "lost_chunk"


def test_unknown_when_eeg_stops_arriving():
    eb = EegBands(EegConfig())
    assert eb.update(0.0).why == "no_data"
    t = feed(eb, sines([(10.0, 20.0)], WINDOW + 24))
    assert eb.update(t + 0.5).bands is not None
    r = eb.update(t + 1.5)
    assert r.bands is None and r.why == "no_data"
    assert r.contact == (WAITING,) * 4


def test_reset_forgets_the_window():
    eb = EegBands(EegConfig())
    t = feed(eb, sines([(10.0, 20.0)], WINDOW + 24))
    eb.reset()
    assert eb.update(t).why == "no_data"


# --- contact ------------------------------------------------------------------------------


def test_flat_and_floating_electrodes_are_off():
    eb = EegBands(EegConfig())
    n = WINDOW + 24
    rng = np.random.default_rng(5)
    x = np.vstack([
        np.full((1, n), 12.0),                                                   # TP9: flat (railed)
        sines([(10.0, 20.0)], n, n_ch=1),                                        # AF7: good
        np.clip(rng.normal(0, 150, (1, n)).cumsum(axis=1), -1000, 1000),         # AF8: floating
        sines([(10.0, 20.0)], n, n_ch=1, seed=3),                                # TP10: good
    ])
    r = eb.update(feed(eb, x))
    assert r.contact == (OFF, GOOD, OFF, GOOD)
    assert r.used == (False, True, False, True)
    assert r.bands[band("alpha")] > 0.95


def test_a_railed_electrode_is_off_even_when_it_wiggles():
    eb = EegBands(EegConfig())
    n = WINDOW + 24
    x = sines([(10.0, 20.0)], n)
    x[0] = np.minimum(999.5, 990.0 + np.random.default_rng(2).normal(0, 6, n))  # pinned at full scale
    assert eb.update(feed(eb, x)).contact == (OFF, GOOD, GOOD, GOOD)


def test_strong_mains_pickup_is_poor_contact_and_left_out():
    eb = EegBands(EegConfig())
    n = WINDOW + 24
    x = np.vstack([sines([(10.0, 10.0), (60.0, 40.0)], n, n_ch=1),  # line power 16x the EEG
                   sines([(20.0, 10.0), (60.0, 2.0)], n, n_ch=3)])
    r = eb.update(feed(eb, x))
    assert r.contact == (POOR, GOOD, GOOD, GOOD)
    assert r.bands[band("beta")] > 0.95
    # In Europe the same 60 Hz is not mains.
    eb50 = EegBands(EegConfig(line_hz=50.0))
    assert eb50.update(feed(eb50, x)).contact[0] == GOOD


def test_no_good_electrode_gives_unknown():
    eb = EegBands(EegConfig())
    r = eb.update(feed(eb, np.zeros((4, WINDOW + 24)) + 5.0))
    assert r.bands is None and r.why == "no_good_electrode"
    assert r.contact == (OFF,) * 4


def test_blinks_and_jaw_clenches_are_not_filtered_out():
    # They are part of the signal (layer-c-design-notes: a blink or clench may be
    # used as an input), so they move delta / gamma instead of blanking the bands.
    eb = EegBands(EegConfig())
    n = CHUNKS_PER_WINDOW * EEG_CHUNK
    base = sines([(10.0, 15.0), (20.0, 5.0)], n, noise=3.0)
    calm = eb.update(feed(eb, base)).bands
    t = np.arange(n) / RATE
    blink = 150.0 * np.exp(-((t - 1.0) ** 2) / (2 * 0.08 ** 2))  # ~150 uV, a quarter second
    x = base.copy()
    x[1:3] += blink  # AF7, AF8 (forehead)
    eb.reset()
    r = eb.update(feed(eb, x))
    assert r.contact == (GOOD,) * 4
    assert r.bands[band("delta")] > calm[band("delta")] + 0.1
    clench = np.random.default_rng(9).normal(0, 30, (4, n))  # muscle: broadband, mostly high
    eb.reset()
    r = eb.update(feed(eb, base + clench))
    assert r.contact == (GOOD,) * 4
    assert r.bands[band("gamma")] > calm[band("gamma")] + 0.2


# --- config -------------------------------------------------------------------------------


def test_eeg_is_on_by_default():
    assert Config().eeg.enabled is True


@pytest.mark.parametrize("field,value", [("window_s", 0.5), ("send_rate_hz", 0.0), ("line_hz", 55.0),
                                         ("contact_min_std_uv", 300.0), ("contact_max_line_ratio", 0.0)])
def test_eeg_config_is_checked(field, value):
    cfg = Config()
    setattr(cfg.eeg, field, value)
    with pytest.raises(ConfigError):
        cfg.validate()


def test_installation_toml_mirrors_the_eeg_defaults():
    import tomllib
    from dataclasses import fields

    from neurocinema.config import load_config, repo_path

    path = repo_path("config/installation.toml")
    section = tomllib.loads(path.read_text())["eeg"]
    assert set(section) == {f.name for f in fields(EegConfig)}
    assert load_config([path]).eeg == EegConfig()


# --- EEG stream through the headset manager -----------------------------------------------


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def harness(eeg=True, ppg=False):
    clock = Clock()
    driver = FakeDriver({"Muse-AAAA": 90.0}, clock=clock, realtime=False, lifted_after_s=1.0)
    worker = BleWorker(driver, start_thread=False, ppg=ppg, eeg=eeg, clock=clock)
    manager = HeadsetManager(HeadsetsConfig(registry=["A=Muse-AAAA"]), worker, clock=clock)
    return clock, driver, worker, manager


def run(clock, worker, manager, seconds, dt=0.05, eeg=None, ppg=None):
    end = clock.t + seconds
    while clock.t < end:
        clock.t += dt
        for _ in range(4):
            worker.step()
        manager.poll()
        chunks, readings = manager.poll_eeg(), manager.poll_ppg()
        if eeg is not None:
            eeg += chunks
        if ppg is not None:
            ppg += readings


def test_eeg_is_its_own_stream_from_the_headset_in_use():
    clock, driver, worker, manager = harness()
    manager.submit("select", "A")
    run(clock, worker, manager, 3.0)
    assert manager.phase == Phase.ACTIVE
    got = []
    run(clock, worker, manager, 2.0, eeg=got)
    assert len(got) * EEG_CHUNK == pytest.approx(2.0 * RATE, abs=2 * EEG_CHUNK)
    assert {c.label for c in got} == {"A"}
    assert all(c.data.shape == (4, EEG_CHUNK) for c in got)
    assert all(b.t > a.t for a, b in zip(got, got[1:]))
    assert not any(any(c.zero_rows) or c.lost_before for c in got)


def test_eeg_off_streams_nothing():
    clock, driver, worker, manager = harness(eeg=False)
    manager.submit("select", "A")
    got = []
    run(clock, worker, manager, 4.0, eeg=got)
    assert manager.phase == Phase.ACTIVE
    assert got == []


def test_eeg_and_ppg_stream_side_by_side():
    clock, driver, worker, manager = harness(eeg=True, ppg=True)
    manager.submit("select", "A")
    run(clock, worker, manager, 3.0)
    eeg, ppg = [], []
    run(clock, worker, manager, 2.0, eeg=eeg, ppg=ppg)
    assert len(eeg) > 35 and len(ppg) > 120


def test_full_worker_queue_drops_chunks_and_reports_them_as_lost():
    worker = BleWorker(FakeDriver({}), start_thread=False, eeg=True)
    cb = worker._eeg_cb("A")
    chunk = np.ones((4, EEG_CHUNK))
    for k in range(EEG_QUEUE_CHUNKS + 3):  # the main loop stopped reading
        cb(float(k), chunk, 0)
    assert len(worker.eeg_chunks()) == EEG_QUEUE_CHUNKS
    cb(999.0, chunk, 0)
    (after,) = worker.eeg_chunks()
    assert after.lost_before == 3


def test_stream_counts_for_the_hardware_soak_run():
    worker = BleWorker(FakeDriver({}), start_thread=False, eeg=True)
    cb = worker._eeg_cb("A")
    chunk = np.ones((4, EEG_CHUNK))
    cb(1.0, chunk, 0)
    lost_tp9 = chunk.copy()
    lost_tp9[0] = 0.0
    cb(2.0, lost_tp9, 2)
    imu = worker._imu_cb("A")
    for t in (0.0, 1 / 52, 2 / 52, 0.5):  # a 0.46 s hole in the gyro
        imu("gyro", t, 0.0, 0.0, 0.0)
    s = worker.stats.as_dict()
    assert s["eeg_chunks"] == 2 and s["eeg_lost_chunks"] == 2
    assert s["eeg_zero_rows"] == {"TP9": 1, "AF7": 0, "AF8": 0, "TP10": 0}
    assert s["imu"] == 4 and s["imu_gaps"] == 1
    assert s["imu_max_gap_s"] == pytest.approx(0.5 - 2 / 52, abs=1e-3)


def test_stream_counts_are_logged_without_values(caplog):
    clock, driver, worker, manager = harness()
    manager.submit("select", "A")
    with caplog.at_level("INFO", logger="neurocinema.ble"):
        run(clock, worker, manager, 65.0, dt=0.1)
    lines = [r.getMessage() for r in caplog.records if "streams over" in r.getMessage()]
    assert lines, "no stream count line"
    assert "eeg 21." in lines[0] and "0 lost" in lines[0]


# --- engine output ------------------------------------------------------------------------


def app_harness():
    clock, driver, worker, manager = harness()
    cfg = Config()
    cfg.eeg.enabled = True
    out = RecordingOutput()
    app = App(cfg, manager, out)
    manager.submit("select", "A")
    return clock, driver, worker, app, out


def run_app(clock, worker, app, seconds, dt=0.02):
    end = clock.t + seconds
    while clock.t < end:
        clock.t += dt
        for _ in range(2):
            worker.step()
        app.step()


def eeg_messages(out):
    return [(a, args) for _, a, args in out.messages if "/eeg/" in a]


def test_nothing_is_sent_while_choosing():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    assert app.engine.phase == FilmPhase.CHOOSING
    assert eeg_messages(out) == []
    # ...but contact is known, for the staff page.
    status = app._page_status(clock.t)
    assert status["eeg_contact"] == dict.fromkeys(CHANNELS, GOOD)
    # The numbers behind each verdict, for tuning (tooltip on the staff page).
    assert set(status["eeg_signal"]) == set(CHANNELS)
    assert 1.0 < status["eeg_signal"]["AF7"]["std_uv"] < 100.0
    assert status["eeg_signal"]["AF7"]["railed"] == 0.0


def test_bands_are_sent_on_their_own_addresses_while_watching():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    app.handle_command("phase", ("watching",), clock.t)
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    msgs = eeg_messages(out)
    addresses = {a for a, _ in msgs}
    assert addresses == {f"/nc/eeg/{b}" for b in BAND_NAMES}
    per_band = {b: [args[0] for a, args in msgs if a == f"/nc/eeg/{b}"] for b in BAND_NAMES}
    assert all(len(v) == pytest.approx(20, abs=2) for v in per_band.values())  # 10 Hz
    for i in range(len(per_band["alpha"])):
        shares = [per_band[b][i] for b in BAND_NAMES]
        assert all(0.0 <= s <= 1.0 for s in shares)
        assert sum(shares) == pytest.approx(1.0, abs=1e-3)
    # The simulated headset's mix: delta largest, gamma smallest.
    last = {b: per_band[b][-1] for b in BAND_NAMES}
    assert max(last, key=last.get) == "delta" and min(last, key=last.get) == "gamma"
    # Back to choosing: sending stops.
    app.handle_command("phase", ("choosing",), clock.t)
    out.messages.clear()
    run_app(clock, worker, app, 1.0)
    assert eeg_messages(out) == []


def test_headset_off_the_head_sends_unknown_and_shows_no_contact():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    app.handle_command("phase", ("watching",), clock.t)
    with driver.lock:
        driver.head.set_worn(False, clock.t)
    run_app(clock, worker, app, 3.0)
    assert out.last("/eeg/alpha") == (-1.0,)
    assert app._page_status(clock.t)["eeg_contact"] == dict.fromkeys(CHANNELS, OFF)


def test_eeg_needs_the_flag_and_a_headset_manager():
    clock, driver, worker, manager = harness()
    off = Config()
    off.eeg.enabled = False
    app = App(off, manager, RecordingOutput())
    assert app.eeg is None
    assert app._page_status(clock.t)["eeg_contact"] is None
    cfg = Config()
    cfg.eeg.enabled = True
    from neurocinema.sources.sim import SimSource

    assert App(cfg, SimSource(), RecordingOutput()).eeg is None  # no poll_eeg: nothing to read


def test_contact_waits_before_the_first_window():
    clock, driver, worker, app, out = app_harness()
    assert app._page_status(clock.t)["eeg_contact"] == dict.fromkeys(CHANNELS, WAITING)
