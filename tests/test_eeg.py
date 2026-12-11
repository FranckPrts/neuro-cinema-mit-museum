"""EEG (Layer C): filter, spectrum and bands, quality verdict, blinks, the EEG stream, engine output."""

import numpy as np
import pytest
from helpers import RecordingOutput
from scipy import signal

from neurocinema.app import App
from neurocinema.ble import (
    EEG_CHUNK,
    EEG_QUEUE_CHUNKS,
    EEG_RATE_HZ,
    BleWorker,
    EegChunk,
    FakeDriver,
)
from neurocinema.config import Config, ConfigError, EegConfig, HeadsetsConfig
from neurocinema.eeg import (
    AF7,
    AF8,
    BAD,
    CHANNELS,
    GOOD,
    OFF,
    OK,
    OSC_NAMES,
    UNKNOWN,
    EegFeed,
    EegProcessor,
    Signal,
    display_filter,
)
from neurocinema.headsets import HeadsetManager, Phase

RATE = EEG_RATE_HZ
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
OFFSET_UV = 800.0  # what a worn Muse 2 reads before any filter


def band(name):
    return BANDS.index(name)


def noise(sd, n, lo=2.0, hi=40.0, n_ch=4, seed=0):
    """(n_ch, n) band-limited noise with standard deviation `sd` microvolts."""
    rng = np.random.default_rng(seed)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=RATE, output="sos")
    x = signal.sosfiltfilt(sos, rng.normal(0.0, 1.0, (n_ch, n + 512)), axis=1)[:, 256:-256]
    return x / x.std(axis=1, keepdims=True) * sd


def sine(freq, amp, n, start=0):
    return amp * np.sin(2 * np.pi * freq * (start + np.arange(n)) / RATE)


class Feeder:
    """Feeds (4, n) microvolts to a processor in 12-sample chunks, one stream
    clock: sample i arrives at t0 + i / RATE."""

    def __init__(self, proc, t0=100.0):
        self.proc = proc
        self.t0 = t0
        self.i = 0
        self.out_t, self.out = [], []
        self.trace = []  # (time, pooled SDs, verdicts) after each chunk
        self.blinks = []

    @property
    def t(self):
        return self.t0 + (self.i - 1) / RATE

    def feed(self, x, lost=0, aux=None):
        for k in range(0, x.shape[1] - EEG_CHUNK + 1, EEG_CHUNK):
            self.i += EEG_CHUNK
            a = None if aux is None else aux[k:k + EEG_CHUNK]
            chunk = EegChunk("A", self.t, x[:, k:k + EEG_CHUNK], (False,) * 4, lost if k == 0 else 0, a)
            sig = self.proc.add([chunk])
            self.out_t.append(sig.t)
            self.out.append(sig.data)
            q = self.proc.quality
            self.trace.append((self.t, q.pooled.copy(), tuple(q.verdict)))
            self.blinks += self.proc.blinks()
        return self

    def signal(self):
        return np.concatenate(self.out_t), np.hstack(self.out)

    def state(self):
        return self.proc.update(self.t)


def processor(**changes):
    """A processor whose signal output is every sample (raw_decimate 1), unless changed."""
    cfg = EegConfig()
    cfg.raw_decimate = 1
    for k, v in changes.items():
        setattr(cfg, k, v)
    return EegProcessor(cfg)


# --- band-pass, spectrum, bands -------------------------------------------------------------


def test_a_10_hz_sine_lands_in_alpha_and_the_spectrum_peaks_at_10_hz():
    f = Feeder(processor()).feed(OFFSET_UV + sine(10.0, 20.0, 6 * 256) + noise(1.0, 6 * 256))
    st = f.state()
    assert np.argmax(st.relative[0]) == band("alpha")
    assert st.relative[0][band("alpha")] > 0.9
    assert st.freqs[np.argmax(st.psd[0])] == 10.0
    assert st.freqs[1] - st.freqs[0] == 0.5  # 2 s Welch segments
    assert st.freqs[-1] == 64.0


@pytest.mark.parametrize("freq,name", [(2.0, "delta"), (6.0, "theta"), (10.0, "alpha"), (20.0, "beta"),
                                       (38.0, "gamma")])
def test_a_sine_lands_in_its_band(freq, name):
    st = Feeder(processor()).feed(OFFSET_UV + sine(freq, 15.0, 6 * 256) + noise(0.5, 6 * 256)).state()
    assert all(np.argmax(st.relative[c]) == band(name) for c in range(4))
    assert np.allclose(st.relative.sum(axis=1), 1.0)


def test_band_power_is_bins_times_bin_width_in_uv2_and_db():
    amp = 20.0
    st = Feeder(processor()).feed(np.tile(sine(10.0, amp, 8 * 256), (4, 1))).state()
    alpha = st.db[0][band("alpha")]
    assert 10 ** (alpha / 10) == pytest.approx(amp ** 2 / 2, rel=0.05)  # a sine's power: A^2 / 2


def test_the_band_pass_removes_dc_and_60_hz_while_the_spectrum_still_shows_mains():
    n = 8 * 256
    raw = OFFSET_UV + sine(60.0, 30.0, n) + sine(10.0, 10.0, n)
    f = Feeder(processor()).feed(np.tile(raw, (4, 1)))
    t, out = f.signal()
    settled = out[:, 2 * 256:]
    assert abs(settled.mean()) < 1.0  # no offset
    spec = np.abs(np.fft.rfft(settled[0] * np.hanning(settled.shape[1])))
    freqs = np.fft.rfftfreq(settled.shape[1], 1 / RATE)
    at = lambda hz: spec[np.argmin(abs(freqs - hz))]  # noqa: E731
    # 60 Hz came in 3x the 10 Hz; out it is at least 20 dB below what it was relative to 10 Hz.
    assert 20 * np.log10(3 * at(10.0) / at(60.0)) >= 20.0
    st = f.state()
    psd = st.psd[0]
    assert psd[st.freqs == 60.0][0] > 100 * psd[st.freqs == 50.0][0]  # the room's mains, visible


@pytest.mark.parametrize("line_hz", [50.0, 60.0])
def test_the_mains_notch_follows_line_hz(line_hz):
    # Europe (50 Hz): the low-pass alone takes only ~10 dB off; with the notch, at least 30.
    n = 8 * 256
    raw = OFFSET_UV + sine(line_hz, 30.0, n) + sine(10.0, 10.0, n)
    _, out = Feeder(processor(line_hz=line_hz)).feed(np.tile(raw, (4, 1))).signal()
    settled = out[:, 2 * 256:]
    spec = np.abs(np.fft.rfft(settled[0] * np.hanning(settled.shape[1])))
    freqs = np.fft.rfftfreq(settled.shape[1], 1 / RATE)
    at = lambda hz: spec[np.argmin(abs(freqs - hz))]  # noqa: E731
    assert 20 * np.log10(3 * at(10.0) / at(line_hz)) >= 30.0
    cfg = EegConfig()
    cfg.line_hz = line_hz
    _, h = signal.sosfreqz(display_filter(cfg), worN=[10.0, 40.0], fs=RATE)
    assert np.all(20 * np.log10(np.abs(h)) > -1.0)  # the bands are untouched


def test_no_start_up_transient_from_the_offset():
    f = Feeder(processor()).feed(OFFSET_UV + noise(5.0, 256))
    _, out = f.signal()
    assert np.abs(out).max() < 40.0  # not hundreds of microvolts ringing from 800 uV


def test_raw_filter_none_sends_true_microvolts():
    x = OFFSET_UV + noise(5.0, 3 * 256)
    f = Feeder(processor(raw_filter="none")).feed(x)
    _, out = f.signal()
    assert np.allclose(out, x[:, :out.shape[1]])
    assert f.state().verdict == (GOOD,) * 4  # quality still on the band-passed signal


@pytest.mark.parametrize("decimate", [1, 2, 4])
def test_decimation_keeps_the_right_rate(decimate):
    f = Feeder(processor(raw_decimate=decimate)).feed(OFFSET_UV + noise(5.0, 4 * 256))
    t, out = f.signal()
    assert out.shape[1] == -(-f.i // decimate)
    assert np.allclose(np.diff(t), decimate / RATE)


def test_decimating_to_64_hz_filters_what_would_alias():
    n = 8 * 256
    x = np.tile(sine(10.0, 10.0, n) + sine(40.0, 10.0, n), (4, 1))  # 40 Hz would fold onto 24 Hz
    _, out = Feeder(processor(raw_decimate=4)).feed(x).signal()
    y = out[0, 64:]
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 4 / RATE)
    assert spec[np.argmin(abs(freqs - 24.0))] < 0.05 * spec[np.argmin(abs(freqs - 10.0))]


def test_aux_is_an_extra_row_when_on():
    n = 2 * 256
    f = Feeder(processor(aux=True)).feed(OFFSET_UV + noise(5.0, n), aux=OFFSET_UV + sine(10.0, 5.0, n))
    _, out = f.signal()
    assert out.shape[0] == 5
    assert f.state().verdict.__len__() == 4  # quality and bands: the four electrodes only


def test_a_long_loss_restarts_the_spectrum():
    f = Feeder(processor()).feed(OFFSET_UV + noise(5.0, 4 * 256))
    assert f.state().relative is not None
    f.feed(OFFSET_UV + noise(5.0, 120), lost=4)  # one more than max_fill_chunks
    st = f.state()
    assert st.relative is None and st.why == "lost_chunk"
    assert f.proc.filled_chunks == 0
    f.feed(OFFSET_UV + noise(5.0, 2 * 256))
    assert f.state().relative is not None


def test_short_losses_are_bridged_and_the_bands_keep_flowing():
    # 10% of chunks lost one at a time, as on a weak link: before, the spectrum
    # never filled; now every update has bands, still peaking at 10 Hz.
    f = Feeder(processor()).feed(OFFSET_UV + sine(10.0, 20.0, 4 * 256) + noise(1.0, 4 * 256))
    n = 0
    for i in range(60):
        x = OFFSET_UV + sine(10.0, 20.0, 120, start=f.i) + noise(1.0, 120, seed=i + 1)
        f.feed(x, lost=1 if i % 2 else 0)  # one chunk lost every 20
        st = f.state()
        assert st.relative is not None and st.why is None
        assert np.argmax(st.relative[0]) == band("alpha")
        n += i % 2
    assert f.proc.filled_chunks == n


def test_bridging_can_be_switched_off():
    f = Feeder(processor(max_fill_chunks=0)).feed(OFFSET_UV + noise(5.0, 4 * 256))
    f.feed(OFFSET_UV + noise(5.0, 120), lost=1)
    assert f.state().why == "lost_chunk"


def test_a_bridge_is_a_straight_line_between_the_two_sides():
    p = processor()
    f = Feeder(p).feed(np.full((4, 24), 100.0))
    f.feed(np.full((4, 12), 200.0), lost=1)  # 12 missing samples between 100 and 200
    x = np.roll(p._buf, -p._pos, axis=1)[:, p.span_n - p._filled:]
    assert x.shape[1] == 48
    np.testing.assert_allclose(x[0, 24:36], 100.0 + 100.0 * np.arange(1, 13) / 13)
    assert (x[:, 36:] == 200.0).all()


def test_max_fill_chunks_is_checked():
    cfg = Config()
    cfg.eeg.max_fill_chunks = 11
    with pytest.raises(ConfigError, match="max_fill_chunks"):
        cfg.validate()


def test_unknown_when_eeg_stops_arriving():
    f = Feeder(processor()).feed(OFFSET_UV + noise(5.0, 4 * 256))
    st = f.proc.update(f.t + 2.0)
    assert st.verdict == (UNKNOWN,) * 4 and st.relative is None and st.why == "no_data"


def test_reset_clears_everything():
    f = Feeder(processor()).feed(OFFSET_UV + noise(5.0, 4 * 256))
    f.proc.reset()
    st = f.proc.update(f.t)
    assert st.verdict == (UNKNOWN,) * 4 and st.relative is None
    assert np.isnan(f.proc.quality.pooled).all()


def test_head_average_uses_ok_and_good_electrodes_only():
    n = 6 * 256
    x = OFFSET_UV + noise(5.0, n)
    x[0] = OFFSET_UV  # TP9 flat: off
    x[3] += sine(10.0, 30.0, n)  # TP10 strong alpha, still good? no: 21 uV SD -> ok
    st = Feeder(processor()).feed(x).state()
    assert st.verdict[0] == OFF and st.verdict[3] in (OK, GOOD)
    assert st.head == pytest.approx(tuple(st.relative[1:].mean(axis=0)))
    assert st.head_db == pytest.approx(tuple(st.db[1:].mean(axis=0)))
    assert st.good_count == 3


def test_head_average_falls_back_to_every_electrode_when_none_is_ok_or_good():
    n = 6 * 256
    x = OFFSET_UV + noise(40.0, n)  # all four noisy: bad
    x[0] = OFFSET_UV  # TP9 flat: off, no power, left out
    st = Feeder(processor()).feed(x).state()
    assert st.verdict[0] == OFF and all(v == BAD for v in st.verdict[1:])
    assert st.good_count == 0
    assert st.head is not None  # streams instead of -1
    assert st.head == pytest.approx(tuple(st.relative[1:].mean(axis=0)))
    assert st.head_db == pytest.approx(tuple(st.db[1:].mean(axis=0)))  # the dB view too
    assert sum(st.head) == pytest.approx(1.0)


def test_head_average_fallback_leaves_out_switched_off_electrodes():
    n = 6 * 256
    proc = processor()
    proc.set_disabled((False, False, False, True))
    st = Feeder(proc).feed(OFFSET_UV + noise(40.0, n)).state()
    assert st.good_count == 0
    assert st.head == pytest.approx(tuple(st.relative[:3].mean(axis=0)))
    assert st.head_db == pytest.approx(tuple(st.db[:3].mean(axis=0)))


def test_head_average_unknown_when_every_electrode_is_flat():
    st = Feeder(processor()).feed(np.full((4, 6 * 256), OFFSET_UV)).state()
    assert all(v == OFF for v in st.verdict)
    assert st.head is None and st.head_db is None


def test_a_switched_off_electrode_leaves_the_head_average_and_the_good_count():
    n = 6 * 256
    proc = processor()
    proc.set_disabled((False, False, False, True))  # TP10 switched off on the page
    x = OFFSET_UV + noise(5.0, n)
    x[3] += sine(10.0, 30.0, n)
    st = Feeder(proc).feed(x).state()
    assert st.disabled == (False, False, False, True)
    assert st.verdict[3] in (OK, GOOD)  # still worked out, for the page
    assert st.head == pytest.approx(tuple(st.relative[:3].mean(axis=0)))
    assert st.good_count == 3


def test_no_blinks_while_a_frontal_electrode_is_switched_off():
    proc = processor()
    proc.set_disabled((False, True, False, False))  # AF7
    assert Feeder(proc).feed(with_blink()).blinks == []
    proc = processor()
    proc.set_disabled((True, False, False, True))  # the ear electrodes do not matter to blinks
    assert len(Feeder(proc).feed(with_blink()).blinks) == 1


# --- quality verdict ------------------------------------------------------------------------


def verdict_times(f, since):
    return [(t, p, v) for t, p, v in f.trace if t > since]


def test_flat_is_off_at_once():
    f = Feeder(processor()).feed(OFFSET_UV + np.zeros((4, 256)))
    assert f.state().verdict == (OFF,) * 4
    # From good: off as soon as the pooled SD says so, no hold.
    f = Feeder(processor()).feed(OFFSET_UV + noise(8.0, 4 * 256))
    t_flat = f.t
    f.feed(OFFSET_UV + np.zeros((4, 3 * 256)))
    for t, pooled, verdict in verdict_times(f, t_flat):
        assert (verdict[0] == OFF) == (pooled[0] < 1.5)


@pytest.mark.parametrize("sd,expected", [(8.0, GOOD), (18.0, OK), (40.0, BAD)])
def test_noise_level_sets_the_verdict(sd, expected):
    st = Feeder(processor()).feed(OFFSET_UV + noise(sd, 5 * 256)).state()
    assert st.verdict == (expected,) * 4
    assert st.pooled_sd[0] == pytest.approx(sd, rel=0.15)


def first_epoch(f, since, test):
    """Time and index in f.trace of the first chunk after `since` where test(pooled, verdict)."""
    for i, (t, pooled, verdict) in enumerate(f.trace):
        if t > since and test(pooled[0], verdict[0]):
            return t, i
    raise AssertionError("never")


def test_a_worse_verdict_must_hold_half_a_second():
    f = Feeder(processor()).feed(OFFSET_UV + noise(8.0, 4 * 256))
    t_switch = f.t
    f.feed(OFFSET_UV + noise(40.0, 4 * 256, seed=1))
    t_crossed, _ = first_epoch(f, t_switch, lambda p, v: p >= 22.5)
    t_bad, _ = first_epoch(f, t_switch, lambda p, v: v == BAD)
    assert t_bad - t_crossed == pytest.approx(0.25, abs=0.06)  # 2nd bad epoch: 0.5 s of bad epochs
    for t, pooled, verdict in verdict_times(f, t_switch):
        if t < t_bad:
            assert verdict[0] == GOOD


def test_recovery_takes_a_second():
    f = Feeder(processor()).feed(OFFSET_UV + noise(40.0, 4 * 256))
    assert f.state().verdict[0] == BAD
    t_switch = f.t
    f.feed(OFFSET_UV + noise(8.0, 4 * 256, seed=1))
    t_crossed, _ = first_epoch(f, t_switch, lambda p, v: p < 15.0)
    t_good, _ = first_epoch(f, t_switch, lambda p, v: v == GOOD)
    assert t_good - t_crossed == pytest.approx(0.75, abs=0.06)  # 4th good epoch: 1 s of good epochs


def test_one_blink_in_good_signal_does_not_change_the_verdict():
    n = 5 * 256
    x = OFFSET_UV + noise(8.0, n)
    start = 3 * 256
    x[:, start:start + 64] += 200.0 * np.sin(np.pi * np.arange(64) / 64) ** 2
    f = Feeder(processor()).feed(x)
    assert all(v == (GOOD,) * 4 for _, _, v in f.trace[5:])


# --- blinks ---------------------------------------------------------------------------------


def calm(n, seed=0):
    """Good, quiet frontal signal: slow (1-12 Hz) EEG, little muscle."""
    return OFFSET_UV + noise(6.0, n, lo=1.0, hi=12.0, seed=seed)


def bump(amp, seconds):
    k = int(seconds * RATE)
    return amp * np.sin(np.pi * np.arange(k) / k) ** 2


def with_blink(af7=150.0, af8=140.0, seconds=0.3, at_s=6.0, total_s=9.0, extra=None):
    n = int(total_s * RATE)
    x = calm(n)
    i = int(at_s * RATE)
    for row, amp in ((AF7, af7), (AF8, af8)):
        b = bump(amp, seconds)
        x[row, i:i + len(b)] += b
    if extra is not None:
        extra(x, i)
    return x


def test_a_blink_on_both_frontal_electrodes_is_detected_once_with_its_amplitude():
    x = with_blink()
    f = Feeder(processor()).feed(x)
    assert len(f.blinks) == 1
    b = f.blinks[0]
    assert 6.0 <= b.t_start - f.t0 <= 6.3 and 0.1 <= b.t_end - b.t_start <= 0.4
    # Amplitude: the larger raw peak-to-peak of AF7 / AF8 over the blink.
    i0, i1 = (round((b.t_start - f.t0) * RATE), round((b.t_end - f.t0) * RATE))
    expected = max(np.ptp(x[AF7, i0:i1 + 1]), np.ptp(x[AF8, i0:i1 + 1]))
    assert b.amplitude_uv == pytest.approx(expected, rel=1e-6)
    assert 60.0 < b.amplitude_uv < 170.0


@pytest.mark.parametrize("case", ["one_electrode", "opposite_signs", "too_long", "muscle"])
def test_what_is_not_a_blink(case):
    if case == "one_electrode":
        x = with_blink(af8=0.0)
    elif case == "opposite_signs":
        x = with_blink(af8=-140.0)
    elif case == "too_long":
        x = with_blink(seconds=0.6)
    else:
        def burst(x, i):
            k = int(0.3 * RATE)
            x[[AF7, AF8], i:i + k] += 150.0 * np.sin(2 * np.pi * 30.0 * np.arange(k) / RATE)
        x = with_blink(af7=0.0, af8=0.0, extra=burst)
    f = Feeder(processor()).feed(x)
    assert f.blinks == []


def test_no_blinks_while_an_electrode_is_off():
    x = with_blink()
    x[AF8] = OFFSET_UV  # AF8 not touching
    x[AF8, int(6.0 * RATE):int(6.3 * RATE)] += bump(140.0, 0.3)[:int(0.3 * RATE)]
    f = Feeder(processor()).feed(x)
    assert f.blinks == []


def test_blink_detection_can_be_switched_off():
    cfg = EegConfig()
    cfg.blink.enabled = False
    proc = EegProcessor(cfg)
    assert proc.blink is None
    f = Feeder(proc).feed(with_blink())
    assert f.blinks == []


# --- config -------------------------------------------------------------------------------


def test_eeg_is_on_by_default():
    assert Config().eeg.enabled is True


@pytest.mark.parametrize("path,value", [
    ("raw_filter", "notch"), ("raw_decimate", 3), ("band_hi_hz", 130.0), ("band_lo_hz", 50.0),
    ("psd_window_s", 5.0), ("update_hz", 0.0), ("line_hz", 55.0),
    ("quality.ok_from_uv", 30.0), ("quality.off_below_uv", 20.0), ("quality.epoch_s", 4.0),
    ("bands.alpha", [7.0, 13.0]), ("bands.gamma", [30.0, 200.0]), ("bands.beta", [13.0]),
    ("blink.min_s", 0.5), ("blink.min_correlation", 1.5),
])
def test_eeg_config_is_checked(path, value):
    cfg = Config()
    obj = cfg.eeg
    *parents, name = path.split(".")
    for p in parents:
        obj = getattr(obj, p)
    setattr(obj, name, value)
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


def test_band_edges_can_be_set_from_toml(tmp_path):
    from neurocinema.config import load_config

    p = tmp_path / "x.toml"
    p.write_text("[eeg.bands]\nalpha = [8, 12]\nbeta = [12.0, 30.0]\n")
    cfg = load_config([p], apply_room=False)
    assert cfg.eeg.bands.alpha == [8.0, 12.0]
    p.write_text('[eeg.bands]\nalpha = ["8", "12"]\n')
    with pytest.raises(ConfigError):
        load_config([p], apply_room=False)


# --- the page feed --------------------------------------------------------------------------


def test_feed_is_incremental_and_restarts_on_reset():
    feed = EegFeed(EegConfig())
    feed.push(Signal(np.arange(10) / RATE, np.ones((4, 10))))
    first = feed.since(-1)
    assert first["restart"] and first["seq"] == 10 and len(first["t"]) == 10
    feed.push(Signal(np.arange(10, 15) / RATE, 2 * np.ones((4, 5))))
    nxt = feed.since(10, first["session"])
    assert not nxt["restart"] and len(nxt["t"]) == 5 and nxt["x"][0] == [2.0] * 5
    feed.reset()
    again = feed.since(15, first["session"])
    assert again["restart"] and again["t"] == []


def test_feed_keeps_only_the_plot_window_and_a_margin():
    feed = EegFeed(EegConfig())
    k = 20 * 256
    feed.push(Signal(np.arange(k) / RATE, np.zeros((4, k))))
    assert len(feed.since(0)["t"]) == feed.n == (3 + 2) * 256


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


def test_fake_headset_gives_256_hz_on_four_electrodes_and_aux():
    clock, driver, worker, manager = harness()
    manager.submit("select", "A")
    run(clock, worker, manager, 3.0)
    got = []
    run(clock, worker, manager, 4.0, eeg=got)
    samples = sum(c.data.shape[1] for c in got)
    assert samples / 4.0 == pytest.approx(RATE, rel=0.02)
    assert all(c.aux is not None and c.aux.shape == (EEG_CHUNK,) for c in got)
    x = np.hstack([c.data for c in got])
    assert 700.0 < x.mean() < 900.0  # a worn Muse 2's offset


# --- engine output ------------------------------------------------------------------------


def app_harness(mute=False, **eeg):
    """The engine stays idle here (a swapped-in headset waits for its stand),
    so muting stays off (the default) unless asked: these tests are about the EEG itself."""
    clock, driver, worker, manager = harness()
    cfg = Config()
    cfg.osc.mute_when_not_worn = mute
    for k, v in eeg.items():
        setattr(cfg.eeg, k, v)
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


def eeg_messages(out, suffix=None):
    return [args for _, a, args in out.messages if "/eeg/" in a and (suffix is None or a == "/nc/eeg" + suffix)]


REMOVED = ("/nc/eeg/bands", "/nc/eeg/blink", "/nc/eeg/status")  # gone or parked in 0.22.0


def assert_no_removed(out):
    """Neither /eeg/bands, /eeg/bands/<electrode>(/db) nor /eeg/blink, and /eeg/status parked."""
    assert not [a for _, a, _ in out.messages if a.startswith(REMOVED)]


def test_signal_quality_and_head_bands_are_sent():
    clock, driver, worker, app, out = app_harness()
    assert app.cfg.eeg.raw_decimate == 4  # 64 Hz on OSC by default
    run_app(clock, worker, app, 6.0)
    assert out.last("/eeg/status") is None  # parked (osc.send_status)
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    for name in OSC_NAMES:
        values = eeg_messages(out, f"/{name}")
        assert len(values) == pytest.approx(2 * 64, rel=0.05)  # 64 Hz
        assert all(len(v) == 1 and isinstance(v[0], float) for v in values)
        assert abs(np.mean([v[0] for v in values])) < 20.0  # band-passed: no 800 uV offset
    assert eeg_messages(out, "/aux") == []  # aux off by default
    quality = eeg_messages(out, "/quality")
    assert len(quality) == pytest.approx(8, abs=1)
    assert quality[-1] == (GOOD,) * 4 and all(isinstance(v, int) for v in quality[-1])
    for b in BANDS:
        assert len(eeg_messages(out, f"/{b}")) == pytest.approx(8, abs=1)  # 4 Hz
    head = [eeg_messages(out, f"/{b}")[-1][0] for b in BANDS]
    assert sum(head) == pytest.approx(1.0, abs=1e-3)
    assert head == [round(v, 4) for v in app._eeg_state.head]
    for b in BANDS:
        assert len(eeg_messages(out, f"/{b}_db")) == pytest.approx(8, abs=1)  # 4 Hz too
    head_db = [eeg_messages(out, f"/{b}_db")[-1][0] for b in BANDS]
    assert head_db == [round(v, 2) for v in app._eeg_state.head_db]
    assert_no_removed(out)
    streaming, rate, age_ms, good, moving, label = app._eeg_status(clock.t)
    assert streaming == 1 and rate == pytest.approx(256, rel=0.1) and 0 <= age_ms < 200
    assert good == 4 and moving in (0, 1) and label == "A"


def test_simulated_blinks_reach_the_eeg_page_not_osc():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 40.0, dt=0.05)
    blinks = app.eeg_feed.since(-1)["state"]["blinks"]
    assert len(blinks) >= 3
    assert all(50.0 < amplitude < 260.0 for _, _, amplitude in blinks)
    assert_no_removed(out)  # /eeg/blink removed in 0.22.0


def test_blink_off_sends_no_blinks():
    clock, driver, worker, manager = harness()
    cfg = Config()
    cfg.eeg.blink.enabled = False
    out = RecordingOutput()
    app = App(cfg, manager, out)
    manager.submit("select", "A")
    run_app(clock, worker, app, 30.0, dt=0.05)
    assert app.eeg_feed.since(-1)["state"]["blinks"] == []


@pytest.mark.parametrize("decimate,rate", [(1, 256), (2, 128)])
def test_aux_and_decimation_shape_the_signal_addresses(decimate, rate):
    clock, driver, worker, app, out = app_harness(aux=True, raw_decimate=decimate)
    run_app(clock, worker, app, 4.0)
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    assert len(eeg_messages(out, "/aux")) == pytest.approx(2 * rate, rel=0.05)
    assert len(eeg_messages(out, "/tp9")) == pytest.approx(2 * rate, rel=0.05)


def test_no_signal_without_a_headset_and_unknowns_instead():
    clock, driver, worker, manager = harness()
    out = RecordingOutput()
    app = App(Config(), manager, out)
    run_app(clock, worker, app, 2.0)  # nothing selected
    # No data: each signal address gets one 0.0 (nothing to send after it), muted or not.
    assert all(eeg_messages(out, f"/{n}") == [(0.0,)] for n in OSC_NAMES)
    assert eeg_messages(out, "/quality")[-1] == (UNKNOWN,) * 4
    assert [eeg_messages(out, f"/{b}")[-1] for b in BANDS] == [(0.0,)] * 5  # unknown bands: 0, never -1
    assert [eeg_messages(out, f"/{b}_db")[-1] for b in BANDS] == [(0.0,)] * 5  # dB too


def test_headset_off_the_head_reads_off():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    with driver.lock:
        driver.head.set_worn(False, clock.t)
    run_app(clock, worker, app, 3.0)
    assert eeg_messages(out, "/quality")[-1] == (OFF,) * 4
    # No ok or good electrode: the head average falls back to all of them and
    # keeps streaming (noise; /worn says not to trust it) instead of -1.
    assert 0.0 <= out.last("/eeg/alpha")[0] <= 1.0
    assert sum(out.last(f"/eeg/{b}")[0] for b in BANDS) == pytest.approx(1.0, abs=0.01)
    assert app._page_status(clock.t)["eeg_contact"] == dict.fromkeys(CHANNELS, "off")


def test_staff_page_status_has_verdicts_and_pooled_sd():
    clock, driver, worker, app, out = app_harness()
    assert app._page_status(clock.t)["eeg_contact"] == dict.fromkeys(CHANNELS, "waiting")
    run_app(clock, worker, app, 6.0)
    status = app._page_status(clock.t)
    assert status["eeg_contact"] == dict.fromkeys(CHANNELS, "good")
    assert 1.5 < status["eeg_signal"]["AF7"]["sd_uv"] < 15.0


def test_page_feed_gets_the_band_passed_signal_and_state():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    data = app.eeg_feed.since(-1)
    assert len(data["x"]) == 4 and 1000 < len(data["t"]) <= app.eeg_feed.n
    st = data["state"]
    assert st["verdict"] == [GOOD] * 4 and st["status"]["label"] == "A"
    assert len(st["psd_db"]) == 4 and len(st["freqs"]) == len(st["psd_db"][0])
    assert st["bands"][2] == ["alpha", 8.0, 13.0]


def test_feed_sends_the_state_only_when_the_page_does_not_have_it():
    feed = EegFeed(EegConfig())
    feed.push(Signal(np.arange(24) / 256, np.ones((4, 24))))
    feed.publish({"verdict": [3, 3, 3, 3]})
    first = feed.since(-1)
    assert first["state"] == {"verdict": [3, 3, 3, 3]}
    same = feed.since(first["seq"], first["session"], first["state_seq"])
    assert same["state"] is None and same["state_seq"] == first["state_seq"]
    feed.publish({"verdict": [3, 3, 2, 3]})
    assert feed.since(first["seq"], first["session"], first["state_seq"])["state"] == {"verdict": [3, 3, 2, 3]}
    feed.reset()  # a restart always carries the state
    assert feed.since(first["seq"], first["session"], feed.since(-1)["state_seq"])["state"] is not None


def test_feed_switches_electrodes_by_name():
    feed = EegFeed(EegConfig())
    assert feed.disabled() == (False,) * 4
    assert feed.set_enabled("AF8", False) == (False, False, True, False)
    assert feed.set_enabled("AF8", True) == (False,) * 4
    with pytest.raises(ValueError):
        feed.set_enabled("Fz", False)
    feed.set_enabled("TP9", False)
    feed.clear_disabled()
    assert feed.disabled() == (False,) * 4


def test_switched_off_electrode_is_left_out_of_what_is_sent():
    clock, driver, worker, app, out = app_harness()
    run_app(clock, worker, app, 6.0)
    app.eeg_feed.set_enabled("AF8", False)
    run_app(clock, worker, app, 0.1)
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    assert eeg_messages(out, "/af8") == [] and eeg_messages(out, "/bands/af8") == []
    assert eeg_messages(out, "/bands/af8/db") == []
    assert len(eeg_messages(out, "/af7")) == pytest.approx(2 * 64, rel=0.05)
    assert eeg_messages(out, "/quality")[-1] == (GOOD, GOOD, UNKNOWN, GOOD)  # -1: not used
    r = app._eeg_state
    assert r.head == pytest.approx(tuple(r.relative[[0, 1, 3]].mean(axis=0)))
    assert app._eeg_status(clock.t)[3] == 3  # good_count
    assert app._page_status(clock.t)["eeg_contact"]["AF8"] == "disabled"
    assert app.eeg_feed.since(-1)["state"]["disabled"] == [False, False, True, False]
    # Switched back on: sent again.
    app.eeg_feed.set_enabled("AF8", True)
    run_app(clock, worker, app, 1.0)
    assert eeg_messages(out, "/quality")[-1] == (GOOD,) * 4
    # A headset change clears what was switched off.
    app.eeg_feed.set_enabled("TP9", False)
    run_app(clock, worker, app, 0.1)
    app._eeg_headset = None  # as if another headset came in
    run_app(clock, worker, app, 0.1)
    assert app.eeg_feed.disabled() == (False,) * 4 and app.eeg.disabled == (False,) * 4


def test_eeg_needs_the_flag_and_a_headset_manager():
    clock, driver, worker, manager = harness()
    off = Config()
    off.eeg.enabled = False
    app = App(off, manager, RecordingOutput())
    assert app.eeg is None and app.eeg_feed is None
    assert app._page_status(clock.t)["eeg_contact"] is None
    cfg = Config()
    from neurocinema.sources.sim import SimSource

    assert App(cfg, SimSource(), RecordingOutput()).eeg is None  # no poll_eeg: nothing to read
