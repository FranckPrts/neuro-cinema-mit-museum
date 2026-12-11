"""OSC monitor: last value per address, in and out, served at /osc and /api/osc."""

import json
import urllib.request

from neurocinema import __version__
from neurocinema.oscwatch import CMD, OUT, OscWatch
from neurocinema.statuspage import StatusPage


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def rows(snap, direction):
    return {r["address"]: r for r in snap[direction]["rows"]}


def test_known_addresses_listed_before_any_message():
    w = OscWatch("/nc", clock=Clock())
    out = rows(w.snapshot(), OUT)
    assert out["/nc/pose"]["count"] == 0
    assert out["/nc/pose"]["age_s"] is None
    assert out["/nc/pose"]["names"] == ["yaw", "pitch", "roll"]
    assert "/nc/cmd/setup" in rows(w.snapshot(), CMD)
    assert set(w.snapshot()) == {OUT, CMD}  # no camera port since 0.22.0
    for gone in ("/nc/setup", "/nc/calib/imu", "/nc/calib/room", "/nc/auto_calibrate", "/nc/cam/state",
                 "/nc/eeg/bands", "/nc/eeg/bands/tp9", "/nc/eeg/bands/tp9/db", "/nc/eeg/blink"):
        assert gone not in out


def test_parked_addresses_are_listed_only_when_switched_on():
    parked = ("/nc/status", "/nc/headset", "/nc/eeg/status")
    off = rows(OscWatch("/nc", clock=Clock()).snapshot(), OUT)
    on = rows(OscWatch("/nc", clock=Clock(), send_status=True).snapshot(), OUT)
    for address in parked:
        assert address not in off
        assert address in on


def test_record_keeps_last_value_age_and_rate():
    clock = Clock()
    w = OscWatch("/x", ports={OUT: "→ 127.0.0.1:7000"}, clock=clock)
    for i in range(30):
        w.record(OUT, "/x/pose", (float(i), 0.0, 0.0))
        clock.t += 0.1
    snap = w.snapshot()
    pose = rows(snap, OUT)["/x/pose"]
    assert pose["args"] == [29.0, 0.0, 0.0]
    assert pose["count"] == 30
    assert abs(pose["age_s"] - 0.1) < 1e-6
    assert pose["rate_hz"] == 10.0
    assert snap[OUT]["port"] == "→ 127.0.0.1:7000"


def test_unknown_address_is_added_and_marked():
    w = OscWatch("/nc", clock=Clock())
    w.record(CMD, "/nc/cmd/bogus", (b"\x00\x01", 3))
    r = rows(w.snapshot(), CMD)["/nc/cmd/bogus"]
    assert not r["known"]
    assert r["args"] == ["<2 bytes>", 3]


def test_page_serves_osc_routes():
    w = OscWatch("/nc")
    w.record(OUT, "/nc/state", ("active",))
    page = StatusPage(None, "127.0.0.1", 0, osc=w)
    page.start()
    try:
        html = urllib.request.urlopen(page.address + "/osc").read().decode()
        assert "<title>Neurocinema OSC</title>" in html
        assert f"v{__version__}</span>" in html and "{{NC_VERSION}}" not in html
        assert f"v{__version__}</span>" in urllib.request.urlopen(page.address + "/").read().decode()
        data = json.loads(urllib.request.urlopen(page.address + "/api/version").read())
        assert data == {"version": __version__}
        data = json.loads(urllib.request.urlopen(page.address + "/api/osc").read())
        assert rows(data, OUT)["/nc/state"]["args"] == ["active"]
    finally:
        page.close()


def test_health_flags_values_not_freshness():
    from neurocinema.oscwatch import BAD, WARN, health

    assert health("/status", (0, -1, 0.0, -1.0)) == {
        "level": BAD, "why": "headset not connected, no packet ever received", "args": [0, 1]}
    assert health("/status", (1, 12, 52.0, 3.1)) is None
    h = health("/headset", ("A", 20.0, 82.0, "reconnecting", "ok"))
    assert h["level"] == BAD and h["args"] == [3]
    assert health("/headset", ("A", 80.0, 120.0, "active", "ok")) is None
    assert health("/headset", ("A", 15.0, 20.0, "active", "swap_soon"))["level"] == WARN
    assert health("/heart", (60.0, 0.0, -1.0, 0)) == {"level": WARN, "why": "heart rate unknown", "args": [2]}
    assert health("/heart", (60.0, 0.9, 2.0, 0)) is None  # a real 60 bpm: age_s >= 0
    assert health("/heart", (72.0, 0.9, 1.0, 0)) is None
    assert health("/eeg/alpha", (0.0,)) == {"level": WARN, "why": "EEG alpha unknown", "args": [0]}
    assert health("/eeg/gamma", (0.04,)) is None
    assert health("/state", ("disconnected",))["level"] == BAD
    assert health("/pose", (1.0, 2.0, 3.0)) is None


def test_snapshot_carries_health_for_outputs_only():
    w = OscWatch("/nc", clock=Clock())
    w.record(OUT, "/nc/status", (0, 5000, 0.0, -1.0))
    w.record(CMD, "/nc/cmd/ping", ())
    snap = w.snapshot()
    assert rows(snap, OUT)["/nc/status"]["health"]["level"] == "bad"
    assert rows(snap, OUT)["/nc/state"]["health"] is None  # never sent: nothing to judge
    assert rows(snap, CMD)["/nc/cmd/ping"]["health"] is None


def test_eeg_bands_are_listed_before_they_arrive():
    out = rows(OscWatch("/nc", clock=Clock()).snapshot(), OUT)
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        assert out[f"/nc/eeg/{band}"]["names"] == ["relative"]
        assert out[f"/nc/eeg/{band}"]["count"] == 0
        assert out[f"/nc/eeg/{band}_db"]["names"] == ["dB"]
        assert out[f"/nc/eeg/{band}_db"]["count"] == 0


def test_eeg_addresses_are_listed_and_their_health_read():
    from neurocinema.oscwatch import BAD, WARN, health

    out = rows(OscWatch("/nc", clock=Clock()).snapshot(), OUT)
    for address in ("/nc/eeg/tp9", "/nc/eeg/quality", "/nc/eeg/alpha"):
        assert address in out
    assert out["/nc/eeg/quality"]["names"] == ["tp9", "af7", "af8", "tp10"]
    assert health("/eeg/quality", (3, 3, 2, 3)) is None
    assert health("/eeg/quality", (0, 3, 1, 3)) == {"level": WARN, "why": "TP9 off, AF8 bad", "args": [0, 2]}
    assert health("/eeg/quality", (-1, -1, -1, -1))["level"] == BAD
    assert health("/eeg/quality", (3, 3, -1, 3)) == {"level": WARN, "why": "AF8 not used (switched off on /eeg)",
                                                    "args": [2]}
    assert health("/eeg/status", (0, 0.0, -1, 0, 0, ""))["level"] == BAD
    assert health("/eeg/status", (1, 256.0, 20, 3, 0, "A"))["why"] == "3 of 4 electrodes ok"
    assert health("/eeg/tp9", (12.5,)) is None
    assert health("/eeg/alpha_db", (-3.2,)) is None  # dB can be negative
    assert health("/eeg/alpha_db", (0.0,))["why"] == "EEG alpha_db unknown"


def test_rate_of_a_256_hz_address_is_right():
    clock = Clock()
    w = OscWatch("/nc", clock=clock)
    for _ in range(3 * 256):
        w.record(OUT, "/nc/eeg/tp9", (1.0,))
        clock.t += 1 / 256
    assert abs(rows(w.snapshot(), OUT)["/nc/eeg/tp9"]["rate_hz"] - 256.0) < 3.0


def test_streams_quiet_while_not_worn_show_as_paused_without_warnings():
    t = [0.0]
    w = OscWatch(clock=lambda: t[0], mute_when_not_worn=True)
    w.record(OUT, "/nc/eeg/alpha", (0.0,))
    w.record(OUT, "/nc/heart", (60.0, 0.0, -1.0, 0))
    w.record(OUT, "/nc/status", (0, -1, 0.0, -1.0))
    w.record(OUT, "/nc/worn", (0, "on its stand"))
    t[0] = 5.0
    rows = {r["address"]: r for r in w.snapshot()[OUT]["rows"]}
    assert rows["/nc/eeg/alpha"]["paused"] and rows["/nc/eeg/alpha"]["health"] is None
    assert rows["/nc/heart"]["paused"] and rows["/nc/heart"]["health"] is None
    assert not rows["/nc/status"]["paused"] and rows["/nc/status"]["health"]  # not muted: still flagged
    w.record(OUT, "/nc/worn", (1, "tracking"))
    rows = {r["address"]: r for r in w.snapshot()[OUT]["rows"]}
    assert not rows["/nc/eeg/alpha"]["paused"] and rows["/nc/eeg/alpha"]["health"]  # worn: stale is stale


def test_without_muting_only_the_signal_is_quiet_on_purpose_and_only_with_no_data():
    t = [0.0]
    w = OscWatch(clock=lambda: t[0])
    w.record(OUT, "/nc/eeg/tp9", (0.0,))
    w.record(OUT, "/nc/heart", (60.0, 0.0, -1.0, 0))
    w.record(OUT, "/nc/worn", (0, "on its stand"))
    t[0] = 5.0
    rows = {r["address"]: r for r in w.snapshot()[OUT]["rows"]}
    assert not rows["/nc/eeg/tp9"]["paused"] and not rows["/nc/heart"]["paused"]  # should still stream: stale
    w.record(OUT, "/nc/worn", (-1, "no data"))
    rows = {r["address"]: r for r in w.snapshot()[OUT]["rows"]}
    assert rows["/nc/eeg/tp9"]["paused"]  # no samples to send
    assert not rows["/nc/heart"]["paused"]  # goes on at 2 Hz as unknown


def test_every_page_shows_the_version():
    from importlib.resources import files

    from neurocinema.statuspage import VERSION_MARK, _page

    static = files("neurocinema").joinpath("static")
    for name in ("status.html", "osc.html", "eeg.html"):
        assert VERSION_MARK in static.joinpath(name).read_bytes(), name
        html = _page(static, name)
        assert VERSION_MARK not in html and f"v{__version__}".encode() in html, name
