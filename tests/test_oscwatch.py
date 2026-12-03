"""OSC monitor: last value per address, in and out, served at /osc and /api/osc."""

import json
import urllib.request

from neurocinema.oscwatch import CAM, CMD, OUT, OscWatch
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
    assert "/nc/cam/heartbeat" in rows(w.snapshot(), CAM)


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
    assert health("/heart", (-1.0, 0.0, -1.0, 0)) == {"level": WARN, "why": "heart rate unknown", "args": [0]}
    assert health("/heart", (72.0, 0.9, 1.0, 0)) is None
    assert health("/eeg/alpha", (-1.0,)) == {"level": WARN, "why": "EEG alpha unknown", "args": [0]}
    assert health("/eeg/gamma", (0.04,)) is None
    assert health("/state", ("disconnected",))["level"] == BAD
    assert health("/cam/event", ("camera_lost",))["level"] == BAD
    assert health("/cam/event", ("camera_connected",)) is None
    assert health("/pose", (1.0, 2.0, 3.0)) is None


def test_snapshot_carries_health_for_outputs_only():
    w = OscWatch("/nc", clock=Clock())
    w.record(OUT, "/nc/status", (0, 5000, 0.0, -1.0))
    w.record(CAM, "/nc/cam/event", ("camera_lost",))
    snap = w.snapshot()
    assert rows(snap, OUT)["/nc/status"]["health"]["level"] == "bad"
    assert rows(snap, OUT)["/nc/state"]["health"] is None  # never sent: nothing to judge
    assert rows(snap, CAM)["/nc/cam/event"]["health"] is None


def test_eeg_bands_are_listed_before_they_arrive():
    out = rows(OscWatch("/nc", clock=Clock()).snapshot(), OUT)
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        assert out[f"/nc/eeg/{band}"]["names"] == ["relative"]
        assert out[f"/nc/eeg/{band}"]["count"] == 0
