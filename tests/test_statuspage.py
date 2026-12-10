"""Status page engine card and buttons, with and without the headset manager."""

import json
import urllib.error
import urllib.request

import pytest

from neurocinema.app import App, PageLink
from neurocinema.config import Config
from neurocinema.engine import Engine, State
from neurocinema.samples import ImuSample
from neurocinema.sim.head import RATE_HZ, VirtualHead
from neurocinema.statuspage import StatusPage


class StepSource:
    """A virtual head on a simulated clock: one sample pair per App.step()."""

    def __init__(self, head: VirtualHead):
        self.head = head
        self.t = 0.0

    def poll(self):
        acc, gyro = self.head.step(self.t)
        out = [ImuSample(self.t, "acc", *acc), ImuSample(self.t, "gyro", *gyro)]
        self.t += 1.0 / RATE_HZ
        return out

    def now(self):
        return self.t

    def connected(self):
        return True

    def last_receive(self):
        return self.t

    def rate_hz(self):
        return RATE_HZ

    def headset_id(self):
        return "test"

    def reset(self):
        pass


class EventsOut:
    def __init__(self):
        self.events = []

    def send(self, address, *args):
        if address.endswith("/event"):
            self.events.append(args[0])


def run(app: App, seconds: float) -> None:
    for _ in range(int(seconds * RATE_HZ)):
        app.step()


def test_page_buttons_drive_the_engine():
    out = EventsOut()
    cfg = Config()
    cfg.imu.backend = "complementary"  # its own stand bias: bias_source "idle" below
    app = App(cfg, StepSource(VirtualHead(seed=5, worn=False)), out)
    run(app, 7.0)  # on its stand
    status = app.engine.status(app.source.now())
    assert status["state"] == "idle"
    assert status["stand_still_s"] >= status["stand_needed_s"]

    app.page.submit("recalibrate")
    run(app, 0.1)
    assert app.engine.state == State.CALIBRATING
    assert app.page.status()["state"] == "calibrating"  # published at once, not at the next status tick
    run(app, 3.0)
    assert app.engine.state == State.ACTIVE
    status = app.engine.status(app.source.now())
    assert status["calibrated"] and status["bias_source"] == "idle"
    assert status["yaw_deg"] is not None and status["tilt_deg"] is not None
    calib = status["calibration"]  # the page's calibration card (was /nc/setup, /nc/calib/*)
    assert calib["imu"]["backend"] == "complementary" and calib["imu"]["bias_source"] == "idle"
    assert calib["imu"]["since_s"] >= 0 and calib["imu"]["clipped"] == 0
    assert set(calib["setup"]["ranges"]) == {"left", "middle", "right"}
    assert len(calib["room"]["centres"]) == 3 and len(calib["room"]["bounds"]) == 4

    app.page.submit("reset")
    run(app, 0.1)
    assert "reset" in out.events

    app.page.submit("idle")
    run(app, 0.1)
    assert app.engine.state == State.IDLE
    assert app.page.status()["state"] == "idle"


def test_page_link_only_takes_page_commands():
    link = PageLink()
    with pytest.raises(ValueError):
        link.submit("phase")
    with pytest.raises(ValueError):
        link.submit("auto_calibrate", [1])  # plain OSC values only
    link.submit("idle")
    link.submit("auto_calibrate", 1)
    assert link.drain() == [("idle", ()), ("auto_calibrate", (1,))]
    assert link.drain() == []


def test_page_buttons_are_the_touchdesigner_commands():
    """Each button goes through the same handler as the OSC command of the same
    name, with the same arguments, and shows on /osc under that address."""
    from neurocinema.oscwatch import CMD, OscWatch

    watch = OscWatch("/nc")
    app = App(Config(), StepSource(VirtualHead(seed=5)), EventsOut(), watch=watch)
    seen = []
    app.handle_command = lambda name, args, now: seen.append((name, args))
    app.page.submit("recalibrate")
    app.page.submit("auto_calibrate", 1)
    app.step()
    assert seen == [("recalibrate", ()), ("auto_calibrate", (1,))]
    rows = {r["address"]: r for r in watch.snapshot()[CMD]["rows"]}
    assert rows["/nc/cmd/recalibrate"]["count"] == 1
    assert rows["/nc/cmd/auto_calibrate"]["count"] == 1 and rows["/nc/cmd/auto_calibrate"]["args"] == [1]


def _get(url):
    return json.load(urllib.request.urlopen(url, timeout=5))


def _post(url, body=b"{}"):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=5))


def test_status_page_without_headsets_serves_the_engine_and_its_buttons():
    link = PageLink()
    link.publish({"state": "active", "calibrated": True})
    page = StatusPage(None, "127.0.0.1", 0, engine=link)
    page.start()
    try:
        assert _get(page.address + "/api/engine")["state"] == "active"
        assert _get(page.address + "/api/status") == {"managed": False}
        html = urllib.request.urlopen(page.address + "/", timeout=5).read()
        assert b"Calibrate now" in html and b"Hand over" in html
        assert b'id="c-facts"' in html and b"renderCalibration(e.calibration)" in html
        assert _post(page.address + "/api/engine/recalibrate") == {"ok": True}
        assert _post(page.address + "/api/engine/handover") == {"ok": True}
        assert _post(page.address + "/api/engine/idle") == {"ok": True}
        assert _post(page.address + "/api/engine/auto_calibrate", b'{"args": [1]}') == {"ok": True}
        with pytest.raises(urllib.error.HTTPError):
            _post(page.address + "/api/engine/auto_calibrate", b'{"args": [{"x": 1}]}')
        for path in ("/api/engine/phase", "/api/select"):  # not a page command; no headsets here
            with pytest.raises(urllib.error.HTTPError):
                _post(page.address + path, b'{"label": "A"}')
    finally:
        page.close()
    assert link.drain() == [("recalibrate", ()), ("handover", ()), ("idle", ()), ("auto_calibrate", (1,))]


def test_eeg_page_and_incremental_api():
    import numpy as np

    from neurocinema.config import EegConfig
    from neurocinema.eeg import EegFeed, Signal

    feed = EegFeed(EegConfig())
    feed.push(Signal(np.arange(24) / 256, np.ones((4, 24))))
    feed.publish({"verdict": [3, 3, 2, 0]})
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), eeg=feed)
    page.start()
    try:
        html = urllib.request.urlopen(page.address + "/eeg", timeout=5).read()
        assert b"<canvas" in html and b"/api/eeg" in html and b'href="/osc"' in html
        first = _get(page.address + "/api/eeg")
        assert first["restart"] and first["seq"] == 24 and len(first["t"]) == 24
        assert first["state"]["verdict"] == [3, 3, 2, 0]
        feed.push(Signal(np.arange(24, 36) / 256, np.zeros((4, 12))))
        nxt = _get(page.address + f"/api/eeg?since={first['seq']}&session={first['session']}")
        assert not nxt["restart"] and nxt["seq"] == 36 and len(nxt["t"]) == 12
        assert nxt["state"]["verdict"] == [3, 3, 2, 0]  # no state= given
        q = f"since={nxt['seq']}&session={nxt['session']}&state={nxt['state_seq']}"
        assert _get(page.address + "/api/eeg?" + q)["state"] is None  # unchanged: not sent again
        with pytest.raises(urllib.error.HTTPError):
            _get(page.address + "/api/eeg?since=x")
        got = _post(page.address + "/api/eeg/electrode", b'{"electrode": "AF7", "enabled": false}')
        assert got == {"ok": True, "disabled": [False, True, False, False]}
        assert feed.disabled() == (False, True, False, False)
        for bad in (b'{"electrode": "Fz", "enabled": false}', b'{"electrode": "AF7"}',
                    b'{"electrode": "AF7", "enabled": "no"}'):
            with pytest.raises(urllib.error.HTTPError):
                _post(page.address + "/api/eeg/electrode", bad)
    finally:
        page.close()


def test_eeg_page_is_absent_without_eeg():
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink())
    page.start()
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(page.address + "/eeg", timeout=5)
    finally:
        page.close()


def test_diagram_page_and_the_osc_counts_it_flashes_from():
    """/diagram serves the drawing; it polls /api/engine for the state and /api/osc
    for progress values and the per-address count of each incoming command, which
    tells two identical commands apart."""
    from neurocinema.oscwatch import CMD, OscWatch

    watch = OscWatch("/nc")
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), osc=watch)
    page.start()
    try:
        for path in ("/diagram", "/diagram/"):
            html = urllib.request.urlopen(page.address + path, timeout=5).read()
            assert b"<svg" in html and b"/api/engine" in html and b"/api/osc" in html
            assert b"{{NC_VERSION}}" not in html
        for link in (b'href="/"', b'href="/osc"', b'href="/eeg"'):
            assert link in html
        assert b'href="/diagram"' in urllib.request.urlopen(page.address + "/", timeout=5).read()
        assert b'href="/diagram"' in urllib.request.urlopen(page.address + "/osc", timeout=5).read()

        def count(address):
            rows = {r["address"]: r for r in _get(page.address + "/api/osc")[CMD]["rows"]}
            return rows[address]["count"]

        watch.record(CMD, "/nc/cmd/recalibrate", ())
        assert count("/nc/cmd/recalibrate") == 1
        watch.record(CMD, "/nc/cmd/recalibrate", ())
        assert count("/nc/cmd/recalibrate") == 2
    finally:
        page.close()


def test_diagram_has_a_box_for_every_engine_state():
    """Drift guard: adding, renaming or removing an engine.State fails here until
    static/diagram.html is redrawn to match."""
    import re
    from importlib.resources import files

    html = files("neurocinema").joinpath("static", "diagram.html").read_text()
    drawn = set(re.findall(r'id="state-([a-z_]+)"', html))
    assert drawn == {s.value for s in State}
    for name in Engine.PROGRESS:
        assert f'data-progress="{name}"' in html
    assert 'data-progress="recentre"' not in html
    for name in ("recalibrate", "handover", "idle", "reset"):
        assert f'data-cmd="{name}"' in html


def test_diagram_command_tags_send_page_commands_after_a_page_confirm():
    """Each clickable tag is a command the status page accepts, and the page asks
    in its own box (no browser confirm() dialog) before it POSTs."""
    import re
    from importlib.resources import files

    from neurocinema.app import PAGE_COMMANDS

    html = files("neurocinema").joinpath("static", "diagram.html").read_text()
    tags = set(re.findall(r'data-cmd="([a-z_]+)"', html))
    assert tags and tags <= set(PAGE_COMMANDS)
    script = html[html.index("<script>"):]
    for name in tags:
        assert re.search(rf"\b{name}: \{{ title:", script), name  # a confirm text for each tag
    assert '"/api/engine/" + a.cmd' in script and 'id="ask-send"' in html
    assert "confirm(" not in script and "alert(" not in script


def _post_code(url, body):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_notify_status_and_test_message():
    from neurocinema.config import NotifyConfig
    from neurocinema.notify import Notifier

    sent = []
    notifier = Notifier(NotifyConfig(enabled=True, server="http://127.0.0.1:2586", topic="nc-test-x",
                                     token="tk_hidden"),
                        post=lambda url, body, headers, timeout: sent.append(json.loads(body)))
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), notify=notifier)
    page.start()
    try:
        got = _get(page.address + "/api/notify")
        assert all(got.pop("messages").values())
        assert got == {"enabled": True, "server": "http://127.0.0.1:2586", "topic": "nc-test-x",
                       "pending": 0, "last": None}
        html = urllib.request.urlopen(page.address + "/", timeout=5).read()
        assert b"Staff alerts (ntfy)" in html and b"/api/notify/test" in html

        url = page.address + "/api/notify/test"
        assert _post_code(url, b'{"message": ""}')[0] == 400
        assert _post_code(url, b'{"message": "   "}')[0] == 400
        assert _post_code(url, json.dumps({"message": "x" * 501}).encode())[0] == 400
        assert _post_code(url, b'{"text": "hi"}')[0] == 400
        assert _post_code(url, json.dumps({"message": "Café … " + "x" * 490}).encode()) \
            == (200, {"ok": True})
        assert _post_code(url, b'{"message": "again"}')[0] == 429  # under 5 s after the last
        assert _get(page.address + "/api/notify")["pending"] == 1
        notifier.deliver_one()
        last = _get(page.address + "/api/notify")["last"]
        assert last["ok"] and last["message"].startswith("Café …")
        assert sent[0]["title"] == "NeuroCinema test"
        assert b"tk_hidden" not in urllib.request.urlopen(page.address + "/api/notify", timeout=5).read()
    finally:
        page.close()


def test_notify_test_is_409_when_off():
    from neurocinema.config import NotifyConfig
    from neurocinema.notify import Notifier

    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), notify=Notifier(NotifyConfig()))
    page.start()
    try:
        assert _get(page.address + "/api/notify")["enabled"] is False
        assert _post_code(page.address + "/api/notify/test", b'{"message": "hi"}') == \
            (409, {"error": "notify is off"})
    finally:
        page.close()


def test_notify_test_is_409_when_test_messages_are_off():
    from neurocinema.config import NotifyConfig
    from neurocinema.notify import Notifier

    c = NotifyConfig(enabled=True, topic="nc-test-x")
    c.messages.test = False
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), notify=Notifier(c, post=lambda *a: None))
    page.start()
    try:
        assert _get(page.address + "/api/notify")["messages"]["test"] is False
        code, body = _post_code(page.address + "/api/notify/test", b'{"message": "hi"}')
        assert code == 409 and "test = false" in body["error"]
    finally:
        page.close()


def test_heart_page_api_and_channel_switch():
    from neurocinema.heartrate import HeartFeed

    feed = HeartFeed()
    for i in range(5):
        feed.push(i / 64, 1.0, 2.0, 3.0, 0.5)
    feed.publish({"attempt": None})
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink(), heart=feed)
    page.start()
    try:
        html = urllib.request.urlopen(page.address + "/heart", timeout=5).read()
        assert b"<canvas" in html and b"/api/heart" in html and b"{{NC_VERSION}}" not in html
        for link in (b'href="/"', b'href="/osc"', b'href="/eeg"', b'href="/diagram"'):
            assert link in html
        first = _get(page.address + "/api/heart")
        assert first["restart"] and first["seq"] == 5 and first["state"]["history"] == []
        q = f"since={first['seq']}&session={first['session']}&state={first['state_seq']}"
        assert _get(page.address + "/api/heart?" + q)["state"] is None
        with pytest.raises(urllib.error.HTTPError):
            _get(page.address + "/api/heart?state=x")
        assert _post(page.address + "/api/heart/channel", b'{"channel": "red"}') == {"ok": True, "channel": "red"}
        assert feed.channel() == "red"
        _post(page.address + "/api/heart/channel", b'{"channel": null}')
        assert feed.channel() is None
        for bad in (b'{"channel": "green"}', b"{}", b"[]"):
            with pytest.raises(urllib.error.HTTPError):
                _post(page.address + "/api/heart/channel", bad)
    finally:
        page.close()


def test_every_page_links_to_heart():
    from importlib.resources import files

    static = files("neurocinema").joinpath("static")
    for name in ("status.html", "osc.html", "eeg.html", "diagram.html", "heart.html"):
        assert b'href="/heart"' in static.joinpath(name).read_bytes(), name


def test_heart_page_is_absent_without_ppg():
    page = StatusPage(None, "127.0.0.1", 0, engine=PageLink())
    page.start()
    try:
        for path in ("/heart", "/api/heart"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(page.address + path, timeout=5)
    finally:
        page.close()
