"""Staff alerts through ntfy: transitions, the JSON request, retries, the engine lifecycle."""

import json
import os

import pytest

from neurocinema import __version__
from neurocinema.config import NotifyConfig
from neurocinema.notify import MESSAGES, QUEUE_MAX, Notifier, messages_table


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakePost:
    def __init__(self):
        self.calls = []
        self.fail = None  # an exception to raise

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, json.loads(body), headers, timeout))
        if self.fail:
            raise self.fail

    @property
    def messages(self):
        return [b["message"] for _, b, _, _ in self.calls]


def cfg(**kw):
    base = dict(enabled=True, server="https://ntfy.example", topic="nc-test-abc", title="NeuroCinema")
    return NotifyConfig(**{**base, **kw})


@pytest.fixture
def setup(tmp_path):
    clock, post = Clock(), FakePost()
    n = Notifier(cfg(), clock=clock, post=post, marker=tmp_path / "run" / "engine.running")
    return n, clock, post


def drain(n):
    while n.deliver_one() is not None or n.status()["pending"]:
        pass


def snap(alert, headline="h"):
    return {"alert": alert, "headline": headline}


def test_transitions(setup):
    n, clock, post = setup
    n.check(snap("ok", "All good: headset A"))  # start: never "ok"
    drain(n)
    assert post.calls == []

    n.check(snap("swap_soon", "Swap headset A soon (18 %)"))
    n.check(snap("swap_soon", "Swap headset A soon (17 %)"))  # same alert: once
    clock.t += 60
    n.check(snap("offline", "Offline: no headset in use"))
    drain(n)
    assert post.messages == ["Swap headset A soon (18 %)", "Offline: no headset in use"]
    assert [b["priority"] for _, b, _, _ in post.calls] == [4, 5]
    assert [b["tags"] for _, b, _, _ in post.calls] == [["battery"], ["warning"]]

    clock.t += 1
    n.check(snap("ok", "All good: headset B, 96 %"))
    clock.t += 29
    n.check(snap("ok", "All good: headset B, 96 %"))
    drain(n)
    assert len(post.calls) == 2  # ok has not held 30 s yet
    clock.t += 1
    n.check(snap("ok", "All good: headset B, 96 %"))
    n.check(snap("ok", "All good: headset B, 96 %"))
    drain(n)
    assert post.messages[2:] == ["All good again: All good: headset B, 96 %"]
    assert post.calls[2][1]["priority"] == 3 and post.calls[2][1]["tags"] == ["white_check_mark"]


def test_flapping_is_not_sent(setup):
    n, clock, post = setup
    n.check(snap("ok"))
    n.check(snap("offline", "off"))
    for _ in range(5):  # ok for a few seconds, offline again
        clock.t += 5
        n.check(snap("ok"))
        clock.t += 5
        n.check(snap("offline", "off"))
    drain(n)
    assert post.messages == ["off"]

    # ok holds, then offline again within 10 min: not repeated
    clock.t += 1
    n.check(snap("ok"))
    clock.t += 31
    n.check(snap("ok", "fine"))
    clock.t += 60
    n.check(snap("offline", "off"))
    drain(n)
    assert post.messages == ["off", "All good again: fine"]
    # after 10 min it is news again
    clock.t += 31
    n.check(snap("ok"))
    clock.t += 600
    n.check(snap("ok"))
    n.check(snap("offline", "off again"))
    drain(n)
    assert post.messages[-1] == "off again"


def test_a_problem_at_start_is_sent(setup):
    n, _, post = setup
    n.check(snap("swap_soon", "low"))
    drain(n)
    assert post.messages == ["low"]


def test_json_request_and_token():
    post = FakePost()
    n = Notifier(cfg(token="tk_secret", status_url="http://nc.local:8081", server="https://ntfy.example/"),
                 clock=Clock(), post=post)
    n.send("Swap headset A soon… é", priority=4, tags=["battery"])
    n.deliver_one()
    url, body, headers, timeout = post.calls[0]
    assert url == "https://ntfy.example/"
    assert body == {"topic": "nc-test-abc", "message": "Swap headset A soon… é", "title": "NeuroCinema",
                    "priority": 4, "tags": ["battery"], "click": "http://nc.local:8081"}
    assert headers == {"Content-Type": "application/json", "Authorization": "Bearer tk_secret"}
    assert timeout == 5.0
    assert "tk_secret" not in json.dumps(n.status())

    post2 = FakePost()
    n2 = Notifier(cfg(), clock=Clock(), post=post2)
    n2.test("hello")
    n2.deliver_one()
    _, body, headers, _ = post2.calls[0]
    assert "Authorization" not in headers and "click" not in body
    assert body["title"] == "NeuroCinema test" and body["tags"] == ["speech_balloon"] and body["priority"] == 3


def test_retry_with_backoff_then_drop(setup, caplog):
    n, clock, post = setup
    post.fail = OSError("network is unreachable")
    n.send("one")
    delays = []
    while True:
        d = n.deliver_one()
        if d is None:
            break
        delays.append(d)
        clock.t += d
    assert delays[:7] == [2, 4, 8, 16, 32, 60, 60]
    assert sum(delays) >= 600 - 60
    assert n.status()["pending"] == 0
    last = n.status()["last"]
    assert not last["ok"] and not last["retrying"] and "unreachable" in last["error"]
    assert "dropped" in caplog.text

    # back online: the next message goes
    post.fail = None
    n.send("two")
    n.deliver_one()
    assert n.status()["last"]["ok"] and n.status()["last"]["message"] == "two"


def test_retrying_is_shown_before_giving_up(setup):
    n, _, post = setup
    post.fail = RuntimeError("HTTP 403 Forbidden")
    n.send("x")
    assert n.deliver_one() == 2
    s = n.status()
    assert s["pending"] == 1 and s["last"]["retrying"] and s["last"]["error"] == "HTTP 403 Forbidden"


def test_queue_is_bounded(setup):
    n, _, post = setup
    for i in range(QUEUE_MAX + 5):
        n.send(str(i))
    assert n.status()["pending"] == QUEUE_MAX
    drain(n)
    assert post.messages[0] == "5"


def test_disabled_sends_nothing(tmp_path):
    post = FakePost()
    marker = tmp_path / "engine.running"
    n = Notifier(NotifyConfig(), clock=Clock(), post=post, marker=marker)
    n.start()
    n.engine_started()
    n.check(snap("ok"))
    n.check(snap("offline"))
    n.test("hi")
    n.hook(lambda: snap("offline"))(0.0)
    n.engine_stopped()
    assert post.calls == [] and not marker.exists()
    status = n.status()
    assert status.pop("messages") == {key: True for key in MESSAGES}
    assert status == {"enabled": False, "server": "https://ntfy.sh", "topic": "", "pending": 0, "last": None}


def test_engine_lifecycle_and_crash_marker(setup):
    n, _, post = setup
    n.engine_started()
    assert n.marker.exists()
    n.start()
    n.engine_stopped()
    assert post.messages == [f"Engine v{__version__} started", "Engine stopped"]
    assert [b["priority"] for _, b, _, _ in post.calls] == [2, 3]
    assert not n.marker.exists()  # clean stop

    # The engine died without stopping: the marker is still there at the next start.
    n.marker.write_text("123\n")
    os.utime(n.marker, (1_700_000_000, 1_700_000_000))
    post2 = FakePost()
    n2 = Notifier(cfg(), clock=Clock(), post=post2, marker=n.marker)
    n2.engine_started()
    n2.deliver_one()
    body = post2.calls[0][1]
    assert body["message"].startswith(f"Engine v{__version__} restarted after an unexpected stop (last running ")
    assert body["priority"] == 5 and body["tags"] == ["rotating_light"]
    assert n.marker.stat().st_mtime > 1_700_000_000 + 86400  # rewritten now


def test_close_flushes_on_the_thread(setup):
    n, _, post = setup
    n.start()
    n.send("a")
    n.send("b")
    n.close(flush_s=3.0)
    assert post.messages == ["a", "b"]


def test_close_does_not_hang_without_network(setup):
    import time

    n, _, post = setup
    post.fail = OSError("down")
    n.start()
    n.send("a")
    started = time.monotonic()
    n.close(flush_s=0.3)
    assert time.monotonic() - started < 2.0
    assert n.status()["pending"] == 1


def test_hook_never_raises(setup):
    n, _, _ = setup

    def broken():
        raise KeyError("boom")

    n.hook(broken)(0.0)  # logged, not raised
    assert n.marker.exists()


def test_stop_file_stops_the_engine(tmp_path, monkeypatch):
    from neurocinema import cli

    t = [100.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: t[0])
    stops = []
    path = tmp_path / "engine.stop"
    tick = cli.stop_file_hook(path, lambda: stops.append(1))
    tick(0.0)
    assert stops == []
    path.write_text("stop")
    t[0] += 0.5
    tick(0.0)
    assert stops == [] and path.exists()  # checked once a second
    t[0] += 0.6
    tick(0.0)
    assert stops == [1] and not path.exists()


def test_every_message_has_a_switch_an_installation_line_and_a_readme_row():
    from dataclasses import fields
    from pathlib import Path

    from neurocinema.config import NotifyMessagesConfig

    root = Path(__file__).resolve().parents[1]
    assert [f.name for f in fields(NotifyMessagesConfig)] == list(MESSAGES)
    site = (root / "config" / "installation.toml").read_text()
    for key in MESSAGES:
        assert f"\n{key} = true" in site, key
    assert messages_table() in (root / "README.md").read_text(), \
        "README table differs from MESSAGES: paste `python -m neurocinema.notify` into README.md"


def test_switched_off_messages_are_not_sent(tmp_path):
    post = FakePost()
    c = cfg()
    c.messages.engine_started = False
    c.messages.offline = False
    c.messages.test = False
    n = Notifier(c, clock=Clock(), post=post, marker=tmp_path / "engine.running")
    n.engine_started()
    assert n.marker.exists()  # the crash check still runs
    assert n.test("hi") is False
    clock = n.clock
    n.check(snap("ok"))
    n.check(snap("offline", "off"))  # switched off...
    clock.t += 1
    n.check(snap("ok"))
    clock.t += 31
    n.check(snap("ok"))  # ...so no "all good again" either
    n.check(snap("swap_soon", "low"))
    drain(n)
    assert post.messages == ["low"]
    assert n.status()["messages"]["offline"] is False and n.status()["messages"]["swap_soon"] is True


def test_every_message_text_fills_in():
    fills = {"headline": "h", "last_running": "Fri 04 Dec 17:00", "error": "E: x", "text": "t", "version": "0.0.0"}
    for m in MESSAGES.values():
        assert "{" not in m.text.format(**fills), m.key
        assert 1 <= m.priority <= 5
