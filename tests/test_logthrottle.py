"""LogThrottle: a repeating fault is shown, counted, and kept from filling the log."""

import io
import logging
from itertools import count

import pytest

from neurocinema.logthrottle import LogThrottle

_names = count()


class Log:
    """A private logger with two handlers sharing one throttle, on a fake clock."""

    def __init__(self):
        self.t = 1000.0
        throttle = LogThrottle(clock=lambda: self.t)
        self.log = logging.getLogger(f"throttle-test-{next(_names)}")
        self.log.propagate = False
        self.log.setLevel(logging.DEBUG)
        self.streams = [io.StringIO(), io.StringIO()]
        for stream in self.streams:
            handler = logging.StreamHandler(stream)
            handler.addFilter(throttle)
            self.log.addHandler(handler)

    def text(self) -> str:
        first, second = (s.getvalue() for s in self.streams)
        assert first == second  # console and file say the same
        return first

    def fail(self, error=OSError, message="Bluetooth device is turned off", log_message="command %s failed"):
        try:
            raise error(message)
        except error:
            self.log.exception(log_message, "scan")


def test_a_repeating_traceback_is_shown_once_then_counted():
    out = Log()
    for _ in range(360):  # an hour of failing scans, one every 10 s
        out.fail()
        out.t += 10.0
    text = out.text()
    assert text.count("Traceback") == 1
    reports = [line for line in text.splitlines() if "still repeating" in line]
    assert len(reports) == 5  # every 10 minutes
    assert "command scan failed (OSError: Bluetooth device is turned off)" in reports[0]
    assert "59 not shown in the last 10 min" in reports[0]


def test_a_flood_whose_message_changes_every_time_is_one_fault():
    out = Log()
    for i in range(10_000):  # asyncio names the packet's bytes in each message
        out.fail(AttributeError, "no sample_index", f"Exception in callback %s with data {i}\nhandle: {i}")
        out.t += 0.02
    assert out.text().count("Traceback") == 1
    assert len(out.text().splitlines()) < 20


def test_another_fault_and_a_returning_one_still_show_in_full():
    out = Log()
    for _ in range(50):
        out.fail()
    out.fail(KeyError, "other")
    assert out.text().count("Traceback") == 2
    out.t += 601.0
    out.fail()
    assert out.text().count("Traceback") == 3
    assert "49 earlier repeats not shown" in out.text()


def test_identical_warnings_are_limited_but_different_ones_are_not():
    out = Log()
    for _ in range(20):
        out.log.warning("could not connect to headset %s", "A")
    out.log.warning("could not connect to headset %s", "B")
    lines = out.text().splitlines()
    assert lines == ["could not connect to headset A"] * 3 + ["could not connect to headset B"]


@pytest.mark.parametrize("level", [logging.INFO, logging.WARNING])
def test_one_log_statement_gets_30_lines_a_minute(level):
    out = Log()

    def say(i):
        out.log.log(level, "command %d", i)

    for i in range(100):
        say(i)
    assert len(out.text().splitlines()) == 30
    out.t += 60.0
    say(100)
    assert out.text().splitlines()[-1] == "command 100 [70 more lines from here not shown]"


def test_repeated_info_under_the_limit_is_untouched():
    out = Log()
    for _ in range(10):
        out.log.info("staff command: select A")
    assert out.text().splitlines() == ["staff command: select A"] * 10
