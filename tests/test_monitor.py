"""nc-monitor: continuous messages fold into the live line instead of flooding the terminal."""

from neurocinema.monitor import Monitor


def test_eeg_bands_fold_into_the_live_line(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    for band, v in (("delta", 0.42), ("theta", 0.18), ("alpha", 0.25), ("beta", 0.11)):  # gamma not yet
        mon.handle(f"/nc/eeg/{band}", v)
    mon._draw(force=True)
    out = capsys.readouterr().out
    assert "\n" not in out  # never printed as lines
    assert "eeg d 0.42 t 0.18 a 0.25 b 0.11 g --" in out.split("\r")[-1]


def test_placeholder_heart_rate_shows_as_unknown(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    mon.handle("/nc/heart", 60.0, 0.0, -1.0, 0)  # age_s -1: the placeholder, not a measured 60
    mon._draw(force=True)
    assert "heart --" in capsys.readouterr().out.split("\r")[-1]
    mon.handle("/nc/heart", 60.0, 0.9, 1.5, 0)  # a measured 60
    mon._draw(force=True)
    assert "heart 60 bpm" in capsys.readouterr().out.split("\r")[-1]


def test_eeg_bands_all_zero_show_as_unknown(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        mon.handle(f"/nc/eeg/{band}", 0.0)  # the engine's "nothing computed"
    mon._draw(force=True)
    assert "eeg d -- t -- a -- b -- g --" in capsys.readouterr().out.split("\r")[-1]


def test_eeg_signal_is_counted_not_printed(capsys):
    import time

    mon = Monitor("/nc", raw=False)
    mon.tty = True
    for _ in range(255):
        mon.handle("/nc/eeg/tp9", 3.2)
    mon._signal_since = time.monotonic() - 1.0
    mon.handle("/nc/eeg/tp9", 3.2)  # a second has passed: the rate is taken
    mon.handle("/nc/eeg/quality", 3, 3, 2, 0)
    mon.handle("/nc/eeg/bands/af7", 0.4, 0.2, 0.2, 0.1, 0.1)
    mon._draw(force=True)
    out = capsys.readouterr().out
    assert "\n" not in out
    live = out.split("\r")[-1]
    assert "quality good good ok off" in live and "tp9 2" in live
    assert 200 < mon.signal_rates["eeg/tp9"] < 300


def test_a_blink_prints_a_line(capsys):
    mon = Monitor("/nc", raw=False)
    mon.handle("/nc/eeg/blink", 142.5)
    assert "eeg/blink" in capsys.readouterr().out


def test_repeated_headset_and_calibration_messages_print_only_changes(capsys):
    mon = Monitor("/nc", raw=False)

    def printed() -> list[str]:
        return [line.split()[1] for line in capsys.readouterr().out.splitlines()]

    for i in range(100):  # the engine's repeats: battery draining, calibration ageing
        mon.handle("/nc/headset", "A", 80.0 - i * 0.1, 200.0 - i, "active", "ok")
        mon.handle("/nc/heart", 60.0 + i % 5, 0.9, 0.5, 0)
        mon.handle("/nc/calib/imu", "vqf", "rest", 0.5 + i * 0.001, 10.0 + 5 * i, i * 0.1, 0)
        mon.handle("/nc/calib/room", 1, "abc", -90.0, 0.0, 90.0)
    assert printed() == ["headset", "calib/imu", "calib/room"]

    mon.handle("/nc/headset", "A", 14.0, 20.0, "active", "swap_soon")
    mon.handle("/nc/calib/imu", "vqf", "rest", 0.5, 2.0, 0.0, 0)  # calibrated again
    mon.handle("/nc/calib/imu", "vqf", "rest", 0.5, 7.0, 0.0, 0)
    mon.handle("/nc/calib/imu", "vqf", "rest", 0.5, 12.0, 0.0, 3)  # new clipped samples
    assert printed() == ["headset", "calib/imu", "calib/imu"]


def test_heart_and_battery_show_in_the_live_line(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    mon.handle("/nc/headset", "B", 71.0, -1.0, "active", "ok")
    mon.handle("/nc/heart", 64.4, 0.9, 0.5, 0)
    mon._draw(force=True)
    live = capsys.readouterr().out.split("\r")[-1]
    assert "headset B 71 %" in live and "heart 64 bpm" in live


def test_a_narrow_terminal_gets_rows_instead_of_a_wrapped_line(capsys, monkeypatch):
    monkeypatch.setattr("neurocinema.monitor._terminal_width", lambda: 60)
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    mon.handle("/nc/pose", 12.0, -3.0, 0.5)
    mon.handle("/nc/status", 1, 20, 52.0, 0.4)
    mon.handle("/nc/heart", 64.4, 0.9, 0.5, 0)
    mon._draw(force=True)
    capsys.readouterr()
    mon._draw(force=True)
    frame = capsys.readouterr().out
    rows = frame.split("\x1b[J")[-1].split("\n")
    assert len(rows) > 1 and all(len(r) < 60 for r in rows)
    assert "heart 64 bpm" in frame and "link ok" in frame  # nothing cut off
    assert frame.startswith(f"\r\x1b[{len(rows) - 1}A")  # redrawn in place


def test_worn_prints_on_change_and_says_eeg_and_heart_are_not_from_a_head(capsys):
    mon = Monitor("/nc", raw=False)
    mon.handle("/nc/worn", 1, "tracking")
    mon.handle("/nc/worn", 1, "tracking")  # repeated every second: printed once
    mon.handle("/nc/worn", 0, "on its stand")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "worn" in ln]
    assert len(lines) == 2
    assert "1 on a head (tracking)" in lines[0] and "not from a head" not in lines[0]
    assert "0 not worn (on its stand): EEG and heart rate not from a head (gate on /worn)" in lines[1]


def test_not_worn_is_said_in_the_live_line_and_eeg_and_heart_stay(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    mon.handle("/nc/heart", 64.4, 0.9, 0.5, 0)
    mon.handle("/nc/eeg/alpha", 0.3)
    mon.handle("/nc/worn", 0, "on its stand")
    mon._draw(force=True)
    live = capsys.readouterr().out.split("\r")[-1]
    assert "NOT WORN (on its stand): EEG and heart rate not from a head" in live
    assert "heart 64" in live and "eeg d" in live  # streamed by default (muted: the -1 sent last shows as --)
