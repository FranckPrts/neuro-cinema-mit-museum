"""nc-monitor: continuous messages fold into the live line instead of flooding the terminal."""

from neurocinema.monitor import Monitor


def test_eeg_bands_fold_into_the_live_line(capsys):
    mon = Monitor("/nc", raw=False)
    mon.tty = True
    for band, v in (("delta", 0.42), ("theta", 0.18), ("alpha", 0.25), ("beta", 0.11), ("gamma", -1.0)):
        mon.handle(f"/nc/eeg/{band}", v)
    mon._draw(force=True)
    out = capsys.readouterr().out
    assert "\n" not in out  # never printed as lines
    assert "eeg d 0.42 t 0.18 a 0.25 b 0.11 g --" in out.split("\r")[-1]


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
