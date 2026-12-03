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
