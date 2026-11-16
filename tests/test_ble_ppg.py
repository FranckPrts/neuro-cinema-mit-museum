"""PPG through the real muselsl Muse class (Bluetooth stubbed out), with EEG off.

muselsl 2.5.3 only set up its PPG sample counter on the first EEG packet, so
with EEG off every PPG packet raised inside its callback and none arrived.
"""

import struct

import pytest

pytest.importorskip("muselsl")

from muselsl.muse import Muse  # noqa: E402

from neurocinema.ble import PPG_RATE_HZ, MuselslDriver  # noqa: E402


class OfflineMuse(Muse):
    """The real Muse, minus the Bluetooth link."""

    def connect(self, interface=None, retries=0):
        return True

    def _write_cmd_str(self, cmd):
        pass


def ppg_packet(index: int, values: list[int]) -> bytes:
    """One PPG channel notification: uint16 packet index, then 6 x uint24 samples."""
    return struct.pack(">H", index) + b"".join(v.to_bytes(3, "big") for v in values)


def test_ppg_arrives_with_eeg_off():
    now = [100.0]
    driver = MuselslDriver(clock=lambda: now[0])
    driver._Muse = OfflineMuse
    got = []
    driver.connect("addr", "Muse-TEST", on_imu=lambda *a: None, on_battery=lambda *a: None,
                   on_ppg=lambda *a: got.append(a))
    muse = driver._muse
    assert muse.callback_eeg is None  # EEG off, as in the installation

    for k in range(3):  # three chunks of 6 samples
        now[0] = 100.0 + k * 6 / PPG_RATE_HZ
        for handle, base in ((56, 1000), (59, 2000), (62, 3000)):  # ambient, infrared, red
            muse._handle_ppg(handle, ppg_packet(k + 1, [base + 6 * k + i for i in range(6)]))

    assert len(got) == 18
    t, ambient, infrared, red = got[-1]
    assert (ambient, infrared, red) == (1017.0, 2017.0, 3017.0)
    # Stamped by arrival: the last sample of a chunk at the clock, earlier ones 1/64 s apart.
    assert t == pytest.approx(now[0])
    assert got[-2][0] == pytest.approx(now[0] - 1 / PPG_RATE_HZ)
    times = [g[0] for g in got]
    assert times == sorted(times)
