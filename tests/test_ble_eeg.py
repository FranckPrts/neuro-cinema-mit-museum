"""EEG through the real muselsl Muse class (Bluetooth stubbed out).

muselsl collects one 12-sample packet per electrode and calls back on AF7's,
the last of each cycle (order 44 AUX, 41 TP10, 38 AF8, 32 TP9, 35 AF7). These
tests feed it real packets: decoding and electrode order, a lost TP9 packet
(a row of zeros), a lost AF7 packet (a whole chunk missing, from the packet
counter), and PPG still arriving with EEG on.
"""

import pytest

pytest.importorskip("muselsl")

from muselsl.muse import Muse  # noqa: E402

from neurocinema.ble import (  # noqa: E402
    EEG_CHANNELS,
    EEG_CHUNK,
    PPG_PRESET,
    PPG_RATE_HZ,
    BleWorker,
    MuselslDriver,
)

UV_PER_COUNT = 0.48828125  # muselsl: 12 bits on a 2 mV range, centred on 2048

# Handle -> electrode, in muselsl's arrival order (AF7 last).
CYCLE = ((44, "AUX"), (41, "TP10"), (38, "AF8"), (32, "TP9"), (35, "AF7"))


class OfflineMuse(Muse):
    """The real Muse, minus the Bluetooth link."""

    def connect(self, interface=None, retries=0):
        return True

    def _write_cmd_str(self, cmd):
        pass


def eeg_packet(index: int, raw: list[int]) -> bytes:
    """One EEG electrode notification: uint16 packet index, then 12 x uint12 samples."""
    bits = index
    for v in raw:
        bits = (bits << 12) | v
    return bits.to_bytes(2 + 12 * 12 // 8, "big")


def ppg_packet(index: int, values: list[int]) -> bytes:
    return index.to_bytes(2, "big") + b"".join(v.to_bytes(3, "big") for v in values)


def raw_for(electrode: str, cycle: int) -> list[int]:
    """Distinct, known samples per electrode and cycle: 2048 + offset (offset uV / 0.488)."""
    base = {"TP9": 100, "AF7": 200, "AF8": 300, "TP10": 400, "AUX": 500}[electrode]
    return [2048 + base + cycle * 12 + i for i in range(EEG_CHUNK)]


def connect(eeg=True, ppg=False):
    now = [100.0]
    driver = MuselslDriver(clock=lambda: now[0])
    driver._Muse = OfflineMuse
    got_eeg, got_ppg = [], []
    driver.connect("addr", "Muse-TEST", on_imu=lambda *a: None, on_battery=lambda *a: None,
                   on_ppg=(lambda *a: got_ppg.append(a)) if ppg else None,
                   on_eeg=(lambda *a: got_eeg.append(a)) if eeg else None)
    return now, driver._muse, got_eeg, got_ppg


def send_cycle(muse, counter: int, cycle: int, skip=()):
    for handle, electrode in CYCLE:
        if electrode not in skip:
            muse._handle_eeg(handle, eeg_packet(counter, raw_for(electrode, cycle)))


def test_eeg_chunks_decode_in_electrode_order():
    now, muse, got, _ = connect()
    assert muse.callback_eeg is not None
    assert muse.preset is None  # EEG alone: the headset's own default preset (p21)
    for k in range(3):
        now[0] = 100.0 + (k + 1) * EEG_CHUNK / 256
        send_cycle(muse, counter=10 + k, cycle=k)
    assert len(got) == 3
    t, data, lost, aux = got[-1]
    assert t == pytest.approx(now[0])  # stamped by arrival
    assert data.shape == (len(EEG_CHANNELS), EEG_CHUNK)  # AUX travels apart
    for row, electrode in enumerate(EEG_CHANNELS):
        expected = [UV_PER_COUNT * (v - 2048) for v in raw_for(electrode, 2)]
        assert list(data[row]) == pytest.approx(expected)
    assert list(aux) == pytest.approx([UV_PER_COUNT * (v - 2048) for v in raw_for("AUX", 2)])
    assert [g[2] for g in got] == [0, 0, 0]


def test_a_lost_electrode_packet_arrives_as_a_row_of_zeros():
    now, muse, got, _ = connect()
    worker = BleWorker(None, start_thread=False, eeg=True)
    cb = worker._eeg_cb("A")
    send_cycle(muse, 1, 0)
    send_cycle(muse, 2, 1, skip=("TP9",))
    send_cycle(muse, 3, 2)
    for t, data, lost, aux in got:
        cb(t, data, lost, aux)
    chunks = worker.eeg_chunks()
    assert [c.zero_rows for c in chunks] == [(False,) * 4, (True, False, False, False), (False,) * 4]
    assert worker.stats.eeg_zero_rows == [1, 0, 0, 0]


def test_a_lost_af7_packet_loses_the_whole_chunk_and_is_counted():
    now, muse, got, _ = connect()
    send_cycle(muse, 1, 0)
    send_cycle(muse, 2, 1, skip=("AF7",))  # no callback for this cycle
    send_cycle(muse, 3, 2)
    assert len(got) == 2
    assert [g[2] for g in got] == [0, 1]
    # The next cycle overwrote the earlier electrodes: the chunk is cycle 2's, whole.
    assert got[1][1][0][0] == pytest.approx(UV_PER_COUNT * (raw_for("TP9", 2)[0] - 2048))


def test_packet_counter_wraps_without_a_false_loss():
    now, muse, got, _ = connect()
    send_cycle(muse, 65534, 0)
    send_cycle(muse, 65535, 1)
    send_cycle(muse, 0, 2)
    send_cycle(muse, 1, 3)
    assert [g[2] for g in got] == [0, 0, 0, 0]


def test_ppg_still_arrives_with_eeg_on():
    # The PPG counter fix (ble.py, _init_timestamp_correction after start) must hold
    # with EEG on: PPG may arrive before the first EEG packet, and the first EEG
    # packet resets muselsl's PPG counter again.
    now, muse, got_eeg, got_ppg = connect(eeg=True, ppg=True)
    assert muse.preset == PPG_PRESET  # p50: PPG on, EEG streams too

    def ppg_chunk(k):
        now[0] = 100.0 + k * 6 / PPG_RATE_HZ
        for handle, base in ((56, 1000), (59, 2000), (62, 3000)):
            muse._handle_ppg(handle, ppg_packet(k + 1, [base + 6 * k + i for i in range(6)]))

    ppg_chunk(0)  # before any EEG
    send_cycle(muse, 1, 0)
    ppg_chunk(1)
    send_cycle(muse, 2, 1)
    ppg_chunk(2)
    assert len(got_ppg) == 18 and len(got_eeg) == 2
    t, ambient, infrared, red = got_ppg[-1]
    assert (ambient, infrared, red) == (1017.0, 2017.0, 3017.0)
    assert t == pytest.approx(now[0])


def test_eeg_off_subscribes_nothing():
    now, muse, got, _ = connect(eeg=False)
    assert muse.callback_eeg is None and not muse.enable_eeg
