from neurocinema.config import Config
from neurocinema.engine import Engine
from neurocinema.sim.head import VirtualHead
from neurocinema.sim.keyboard import SimKeyboard
from neurocinema.sources.sim import SimSource

from helpers import RecordingOutput


def test_keys_drive_the_virtual_head():
    source = SimSource(VirtualHead(seed=0))
    quit_called = []
    kb = SimKeyboard(source, Engine(Config(), RecordingOutput()), lambda: quit_called.append(True))
    head = source.head

    kb._handle("3", 0.0)
    assert head.target_yaw == 40.0
    kb._handle("left", 0.0)
    assert head.target_yaw == 30.0
    kb._handle("t", 0.0)
    assert head.target_pitch == 12.0
    kb._handle("0", 0.0)
    assert (head.target_yaw, head.target_pitch) == (0.0, 0.0)

    kb._handle("n", 1.0)
    kb._handle("h", 2.0)
    assert [g[0] for g in head._gestures] == ["nod", "shake"]

    kb._handle("o", 3.0)
    assert not head.worn
    kb._handle("c", 3.0)
    assert not source.streaming
    kb._handle("q", 3.0)
    assert quit_called
    kb.close()


def test_s_cycles_setups_and_column_keys_follow_their_centres():
    source = SimSource(VirtualHead(seed=0))
    engine = Engine(Config(), RecordingOutput())
    kb = SimKeyboard(source, engine, lambda: None)
    assert list(engine.setups) == ["room", "narrow-centre"]
    kb._handle("3", 0.0)
    assert source.head.target_yaw == 40.0
    kb._handle("s", 0.0)
    assert engine.setup_name == "narrow-centre"
    kb._handle("3", 0.0)
    assert source.head.target_yaw == 30.0
    kb._handle("1", 0.0)
    assert source.head.target_yaw == -30.0
    kb._handle("s", 0.0)
    assert engine.setup_name == "room"
    kb.close()


def test_keys_drive_the_connected_fake_headset():
    """--sim-headsets: pick a headset on the status page, `o` picks it up, keys drive it."""
    import pytest

    from neurocinema.ble import BleWorker, FakeDriver
    from neurocinema.config import HeadsetsConfig
    from neurocinema.headsets import HeadsetManager, Phase

    clock = [1000.0]
    driver = FakeDriver({"Muse-AAAA": 90.0}, clock=lambda: clock[0], realtime=False, lifted_after_s=None)
    worker = BleWorker(driver, start_thread=False)
    m = HeadsetManager(HeadsetsConfig(registry=["A=Muse-AAAA"], reconnect_interval_s=1.0), worker,
                       clock=lambda: clock[0])
    kb = SimKeyboard(driver, Engine(Config(), RecordingOutput()), lambda: None)

    def run(seconds):
        end = clock[0] + seconds
        while clock[0] < end:
            clock[0] += 0.05
            for _ in range(4):
                worker.step()
            m.poll()

    kb._handle("3", 0.0)  # nothing connected: ignored, no crash
    kb._handle("c", 0.0)
    assert driver.streaming

    m.submit("select", "A")
    run(2.0)
    assert m.phase == Phase.CONFIRMING  # connected, lying on the stand
    head = driver.head
    assert head is not None and not head.worn
    kb._handle("o", clock[0])  # staff picks it up
    run(2.0)
    assert m.phase == Phase.ACTIVE
    kb._handle("3", clock[0])
    assert head.target_yaw == 40.0

    kb._handle("c", clock[0])  # out of range: data stops, reconnects fail
    run(4.0)
    assert m.phase == Phase.RECONNECTING
    assert not driver.streaming
    kb._handle("c", clock[0])  # back in range
    run(3.0)
    assert m.phase == Phase.ACTIVE
    assert driver.head is head and head.worn  # still on the visitor's head
    assert head.target_yaw == pytest.approx(40.0)
    kb.close()


def test_sim_flags_are_exclusive():
    import pytest

    from neurocinema.cli import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--sim", "--sim-headsets"])
