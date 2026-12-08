"""A progress whose change completes sends 1.0 once, then 0 (not just below 1, then 0)."""

import pytest
from helpers import RecordingOutput, Rig

from neurocinema.camera import DWELL_DONE_S, CameraRelay
from neurocinema.config import Config
from neurocinema.engine import State
from neurocinema.sim.head import VirtualHead


def series(rig: Rig, name: str) -> list[float]:
    return [args[0] for _, a, args in rig.out.messages if a.endswith(f"/progress/{name}")]


def assert_completes(values: list[float]) -> None:
    """Climbs below 1, sends 1.0 once, then 0."""
    assert values.count(1.0) == 1, f"peak {max(values)}"
    i = values.index(1.0)
    assert 0.0 < values[i - 1] < 1.0
    assert values[i + 1] == 0.0


def test_calibration_sends_1_then_0():
    rig = Rig(seed=34)
    rig.start_session()
    rig.run(0.5)
    assert_completes(series(rig, "calibration"))


def test_putdown_sends_1_then_0():
    cfg = Config()
    rig = Rig(cfg, head=VirtualHead(seed=8, worn=False, gyro_noise_dps=0.27))
    rig.run(15.0)  # on the stand: learn its noise
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    rig.engine.command("start", (), rig.t)
    rig.run(3.5)
    assert rig.state == State.ACTIVE
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + cfg.imu.spread_window_s + cfg.interaction.idle_still_s + 1.0)
    assert rig.state == State.IDLE
    assert_completes(series(rig, "putdown"))


# --- the camera relay ----------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def camera():
    out, clock = RecordingOutput(), Clock()
    return CameraRelay(out, "/nc", 3.0, clock=clock), out, clock


def cam_dwell(out: RecordingOutput) -> list[float]:
    return [args[0] for _, a, args in out.messages if a == "/nc/cam/progress/dwell"]


@pytest.mark.parametrize("phase", ["choosing", "watching"])
def test_camera_dwell_that_selects_sends_1_then_0(phase):
    relay, out, clock = camera()
    relay.receive("/nc/cam/target", "left", "none")
    relay.receive("/nc/cam/dwell", 0.98)  # the bench's last, the frame before it selects
    relay.poll(phase)
    relay.receive("/nc/cam/selected", "left", "none")
    relay.receive("/nc/cam/state", "selected")  # and no /dwell from now on
    relay.poll(phase)
    assert cam_dwell(out) == [0.98, 1.0]
    clock.t += DWELL_DONE_S / 2
    relay.poll(phase)
    assert cam_dwell(out) == [0.98, 1.0]
    clock.t += DWELL_DONE_S
    relay.poll(phase)
    clock.t += 1.0
    relay.poll(phase)
    assert cam_dwell(out) == [0.98, 1.0, 0.0]


def test_camera_next_highlight_takes_over_from_a_pending_0():
    relay, out, clock = camera()
    relay.receive("/nc/cam/selected", "left", "none")
    relay.poll("choosing")
    relay.receive("/nc/cam/target", "right", "none")
    relay.receive("/nc/cam/dwell", 0.0)
    relay.poll("choosing")
    clock.t += DWELL_DONE_S * 2
    relay.receive("/nc/cam/dwell", 0.1)
    relay.poll("choosing")
    assert cam_dwell(out) == [1.0, 0.0, 0.1]
