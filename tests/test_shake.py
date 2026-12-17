"""Head shake = re-centre (0.24.0), behind the shake_recentre switch."""

import math

from neurocinema.config import Config
from neurocinema.engine import State
from neurocinema.gestures import OscillationDetector

from helpers import Rig

RATE = 52.0


def shake_rate(t, amp=14.0, f=2.5, dur=1.2, t0=0.5):
    tau = t - t0
    if not 0 <= tau <= dur:
        return 0.0
    env = math.sin(math.pi * tau / dur) ** 2
    denv = 2 * math.sin(math.pi * tau / dur) * math.cos(math.pi * tau / dur) * math.pi / dur
    return amp * (2 * math.pi * f * math.cos(2 * math.pi * f * tau) * env + math.sin(2 * math.pi * f * tau) * denv)


def nod_rate(t, amp=16.0, period=0.6, t0=0.5):
    tau = t - t0
    if not 0 <= tau <= period:
        return 0.0
    return -amp * math.pi / period * math.sin(2 * math.pi * tau / period)


def run(detector, fn, seconds, other=lambda t: 0.0):
    found = []
    for i in range(int(seconds * RATE)):
        t = i / RATE
        g = detector.update(t, fn(t), other(t))
        if g:
            found.append(g)
    return found


# --- the detector ------------------------------------------------------------

def test_shake_detected_once():
    found = run(OscillationDetector("shake", Config().shake), shake_rate, 2.5)
    assert len(found) == 1 and found[0].lobes >= 3


def test_a_nod_is_not_a_shake():
    # The nod's pitch swing is on the shake detector's "other" axis only.
    assert run(OscillationDetector("shake", Config().shake), lambda t: 0.0, 2.0, other=nod_rate) == []


def test_a_turn_and_return_glance_is_not_a_shake():
    def glance(t):  # right, then back: two lobes, not three
        tau = t - 0.5
        return 120 * math.sin(2 * math.pi * tau / 0.8) if 0 <= tau <= 0.8 else 0.0
    assert run(OscillationDetector("shake", Config().shake), glance, 2.0) == []


def test_diagonal_motion_fails_dominance():
    d = OscillationDetector("shake", Config().shake)
    assert run(d, shake_rate, 2.5, other=lambda t: 1.2 * shake_rate(t)) == []


# --- in the engine -------------------------------------------------------------

def on() -> Config:
    cfg = Config()
    cfg.shake.recentre = True
    return cfg


def test_off_by_default_a_shake_changes_nothing():
    rig = Rig(seed=2)
    assert rig.engine.status(0.0)["shake_recentre"] is False
    rig.start_session()
    rig.engine.fusion.yaw_deg += 30
    rig.run(1.0)
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert not rig.out.events("reset")
    assert abs(rig.engine.fusion.yaw_deg) > 20


def test_shake_resets_yaw_drift_without_a_state_change():
    rig = Rig(on(), seed=2)
    rig.start_session()
    rig.engine.fusion.yaw_deg += 30  # a large accumulated drift
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "2"  # wrong: the visitor faces the middle
    n = len(rig.out.messages)
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert rig.out.events("reset")
    assert not rig.out.events("shake")  # no new OSC event: just the reset
    states = [args[0] for _, a, args in rig.out.messages[n:] if a.endswith("/nc/state")]
    assert set(states) <= {"active"}
    assert rig.state == State.ACTIVE
    assert abs(rig.engine.fusion.yaw_deg) < 3
    rig.head.look(pitch=8)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"


def test_a_shake_faster_than_the_gyro_range_still_resets_yaw():
    # The gyro clips at 245 deg/s, so a vigorous shake leaves yaw error behind;
    # the re-centre that follows erases it.
    rig = Rig(on(), seed=7)
    rig.start_session()
    rig.head.shake(rig.t, amplitude_deg=28)
    rig.run(3.0)
    assert rig.engine.fusion.clipped_samples > 10
    assert rig.out.events("reset")
    assert abs(rig.engine.fusion.yaw_deg) < 3


def test_the_target_drops_at_the_shake_and_returns_after():
    rig = Rig(on(), seed=3)
    rig.start_session()
    rig.head.look(pitch=8)
    rig.run(1.0)
    rig.head.shake(rig.t)
    while not rig.engine.status(rig.t)["shake_pending"] and rig.t < 20:
        rig.run(0.02)
    rig.run(0.05)
    assert rig.out.last("/state/target")[0] == "-1"
    rig.run(3.0)
    assert not rig.engine.status(rig.t)["shake_pending"]
    assert rig.out.last("/state/target")[0] == "1"
    assert rig.engine.status(rig.t)["shake_s_ago"] is not None


def test_looking_around_does_not_re_centre():
    rig = Rig(on(), seed=6)
    rig.start_session()
    for yaw, pitch in [(-40, 10), (0, -10), (40, 10), (40, -10), (0, 10), (-40, -10)] * 3:
        rig.head.look(yaw=yaw, pitch=pitch)
        rig.run(1.2)
    rig.head.nod(rig.t)
    rig.run(1.5)
    assert not rig.out.events("reset")


def test_shakes_do_nothing_outside_active():
    rig = Rig(on(), seed=8)
    rig.run(0.5)
    rig.head.set_worn(False, rig.t)
    rig.run(0.2)
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert rig.state == State.IN_HANDS
    assert not rig.out.events("reset")


def test_the_switch_works_while_running_and_is_not_sent_over_osc():
    rig = Rig(seed=9)
    rig.start_session()
    for bad in ((), ("maybe",)):
        rig.engine.command("shake_recentre", bad, rig.t)
        assert not rig.engine.shake_recentre
    n = len(rig.out.messages)
    rig.engine.command("shake_recentre", (1,), rig.t)
    assert rig.engine.status(rig.t)["shake_recentre"] is True
    assert len(rig.out.messages) == n  # a page switch, no OSC echo
    rig.engine.fusion.yaw_deg += 25
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert rig.out.events("reset")
    rig.engine.command("shake_recentre", ("off",), rig.t)
    assert not rig.engine.shake_recentre
    resets = len(rig.out.events("reset"))
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert len(rig.out.events("reset")) == resets


def test_switching_off_mid_shake_cancels_the_re_centre():
    rig = Rig(on(), seed=10)
    rig.start_session()
    rig.engine.fusion.yaw_deg += 25
    rig.head.shake(rig.t)
    while not rig.engine.status(rig.t)["shake_pending"] and rig.t < 20:
        rig.run(0.02)
    rig.engine.command("shake_recentre", (0,), rig.t)
    rig.run(3.0)
    assert not rig.out.events("reset")
