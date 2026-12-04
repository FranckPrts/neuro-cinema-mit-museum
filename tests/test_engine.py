import importlib.util
import json

import numpy as np
import pytest

from neurocinema.config import Config
from neurocinema.engine import State
from neurocinema.sim.head import VirtualHead

from helpers import Rig


def split() -> Config:
    """The parked top / bottom split: six targets."""
    cfg = Config()
    cfg.targets.areas = "split"
    return cfg


def test_full_flow_selects_a_whole_column_by_default():
    rig = Rig()
    rig.start_session()
    assert rig.out.events("calibrated")

    rig.head.look(yaw=-40, pitch=12)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "0"
    rig.head.look(pitch=-12)  # down the same screen: same target
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "0"
    assert rig.out.last("/progress/dwell") == (1.0,)

    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.state == State.ACTIVE  # a selection is an event, not a state
    assert rig.out.last("/state/selected")[0] == "0"
    assert rig.out.events("selected") == [("selected", "0")]
    assert rig.engine.targets.current.surface_id == "0"


def test_full_flow_select_left_top_with_the_split():
    rig = Rig(split())
    rig.start_session()
    assert rig.out.events("calibrated")

    rig.head.look(yaw=-40, pitch=12)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "0.0"
    assert rig.out.last("/progress/dwell") == (1.0,)

    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.state == State.ACTIVE
    assert rig.out.last("/state/selected")[0] == "0.0"

    rig.run(2.5)
    assert rig.state == State.ACTIVE


def test_nod_selects_bottom_of_right_screen_without_flipping_row():
    rig = Rig(split(), seed=1)
    rig.start_session()
    rig.head.look(yaw=40, pitch=-8)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "2.1"
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.out.last("/state/selected")[0] == "2.1"


def test_shake_resets_yaw_drift():
    rig = Rig(seed=2)
    rig.start_session()
    rig.engine.fusion.yaw_deg += 30  # simulate a large accumulated drift
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "2"  # wrong: visitor faces middle
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert rig.out.events("shake")
    assert rig.out.events("reset")
    assert rig.state == State.ACTIVE
    assert abs(rig.engine.fusion.yaw_deg) < 3
    rig.head.look(pitch=8)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"


def test_a_shake_faster_than_the_gyro_range_still_resets_yaw():
    # The gyro clips at 245 deg/s, so a vigorous shake leaves ~10 deg of yaw
    # error behind; the reset that follows the shake erases it.
    rig = Rig(seed=7)
    rig.start_session()
    rig.head.shake(rig.t, amplitude_deg=28)
    rig.run(3.0)
    assert rig.engine.fusion.clipped_samples > 10
    assert rig.out.events("reset")
    assert abs(rig.engine.fusion.yaw_deg) < 3
    rig.head.look(pitch=8)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"


def test_selection_reanchors_yaw_towards_screen_centre():
    rig = Rig(seed=3)
    rig.start_session()
    rig.head.look(yaw=-40, pitch=10)
    rig.run(1.5)
    rig.engine.fusion.yaw_deg += 8  # drift
    rig.run(0.5)
    before = rig.engine.fusion.yaw_deg
    rig.head.nod(rig.t)
    rig.run(1.0)
    after = rig.engine.fusion.yaw_deg
    assert abs(after + 40) < abs(before + 40)


def test_nod_too_soon_after_arriving_is_ignored():
    cfg = Config()
    cfg.interaction.min_dwell_s = 1.5
    rig = Rig(cfg, seed=4)
    rig.start_session()
    rig.head.look(yaw=40, pitch=10)
    rig.run(0.8)
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.state == State.ACTIVE
    assert ("nod_ignored", "dwell") in rig.out.events("nod_ignored")


def test_nods_do_not_select_while_watching():
    rig = Rig(seed=5)
    rig.start_session()
    rig.engine.command("phase", ("watching",), rig.t)
    rig.head.look(yaw=0, pitch=10)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.state == State.ACTIVE
    assert ("nod_ignored", "watching") in rig.out.events("nod_ignored")


def test_looking_around_without_gestures_never_selects():
    rig = Rig(seed=6)
    rig.start_session()
    for yaw, pitch in [(-40, 10), (0, -10), (40, 10), (40, -10), (0, 10), (-40, -10)] * 3:
        rig.head.look(yaw=yaw, pitch=pitch)
        rig.run(1.2)
    assert not rig.out.events("selected")
    assert not rig.out.events("shake")


def test_dropout_mid_session_returns_in_hands_until_recalibrated():
    rig = Rig(seed=7)
    rig.start_session()
    rig.drop()
    rig.run(1.0)
    assert rig.state == State.DISCONNECTED
    rig.streaming = True
    rig.run(0.1)
    assert rig.state == State.IN_HANDS
    rig.run(5.0)
    assert rig.state == State.IN_HANDS  # no calibration until TouchDesigner says so
    rig.calibrate()
    assert rig.state == State.ACTIVE


def test_headset_taken_off_goes_idle_and_is_in_hands_when_put_back_on():
    rig = _from_the_stand(0.25)
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + rig.cfg.imu.spread_window_s + rig.cfg.interaction.idle_still_s)  # 2 s taking it off
    assert rig.state == State.IDLE
    rig.head.set_worn(True, rig.t)
    rig.run(1.0)
    assert rig.state == State.IN_HANDS


def test_snapshot_repeats_state_for_late_listeners():
    rig = Rig(seed=9)
    rig.start_session()
    rig.out.messages.clear()
    rig.run(1.2)
    assert rig.out.last("/state") == ("active",)
    assert rig.out.last("/phase") == ("choosing",)


def test_reset_command_zeroes_yaw():
    rig = Rig(seed=10)
    rig.start_session()
    rig.engine.fusion.yaw_deg = 25
    rig.engine.command("reset", (), rig.t)
    assert rig.engine.fusion.yaw_deg == 0
    assert rig.out.events("reset")


def test_target_follows_a_turn_promptly():
    rig = Rig(seed=11)
    rig.start_session()
    rig.head.look(yaw=40, pitch=10)
    rig.run(0.5)
    assert rig.out.last("/state/target")[0] == "2"


def test_nod_right_after_looking_up_never_selects_the_previous_row():
    cfg = split()
    cfg.interaction.min_dwell_s = 0.3
    rig = Rig(cfg, seed=12)
    rig.start_session()
    rig.head.look(yaw=0, pitch=-10)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "1.1"
    rig.head.look(pitch=10)
    rig.run(0.15)  # still moving up
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert ("selected", "1.1") not in rig.out.events("selected")


def _on_the_stand_then_worn(rig: Rig, stand_s: float = 15.0) -> None:
    rig.head.set_worn(False, rig.t)
    rig.run(stand_s)
    assert rig.state == State.IDLE
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS
    rig.calibrate()
    assert rig.state == State.ACTIVE


def complementary() -> Config:
    """The complementary filter, whose own idle-bias logic some tests check."""
    cfg = Config()
    cfg.imu.backend = "complementary"
    return cfg


def test_bias_learned_on_the_stand_is_used_at_calibration():
    rig = Rig(complementary(), head=VirtualHead(seed=13, worn=False))
    _on_the_stand_then_worn(rig)
    assert rig.engine.fusion.bias_source == "idle"
    assert np.linalg.norm(rig.engine.fusion.bias - rig.head.bias) < 0.15


def test_bias_is_learned_only_while_idle():
    rig = Rig(seed=14)
    rig.run(1.0)
    assert rig.state == State.IDLE
    assert rig.engine.fusion.learn_idle_bias
    rig.engine.command("start", (), rig.t)
    assert rig.state == State.CALIBRATING
    assert not rig.engine.fusion.learn_idle_bias


def test_stand_bias_survives_a_dropout_of_the_same_headset_only():
    rig = Rig(complementary(), head=VirtualHead(seed=15, worn=False))
    rig.headset = "A"
    rig.run(10.0)
    assert rig.engine.fusion.idle_bias() is not None
    rig.drop()
    rig.run(1.0)
    rig.streaming = True
    rig.run(0.5)
    assert rig.state == State.IDLE
    assert rig.engine.fusion.idle_bias() is not None  # same headset: kept
    rig.drop()
    rig.run(1.0)
    rig.headset = "B"
    rig.streaming = True
    rig.run(0.5)
    assert rig.engine.fusion.idle_bias() is None  # another headset: dropped


def test_stand_bias_is_dropped_when_the_headset_is_unknown():
    rig = Rig(head=VirtualHead(seed=16, worn=False))
    rig.run(10.0)
    rig.drop()
    rig.run(1.0)
    rig.streaming = True
    rig.run(0.5)
    assert rig.engine.fusion.idle_bias() is None


@pytest.mark.skipif(importlib.util.find_spec("vqf") is None, reason="pip install -e '.[vqf]'")
def test_full_flow_with_the_vqf_backend():
    cfg = Config()
    cfg.imu.backend = "vqf"
    rig = Rig(cfg, head=VirtualHead(seed=17, worn=False))
    _on_the_stand_then_worn(rig)
    assert rig.engine.fusion.bias_source == "vqf"
    rig.head.look(yaw=-40, pitch=12)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "0"
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.out.last("/state/selected")[0] == "0"
    rig.run(2.5)
    rig.head.look(yaw=0, pitch=0)
    rig.run(1.5)
    rig.engine.fusion.yaw_deg += 30
    rig.head.shake(rig.t)
    rig.run(3.0)
    assert rig.out.events("reset")
    assert abs(rig.engine.fusion.yaw_deg) < 3


def test_calibration_is_reported_for_the_viewer():
    rig = Rig(complementary(), seed=8)
    rig.run(0.5)
    imu = rig.out.last("/calib/imu")
    assert imu[:2] == ("complementary", "none") and imu[3] == -1.0  # not calibrated yet
    rig.start_session()
    backend, source, bias, since, corrected, clipped = rig.out.last("/calib/imu")
    assert source in ("idle", "worn") and 0.5 < bias < 3 and 0 <= since < 1 and corrected == 0 and clipped == 0
    rig.head.look(yaw=40, pitch=10)
    rig.run(1.5)
    rig.engine.fusion.yaw_deg += 6  # drift
    rig.head.nod(rig.t)
    rig.run(6.0)  # selection re-anchors; /calib/imu repeats every 5 s
    assert rig.out.last("/calib/imu")[4] > 1
    room = rig.out.last("/calib/room")
    assert room[0] == 1 and len(room) == 9  # Config() defaults: from_room, but no room file loaded


def test_setup_command_switches_columns_live():
    rig = Rig(seed=12)
    rig.start_session()
    rig.head.look(yaw=17, pitch=8)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"  # built-in: middle up to 20
    yaw, calibrated = rig.engine.fusion.yaw_deg, rig.engine.fusion.calibrated
    rig.out.messages.clear()
    rig.engine.command("setup", ("narrow-centre",), rig.t)
    sent = [(a, args) for _, a, args in rig.out.messages]
    assert ("/nc/state/target", ("-1", -1.0)) in sent
    assert ("/nc/setup", ("narrow-centre", -60, -12, -18, 18, 12, 60, -30, 0, 30, 0, 40, "full")) in sent
    assert rig.out.events("setup") == [("setup", "narrow-centre")]
    assert rig.engine.fusion.yaw_deg == yaw and rig.engine.fusion.calibrated == calibrated
    assert rig.state == State.ACTIVE
    rig.run(0.5)
    assert rig.out.last("/state/target")[0] == "2"  # narrow-centre: middle ends at 18


def test_unknown_setup_changes_nothing():
    rig = Rig(seed=13)
    rig.start_session()
    before = rig.engine.targets.setup
    rig.out.messages.clear()
    rig.engine.command("setup", ("nope",), rig.t)
    assert rig.engine.setup_name == "room" and rig.engine.targets.setup is before
    assert not rig.out.messages


def test_setup_without_name_rereads_the_file(tmp_path):
    f = tmp_path / "s.toml"
    f.write_text("[x]\nleft = [-60, -12]\nmiddle = [-18, 18]\nright = [12, 60]\n")
    cfg = Config()
    cfg.targets.setups_file = str(f)
    cfg.targets.setup = "x"
    rig = Rig(cfg)
    assert rig.engine.targets.setup.ranges["middle"] == (-18, 18)
    f.write_text("[x]\nleft = [-60, -8]\nmiddle = [-10, 10]\nright = [8, 60]\n"
                 "[y]\nleft = [-60, -20]\nmiddle = [-20, 20]\nright = [20, 60]\n")
    rig.engine.command("setup", (), rig.t)
    assert rig.engine.setup_name == "x" and rig.engine.targets.setup.ranges["middle"] == (-10, 10)
    assert rig.out.last("/setup")[:5] == ("x", -60, -8, -10, 10)
    assert set(rig.engine.setups) == {"room", "x", "y"}
    f.write_text("[x]\nleft = 3\n")  # broken: keep what we have
    rig.engine.command("setup", (), rig.t)
    assert rig.engine.targets.setup.ranges["middle"] == (-10, 10)


def test_snapshot_and_calibration_carry_the_setup():
    rig = Rig(seed=14)
    rig.run(1.2)
    assert rig.out.last("/setup")[0] == "room"
    assert len(rig.out.last("/setup")) == 13 and rig.out.last("/setup")[-1] == "full"


def test_target_sent_once_per_tick_not_per_sample():
    """A burst of samples (the Muse sends 3 at a time) may change column, then
    row, or cross a boundary and back: TouchDesigner gets only where it ended."""
    rig = Rig(split())
    rig.start_session()
    rig.head.look(yaw=0, pitch=12)
    rig.run(1.0)
    e = rig.engine
    assert rig.out.last("/state/target")[0] == "1.0"

    def burst(*poses):
        n = len(rig.out.messages)
        for yaw, pitch in poses:  # what process() does for each sample of the burst
            if e.targets.update(rig.t, yaw, pitch):
                e._target_pending = True
        e.tick(rig.t)
        return [args for _, a, args in rig.out.messages[n:] if a.endswith("/state/target")]

    assert burst((-40, 12), (-40, -12)) == [("0.1", -1.0)]  # not left top first
    assert burst((0, -12), (-40, -12)) == []                    # there and back: nothing



def _from_the_stand(gyro_noise_dps: float, stand_s: float = 15.0, seed: int = 8) -> Rig:
    """On the stand long enough to learn its noise, then put on and calibrated.
    gyro_noise_dps: ~0.08 is a quiet Muse, ~0.27 a noisy one (bench/imu)."""
    cfg = Config()
    rig = Rig(cfg, head=VirtualHead(seed=seed, worn=False, gyro_noise_dps=gyro_noise_dps))
    rig.run(stand_s)
    assert rig.state == State.IDLE
    assert rig.engine.floor.value() is not None
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    rig.calibrate()
    assert rig.state == State.ACTIVE
    return rig


@pytest.mark.parametrize("noise", [0.08, 0.27])
def test_headset_put_back_on_its_stand_goes_idle(noise):
    rig = _from_the_stand(noise)
    rig.run(20.0)
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + rig.cfg.imu.spread_window_s + rig.cfg.interaction.idle_still_s)  # 2 s taking it off
    assert rig.state == State.IDLE


@pytest.mark.parametrize("noise", [0.08, 0.27])
def test_a_visitor_keeping_still_is_not_taken_for_a_headset_put_down(noise):
    rig = _from_the_stand(noise)
    rig.run(3 * rig.cfg.interaction.idle_still_s)
    assert rig.state == State.ACTIVE
    assert rig.engine.fusion.spread.std() > rig.engine.stand_quiet_dps()


def test_a_quiet_headset_is_not_judged_by_a_noisy_ones_floor():
    """The floor is per headset: E's stand (0.08) must not use A's (0.27)."""
    rig = _from_the_stand(0.27)
    noisy = rig.engine.stand_quiet_dps()
    rig.head.set_worn(False, rig.t)
    rig.run(20.0)
    assert rig.state == State.IDLE
    rig.drop()  # headset swapped on the stand
    rig.headset, rig.head.gyro_noise = "E", 0.08
    rig.streaming = True
    rig.run(0.5)
    assert rig.engine.stand_quiet_dps() is None  # E's own floor, not learned yet
    rig.run(15.0)
    assert rig.engine.stand_quiet_dps() < noisy / 2


def test_without_a_learned_stand_noise_a_session_does_not_end_by_itself():
    rig = Rig(Config(), seed=8)
    rig.start_session()  # straight from startup: no time on the stand
    rig.head.set_worn(False, rig.t)
    rig.run(30.0)
    assert rig.state == State.ACTIVE
    assert rig.engine.stand_quiet_dps() is None


def _saving_to(path, registry=("A=Muse-1E58", "E=Muse-33D6")) -> Config:
    cfg = Config()
    cfg.interaction.stand_noise_file = str(path)
    cfg.headsets.registry = list(registry)
    return cfg


def _learned_on_the_stand(path, noise: float = 0.27) -> float:
    """One engine run: headset A idle on its stand, then picked up. Returns its floor."""
    rig = Rig(_saving_to(path), head=VirtualHead(seed=8, worn=False, gyro_noise_dps=noise))
    rig.headset = "A"
    rig.run(15.0)
    floor = rig.engine.floor.value()
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)  # leaving idle saves it
    rig.calibrate()
    assert rig.state == State.ACTIVE
    return floor


def test_stand_noise_is_saved_by_bluetooth_name(tmp_path):
    path = tmp_path / "stand-noise.json"
    floor = _learned_on_the_stand(path)
    saved = json.loads(path.read_text())
    assert list(saved) == ["Muse-1E58"]
    assert saved["Muse-1E58"]["dps"] == pytest.approx(floor, abs=1e-3)


def test_a_headset_handled_at_startup_still_ends_its_session_on_the_stand(tmp_path):
    """The engine starts with the headset already picked up: it never idles on
    the stand, so only the saved stand noise lets the put-down rule work."""
    path = tmp_path / "stand-noise.json"
    _learned_on_the_stand(path)
    cfg = _saving_to(path)
    cfg.interaction.swap_stand_timeout_s = 0.0  # no wait for the stand after the swap
    rig = Rig(cfg, head=VirtualHead(seed=9, gyro_noise_dps=0.27))
    rig.headset = "A"
    rig.start_session()
    assert rig.engine.status(rig.t)["stand_floor_from"] == "saved"
    rig.run(3 * rig.cfg.interaction.idle_still_s)
    assert rig.state == State.ACTIVE  # a still visitor is not a put-down
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + rig.cfg.imu.spread_window_s + rig.cfg.interaction.idle_still_s)
    assert rig.state == State.IDLE


def test_a_saved_stand_noise_follows_the_headset_not_its_label(tmp_path):
    path = tmp_path / "stand-noise.json"
    _learned_on_the_stand(path)
    relabelled = Rig(_saving_to(path, registry=("B=Muse-1E58",)), seed=9)
    relabelled.headset = "B"
    relabelled.run(0.5)
    assert relabelled.engine.floor.value() is not None
    other = Rig(_saving_to(path), seed=9)
    other.headset = "E"
    other.run(0.5)
    assert other.engine.floor.value() is None


@pytest.mark.parametrize("content", [
    "not json",
    '["a list"]',
    '{"Muse-1E58": {"dps": 0.9}}',  # above the cap: never a stand
    '{"Muse-1E58": "0.2"}',
])
def test_a_bad_stand_noise_file_is_ignored(tmp_path, content):
    path = tmp_path / "stand-noise.json"
    path.write_text(content)
    rig = Rig(_saving_to(path), seed=9)
    rig.headset = "A"
    rig.run(0.5)
    assert rig.engine.floor.value() is None


def test_the_tilt_rule_is_off_unless_configured():
    """A headset left upside down (or a visitor looking far up) is not a
    put-down by default; idle_tilt_deg > 0 turns the old rule back on."""
    for tilt_deg, expected in [(0.0, State.ACTIVE), (70.0, State.IDLE)]:
        cfg = Config()
        cfg.interaction.idle_tilt_deg = tilt_deg
        rig = Rig(cfg, seed=8)
        rig.start_session()  # no stand noise: only tilt could end it
        rig.head.set_worn(False, rig.t)
        rig.run(cfg.interaction.idle_tilt_s + 3.0)
        assert rig.state == expected, tilt_deg


@pytest.mark.parametrize("noise", [0.08, 0.27])
def test_a_headset_handled_on_its_stand_does_not_calibrate_there(noise):
    """Calibrating on pickup, straightened on the stand: it wakes and starts
    calibrating, but the stillness that follows is the stand's, so it goes
    back to idle instead of taking the stand pose for "straight ahead".
    Picked up afterwards, it calibrates on the head."""
    rig = Rig(auto(), head=VirtualHead(seed=8, worn=False, gyro_noise_dps=noise))
    rig.run(15.0)  # stand noise learned
    rig.head.set_worn(True, rig.t)  # a quick knock: big motion...
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)  # ...and back down on the stand
    assert rig.state == State.CALIBRATING
    rig.run(8.0)
    assert rig.state == State.IDLE
    assert not rig.engine.fusion.calibrated or rig.engine._calib_t is None
    rig.head.set_worn(True, rig.t)
    rig.run(1.6 + 3.5)
    assert rig.state == State.ACTIVE  # calibrated on the head: a head is never that quiet


@pytest.mark.parametrize("noise", [0.08, 0.27])
def test_knocked_on_its_stand_waits_in_hands_then_idles(noise):
    """Waiting for TouchDesigner: a knock on the stand only reaches in_hands,
    never calibrates, and the stand rule takes it back to idle."""
    rig = Rig(head=VirtualHead(seed=8, worn=False, gyro_noise_dps=noise))
    rig.run(15.0)
    rig.head.set_worn(True, rig.t)
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)
    assert rig.state == State.IN_HANDS
    rig.run(4.0 + rig.cfg.interaction.idle_still_s)
    assert rig.state == State.IDLE
    assert not rig.out.events("calibrated")


@pytest.mark.parametrize("noise", [0.08, 0.27])
def test_a_calibration_asked_for_is_never_taken_for_the_stand(noise):
    """2026-12-04, headset E: a still head at 0.39 deg/s against a 0.41 line
    was rejected as "on the stand" after Calibrate now. Asked for, a
    calibration goes through however quiet it is (here: lying on the stand)."""
    rig = Rig(head=VirtualHead(seed=8, worn=False, gyro_noise_dps=noise))
    rig.run(15.0)
    assert rig.engine.stand_quiet_dps() is not None
    rig.head.set_worn(True, rig.t)
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)
    rig.run(4.0)  # settled on the stand, quieter than the line
    assert rig.state == State.IN_HANDS
    assert rig.engine.fusion.spread.std() < rig.engine.stand_quiet_dps()
    rig.calibrate()
    assert rig.state == State.ACTIVE
    assert rig.out.events("calibrated")


def test_without_stand_noise_a_calibration_on_the_stand_is_still_accepted():
    """Nothing to compare with yet: keep the old behaviour."""
    rig = Rig(auto(), head=VirtualHead(seed=8, worn=False))
    rig.run(0.5)
    rig.head.set_worn(True, rig.t)
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)
    rig.run(8.0)
    assert rig.state == State.ACTIVE


def test_split_back_on_restores_six_targets():
    rig = Rig(split(), seed=21)
    rig.start_session()
    rig.head.look(yaw=40, pitch=10)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "2.0"
    rig.head.look(pitch=-10)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "2.1"
    assert rig.engine.targets.current.surface_id == "2.1"
    assert rig.out.last("/setup")[-1] == "split"


def test_state_target_and_selected_carry_the_age_since_a_selection():
    rig = Rig(seed=31)
    rig.start_session()
    assert rig.out.last("/state/selected") == ("-1", -1.0)  # nothing selected yet
    rig.head.look(yaw=-40, pitch=5)
    rig.run(1.5)
    assert rig.out.last("/state/target") == ("0", -1.0)  # left, never selected
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.out.last("/state/selected")[0] == "0"
    rig.run(3.0)  # cooldown over; snapshots every second
    surface, age = rig.out.last("/state/target")
    assert surface == "0" and 2.5 < age < 4.5
    assert rig.out.last("/state/selected")[0] == "0" and rig.out.last("/state/selected")[1] > 2.5
    rig.head.look(yaw=0)
    rig.run(1.0)
    assert rig.out.last("/state/target") == ("1", -1.0)  # middle was never selected
    assert rig.out.last("/state/selected")[0] == "0"  # still the last selection


def test_a_new_visitor_starts_with_nothing_selected():
    rig = Rig(seed=32)
    rig.start_session()
    rig.head.look(yaw=40, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(3.0)
    assert rig.out.last("/state/selected")[0] == "2"
    rig.engine.command("idle", (), rig.t)
    assert rig.out.last("/state/selected") == ("-1", -1.0)
    assert rig.out.last("/state/target") == ("-1", -1.0)


def test_every_progress_is_sent_all_the_time():
    rig = Rig(seed=33)
    rig.run(0.5)  # disconnected or idle: all zero, still sent
    names = ("calibration", "dwell", "putdown", "recentre")
    assert all(rig.out.last(f"/progress/{n}") == (0.0,) for n in names)
    counts = {n: sum(a.endswith(f"/progress/{n}") for _, a, _ in rig.out.messages) for n in names}
    assert len(set(counts.values())) == 1 and counts["dwell"] > 5
    sent = {a.rsplit("/", 1)[-1] for _, a, _ in rig.out.messages if "/progress/" in a}
    assert sent == set(names)  # no /progress/hold any more


def test_progress_follows_each_transition():
    rig = Rig(seed=34)
    rig.start_session()
    seen = [args[0] for _, a, args in rig.out.messages if a.endswith("/progress/calibration")]
    assert max(seen) > 0.9 and rig.out.last("/progress/calibration") == (0.0,)  # back to 0 once active
    rig.head.look(yaw=40, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.state == State.ACTIVE and rig.out.events("selected")
    assert rig.out.last("/progress/dwell") == (0.0,)  # not during the nod cooldown
    rig.run(2.0)
    assert rig.out.last("/progress/dwell") == (1.0,)  # still facing it, cooldown over
    rig.head.shake(rig.t)
    rig.run(0.8)
    if rig.state == State.RESETTING:
        assert rig.out.last("/progress/recentre")[0] > 0
    rig.run(3.0)
    assert rig.out.last("/progress/recentre") == (0.0,)


def test_putdown_progress_rises_as_the_headset_lies_still():
    rig = _from_the_stand(0.25)
    rig.head.set_worn(False, rig.t)  # back on the stand
    peak = 0.0
    for _ in range(100):  # 2 s taking it off, the spread window, then idle_still_s
        rig.run(0.25)
        if rig.state != State.ACTIVE:
            break
        peak = max(peak, rig.out.last("/progress/putdown")[0])
    assert rig.state == State.IDLE
    assert peak > 0.5
    assert rig.out.last("/progress/putdown") == (0.0,)


def _confirmed_by_lifting(tmp_path, saved_floor: float | None = 0.27, noise: float = 0.27) -> Rig:
    """muse_direct swap: the manager drops every sample until staff lift the
    chosen headset, so the engine first hears of headset A mid-lift."""
    path = tmp_path / "stand-noise.json"
    if saved_floor is not None:
        path.write_text(json.dumps({"Muse-1E58": {"dps": saved_floor, "at": "x", "learned_s": 60}}))
    rig = Rig(_saving_to(path), head=VirtualHead(seed=8, worn=False, gyro_noise_dps=noise))
    rig.headset = "A"
    rig.streaming = False
    rig.run(5.0)  # on the stand, CONFIRMING: nothing reaches the engine
    rig.head.set_worn(True, rig.t)  # the staff lift (a worn head stands in for the hand)
    rig.streaming = True
    return rig


def test_the_confirm_lift_does_not_calibrate_on_the_staff_hand(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.run(8.0)  # lifted and held: plenty for a calibration
    assert rig.state == State.IDLE
    assert rig.engine._calib_t is None
    status = rig.engine.status(rig.t)
    assert status["awaiting_stand"]
    assert status["swap_picked_up"]  # the page says the pickup was ignored


def test_back_on_its_stand_the_visitor_calibrates_with_the_stand_bias(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.run(3.0)
    rig.head.set_worn(False, rig.t)  # back on the stand
    rig.run(rig.cfg.imu.spread_window_s + rig.cfg.imu.idle_bias_min_s + 3.0)
    assert rig.state == State.IDLE
    assert not rig.engine.status(rig.t)["awaiting_stand"]
    assert not rig.engine.status(rig.t)["swap_picked_up"]
    rig.head.set_worn(True, rig.t)  # the visitor
    rig.run(1.6)
    rig.calibrate()
    assert rig.state == State.ACTIVE
    assert rig.engine.fusion.bias_source == "vqf"


def test_a_new_headset_learns_its_stand_noise_before_the_first_visitor(tmp_path):
    """No stand noise known: it waits for idle_floor_min_s on the stand, so
    the put-down rule works from the first visitor on."""
    rig = _confirmed_by_lifting(tmp_path, saved_floor=None)
    rig.run(2.0)
    rig.head.set_worn(False, rig.t)
    rig.run(rig.cfg.imu.spread_window_s + 0.5 * rig.cfg.interaction.idle_floor_min_s)
    assert rig.engine.status(rig.t)["awaiting_stand"]  # bias ready, stand noise not yet
    rig.run(rig.cfg.interaction.idle_floor_min_s)
    assert not rig.engine.status(rig.t)["awaiting_stand"]
    assert rig.engine.stand_quiet_dps() is not None
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    rig.calibrate()
    rig.run(20.0)
    assert rig.state == State.ACTIVE
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + rig.cfg.imu.spread_window_s + rig.cfg.interaction.idle_still_s)
    assert rig.state == State.IDLE


def test_handed_straight_to_a_visitor_it_wakes_after_the_timeout(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.run(rig.cfg.interaction.swap_stand_timeout_s - 1.0)
    assert rig.state == State.IDLE
    rig.run(2.0)
    rig.head.shake(rig.t)  # any visitor motion
    rig.run(1.0)
    assert rig.state == State.IN_HANDS


def test_staff_can_still_calibrate_while_it_waits_for_the_stand(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.run(1.0)
    rig.engine.command("recalibrate", (), rig.t)
    assert rig.state == State.CALIBRATING
    assert not rig.engine.status(rig.t)["awaiting_stand"]


def test_the_same_headset_reconnecting_does_not_wait_again(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.head.set_worn(False, rig.t)
    rig.run(rig.cfg.imu.spread_window_s + rig.cfg.imu.idle_bias_min_s + 3.0)
    assert not rig.engine.status(rig.t)["awaiting_stand"]
    rig.drop()
    rig.streaming = True
    rig.run(0.5)
    assert rig.state == State.IDLE
    assert not rig.engine.status(rig.t)["awaiting_stand"]


def test_the_stand_wait_can_be_turned_off(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.cfg.interaction.swap_stand_timeout_s = 0.0
    rig.run(1.6)
    assert rig.state == State.IN_HANDS


# --- in_hands, handover, selection as an event ---------------------------------


def auto() -> Config:
    cfg = Config()
    cfg.interaction.auto_calibrate = True
    return cfg


def test_picked_up_it_waits_in_hands_for_touchdesigner():
    rig = _from_the_stand(0.25)  # put on: in_hands, then /cmd/recalibrate
    assert [args[0] for _, a, args in rig.out.messages if a.endswith("/state")].count("in_hands") >= 1
    rig.head.set_worn(False, rig.t)
    rig.run(2.0 + rig.cfg.imu.spread_window_s + rig.cfg.interaction.idle_still_s)
    assert rig.state == State.IDLE
    n_calibrated = len(rig.out.events("calibrated"))
    rig.head.set_worn(True, rig.t)  # the next visitor picks it up and wears it
    rig.run(1.0)
    assert rig.state == State.IN_HANDS
    rig.run(20.0)  # worn and still for a long time: still no calibration
    assert rig.state == State.IN_HANDS
    assert len(rig.out.events("calibrated")) == n_calibrated
    assert rig.out.last("/pose") is not None and rig.out.last("/progress/calibration") == (0.0,)
    rig.calibrate()
    assert rig.state == State.ACTIVE
    assert len(rig.out.events("calibrated")) == n_calibrated + 1


def test_start_also_calibrates_from_in_hands():
    rig = Rig(seed=40)
    rig.run(0.5)
    rig.head.set_worn(False, rig.t)
    rig.run(0.2)
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS
    rig.engine.command("start", (), rig.t)
    assert rig.state == State.CALIBRATING
    rig.run(3.5)
    assert rig.state == State.ACTIVE


def test_in_hands_back_on_the_stand_goes_idle_with_putdown_progress():
    cfg = Config()
    rig = Rig(cfg, head=VirtualHead(seed=8, worn=False, gyro_noise_dps=0.25))
    rig.run(15.0)  # stand noise learned
    rig.head.set_worn(True, rig.t)  # picked up...
    rig.run(1.5)
    assert rig.state == State.IN_HANDS
    rig.head.set_worn(False, rig.t)  # ...and put back without a calibration
    peak = 0.0
    for _ in range(100):
        rig.run(0.25)
        if rig.state != State.IN_HANDS:
            break
        peak = max(peak, rig.out.last("/progress/putdown")[0])
    assert rig.state == State.IDLE
    assert peak > 0.5
    assert rig.out.last("/progress/putdown") == (0.0,)
    assert rig.engine.status(rig.t)["state"] == "idle"


def test_in_hands_without_a_stand_noise_waits_for_a_command():
    rig = Rig(head=VirtualHead(seed=8, worn=False))
    rig.run(0.5)
    rig.head.set_worn(True, rig.t)
    rig.run(0.5)
    rig.head.set_worn(False, rig.t)
    rig.run(30.0)
    assert rig.engine.stand_quiet_dps() is None
    assert rig.state == State.IN_HANDS


def test_handover_from_active_ends_the_session():
    rig = Rig(seed=41)
    rig.start_session()
    rig.head.look(yaw=40, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(3.0)
    assert rig.out.last("/state/selected")[0] == "2"
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IN_HANDS
    assert rig.out.last("/state") == ("in_hands",)
    assert rig.out.last("/state/selected") == ("-1", -1.0)  # the next visitor starts afresh
    assert rig.out.last("/state/target") == ("-1", -1.0)
    n_pose = sum(a.endswith("/pose") for _, a, _ in rig.out.messages)
    rig.head.nod(rig.t)  # nods and shakes do nothing in in_hands
    rig.run(1.0)
    rig.head.shake(rig.t)
    rig.run(2.0)
    assert rig.state == State.IN_HANDS
    assert sum(a.endswith("/pose") for _, a, _ in rig.out.messages) == n_pose  # not tracking
    assert rig.out.events("selected") == [("selected", "2")]
    rig.calibrate()
    assert rig.state == State.ACTIVE


def test_handover_from_resetting():
    rig = Rig(seed=42)
    rig.start_session()
    rig.head.shake(rig.t)
    for _ in range(40):
        rig.run(0.05)
        if rig.state == State.RESETTING:
            break
    assert rig.state == State.RESETTING
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IN_HANDS
    rig.run(4.0)
    assert rig.state == State.IN_HANDS  # the reset timeout does not bring it back


def test_handover_is_ignored_outside_a_session():
    rig = Rig(seed=43)
    rig.run(0.5)
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IDLE
    rig.engine.command("recalibrate", (), rig.t)
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.CALIBRATING


def test_reset_from_in_hands_only_with_a_calibration():
    rig = Rig(seed=44)
    rig.run(0.5)
    rig.head.set_worn(False, rig.t)
    rig.run(0.2)
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS and not rig.engine.fusion.calibrated
    rig.engine.command("reset", (), rig.t)
    assert rig.state == State.IN_HANDS and not rig.out.events("reset")
    rig.calibrate()
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IN_HANDS and rig.engine.fusion.calibrated
    rig.engine.command("reset", (), rig.t)
    assert rig.state == State.ACTIVE and rig.out.events("reset")


def test_auto_calibrate_calibrates_by_itself_through_in_hands():
    rig = Rig(auto(), head=VirtualHead(seed=8, worn=False, gyro_noise_dps=0.25))
    rig.run(15.0)  # stand noise learned
    # Handled on the stand: calibrates by itself, rejected, straight back to idle.
    rig.head.set_worn(True, rig.t)
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)
    assert rig.state == State.CALIBRATING
    rig.run(8.0)
    assert rig.state == State.IDLE
    # Picked up and worn: calibrates by itself.
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.CALIBRATING
    rig.run(3.5)
    assert rig.state == State.ACTIVE
    # Back mid-session after a dropout: calibrates by itself.
    rig.drop()
    rig.run(1.0)
    rig.streaming = True
    rig.run(0.1)
    assert rig.state == State.CALIBRATING
    rig.run(3.5)
    assert rig.state == State.ACTIVE
    # Handed over: calibrates by itself too.
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.CALIBRATING
    # Every pickup passes through in_hands, at the same instant, as with TouchDesigner.
    states = [args[0] for _, a, args in rig.out.messages if a.endswith("/nc/state")]
    pickups = [states[i + 1] for i, s in enumerate(states[:-1]) if s == "in_hands"]
    assert pickups and set(pickups) == {"calibrating"}
    assert ("idle", "calibrating") not in zip(states, states[1:])


def test_a_double_nod_selects_once():
    rig = Rig(seed=45)
    rig.start_session()
    rig.head.look(yaw=-40, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.head.nod(rig.t + 1.0)  # second nod lands inside nod_cooldown_s
    rig.run(2.0)
    assert rig.state == State.ACTIVE
    assert rig.out.events("selected") == [("selected", "0")]
    assert ("nod_ignored", "cooldown") in rig.out.events("nod_ignored")
    rig.run(1.0)  # cooldown over: a nod selects again
    rig.head.nod(rig.t)
    rig.run(1.0)
    assert rig.out.events("selected") == [("selected", "0"), ("selected", "0")]


def test_the_target_is_held_during_the_nod_cooldown():
    rig = Rig(seed=46)
    rig.start_session()
    rig.head.look(yaw=-40, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(0.9)
    assert rig.out.events("selected") == [("selected", "0")]
    rig.head.look(yaw=40)  # turns away straight after selecting
    rig.run(0.9)
    assert rig.out.last("/state/target")[0] == "0"  # held
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "2"  # follows again


def test_state_is_never_selected():
    rig = Rig(seed=47)
    rig.start_session()
    rig.head.look(yaw=0, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(3.0)
    assert rig.out.events("selected")
    assert rig.out.last("/state/selected")[0] == "1"
    states = {args[0] for _, a, args in rig.out.messages if a.endswith("/nc/state")}
    assert "selected" not in states
    assert states <= {s.value for s in State}
    assert "selected" not in {s.value for s in State}
    assert not any(a.endswith("/progress/hold") for _, a, _ in rig.out.messages)


def test_the_calibration_mode_switches_while_running():
    rig = Rig(seed=48)
    rig.run(1.2)
    assert rig.out.last("/auto_calibrate") == (0,)  # in the snapshot
    rig.head.set_worn(False, rig.t)
    rig.run(0.2)
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS
    rig.engine.command("auto_calibrate", (1,), rig.t)  # switched on while in hands: calibrates now
    assert rig.out.last("/auto_calibrate") == (1,)
    assert rig.state == State.CALIBRATING
    assert rig.engine.status(rig.t)["auto_calibrate"] is True
    rig.run(5.0)
    assert rig.state == State.ACTIVE
    for bad in ((), ("maybe",)):
        rig.engine.command("auto_calibrate", bad, rig.t)
        assert rig.engine.auto_calibrate
    rig.engine.command("auto_calibrate", ("off",), rig.t)
    assert not rig.engine.auto_calibrate and rig.out.last("/auto_calibrate") == (0,)
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IN_HANDS  # waits for TouchDesigner again
    n = len(rig.out.messages)
    rig.engine.command("auto_calibrate", (0,), rig.t)  # no change: nothing sent
    assert len(rig.out.messages) == n


def test_a_command_during_an_automatic_calibration_is_not_checked_against_the_stand():
    rig = Rig(auto(), head=VirtualHead(seed=8, worn=False, gyro_noise_dps=0.25))
    rig.run(15.0)
    rig.head.set_worn(True, rig.t)
    rig.run(0.3)
    rig.head.set_worn(False, rig.t)
    assert rig.state == State.CALIBRATING  # started by itself...
    rig.engine.command("recalibrate", (), rig.t)  # ...then asked for
    rig.run(8.0)
    assert rig.state == State.ACTIVE
