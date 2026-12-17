import importlib.util
import json

import numpy as np
import pytest

from neurocinema.config import Config
from neurocinema.engine import State, aim_args
from neurocinema.sim.head import VirtualHead

from helpers import Rig


def split() -> Config:
    """The parked top / bottom split: six targets."""
    cfg = Config()
    cfg.targets.areas = "split"
    return cfg


def test_full_flow_aims_at_a_whole_column_by_default():
    rig = Rig()
    rig.start_session()
    assert rig.out.events("calibrated")

    rig.head.look(yaw=-40, pitch=12)
    rig.run(1.5)
    assert rig.out.last("/state/target")[0] == "0"
    rig.head.look(pitch=-12)  # down the same screen: same target
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "0"
    assert rig.out.last("/progress/dwell") == (1.0,)  # held at 1 while on the target
    assert rig.out.last("/aimTile") == (0,)
    assert rig.state == State.ACTIVE
    assert not rig.out.last("/state/selected")  # the engine never selects


def test_full_flow_aims_at_left_top_with_the_split():
    rig = Rig(split())
    rig.start_session()
    assert rig.out.events("calibrated")

    rig.head.look(yaw=-40, pitch=12)
    rig.run(1.5)
    assert rig.out.last("/state/target") == ("0.0",)
    assert rig.out.last("/progress/dwell") == (1.0,)


def test_aims_at_the_bottom_of_the_right_screen_with_the_split():
    rig = Rig(split(), seed=1)
    rig.start_session()
    rig.head.look(yaw=40, pitch=-8)
    rig.run(1.5)
    assert rig.out.last("/state/target") == ("2.1",)


def test_reset_command_clears_yaw_drift():
    rig = Rig(seed=2)
    rig.start_session()
    rig.engine.fusion.yaw_deg += 30  # simulate a large accumulated drift
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "2"  # wrong: visitor faces middle
    rig.engine.command("reset", (), rig.t)
    assert rig.out.events("reset")
    assert rig.state == State.ACTIVE
    assert abs(rig.engine.fusion.yaw_deg) < 3
    rig.head.look(pitch=8)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"


def test_head_movements_neither_select_nor_reset():
    # Nods and shakes are plain head movement now: no gesture, no state change.
    # A shake faster than the gyro range (245 deg/s) leaves yaw error behind,
    # which only /cmd/reset or a calibration clears.
    rig = Rig(seed=7)
    rig.start_session()
    rig.head.look(yaw=-40, pitch=10)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.run(1.0)
    rig.head.look(yaw=0, pitch=8)
    rig.run(1.5)
    rig.head.shake(rig.t, amplitude_deg=28)
    rig.run(3.0)
    assert rig.engine.fusion.clipped_samples > 10
    assert rig.state == State.ACTIVE
    assert not [n for n, *_ in rig.out.events() if n in ("nod", "shake", "selected", "nod_ignored", "reset")]
    assert not rig.out.last("/state/selected")
    states = [args[0] for _, a, args in rig.out.messages if a == "/nc/state"]
    assert set(states) <= {"idle", "in_hands", "calibrating", "active"}
    rig.engine.command("reset", (), rig.t)
    rig.run(1.0)
    assert rig.out.last("/state/target")[0] == "1"


def test_looking_around_never_selects():
    rig = Rig(seed=6)
    rig.start_session()
    for yaw, pitch in [(-40, 10), (0, -10), (40, 10), (40, -10), (0, 10), (-40, -10)] * 3:
        rig.head.look(yaw=yaw, pitch=pitch)
        rig.run(1.2)
    assert not rig.out.events("selected")
    assert not rig.out.last("/state/selected")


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


def test_pose_and_aim_go_out_from_boot_before_any_headset():
    rig = Rig()
    rig.streaming = False
    rig.run(0.1)  # first tick: snapshot, no headset yet
    assert rig.state == State.DISCONNECTED
    assert rig.out.last("/pose") == (0.0, 0.0, 0.0)
    tile, u, v = aim_args(rig.engine.room, 0.0, 0.0)  # straight ahead: the middle screen
    assert rig.out.last("/aimTile") == (tile,)
    assert rig.out.last("/aimUv") == (u, v)
    n = sum(a.endswith("/pose") for _, a, _ in rig.out.messages)
    rig.run(2.0)
    assert sum(a.endswith("/pose") for _, a, _ in rig.out.messages) > n  # repeated with the 1 Hz snapshot


def test_pose_goes_to_rest_when_the_headset_drops():
    rig = Rig(seed=7)
    rig.start_session()
    rig.run(1.0)
    assert rig.out.last("/pose") != (0.0, 0.0, 0.0)
    rig.drop()
    assert rig.out.last("/pose") == (0.0, 0.0, 0.0)  # at once, not the visitor's last frame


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
    rig.head.look(yaw=0, pitch=0)
    rig.run(1.5)
    rig.engine.fusion.yaw_deg += 30
    rig.engine.command("reset", (), rig.t)
    assert rig.out.events("reset")
    assert abs(rig.engine.fusion.yaw_deg) < 3


def test_calibration_is_reported_on_the_status_page_not_over_osc():
    rig = Rig(complementary(), seed=8)
    rig.run(0.5)
    imu = rig.engine.status(rig.t)["calibration"]["imu"]
    assert (imu["backend"], imu["bias_source"], imu["since_s"]) == ("complementary", "none", -1.0)
    rig.start_session()
    imu = rig.engine.status(rig.t)["calibration"]["imu"]
    assert imu["bias_source"] in ("idle", "worn") and 0.5 < imu["bias_dps"] < 3
    assert 0 <= imu["since_s"] < 1 and imu["yaw_corrected_deg"] == 0 and imu["clipped"] == 0
    rig.head.look(yaw=40, pitch=10)
    rig.run(1.5)
    rig.engine.fusion.yaw_deg += 6  # drift
    rig.engine.command("reset", (), rig.t)
    rig.run(1.0)
    assert rig.engine.status(rig.t)["calibration"]["imu"]["yaw_corrected_deg"] > 1
    room = rig.engine.status(rig.t)["calibration"]["room"]
    assert room["from_room"] is True and len(room["centres"]) == 3 and len(room["bounds"]) == 4
    sent = {a for _, a, _ in rig.out.messages}
    assert not sent & {"/nc/calib/imu", "/nc/calib/room", "/nc/setup", "/nc/auto_calibrate"}  # removed in 0.22.0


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
    assert ("/nc/state/target", ("-1",)) in sent
    setup = rig.engine.status(rig.t)["calibration"]["setup"]
    assert setup["name"] == "narrow-centre" and setup["ranges"]["middle"] == [-18, 18] and setup["areas"] == "full"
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
    assert rig.engine.status(rig.t)["calibration"]["setup"]["ranges"]["left"] == [-60, -8]
    assert set(rig.engine.setups) == {"room", "x", "y"}
    f.write_text("[x]\nleft = 3\n")  # broken: keep what we have
    rig.engine.command("setup", (), rig.t)
    assert rig.engine.targets.setup.ranges["middle"] == (-10, 10)


def test_status_carries_the_setup():
    rig = Rig(seed=14)
    rig.run(1.2)
    setup = rig.engine.status(rig.t)["calibration"]["setup"]
    assert setup["name"] == "room" and setup["areas"] == "full"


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

    assert burst((-40, 12), (-40, -12)) == [("0.1",)]  # not left top first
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
    assert rig.engine.status(rig.t)["calibration"]["setup"]["areas"] == "split"


def test_state_target_carries_only_the_surface():
    rig = Rig(seed=31)
    rig.start_session()
    rig.head.look(yaw=-40, pitch=5)
    rig.run(1.5)
    assert rig.out.last("/state/target") == ("0",)  # no age: the engine does not select
    rig.head.look(yaw=0)
    rig.run(1.0)
    assert rig.out.last("/state/target") == ("1",)
    rig.engine.command("idle", (), rig.t)
    assert rig.out.last("/state/target") == ("-1",)


def test_every_progress_is_sent_all_the_time():
    rig = Rig(seed=33)
    rig.run(0.5)  # disconnected or idle: all zero, still sent
    names = ("calibration", "dwell", "putdown")
    assert all(rig.out.last(f"/progress/{n}") == (0.0,) for n in names)
    counts = {n: sum(a.endswith(f"/progress/{n}") for _, a, _ in rig.out.messages) for n in names}
    assert len(set(counts.values())) == 1 and counts["dwell"] > 5
    sent = {a.rsplit("/", 1)[-1] for _, a, _ in rig.out.messages if "/progress/" in a}
    assert sent == set(names)  # no /progress/hold or /progress/recentre any more


def test_progress_follows_each_transition():
    rig = Rig(seed=34)
    rig.start_session()
    seen = [args[0] for _, a, args in rig.out.messages if a.endswith("/progress/calibration")]
    assert max(seen) > 0.9 and rig.out.last("/progress/calibration") == (0.0,)  # back to 0 once active
    rig.head.look(yaw=40, pitch=5)
    n = len(rig.out.messages)
    rig.run(2.0)
    dwell = [args[0] for _, a, args in rig.out.messages[n:] if a.endswith("/progress/dwell")]
    assert any(0 < d < 1 for d in dwell)  # rises over min_dwell_s (1 s)...
    assert rig.out.last("/progress/dwell") == (1.0,)  # ...and is held at 1 while facing it
    rig.head.nod(rig.t)  # head movement on the same screen does not restart it
    rig.run(1.0)
    assert rig.out.last("/progress/dwell") == (1.0,)
    rig.head.look(yaw=-40)
    rig.run(0.3)
    assert rig.out.last("/progress/dwell")[0] < 1  # a new target starts again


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


def test_staff_choosing_the_same_headset_again_waits_for_the_stand(tmp_path):
    """Stop using headset, then Use this headset on the same letter: a full swap
    (lift, then the stand), unlike a dropout reconnect (seen 2026-12-17 11:32)."""
    rig = _confirmed_by_lifting(tmp_path)
    rig.head.set_worn(False, rig.t)
    rig.run(rig.cfg.imu.spread_window_s + rig.cfg.imu.idle_bias_min_s + 3.0)
    assert not rig.engine.status(rig.t)["awaiting_stand"]
    rig.drop()
    rig.staff_swap = True  # the manager confirmed the staff lift
    rig.head.set_worn(True, rig.t)
    rig.streaming = True
    rig.run(0.5)
    assert rig.state == State.IDLE
    assert rig.engine.status(rig.t)["awaiting_stand"]
    rig.head.set_worn(False, rig.t)
    rig.run(rig.cfg.imu.spread_window_s + rig.cfg.interaction.swap_stand_s + 2.0)
    assert not rig.engine.status(rig.t)["awaiting_stand"]


def test_the_stand_wait_is_a_setting(tmp_path):
    rig = _confirmed_by_lifting(tmp_path)
    rig.cfg.interaction.swap_stand_s = 8.0
    assert rig.engine.status(rig.t)["swap_stand_needed_s"] == 8.0
    rig.head.set_worn(False, rig.t)
    rig.run(rig.cfg.imu.spread_window_s + 6.0)
    assert rig.engine.status(rig.t)["awaiting_stand"]  # 5 s would have been enough before
    rig.run(4.0)
    assert not rig.engine.status(rig.t)["awaiting_stand"]
    rig.cfg.interaction.swap_stand_s = 1.0  # never below what the idle bias needs
    assert rig.engine.swap_stand_needed_s() == rig.cfg.imu.idle_bias_min_s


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
    ended = rig.engine.sessions_ended
    rig.engine.command("handover", (), rig.t)
    assert rig.state == State.IN_HANDS
    assert rig.engine.sessions_ended == ended + 1
    assert rig.out.last("/state") == ("in_hands",)
    assert rig.out.last("/state/target") == ("-1",)
    n_pose = sum(a.endswith("/pose") for _, a, _ in rig.out.messages)
    rig.head.shake(rig.t)  # visitors handling it: no target in in_hands, but the pose still streams
    rig.run(2.0)
    assert rig.state == State.IN_HANDS
    assert rig.out.last("/state/target") == ("-1",)
    assert sum(a.endswith("/pose") for _, a, _ in rig.out.messages) > n_pose  # streams in every state
    rig.calibrate()
    assert rig.state == State.ACTIVE


def test_recalibrate_from_active_ends_the_session():
    # TouchDesigner may start the next visitor with a calibration straight
    # from active, without a handover first.
    rig = Rig(seed=42)
    rig.start_session()
    rig.head.look(yaw=40, pitch=5)
    rig.run(1.5)
    assert rig.out.last("/state/target") == ("2",)
    ended = rig.engine.sessions_ended
    rig.calibrate()  # the next visitor, already wearing it, looks ahead and keeps still
    assert rig.engine.sessions_ended == ended + 1
    assert ("/nc/state/target", ("-1",)) in [(a, args) for _, a, args in rig.out.messages]
    assert rig.state == State.ACTIVE
    assert rig.engine.sessions_ended == ended + 1  # calibrating -> active ends nothing


def test_a_calibration_from_in_hands_does_not_end_another_session():
    rig = Rig(seed=48)
    rig.start_session()
    ended = rig.engine.sessions_ended
    rig.engine.command("handover", (), rig.t)
    rig.engine.command("recalibrate", (), rig.t)  # in_hands -> calibrating: same handover
    assert rig.state == State.CALIBRATING
    assert rig.engine.sessions_ended == ended + 1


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


def test_there_is_no_selected_or_resetting_state():
    rig = Rig(seed=47)
    rig.start_session()
    rig.head.look(yaw=0, pitch=5)
    rig.run(1.5)
    rig.head.nod(rig.t)
    rig.head.shake(rig.t + 1.0)
    rig.run(3.0)
    states = {args[0] for _, a, args in rig.out.messages if a.endswith("/nc/state")}
    assert states <= {s.value for s in State}
    assert {s.value for s in State} == {"disconnected", "idle", "in_hands", "calibrating", "active"}
    assert not any(a.endswith("/progress/hold") for _, a, _ in rig.out.messages)


def test_the_calibration_mode_switches_while_running():
    rig = Rig(seed=48)
    rig.run(1.2)
    assert rig.engine.status(rig.t)["auto_calibrate"] is False
    rig.head.set_worn(False, rig.t)
    rig.run(0.2)
    rig.head.set_worn(True, rig.t)
    rig.run(1.6)
    assert rig.state == State.IN_HANDS
    rig.engine.command("auto_calibrate", (1,), rig.t)  # switched on while in hands: calibrates now
    assert rig.state == State.CALIBRATING
    assert rig.engine.status(rig.t)["auto_calibrate"] is True
    rig.run(5.0)
    assert rig.state == State.ACTIVE
    for bad in ((), ("maybe",)):
        rig.engine.command("auto_calibrate", bad, rig.t)
        assert rig.engine.auto_calibrate
    rig.engine.command("auto_calibrate", ("off",), rig.t)
    assert not rig.engine.auto_calibrate
    assert rig.out.last("/auto_calibrate") is None  # no OSC echo since 0.22.0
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
