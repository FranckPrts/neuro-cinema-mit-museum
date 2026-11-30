"""/nc/gaze and /nc/cam/gaze: the wall faced, where across it, and the angle."""

import math
from pathlib import Path

import pytest
from helpers import RecordingOutput, Rig

from neurocinema.camera import CameraRelay
from neurocinema.config import Config
from neurocinema.engine import State, gaze_args, gaze_room
from neurocinema.room import WALL_INDEX, load_room, wall_gaze, walls, wrap_deg

ROOMS = Path(__file__).resolve().parents[1] / "config/rooms"


@pytest.fixture(params=["onx", "mit-museum"])
def room(request):
    return load_room(ROOMS / f"{request.param}.toml")


def test_straight_ahead_is_the_middle_of_the_front_wall(room):
    g = wall_gaze(room, 0.0)
    assert (g.wall, g.index, g.angle_deg) == ("front", 1, 0.0)
    assert g.x == pytest.approx(0.5)
    assert g.u_m == pytest.approx(room["room"]["width_m"] / 2)


@pytest.mark.parametrize("yaw, wall", [(-90, "left"), (90, "right"), (180, "back"), (-180, "back")])
def test_each_wall_has_its_index(room, yaw, wall):
    g = wall_gaze(room, yaw)
    assert (g.wall, g.index) == (wall, WALL_INDEX[wall])
    assert [n for n, _ in sorted(WALL_INDEX.items(), key=lambda kv: kv[1])] == ["left", "front", "right", "back"]


def test_x_runs_left_to_right_on_every_wall_as_the_head_turns_right(room):
    # Turning right sweeps each wall from its left edge to its right edge.
    last = None
    for yaw in range(-180, 181):
        g = wall_gaze(room, yaw + 0.5)
        if last is not None and g.wall == last.wall:
            assert g.x >= last.x
        last = g


def test_x_matches_where_the_ray_meets_the_wall(room):
    inset = room["screens"]["inset_m"]
    for yaw in (-120.0, -60.0, -20.0, 10.0, 45.0, 75.0, 150.0):
        g = wall_gaze(room, yaw)
        w = walls(room)[g.wall]
        x, z = (w["origin"][0] + g.u_m * w["u"][0], w["origin"][2] + g.u_m * w["u"][2])
        # The point lies on the gaze's bearing from the eye.
        assert math.degrees(math.atan2(x, -z)) == pytest.approx(yaw, abs=1e-6)
        assert g.x == pytest.approx((g.u_m - inset) / (w["width"] - 2 * inset))


def test_angle_is_the_yaw_wrapped():
    room = load_room(ROOMS / "mit-museum.toml")
    assert wall_gaze(room, 370.0).angle_deg == pytest.approx(10.0)
    assert wall_gaze(room, -200.0).angle_deg == pytest.approx(160.0)
    assert wall_gaze(room, 370.0) == wall_gaze(room, 10.0)
    assert wrap_deg(180.0) == -180.0


def test_x_is_clamped_to_the_screen():
    room = load_room(ROOMS / "mit-museum.toml")
    for yaw in range(-180, 180):
        assert 0.0 <= wall_gaze(room, yaw).x <= 1.0


def test_engine_sends_gaze_with_the_pose_while_tracking():
    rig = Rig(seed=4)
    rig.run(0.5)
    assert rig.out.last("/gaze") is None  # nothing before calibration
    rig.start_session()
    rig.head.look(yaw=-60, pitch=-20)  # left wall, looking down: still a wall
    rig.run(1.5)
    index, x, angle = rig.out.last("/gaze")
    yaw = rig.out.last("/pose")[0]
    assert index == WALL_INDEX["left"]
    assert angle == pytest.approx(yaw, abs=0.01)
    assert (index, x, angle) == gaze_args(rig.engine.room, rig.engine.fusion.yaw_deg)
    assert sum(a.endswith("/gaze") for _, a, _ in rig.out.messages) == \
        sum(a.endswith("/pose") for _, a, _ in rig.out.messages)


def test_engine_gaze_stops_with_tracking():
    rig = Rig(seed=5)
    rig.start_session()
    rig.run(0.5)
    rig.engine.command("idle", (), rig.t)
    assert rig.state == State.IDLE
    n = len([1 for _, a, _ in rig.out.messages if a.endswith("/gaze")])
    rig.run(1.0)
    assert len([1 for _, a, _ in rig.out.messages if a.endswith("/gaze")]) == n


def test_gaze_room_is_the_configured_room():
    cfg = Config()
    cfg.targets.room = "mit-museum"
    assert gaze_room(cfg.targets) == load_room(ROOMS / "mit-museum.toml")


def test_gaze_room_falls_back_to_the_default_room():
    cfg = Config()
    cfg.targets.room = "no-such-room"
    assert gaze_room(cfg.targets) == load_room(None)


def test_camera_relay_follows_each_pose_with_a_gaze():
    room = load_room(ROOMS / "mit-museum.toml")
    out = RecordingOutput()
    relay = CameraRelay(out, "/nc", 3.0, clock=lambda: 0.0, room=room)
    relay.receive("/nc/cam/pose", 60.0, 5.0, 0.0)
    relay.poll("choosing")
    sent = [(a, args) for _, a, args in out.messages]
    assert sent[-2:] == [("/nc/cam/pose", (60.0, 5.0, 0.0)), ("/nc/cam/gaze", gaze_args(room, 60.0))]
    assert sent[-1][1][0] == WALL_INDEX["right"]


def test_camera_relay_without_a_room_sends_no_gaze():
    out = RecordingOutput()
    relay = CameraRelay(out, "/nc", 3.0, clock=lambda: 0.0)
    relay.receive("/nc/cam/pose", 60.0, 5.0, 0.0)
    relay.poll("choosing")
    assert not [a for _, a, _ in out.messages if a.endswith("/gaze")]
