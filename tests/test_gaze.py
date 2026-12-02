"""/nc/aimTile + /nc/aimUv and /nc/cam/aimTile + /nc/cam/aimUv: the wall faced, and where on its screen."""

import math
from pathlib import Path

import pytest
from helpers import RecordingOutput, Rig

from neurocinema.camera import CameraRelay
from neurocinema.config import Config
from neurocinema.engine import State, aim_args, aim_room
from neurocinema.room import AIM_V_RANGE, WALL_INDEX, load_room, wall_aim, walls, wrap_deg

ROOMS = Path(__file__).resolve().parents[1] / "config/rooms"


@pytest.fixture(params=["onx", "mit-museum"])
def room(request):
    return load_room(ROOMS / f"{request.param}.toml")


def screen_v(room, height_m):
    i = room["screens"]["inset_m"]
    return (height_m - i) / (room["room"]["ceiling_m"] - 2 * i)


def test_straight_ahead_is_the_middle_screen_at_eye_height(room):
    a = wall_aim(room, 0.0, 0.0)
    assert (a.wall, a.tile) == ("front", 1)
    assert a.u == pytest.approx(0.5)
    assert a.v == pytest.approx(screen_v(room, room["room"]["eye_height_m"]))


@pytest.mark.parametrize("yaw, wall", [(-90, "left"), (90, "right"), (180, "back"), (-180, "back")])
def test_each_wall(room, yaw, wall):
    a = wall_aim(room, yaw)
    assert a.wall == wall
    assert a.tile == (-1 if wall == "back" else WALL_INDEX[wall])


def test_u_runs_left_to_right_on_every_wall_as_the_head_turns_right(room):
    last = None
    for yaw in range(-180, 181):
        a = wall_aim(room, yaw + 0.5)
        if last is not None and a.wall == last.wall:
            assert a.u >= last.u
        last = a


def test_u_and_v_are_metres_on_the_wall(room):
    inset = room["screens"]["inset_m"]
    eye = room["room"]["eye_height_m"]
    for yaw, pitch in ((-120.0, 10.0), (-60.0, -20.0), (-20.0, 5.0), (10.0, 30.0), (45.0, -5.0), (75.0, 0.0)):
        a = wall_aim(room, yaw, pitch)
        w = walls(room)[a.wall]
        u_m = inset + a.u * (w["width"] - 2 * inset)
        x, z = w["origin"][0] + u_m * w["u"][0], w["origin"][2] + u_m * w["u"][2]
        # The point lies on the gaze's bearing and elevation from the eye.
        assert math.degrees(math.atan2(x, -z)) == pytest.approx(yaw, abs=1e-6)
        y = inset + a.v * (w["height"] - 2 * inset)
        assert math.degrees(math.atan2(y - eye, math.hypot(x, z))) == pytest.approx(pitch, abs=1e-6)


def test_tile_is_set_only_on_a_screen():
    room = load_room(ROOMS / "mit-museum.toml")
    for yaw in range(-180, 180, 3):
        for pitch in range(-80, 81, 10):
            a = wall_aim(room, yaw, pitch)
            on = 0 <= a.u <= 1 and 0 <= a.v <= 1 and a.wall != "back"
            assert a.tile == (WALL_INDEX[a.wall] if on else -1)


def test_above_and_below_a_screen_keep_the_wall_and_leave_0_1():
    room = load_room(ROOMS / "mit-museum.toml")
    up, down = wall_aim(room, 0.0, 40.0), wall_aim(room, 0.0, -60.0)
    assert (up.wall, up.tile, up.u) == ("front", -1, pytest.approx(0.5))
    assert up.v > 1
    assert (down.wall, down.tile) == ("front", -1)
    assert down.v < 0


def test_v_is_clamped_near_straight_up_and_down():
    room = load_room(ROOMS / "mit-museum.toml")
    assert wall_aim(room, 0.0, 90.0).v == AIM_V_RANGE[1]
    assert wall_aim(room, 0.0, -90.0).v == AIM_V_RANGE[0]


def test_past_a_screen_edge_u_leaves_0_1():
    room = load_room(ROOMS / "mit-museum.toml")
    a = wall_aim(room, 30.5)  # just past the front screen's right edge, in the corner gap
    assert a.wall == "front" and a.tile == -1 and a.u > 1


def test_yaw_is_wrapped():
    room = load_room(ROOMS / "mit-museum.toml")
    assert wall_aim(room, 370.0, 5.0) == wall_aim(room, 10.0, 5.0)
    assert wrap_deg(180.0) == -180.0


def test_engine_sends_aim_with_the_pose_while_tracking():
    rig = Rig(seed=4)
    rig.run(0.5)
    assert rig.out.last("/aimUv") is None  # nothing before calibration
    assert rig.out.last("/aimTile") is None
    rig.start_session()
    rig.head.look(yaw=-60, pitch=-20)
    rig.run(1.5)
    (tile,) = rig.out.last("/aimTile")
    u, v = rig.out.last("/aimUv")
    assert tile == WALL_INDEX["left"]
    assert (tile, u, v) == pytest.approx(
        aim_args(rig.engine.room, rig.engine.fusion.yaw_deg, rig.engine.fusion.pitch_deg), abs=0.01)
    n_pose = sum(a.endswith("/pose") for _, a, _ in rig.out.messages)
    assert sum(a.endswith("/aimUv") for _, a, _ in rig.out.messages) == n_pose
    assert sum(a.endswith("/aimTile") for _, a, _ in rig.out.messages) == n_pose
    # Each /aimTile comes just before its /aimUv.
    addrs = [a for _, a, _ in rig.out.messages]
    assert all(addrs[i + 1].endswith("/aimUv") for i, a in enumerate(addrs) if a.endswith("/aimTile"))


def test_engine_aim_stops_with_tracking():
    rig = Rig(seed=5)
    rig.start_session()
    rig.run(0.5)
    rig.engine.command("idle", (), rig.t)
    assert rig.state == State.IDLE
    n = len([1 for _, a, _ in rig.out.messages if a.endswith(("/aimUv", "/aimTile"))])
    rig.run(1.0)
    assert len([1 for _, a, _ in rig.out.messages if a.endswith(("/aimUv", "/aimTile"))]) == n


def test_aim_room_is_the_configured_room():
    cfg = Config()
    cfg.targets.room = "mit-museum"
    assert aim_room(cfg.targets) == load_room(ROOMS / "mit-museum.toml")


def test_aim_room_falls_back_to_the_default_room():
    cfg = Config()
    cfg.targets.room = "no-such-room"
    assert aim_room(cfg.targets) == load_room(None)


def test_camera_relay_follows_each_pose_with_an_aim():
    room = load_room(ROOMS / "mit-museum.toml")
    out = RecordingOutput()
    relay = CameraRelay(out, "/nc", 3.0, clock=lambda: 0.0, room=room)
    relay.receive("/nc/cam/pose", 60.0, 5.0, 0.0)
    relay.poll("choosing")
    sent = [(a, args) for _, a, args in out.messages]
    tile, u, v = aim_args(room, 60.0, 5.0)
    assert sent[-3:] == [("/nc/cam/pose", (60.0, 5.0, 0.0)), ("/nc/cam/aimTile", (tile,)), ("/nc/cam/aimUv", (u, v))]
    assert tile == WALL_INDEX["right"]


def test_camera_relay_without_a_room_sends_no_aim():
    out = RecordingOutput()
    relay = CameraRelay(out, "/nc", 3.0, clock=lambda: 0.0)
    relay.receive("/nc/cam/pose", 60.0, 5.0, 0.0)
    relay.poll("choosing")
    assert not [a for _, a, _ in out.messages if a.endswith(("/aimUv", "/aimTile"))]


def test_pose_yaw_is_wrapped():
    rig = Rig(seed=6)
    rig.start_session()
    rig.head.look(yaw=170, pitch=0)
    rig.run(1.0)
    rig.head.look(yaw=200, pitch=0)  # past the back: wraps to about -160
    rig.run(1.5)
    yaw = rig.out.last("/pose")[0]
    assert -180.0 <= yaw < 180.0
    assert yaw == pytest.approx(wrap_deg(rig.engine.fusion.yaw_deg), abs=0.01)


def test_camera_relay_wraps_the_pose_yaw():
    room = load_room(ROOMS / "mit-museum.toml")
    out = RecordingOutput()
    relay = CameraRelay(out, "/nc", 3.0, clock=lambda: 0.0, room=room)
    relay.receive("/nc/cam/pose", 200.0, 5.0, 0.0)
    relay.poll("choosing")
    sent = [(a, args) for _, a, args in out.messages]
    tile, u, v = aim_args(room, -160.0, 5.0)
    assert sent[-3:] == [("/nc/cam/pose", (-160.0, 5.0, 0.0)), ("/nc/cam/aimTile", (tile,)), ("/nc/cam/aimUv", (u, v))]
