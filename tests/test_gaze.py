"""/nc/aimTile + /nc/aimUv: the wall faced, and where on the screens
(u across the three screens as one strip)."""

import math
from pathlib import Path

import pytest
from helpers import Rig

from neurocinema.config import Config
from neurocinema.engine import State, aim_args, aim_room
from neurocinema.room import (AIM_V_RANGE, STRIP_WALLS, WALL_INDEX, RoomError, hit, load_room, screen_gaps, screen_layout,
                              screen_rect, strip_u, strip_widths, wall_aim, walls, wrap_deg)

ROOMS = Path(__file__).resolve().parents[1] / "config/rooms"

# Projectors placed differently on each wall: every screen off-centre, with
# its own gaps; the middle screen gives only top and bottom (left and right
# fall back to inset_m).
OFF_CENTRE = """
[room]
width_m = 6.35
depth_m = 5.9436
ceiling_m = 3.048
eye_height_m = 1.6
visitor_inset_m = 0.6096

[screens]
walls = ["front", "left", "right"]
inset_m = 0.0366

[screens.left]
top_m = 0.4572
bottom_m = 0.1524
left_m = 0.254
right_m = 0.0762

[screens.middle]
top_m = 0.3048
bottom_m = 0.1016

[screens.right]
top_m = 0.2032
bottom_m = 0.0508
left_m = 0.0762
right_m = 0.3556
"""


@pytest.fixture(params=["onx", "mit-museum", "off-centre"])
def room(request, tmp_path):
    if request.param == "off-centre":
        path = tmp_path / "off-centre.toml"
        path.write_text(OFF_CENTRE)
        return load_room(path)
    return load_room(ROOMS / f"{request.param}.toml")


def screen_v(room, height_m, wall="front"):
    _, v0, _, sh = screen_rect(room, wall)
    return (height_m - v0) / sh


def test_straight_ahead_is_the_middle_screen_at_eye_height(room):
    a = wall_aim(room, 0.0, 0.0)
    assert (a.wall, a.tile) == ("front", 1)
    left, front, right = strip_widths(room)  # 0.5 when the side screens are the same width
    assert a.u == pytest.approx((left + front / 2) / (left + front + right))
    assert a.v == pytest.approx(screen_v(room, room["room"]["eye_height_m"]))


@pytest.mark.parametrize("yaw, wall", [(-90, "left"), (90, "right"), (180, "back"), (-180, "back")])
def test_each_wall(room, yaw, wall):
    a = wall_aim(room, yaw)
    assert a.wall == wall
    assert a.tile == (-1 if wall == "back" else WALL_INDEX[wall])


def strip_point(room, u):
    """The wall and metres along it for a strip u on a screen (the inverse of room.strip_u)."""
    widths = strip_widths(room)
    s = u * sum(widths)
    for wall, width in zip(STRIP_WALLS, widths):
        if s <= width + 1e-9:
            return wall, screen_rect(room, wall)[0] + s
        s -= width
    raise AssertionError(f"u {u} is past the strip")


def test_u_runs_left_to_right_across_all_screens_flipping_once_behind(room):
    us = [wall_aim(room, yaw + 0.5).u for yaw in range(-180, 180)]
    drops = [k for k in range(1, len(us)) if us[k] < us[k - 1]]
    assert drops == []  # from just right of straight back (-179.5) round to just left of it (179.5)
    assert us[0] < 0 and us[-1] > 1
    # Straight behind, the end of the right side meets the start of the left one.
    assert wall_aim(room, 179.9).u > 1 > 0 > wall_aim(room, -179.9).u


def test_u_is_0_and_1_at_the_strip_ends_and_holds_across_corner_gaps(room):
    left, front, right = strip_widths(room)
    total = left + front + right
    w = walls(room)
    g = {wall: screen_gaps(room, wall) for wall in STRIP_WALLS}
    assert strip_u(room, "left", g["left"]["left_m"]) == pytest.approx(0.0)
    assert strip_u(room, "right", w["right"]["width"] - g["right"]["right_m"]) == pytest.approx(1.0)
    # Both sides of the left|front corner, gap included, give the join.
    for wall, m in (("left", w["left"]["width"] - g["left"]["right_m"]), ("left", w["left"]["width"]),
                    ("front", 0.0), ("front", g["front"]["left_m"])):
        assert strip_u(room, wall, m) == pytest.approx(left / total)
    for wall, m in (("front", w["front"]["width"] - g["front"]["right_m"]), ("front", w["front"]["width"]),
                    ("right", 0.0), ("right", g["right"]["left_m"])):
        assert strip_u(room, wall, m) == pytest.approx((left + front) / total)


def test_each_screen_takes_its_share_of_the_strip_by_width(room):
    left, front, right = strip_widths(room)
    total = left + front + right
    lay = screen_layout(room)
    for col, wall, lo in (("left", "left", 0.0), ("middle", "front", left), ("right", "right", left + front)):
        width = dict(zip(STRIP_WALLS, (left, front, right)))[wall]
        a = wall_aim(room, lay.centre[col])
        assert a.tile == WALL_INDEX[wall]
        assert a.u == pytest.approx((lo + width / 2) / total, abs=1e-6)


def test_u_and_v_are_metres_on_the_screens(room):
    eye = room["room"]["eye_height_m"]
    for yaw, pitch in ((-95.0, 10.0), (-60.0, -20.0), (-20.0, 5.0), (10.0, 30.0), (45.0, -5.0), (75.0, 0.0)):
        a = wall_aim(room, yaw, pitch)
        wall, u_m = strip_point(room, a.u)
        assert wall == a.wall
        w = walls(room)[wall]
        x, z = w["origin"][0] + u_m * w["u"][0], w["origin"][2] + u_m * w["u"][2]
        # The point lies on the gaze's bearing and elevation from the eye.
        assert math.degrees(math.atan2(x, -z)) == pytest.approx(yaw, abs=1e-6)
        _, v0, _, sh = screen_rect(room, wall)
        y = v0 + a.v * sh
        assert math.degrees(math.atan2(y - eye, math.hypot(x, z))) == pytest.approx(pitch, abs=1e-6)


def test_tile_is_set_only_on_a_screen():
    room = load_room(ROOMS / "mit-museum.toml")
    for yaw in range(-180, 180, 3):
        for pitch in range(-80, 81, 10):
            a = wall_aim(room, yaw, pitch)
            su = hit(room, wrap_deg(yaw), 0.0)["su"]
            on = 0 <= su <= 1 and 0 <= a.v <= 1 and a.wall != "back"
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


def test_in_a_corner_gap_tile_is_off_and_u_holds_at_the_join():
    room = load_room(ROOMS / "mit-museum.toml")
    left, front, right = strip_widths(room)
    a = wall_aim(room, 30.5)  # just past the front screen's right edge, in the corner gap
    assert a.wall == "front" and a.tile == -1
    assert a.u == pytest.approx((left + front) / (left + front + right))


def test_yaw_is_wrapped():
    room = load_room(ROOMS / "mit-museum.toml")
    assert wall_aim(room, 370.0, 5.0) == wall_aim(room, 10.0, 5.0)
    assert wrap_deg(180.0) == -180.0


def test_engine_sends_aim_with_the_pose_while_tracking():
    rig = Rig(seed=4)
    rig.run(0.5)
    assert rig.state != State.ACTIVE
    _yaw, pitch, roll = rig.out.last("/pose")  # streams before calibration: yaw from wherever it connected
    assert (pitch, roll) == (0.0, 0.0)  # no "up" before calibration
    assert rig.out.last("/aimTile") is not None and rig.out.last("/aimUv") is not None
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


def test_engine_pose_and_aim_carry_on_after_tracking():
    rig = Rig(seed=5)
    rig.start_session()
    rig.run(0.5)
    rig.engine.command("idle", (), rig.t)
    assert rig.state == State.IDLE
    n = len([1 for _, a, _ in rig.out.messages if a.endswith(("/pose", "/aimUv", "/aimTile"))])
    rig.run(1.0)
    assert len([1 for _, a, _ in rig.out.messages if a.endswith(("/pose", "/aimUv", "/aimTile"))]) > n


def test_engine_pose_rests_when_disconnected():
    """0.22.0: no frozen last frame and no 30 Hz stream, a resting pose with each snapshot."""
    rig = Rig(seed=6)
    rig.start_session()
    rig.engine.on_connection(False, rig.t)
    assert rig.state == State.DISCONNECTED
    n = len(rig.out.messages)
    for k in range(1, 31):  # 3 s of ticks at 10 Hz
        rig.engine.tick(rig.t + k / 10)
    poses = [args for _, a, args in rig.out.messages[n:] if a.endswith("/pose")]
    assert poses and all(p == (0.0, 0.0, 0.0) for p in poses)
    assert len(poses) <= 4  # the 1 Hz snapshot, not the pose rate


def test_aim_room_is_the_configured_room():
    cfg = Config()
    cfg.targets.room = "mit-museum"
    assert aim_room(cfg.targets) == load_room(ROOMS / "mit-museum.toml")


def test_aim_room_falls_back_to_the_default_room():
    cfg = Config()
    cfg.targets.room = "no-such-room"
    assert aim_room(cfg.targets) == load_room(None)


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


# --- per-screen gaps (off-centre projections) --------------------------------

def _off_centre(tmp_path, text=OFF_CENTRE):
    path = tmp_path / "room.toml"
    path.write_text(text)
    return load_room(path)


def test_missing_gaps_fall_back_to_inset(tmp_path):
    room = _off_centre(tmp_path)
    i = room["screens"]["inset_m"]
    assert screen_gaps(room, "front") == {"top_m": 0.3048, "bottom_m": 0.1016, "left_m": i, "right_m": i}
    assert screen_gaps(room, "back") == {k: i for k in ("top_m", "bottom_m", "left_m", "right_m")}
    # A room file with no per-screen tables is unchanged: every gap is inset_m.
    mit = load_room(ROOMS / "mit-museum.toml")
    assert set(screen_gaps(mit, "left").values()) == {mit["screens"]["inset_m"]}


def test_screen_centres_follow_the_gaps(tmp_path):
    room = _off_centre(tmp_path)
    lay = screen_layout(room)
    assert lay.centre["middle"] == pytest.approx(0.0)  # left and right gaps equal (both inset_m)
    for col, wall in (("left", "left"), ("right", "right")):
        u0, _, sw, _ = screen_rect(room, wall)
        h = hit(room, lay.centre[col])
        assert h["surface"] == wall and h["u"] == pytest.approx(u0 + sw / 2)
        assert h["su"] == pytest.approx(0.5)
    # The left screen's bigger gap is on the back-wall side: its centre turns
    # towards the front, past where a centred screen would be.
    centred = load_room(None)
    centred["room"].update(room["room"])
    assert lay.centre["left"] > screen_layout(centred).centre["left"]


def test_on_screen_uses_each_screens_own_edges(tmp_path):
    room = _off_centre(tmp_path)
    eye = room["room"]["eye_height_m"]
    for wall in STRIP_WALLS:
        _, v0, _, sh = screen_rect(room, wall)
        yaw = {"left": -90.0, "front": 0.0, "right": 90.0}[wall]
        d = hit(room, yaw)["distance"]
        for height, inside in ((v0 + 0.01, True), (v0 - 0.01, False), (v0 + sh - 0.01, True), (v0 + sh + 0.01, False)):
            pitch = math.degrees(math.atan2(height - eye, d))
            assert hit(room, yaw, pitch)["on_screen"] is inside, (wall, height)
            assert (wall_aim(room, yaw, pitch).tile != -1) is inside, (wall, height)


@pytest.mark.parametrize("extra, match", [
    ("[screens.left]\nleft = 0.1\n", "unknown key 'screens.left.left'"),
    ("[screens.left]\ntop_m = -0.1\n", "non-negative"),
    ("[screens.right]\nleft_m = 3.1\nright_m = 3.1\n", "right screen's gaps leave no screen"),
    ("[screens.middle]\ntop_m = 2.0\nbottom_m = 1.1\n", "middle screen's gaps leave no screen"),
    ("[screens.back]\ntop_m = 0.1\n", "unknown key 'screens.back'"),
])
def test_bad_gaps_are_rejected(tmp_path, extra, match):
    path = tmp_path / "room.toml"
    path.write_text("[room]\nwidth_m = 6.0\n" + extra)
    with pytest.raises(RoomError, match=match):
        load_room(path)
