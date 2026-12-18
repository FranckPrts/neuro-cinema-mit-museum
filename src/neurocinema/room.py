"""Room and screen geometry: config/rooms/<room>.toml, the one description of the room.

Used by the engine (screen angles for the targets), the viewer (drawing and
gaze projection) and the camera bench. Standard library only.
[targets] room in the config picks the file ("onx", "mit-museum"); missing
keys keep the defaults (the ONX room).

Room frame: metres, y up, origin on the floor under the visitor's eyes,
x = visitor's right, -z = straight ahead (yaw 0). Engine convention:
+yaw = right, +pitch = up.

Each wall has a 2D frame as seen from inside the room, facing it:
u runs left to right from the wall's bottom-left corner, v runs up from the floor.

Each screen sits inside its wall with four gaps (top, bottom, left, right as
seen facing it), from [screens.left], [screens.middle] and [screens.right];
a gap a file leaves out is screens.inset_m (the same on every edge, so the
screen is centred on its wall).
"""

from __future__ import annotations

import copy
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULTS: dict = {
    "room": {
        "width_m": 20 * 0.3048,
        "depth_m": 20 * 0.3048,
        "ceiling_m": 10 * 0.3048,      # unconfirmed
        "eye_height_m": 1.6,           # unconfirmed
        "visitor_inset_m": 2 * 0.3048,
    },
    "screens": {
        "walls": ["front", "left", "right"],  # unconfirmed
        "inset_m": 1.44 * 0.0254,     # every gap not given per screen below
        # Per-screen gaps (m) from the projection's edge to the wall's edge, as
        # seen facing that screen: top_m, bottom_m, left_m, right_m.
        "left": {},
        "middle": {},
        "right": {},
    },
    "gaze": {"cone_deg": 5.0},
    # Selection setup this room starts with when [targets] setup is empty:
    # "room" (the screens' edges), a name from selection_setups.toml, or ""
    # (the built-in one). Every setup stays switchable at runtime.
    "selection": {"setup": ""},
}

WALL_NAMES = ("front", "right", "back", "left")
SCREEN_OF_WALL = {"left": "left", "front": "middle", "right": "right"}
GAP_KEYS = ("top_m", "bottom_m", "left_m", "right_m")


class RoomError(ValueError):
    pass


def load_room(path: Path | None) -> dict:
    """Defaults, overlaid with the file if it exists. Unknown keys are errors."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is None or not Path(path).exists():
        return cfg
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise RoomError(f"{path}: {e}") from e
    for section, values in data.items():
        if section not in cfg or not isinstance(values, dict):
            raise RoomError(f"{path}: unknown section [{section}]")
        for key, value in values.items():
            if key not in cfg[section]:
                raise RoomError(f"{path}: unknown key '{section}.{key}'")
            default = cfg[section][key]
            if isinstance(default, dict):  # [screens.left] etc.: a screen's gaps
                if not isinstance(value, dict):
                    raise RoomError(f"{path}: [{section}.{key}] must be a table of {', '.join(GAP_KEYS)}")
                for gap, g in value.items():
                    if gap not in GAP_KEYS:
                        raise RoomError(f"{path}: unknown key '{section}.{key}.{gap}' (known: {', '.join(GAP_KEYS)})")
                    if not isinstance(g, (int, float)) or isinstance(g, bool) or g < 0:
                        raise RoomError(f"{path}: {section}.{key}.{gap} must be a non-negative number")
                cfg[section][key] = {gap: float(g) for gap, g in value.items()}
                continue
            if isinstance(default, str):
                if not isinstance(value, str):
                    raise RoomError(f"{path}: {section}.{key} must be a string")
            elif isinstance(default, list):
                if not isinstance(value, list) or any(v not in WALL_NAMES for v in value):
                    raise RoomError(f"{path}: {section}.{key} must be a list of {WALL_NAMES}")
            elif not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                raise RoomError(f"{path}: {section}.{key} must be a non-negative number")
            cfg[section][key] = (value if isinstance(default, str)
                                 else list(value) if isinstance(default, list) else float(value))
    for wall, screen in SCREEN_OF_WALL.items():
        g, w = screen_gaps(cfg, wall), walls(cfg)[wall]
        if g["left_m"] + g["right_m"] >= w["width"] or g["top_m"] + g["bottom_m"] >= w["height"]:
            raise RoomError(f"{path}: the {screen} screen's gaps leave no screen "
                            f"(left + right must be under {w['width']:.3f} m, top + bottom under {w['height']:.3f} m)")
    return cfg


def walls(cfg: dict) -> dict[str, dict]:
    """Each wall: plane origin (bottom-left), u axis, inward normal, width, height (room frame)."""
    r = cfg["room"]
    hw, front, back, h = r["width_m"] / 2, -(r["depth_m"] - r["visitor_inset_m"]), r["visitor_inset_m"], r["ceiling_m"]
    return {
        "front": {"origin": (-hw, 0.0, front), "u": (1.0, 0.0, 0.0), "normal": (0.0, 0.0, 1.0), "width": r["width_m"], "height": h},
        "right": {"origin": (hw, 0.0, front), "u": (0.0, 0.0, 1.0), "normal": (-1.0, 0.0, 0.0), "width": r["depth_m"], "height": h},
        "back": {"origin": (hw, 0.0, back), "u": (-1.0, 0.0, 0.0), "normal": (0.0, 0.0, -1.0), "width": r["width_m"], "height": h},
        "left": {"origin": (-hw, 0.0, back), "u": (0.0, 0.0, -1.0), "normal": (1.0, 0.0, 0.0), "width": r["depth_m"], "height": h},
    }


def screen_gaps(cfg: dict, wall: str) -> dict[str, float]:
    """Gaps (m) around the screen on `wall`, as seen facing it: top_m, bottom_m, left_m, right_m.

    From the screen's [screens.<left|middle|right>] table; any gap it leaves
    out (and every gap of the bare back wall) is screens.inset_m.
    """
    s = cfg["screens"]
    own = s.get(SCREEN_OF_WALL.get(wall, ""), {}) or {}
    return {k: float(own.get(k, s["inset_m"])) for k in GAP_KEYS}


def screen_rect(cfg: dict, wall: str) -> tuple[float, float, float, float]:
    """The screen on `wall` in the wall's frame: (u0, v0, width, height), metres."""
    g, w = screen_gaps(cfg, wall), walls(cfg)[wall]
    return (g["left_m"], g["bottom_m"], w["width"] - g["left_m"] - g["right_m"],
            w["height"] - g["top_m"] - g["bottom_m"])


def gaze_dir(yaw_deg: float, pitch_deg: float) -> tuple[float, float, float]:
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return (math.cos(p) * math.sin(y), math.sin(p), -math.cos(p) * math.cos(y))


def hit(cfg: dict, yaw_deg: float, pitch_deg: float = 0.0) -> dict:
    """Where the gaze ray from the eye meets the room (first surface)."""
    r, s = cfg["room"], cfg["screens"]
    eye = (0.0, r["eye_height_m"], 0.0)
    d = gaze_dir(yaw_deg, pitch_deg)
    best: tuple[float, str] | None = None
    for name, w in walls(cfg).items():
        n = w["normal"]
        denom = sum(a * b for a, b in zip(d, n))
        if denom < -1e-9:
            t = sum((o - e) * k for o, e, k in zip(w["origin"], eye, n)) / denom
            if t > 0 and (best is None or t < best[0]):
                best = (t, name)
    if d[1] < -1e-9:
        t = -eye[1] / d[1]
        if best is None or t < best[0]:
            best = (t, "floor")
    elif d[1] > 1e-9:
        t = (r["ceiling_m"] - eye[1]) / d[1]
        if best is None or t < best[0]:
            best = (t, "ceiling")
    t, name = best  # a closed box always gives a hit
    p = tuple(e + t * k for e, k in zip(eye, d))
    out = {"surface": name, "point": p, "distance": t, "yaw_deg": yaw_deg, "pitch_deg": pitch_deg,
           "on_screen": False}
    if name in ("floor", "ceiling"):
        return out
    w = walls(cfg)[name]
    u = sum((a - o) * k for a, o, k in zip(p, w["origin"], w["u"]))
    v = p[1]
    u0, v0, sw, sh = screen_rect(cfg, name)
    out.update(u=u, v=v, su=(u - u0) / sw, sv=(v - v0) / sh)
    out["on_screen"] = name in s["walls"] and 0 <= out["su"] <= 1 and 0 <= out["sv"] <= 1
    return out


# Index of each wall: left to right as the visitor turns from the left screen
# to the right one, then the (bare) back wall. /nc/aimTile is 0..2.
WALL_INDEX = {"left": 0, "front": 1, "right": 2, "back": 3}

# /nc/aimUv v grows without bound as the pitch nears +-90 deg.
AIM_V_RANGE = (-2.0, 3.0)
_MAX_PITCH_DEG = 89.9


def wrap_deg(a: float) -> float:
    """An angle in [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class WallAim:
    """Where the gaze falls on the wall it faces (what /nc/aimTile and /nc/aimUv send).

    The gaze ray (yaw and pitch, from the eyes) meets the wall the yaw faces;
    floor and ceiling are ignored (the wall is taken as an infinite plane), so
    the gaze always belongs to a wall.

    u: across the three screens as one strip (see strip_u): 0 = the left
    screen's left end, 1 = the right screen's right end, in metres along the
    screens / their summed width. It does not restart from one screen to the
    next; past the strip's ends it carries on along the walls (back wall
    included), flipping from > 1 to < 0 behind the visitor (yaw 180).
    v: metres above the screen's bottom edge / screen height, clamped to
    AIM_V_RANGE (each screen's own bottom and height, from its gaps).
    Neither is linear in degrees.
    tile: WALL_INDEX of the wall when the gaze is on its screen, else -1 (above
    or below a screen, in a corner gap, on the back wall).
    """

    wall: str
    tile: int
    u: float
    v: float


STRIP_WALLS = ("left", "front", "right")  # the screens, left to right: /nc/aimUv u runs across them


def strip_widths(cfg: dict) -> tuple[float, float, float]:
    """Screen widths (m) on the left, front and right walls, in strip order."""
    return tuple(screen_rect(cfg, name)[2] for name in STRIP_WALLS)


def strip_u(cfg: dict, wall: str, wall_u_m: float) -> float:
    """/nc/aimUv u for a point `wall_u_m` metres along `wall`'s u axis.

    The left, front and right screens join into one strip, 0..1 from the left
    screen's left end to the right screen's right end, each screen taking its
    share by width. The corner gaps between screens are left out (u holds at
    the join while the gaze crosses one). Past the strip's ends, u carries on
    in metres along the walls and around the back wall, meeting at its middle
    (behind the visitor): < 0 on the left side, > 1 on the right.
    """
    left, front, right = strip_widths(cfg)
    total = left + front + right
    if wall == "left":      # runs back -> front: towards the strip's start, u < 0
        s = min(wall_u_m - screen_gaps(cfg, "left")["left_m"], left)
    elif wall == "front":
        s = left + min(max(wall_u_m - screen_gaps(cfg, "front")["left_m"], 0.0), front)
    elif wall == "right":   # runs front -> back: past the strip's end, u > 1
        s = left + front + max(wall_u_m - screen_gaps(cfg, "right")["left_m"], 0.0)
    else:                   # back: runs from the right corner to the left one
        back = walls(cfg)["back"]["width"]
        if wall_u_m <= back / 2:
            s = total + screen_gaps(cfg, "right")["right_m"] + wall_u_m
        else:
            s = -screen_gaps(cfg, "left")["left_m"] - (back - wall_u_m)
    return s / total


def wall_aim(cfg: dict, yaw_deg: float, pitch_deg: float = 0.0) -> WallAim:
    """The wall the gaze faces, and where on the screens (see WallAim)."""
    h = hit(cfg, wrap_deg(yaw_deg), 0.0)  # level ray: always meets a wall, at horizontal distance d
    wall, d = h["surface"], h["distance"]
    _, v0, _, sh = screen_rect(cfg, wall)
    pitch = max(-_MAX_PITCH_DEG, min(_MAX_PITCH_DEG, pitch_deg))
    y = cfg["room"]["eye_height_m"] + d * math.tan(math.radians(pitch))
    v = max(AIM_V_RANGE[0], min(AIM_V_RANGE[1], (y - v0) / sh))
    on = wall in cfg["screens"]["walls"] and wall != "back" and 0.0 <= h["su"] <= 1.0 and 0.0 <= v <= 1.0
    return WallAim(wall, WALL_INDEX[wall] if on else -1, strip_u(cfg, wall, h["u"]), v)


@dataclass(frozen=True)
class ScreenLayout:
    """Yaw of each screen, degrees, as seen from the visitor's eyes (+ = right).

    `centre` per column; `bounds` = (left outer end, left|middle, middle|right,
    right outer end): the yaws where the gaze leaves one screen for the next.
    """

    centre: dict[str, float]
    bounds: tuple[float, float, float, float]


def _yaw_of(x: float, z: float) -> float:
    return math.degrees(math.atan2(x, -z))


def _screen_span(cfg: dict, wall: str) -> tuple[float, float, float]:
    """Yaw of a wall screen's start, centre and end (along the wall's u axis)."""
    w = walls(cfg)[wall]
    u0, _, sw, _ = screen_rect(cfg, wall)
    ox, _, oz = w["origin"]
    ux, _, uz = w["u"]
    def at(u: float) -> float:
        return _yaw_of(ox + u * ux, oz + u * uz)
    return at(u0), at(u0 + sw / 2), at(u0 + sw)


def screen_layout(cfg: dict) -> ScreenLayout:
    """Left / middle / right screens on the left, front and right walls."""
    missing = {"front", "left", "right"} - set(cfg["screens"]["walls"])
    if missing:
        raise RoomError(f"screens on the front, left and right walls are needed, missing {sorted(missing)}")
    l_back, l_mid, l_front = _screen_span(cfg, "left")    # left wall runs back -> front
    f_left, f_mid, f_right = _screen_span(cfg, "front")
    r_front, r_mid, r_back = _screen_span(cfg, "right")
    return ScreenLayout(
        centre={"left": l_mid, "middle": f_mid, "right": r_mid},
        bounds=(l_back, (l_front + f_left) / 2, (f_right + r_front) / 2, r_back),
    )


def configured_room_file(repo: Path) -> Path:
    """The room file config/installation.toml (+ config/local.toml) picks, as nc-engine at repo/."""
    from .config import load_config, room_path

    files = [p for p in (repo / "config/installation.toml", repo / "config/local.toml") if p.exists()]
    return room_path(load_config(files, apply_room=False).targets)


if __name__ == "__main__":  # quick table: python -m neurocinema.room [room name or file]
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    repo = Path(__file__).resolve().parents[2]
    if not arg:
        path = configured_room_file(repo)
    elif arg.endswith(".toml"):
        path = Path(arg)
    else:
        path = repo / "config/rooms" / f"{arg}.toml"
    if not path.exists():
        sys.exit(f"no room file {path}")
    print("room", path)
    cfg = load_room(path)
    lay = screen_layout(cfg)
    for wall, screen in SCREEN_OF_WALL.items():
        print(f"{screen:6s} gaps", {k: round(v, 4) for k, v in screen_gaps(cfg, wall).items()})
    print("centres", {k: round(v, 1) for k, v in lay.centre.items()}, "bounds", [round(b, 1) for b in lay.bounds])
    for yaw in (-90, -60, -29.64, -29.5, 0, 29.5, 29.64, 60, 90, 150, 180):
        h = hit(cfg, yaw)
        where = f"screen {h['surface']}" if h["on_screen"] else h["surface"]
        print(f"yaw {yaw:7.2f}  {where:13s} d={h['distance']:.3f}  "
              f"u={h.get('u', float('nan')):.3f} su={h.get('su', float('nan')):.3f}")
