# nc-viewer

A 3D view of the room in the browser: the visitor's head (with the Muse band),
a gaze arrow, the target regions painted on the walls from the active
selection setup (one full-height region per column, or six top/bottom halves
with `targets.areas = "split"`), and floor rays at each column's range edges (in the
column's colour; grey = column centres, faint = where the outer ends are
entered / kept). Overlapping columns are drawn as overlapping translucent
strips, so the shared zone shows brighter.
The faced target lights up and fills with dwell; a selection flashes; events
are listed in the log card. Separate from `nc-monitor`, which is unchanged.

```bash
nc-engine --sim                    # or nc-engine with the headset
python viewer/nc_viewer.py         # opens http://127.0.0.1:8080
```

It listens on OSC port 7000, like `nc-monitor`, so only one of them (or
TouchDesigner) can run on that port. To run it alongside, add a destination in
`config/local.toml` and point the viewer at it:

```toml
[osc]
destinations = ["127.0.0.1:7000", "127.0.0.1:7003"]
```

```bash
python viewer/nc_viewer.py --osc-port 7003
```

**Cards.** Left, what is happening: **state** (the engine state: disconnected,
idle, in_hands, calibrating or active; a progress bar per pending change, with room kept for two so the cards below move less,
the engine link and the phase), **headset** (label, battery and time left with
`muse_direct`, yaw/pitch/roll while tracking; in its heading the `/nc/worn` word
("on its stand", or "in hands" in orange; nothing while it is on a head; on
the stand or with no data the dots and heart dim, as the engine stops sending
EEG and heart rate then), one dot per electrode from
`/nc/eeg/quality`, TP9 AF7 AF8 TP10 left to right (green good, yellow ok, red
bad, dark off or no headset; hover for the verdict) and a heart for the PPG
from `/nc/heart` (green and beating at the heart rate with the bpm next to it,
yellow while there is no estimate yet (`age_s` -1: the bpm sent then is only a placeholder), dark when nothing arrives); and from `/nc/calib/imu` the gyro bias and where
it came from (orange when it came from the 2 s worn mean instead of the stand),
time since calibration, the yaw corrected since then (yaw zeroed by
`/nc/cmd/reset`; orange above 12°, red above 30° = drift), gyro samples at full scale,
and links to the status page's `/eeg`, `/heart` and `/osc` pages), and **scene** (what
the 3D view shows: target, aim, the gaze projection's hit, the camera
comparison). Right, the set-up: **room** (the room in use, the selection
setup), **imu · backends** (headset source, orientation filter, room size and
eye height, the camera's calibration) and the **log**, which takes the rest of
the column and scrolls. Each card's heading folds it (remembered after a
reload). Cards are 300 px wide, pinned left and right; each column scrolls
when the window is short. Below 900 px wide (split screen, tablet portrait,
phone) the right column's cards go under the left column's and scroll with
them; below 640 px high the help line is hidden. The status page links use this
page's host with `[status_page] port`, and are hidden when the status page is
off. The dashed grey line is the calibration gaze (yaw 0, pitch 0). When the
camera bench sends to the engine (`camera_bench.py --osc 127.0.0.1:7004`),
the camera appears as a gold cone at its `camera.toml` position, aimed at its
aim point, with its bearing, tilt, eye height and divider in the backends card. With both streams, the camera's gaze is a gold arrow next to the IMU's white
one, and its target is hatched in gold (a whole column in head mode). The
scene card shows the camera's target, the share of time both picked the same target
while both were tracking, and how many times they differed for more than 0.5 s
(each one is logged). `b` makes the visitor's view (`v`) follow the camera
instead of the IMU. A
banner warns when the engine's screen angles differ from the viewer's, or the
camera's eye height differs from the room file.

**Room check** (`r`, once per setup or after moving anything): the viewer
says and shows "look at middle top", then the other five screen halves, then
middle top again (2 s to turn, 2.5 s to hold each). For each, it averages
every running backend's yaw and pitch and subtracts the true direction to the
centre of that half, worked out from the room file. The table shows the errors
(orange above 6°, red above 15°) and the median per backend; the last row,
middle top again, shows drift over the check. `c` copies it as CSV. Heads turn
less than eyes, so a few degrees of yaw error toward the middle is normal for
the IMU; a large error on one screen only usually means a wrong room number.

**Selection setup** (room card): the dropdown lists the setups from
`config/selection_setups.toml` plus the built-in one. Choosing one sends
`/nc/cmd/setup <name>` to the engine (`osc.listen_host:listen_port` from the
config); the regions are redrawn when the engine's `/nc/setup` comes back, so
the page always shows what the engine uses (also after a switch from
TouchDesigner or the simulator's `s`). "reload" asks the engine to re-read the
file. The ranges of the active setup are listed below the dropdown.

**Gaze line**: from the engine's `/nc/aimTile` (the wall's screen) and
`/nc/aimUv` (u across the three screens as one strip, v), a vertical line from
floor to ceiling at u on that screen; white for the IMU, gold for the camera (`/nc/cam/aimTile`,
`/nc/cam/aimUv`). It is drawn from what the engine
sends, not from the pose, so it shows what TouchDesigner receives. It is hidden
off the screens (tile -1) and 1 s after the messages stop. The scene card's "aimTile aimUv"
row shows the same values.

Press `v` to toggle the visitor's own view. Reload the page after editing the
target angles. Room: 20 x 20 ft, visitor centred on one edge, 2 ft in,
yaw 0 straight across the room. Ceiling (10 ft) and eye height (1.6 m) are
assumptions at the top of `static/index.html`. Three.js loads from a CDN, so
the page needs internet the first time.

## Gaze projection (proof of concept)

The visitor's gaze is also drawn as a cone footprint on the wall screens
(`static/gaze_projection.js`). Each surface has a `THREE.ShaderMaterial` that
works out, per pixel, the angle between the ray from the eye to that pixel and
the gaze direction. The reticle (gold spot, ring at the cone edge, white
centre dot) is drawn from that angle, so its footprint is the exact cone/wall
intersection: it stretches on oblique walls and carries on across screen
edges and corners. Around the gaze point the picture brightens (more as dwell
builds) and a faint ripple runs outward, to show the uniforms can drive
content. Bare surfaces (the back wall, the 1.44 in gaps around each screen,
floor, ceiling) show the footprint hatched in red, so "off-screen" stands out.

The scene card shows what the gaze ray hits: the screen (green) or a gap/bare wall
(red), `u v` in metres from the wall's bottom-left (as seen from inside the room,
facing it), `u v` from 0 to 1 across the screen (outside 0-1 = in the gap),
distance from the eye, and yaw/pitch of the hit point. Floor and ceiling hits
show the room-frame `x` and forward distance.

Controls: `[` / `]` cone half-angle -/+ 1°; "load file" in the scene card puts an
image or video on every screen ("test card" goes back to the grid). URL
parameters: `?cone=8`, `?tex=<image or video URL>`, `?view=visitor`.

**Geometry** lives in `config/rooms/<room>.toml`, picked by `[targets] room`
in the config (`onx`, `mit-museum`), read by `neurocinema.room` (the engine
uses it too, for the screens' yaws and edges; `room_geometry.py` here just
re-exports it). The viewer reads the same config as the engine, so both use
the same room; restart both after changing it. `python -m neurocinema.room [name]`
prints the screen angles and a check table. `--room <file>` overrides the
room for the viewer only.

| key | default | |
|---|---|---|
| `room.width_m`, `room.depth_m` | 6.096 (20 ft) | |
| `room.ceiling_m` | 3.048 (10 ft) | **unconfirmed** |
| `room.eye_height_m` | 1.6 | **unconfirmed** |
| `room.visitor_inset_m` | 0.6096 (2 ft) | from the back wall, centred left/right |
| `screens.walls` | front, left, right | **unconfirmed**; back wall bare |
| `screens.inset_m` | 0.0366 (1.44 in) | from every wall edge, for any gap not given per screen |
| `screens.<left\|middle\|right>.top_m`, `.bottom_m`, `.left_m`, `.right_m` | `inset_m` | that screen's own gaps to the ceiling, floor and corners, left and right as seen facing it (left screen: `left_m` is the back-wall side; right screen: `right_m` is) |
| `gaze.cone_deg` | 5 | cone half-angle |

Per-screen gaps are for projectors that can't sit centred on their walls. For
example, a middle screen higher up the wall:

```toml
[screens.middle]
top_m = 0.3048       # 12 in
bottom_m = 0.1016    # 4 in (left_m, right_m left out: inset_m)
```

The engine's screen centres and edges, `/nc/aimTile`, `/nc/aimUv`, the drawn
screens and the room check all follow each screen's own rectangle.

Room frame: metres, y up, origin on the floor under the visitor's eyes, x to
the visitor's right, -z straight ahead (yaw 0). With the defaults the front wall
is 5.486 m away, the side walls 3.048 m to each side, and the front/side corners
are at ±29.05° yaw.

**Uniforms** (all in the room frame, shared by every surface):

| uniform | type | |
|---|---|---|
| `uEye` | vec3 | eye position |
| `uGazeDir` | vec3 | unit gaze direction, from `/nc/pose` yaw and pitch |
| `uConeAngle` | float | cone half-angle, radians |
| `uTex` | sampler2D | screen content (screens only), uv (0,0) = bottom-left |
| `uTime` | float | seconds |
| `uHighlight` | float | `/nc/progress/dwell` while a target is faced, else 0 |
| `uSelected` | float | selection flash; always 0 since 0.16.0 (the engine does not select) |
| `uOrigin` | vec3 | world position of the room origin (the vertex shader subtracts it) |

Screenshots: `screenshots/` (room view, visitor's view at a corner, back wall).
