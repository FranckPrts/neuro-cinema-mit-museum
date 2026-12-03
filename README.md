# Neurocinema: head-gesture engine

Layer A of the Neurocinema installation. A visitor wearing a Muse 2 faces one of
three screens (one full-height target per screen: left, middle, right) and
**nods** to choose. Splitting each screen into a **top** and **bottom** half
(six targets) is parked, one setting away (see [Selection areas](#selection-areas)).
A **head shake** while facing the middle screen re-centres the system. The
engine reads the headset's accelerometer + gyroscope and sends everything to
TouchDesigner over OSC. It recovers from dropouts and crashes by
itself.

```
Muse 2 ──BLE──► muselsl (child process, supervised)
                   │ LSL: ACC + GYRO, 52 Hz
                   ▼
               nc-engine ── fusion ─ gestures ─ targets ─ state machine
                   │  ▲  ▲
                   │  │  └── OSC :7004 /nc/cam/* ── camera bench (optional, bench/camera)
         OSC :7000 ▼  │ OSC :7001
                TouchDesigner
```

nc-engine is the hub: TouchDesigner only talks to it. The headset's messages
are `/nc/...`; the camera bench's are re-published as `/nc/cam/...`. The
contract for TouchDesigner is the OSC reference below (and
`docs/osc-contract.csv` locally).

EEG is not used yet (Layer C will add live EEG on a separate `/nc/eeg/...`
namespace; EEG is never recorded).

## Setup

Python 3.11 or newer (3.12 preferred on macOS: `vqf` ships wheels for it).

The VS Code tasks work on macOS and Windows under the same names: on Windows,
VS Code runs each task's `windows` variant (PowerShell and `scripts/*.ps1`),
elsewhere the bash one (`scripts/*.sh`).

In VS Code: **Tasks: Run Task > Environment Setup/Update**. It creates `.venv` if
missing and installs or updates everything (`neurocinema[muse,dev]` plus the camera
bench requirements). Run it again after pulling new dependencies. Every other task
runs inside `.venv` and stops with a pointer to this one if `.venv` does not exist.
The same thing from a terminal (`--fresh` rebuilds):

| macOS / Linux (bash) | Windows (PowerShell) |
| --- | --- |
| `bash scripts/nc-setup-env.sh` | `.\scripts\nc-setup-env.ps1` |
| `bash scripts/nc-cleanup.sh` | `.\scripts\nc-cleanup.ps1` |
| `scripts/nc-venv-shell.sh -c "<command>"` | `.\scripts\nc-venv-shell.ps1 -c "<command>"` |

Each `scripts/*.sh` has a PowerShell twin `scripts/*.ps1` with the same steps and
arguments. If PowerShell says running scripts is disabled, allow them for the
current window first:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

By hand:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[muse,dev]"
pytest                             # about 15 s
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[muse,dev]"
pytest                             # about 15 s
```

Known failure, on every OS (not a Windows problem):
`tests/test_lsl_source.py::test_discovers_reads_and_recovers_after_outlet_restart`
is timing-dependent and can fail; the rest should pass.

If `pylsl` cannot find the LSL library, install it (macOS:
`brew install labstreaminglayer/tap/lsl`).

## Running

**Without a headset** (virtual head, keyboard controlled):

```bash
nc-engine --sim
```

Keys: arrows to turn and look up/down, `1 2 3` face left/middle/right (the
active selection setup's centres), `s` next selection setup, `t b`
look up/down (top/bottom with the split on), `n` nod, `h` shake, `o` take the headset off/put it on, `c` drop
the connection, `q` quit. The virtual head starts idle: move it (or press `o`
twice) to start calibration, then keep still for 2 s.

**Closest to the museum without hardware** (headset manager, status page,
battery, heart rate, and the same keys): `nc-engine --sim-headsets`, see
[Headset manager](#headset-manager-proof-of-concept).

**With the headset:**

```bash
nc-engine
```

This launches `muselsl stream` itself, finds the LSL streams and restarts
everything as needed. Use `--unmanaged` if something else (BlueMuse, a manual
`muselsl stream --acc --gyro --lsltime`) already publishes the streams.

**Camera only** (no headset; the engine just relays the camera):

```bash
nc-engine --no-headset
```

`--no-camera` turns the camera input off.

**See what is sent**, without TouchDesigner:

```bash
nc-monitor
```

Port 7000 can only be bound by one program. To watch alongside
TouchDesigner, add a second destination in `config/local.toml`:

```toml
[osc]
destinations = ["127.0.0.1:7000", "127.0.0.1:7002"]
```

and run `nc-monitor --port 7002`.

## Everything together: engine, camera, viewer

The camera bench sends to the engine, and the engine sends everything on:

```bash
nc-engine                                                  # headset -> /nc/..., camera -> /nc/cam/..., on 7000
python bench/camera/camera_bench.py --osc 127.0.0.1:7004   # camera -> engine (camera.listen_port)
python viewer/nc_viewer.py                                 # receives both, http://127.0.0.1:8080
```

One OSC port can be received by one program, but any number can send to it.
To keep TouchDesigner on 7000, send the engine to more ports
(`[osc] destinations = ["127.0.0.1:7000", "127.0.0.1:7002", "127.0.0.1:7003"]`
in `config/local.toml`) and run `nc-monitor --port 7002` and
`python viewer/nc_viewer.py --osc-port 7003`.

In VS Code, "Tasks: Run Task" has these ready: each `Try: ...` task (headset,
camera, sim, sim headsets, alone or together, with the viewer and monitor) first runs
`scripts/nc-cleanup.sh`, which stops whatever this repo left running and shows
who still holds the ports. From a terminal: `bash scripts/nc-cleanup.sh`
(Windows: `.\scripts\nc-cleanup.ps1`).

In the viewer: white = IMU, gold = camera; the calibration card (top right)
shows what each one was set up with; `r` runs the room check (each backend's
error at each screen). Everything reads the room `[targets] room` picks
(`config/rooms/<room>.toml`), so measure the room there first. See `viewer/README.md`.

## Recording and replaying sessions (for TouchDesigner work)

`nc-osc-record` saves what the engine sends on OSC; `nc-osc-play` sends it
again later with the original timing, so TouchDesigner can be built and tested
without a headset or a visitor. Only the engine's OSC output is recorded (pose,
targets, gestures, state, events, `/nc/cam/...`): no sensor samples, and never
EEG: `/nc/eeg/...` is dropped on arrival, even with `--filter /nc/eeg`.

1. Have the engine also send to 7005, in `config/local.toml` (then restart it):

   ```toml
   [osc]
   destinations = ["127.0.0.1:7000", "127.0.0.1:7002", "127.0.0.1:7003", "127.0.0.1:7005"]
   ```

2. Record, Ctrl-C to stop (files go to `recordings/osc/`, which git ignores):

   ```bash
   nc-osc-record --name nods-left-top
   ```

3. Play back to TouchDesigner (stop `nc-engine` first, or both send to 7000):

   ```bash
   nc-osc-play --latest                  # newest recording -> 127.0.0.1:7000
   nc-osc-play FILE --loop --speed 0.5   # loop, half speed
   nc-osc-play FILE --start 30 --end 90  # one stretch, in seconds
   nc-osc-play FILE --exclude /nc/cam    # headset only (or --filter /nc/cam)
   nc-osc-play FILE --info               # addresses and timed events, to pick --start/--end
   nc-osc-play FILE --to 192.168.1.20:7000   # TouchDesigner on another machine
   ```

Files are JSON Lines, one message per line with its time and OSC type tags, so
playback sends exactly the same types; they are written as messages arrive.
`nc-osc-play` also reads the NeuroTheater `osc_recorder.py` JSON files.

## First session with the real headset

1. `muselsl list` and put the headset's address in `config/local.toml`
   (`[muse] address = "..."`). On macOS this is a CoreBluetooth UUID, not a MAC.
2. Run `nc-engine` and `nc-monitor`. Put the headset on, look at the centre of
   the middle screen and keep still until `calibrated`.
3. **Check the axes.** Turn right: `yaw` must go **positive**. Look up: `pitch`
   must go **positive**. If not, set `imu.invert_yaw` / `imu.invert_pitch`. If
   pitch barely moves when looking up and down, the headset's forward axis is
   not `x`: try the others in `imu.forward_axis` (and recalibrate).
4. Pick the room: `[targets] room` in `config/local.toml`, `"onx"` (16.5 ft
   square test room, the default) or `"mit-museum"` (250 x 234 in). Each is a
   file in `config/rooms/` (room size, where the visitor stands, eye height,
   which walls have screens); measure and fill in the UNCONFIRMED values, or
   add a file for a new room. The engine works out the screens' yaws and edges
   from it (`[targets] from_room = true`), and the viewer and camera bench read
   the same config, so all three use the same room. It is read at startup:
   restart them to change rooms. `python -m neurocinema.room [name]` prints the
   angles. Each room also names the selection setup it starts
   with (`[selection] setup`: ONX `narrow-centre`, MIT Museum `room`, the
   screens' edges); every setup stays switchable while running. With the top/bottom split
   on (`areas = "split"`), set `split_pitch_deg` if the screens' divider is
   not at the calibration gaze height.
5. Tune gestures with real visitors (see the checklist below). The
   `nod_ignored` events and the `motion` value in `nc-monitor` help.

## Status page: calibrate, put down, re-centre

`nc-engine` serves a local page for staff at http://127.0.0.1:8081, whatever
the source (`[status_page]`; `host = "0.0.0.0"` to open it from a tablet). Its
Engine card shows what the engine is doing, when it last calibrated and where
the gyro bias came from, and three buttons:

- **Calibrate now**: the visitor wears the headset, looks at the centre of the
  middle screen and keeps still for 2 s; that gaze becomes straight ahead and
  level. Calibration also starts by itself when the headset is picked up, at
  the first 2 s of stillness, wherever the visitor is looking then. Press it
  when the height looks off.
- **Headset is on its stand**: the engine goes idle. It notices by itself when
  the headset is as quiet as a stand for 10 s: gyro standard deviation over
  2 s below 1.6x that headset's own noise on the stand (learned while idle,
  10 s minimum; headsets differ several-fold, about 0.08 to 0.3 °/s, and a
  head stays above 2x). Each headset's stand noise is saved in
  `run/stand-noise.json` (by Bluetooth name) and reused after a restart, so a
  headset only needs to sit idle on its stand for 10 s once; it is relearned
  each time it idles there. Until then a session does not end by itself: use
  this button. There is no tilt rule by default, as a headset left in an odd
  position made it brittle (`idle_tilt_deg` turns it back on). The card shows
  the numbers live, and whether the stand noise is saved or learned now.
  While idle and still it learns the gyro bias ("On the stand": 5 s minimum,
  10 s better), and the next calibration starts from it.
- **Re-centre**: the visitor faces the middle screen; this resets the
  left/right drift, like a head shake.

The same actions are OSC commands: `/nc/cmd/recalibrate`, `/nc/cmd/idle`,
`/nc/cmd/reset`.

**OSC monitor**: http://127.0.0.1:8081/osc lists every OSC address the engine
sends (to `osc.destinations`) and receives (commands on 7001, camera bench on
7004), with its last value, age, rate and count. The dot is freshness (green = sent
within 2 s, grey = never); a red or amber bar flags what the value says
(headset not connected or lost, camera lost, -1 = unknown, swap soon...), so a
fresh `/nc/status` reporting `connected=0` is green-dot, red-bar. JSON at `/api/osc`.

## Headset manager (proof of concept)

`source.kind = "muse_direct"` connects to the headset inside the engine
(muselsl's `Muse` class, no `muselsl stream`, no LSL), so the engine can read
the battery and switch headsets without a restart. The status page then also
shows the headsets, their battery and the swap buttons.

**Try it without hardware** (four simulated headsets, A starts at 22 %):

```bash
nc-engine --sim-headsets
# open http://127.0.0.1:8081, tap "Use headset B", then press o in the engine's terminal to pick it up
```

The simulator keys (see [Running](#running)) then drive the headset in use:
`o` picks it up (confirms it) and later takes it off, `c` takes it out of range
and back (the manager reconnects), arrows / `1 2 3` / `n` / `h` look, select and
reset. Each fake headset stays where it was across a reconnect or a swap. With
`--no-keyboard` (or no terminal) the chosen headset lifts itself 3 s after
connecting. VS Code task: "sim headsets + viewer + monitor (closest to the museum)".

**With real headsets**, in `config/local.toml`:

```toml
[source]
kind = "muse_direct"

[headsets]
registry = ["A=Muse-41D2", "B=Muse-0C3A", "C=Muse-....", "D=Muse-...."]  # names from `muselsl list`

[status_page]
host = "0.0.0.0"   # reach it from a tablet on the same network
```

Swap: switch the old headset off, switch a charged one on, tap its letter on
the page, pick it up. The engine only uses a headset once it sees it move, so
the wrong one is never locked in, and headsets outside `registry` are never
connected. Status has three states: all good, swap soon (under 20 % or 30 min
left), offline (no headset in use for 60 s). Settings are in `[headsets]`.

Not verified on hardware yet: muselsl's battery reading (raw / 512) against
the Muse app, how often the Muse sends battery telemetry (the engine asks once
after 60 s if none arrived), and bleak running on a background thread on macOS.
The existing `muse` source (supervised `muselsl stream`) is unchanged and stays
the default.

## EEG band powers (Layer C)

With `[eeg] enabled = true` and `source.kind = "muse_direct"`, the engine also
reads the headset's four EEG electrodes and, while the film plays (phase
`watching`), sends the share of each frequency band to TouchDesigner, ten times
a second, one address per band: `/nc/eeg/delta`, `/nc/eeg/theta`,
`/nc/eeg/alpha`, `/nc/eeg/beta`, `/nc/eeg/gamma` (see the
[OSC reference](#osc-reference)). It is on by default (with any other source
it is skipped, with a note in the log). EEG roughly quadruples the Bluetooth
notifications next to the IMU, and a hardware soak run has not yet shown the
gestures do not suffer (`docs/layer-c-plan.md`, step 2): if they do, set
`enabled = false` in `[eeg]`.

```toml
# config/local.toml
[source]
kind = "muse_direct"

[eeg]
enabled = false   # only to switch it off
```

Try it without hardware: `nc-engine --sim-headsets` (simulated headsets stream
a synthetic EEG), then send `/nc/cmd/phase watching`.
The `/osc` page and `nc-monitor` show the five values.

**How the values are made** (`src/neurocinema/eeg.py`, numpy only):

1. The last `window_s` (2 s = 512 samples) of TP9, AF7, AF8 and TP10 at
   256 Hz; the AUX channel is dropped.
2. A Welch spectrum per electrode: 1 s segments, 50 % overlap, mean removed,
   Hann window. No filters, no notch: mains (50 / 60 Hz) is outside the bands.
3. Band power = the spectrum summed over the band, lower edge included, upper
   excluded: delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz.
4. Each band divided by the 1–45 Hz total, per electrode, then averaged over
   the usable electrodes (good contact, no lost packet in the window). The five
   values sum to 1.

All five are `-1` when no electrode is usable, the window is not full yet
(2 s after connecting), nothing has arrived for 1 s, or a whole chunk was lost
on every electrode (then until a full window has arrived after the hole).

**What they mean, and don't**: shares, not levels, so no per-visitor baseline
is needed, and one band rising pushes the others down. They are not evenly
spread (delta usually the largest, gamma a few percent), so scale each one on
its own in TouchDesigner. On a Muse, delta mostly reflects blinks, eye and
head movement, and gamma mostly jaw and forehead muscles; they say little
about brain state. Those artifacts are deliberately not filtered out (a blink
or clench could be an input; `docs/layer-c-design-notes.md`).

**Electrode contact** is for staff only, on the status page: four chips on the
in-use headset card, TP9 / TP10 behind the ears, AF7 / AF8 on the forehead.
Green = good; amber = poor (strong mains pickup: press the electrode on, move
hair aside); red = no contact (flat, floating or railed signal); grey =
checking. Only green electrodes count. Hover a chip for the numbers behind it
(std in µV, mains ratio, railed share). The thresholds (`contact_*` in `[eeg]`)
are placeholders: tune them with the EEG bench (`bench/eeg/README.md`), which
records raw EEG under known conditions (staff only, with consent) and replays
it through the engine's EEG code. Set `line_hz = 50` in Europe.

**Never stored**: EEG is not written to disk: not logged, not recorded by
`nc-osc-record`. The staff page shows only contact, never the band values; the
`/osc` monitor shows their last value, held in memory. The engine logs only counts:
once a minute, per stream, how many samples arrived, IMU gaps, EEG chunks lost
and lost electrode packets, for the hardware soak run.

Not verified on hardware yet: the Bluetooth load (IMU loss and timing with EEG
on), that preset p50 (PPG on) streams EEG on this firmware, the contact
thresholds, and how often packets are lost. EEG over the LSL path
(`source.kind = "muse"`) is not supported.

## Interaction

| State | Meaning | Leaves when |
|---|---|---|
| `disconnected` | no data from the headset | data returns (to `calibrating` if a visitor was mid-session, otherwise `idle`) |
| `idle` | headset not worn (attract mode) | strong motion (someone picks it up), or `/cmd/start` |
| `calibrating` | "look at the middle screen and keep still" | 2 s of stillness (→ `active`); back to `idle` if that stillness was as quiet as the headset's stand (handled on the stand, then left there) |
| `active` | tracking: `/state/target` and `/progress/dwell` update | nod (`selected`), shake (`resetting`), headset off (`idle`) |
| `selected` | a choice was made; target frozen | after 2 s, back to `active` |
| `resetting` | shake seen; waiting for the head to settle | still for 0.3 s (or 3 s), yaw zeroed, `active` |

- A nod only selects after looking at the target for `min_dwell_s` (0.4 s), and
  only in the `choosing` phase. TouchDesigner sets the phase from the film
  timeline (`/nc/cmd/phase watching|choosing`).
- The selected target is the one faced **when the nod began**.
- Each selection pulls yaw halfway back to that screen's centre, so drift
  rarely builds up. The shake is the visitor's manual fix.
- Pitch is measured against gravity and does not drift. It only limits the
  targets (more than `max_pitch_deg`, 40°, above or below = no target),
  unless the top/bottom split is on (below).
- Which yaw picks which column comes from the active **selection setup**: the
  built-in one (`room`: the screens' edges; `manual` with `from_room = false`)
  or a named one in `config/selection_setups.toml`, where each column has its
  own `[lo, hi]` yaw range. Ranges may overlap (the head keeps the column it
  came from across the shared zone) or leave gaps (no target). `[targets] setup`
  picks the one at startup, `nc-engine --setup <name>` overrides it, and
  `/nc/cmd/setup <name>` (or the viewer's dropdown, or `s` in the simulator)
  switches while running without recalibrating. The surface IDs in
  `/nc/state/target` and `/nc/state/selected` are unchanged; only which angles
  map to which column changes.

### Selection areas

`[targets] areas` says how each column is divided:

- `"full"` (default): one full-height target per column. Surface IDs `"0"`
  `"1"` `"2"` (left, middle, right).
- `"split"` (parked): top and bottom halves divided by pitch at
  `split_pitch_deg`, with a `pitch_hysteresis_deg` dead band, and the row
  held while a nod is under way: six targets, surface IDs `"0.0"` (left top)
  to `"2.1"` (right bottom).

To turn the split back on, set it for every setup in `config/local.toml` (or
`config/installation.toml`):

```toml
[targets]
areas = "split"
```

or for one selection setup only, with `areas = "split"` in its table in
`config/selection_setups.toml`. A setup's `split_pitch_deg` is kept either way
and only divides with `"split"`. `/nc/setup` ends with the active setup's
`areas`, so the viewer draws three or six regions. Other shapes would be
another layout in `targets.LAYOUTS`.
- While the headset lies still on its stand (`idle`), the engine learns the
  gyro bias. Calibration starts from it, so a visitor who sways or drifts a
  little during "keep still" doesn't spoil it. It is kept across a dropout of
  the same headset and dropped when the headset changes (`imu.idle_bias_*`).

### Orientation backend

The default, `imu.backend = "vqf"`, uses [VQF](https://vqf.readthedocs.io),
which estimates "up" and the gyro bias with an accelerometer filtered in a
near-inertial frame and a Kalman bias estimate. `imu.backend = "complementary"`
switches back to the complementary filter (the default until 2026-11-10). Only
those two estimates differ: yaw, gestures, targets and re-centring are shared.
`bench/imu/` replays headset recordings through both to compare them. VQF can
only follow a gyro bias up to `imu.vqf_bias_clip_dps`
per axis (10 °/s; headset C has about 6 °/s on one axis). Above it pitch is
off by a few degrees, and the engine logs a warning at calibration.

## OSC reference

Engine → TouchDesigner (default `127.0.0.1:7000`):

| Address | Arguments | When |
|---|---|---|
| `/nc/heartbeat` | uptime_s (float) | 1 Hz, always. No heartbeat for ~3 s means the engine is down. |
| `/nc/status` | connected (0/1), packet_age_ms (int, -1 = never), rate_hz (float), motion_dps (float, -1 = unknown) | 2 Hz |
| `/nc/status/stream` | state (`stopped` `starting` `streaming` `backoff`), consecutive_failures (int) | 2 Hz, headset mode |
| `/nc/status/error` | code (`stream_unrecoverable` / `ok`), message | after repeated stream failures; `ok` once recovered |
| `/nc/headset` | label (string, `""` = none), battery_percent (float, -1 = unknown), minutes_left (float, -1 = unknown), phase (`no_headset` `connecting` `confirming` `active` `reconnecting`), alert (`ok` `swap_soon` `offline`) | 2 Hz, `muse_direct` only |
| `/nc/heart` | bpm (float, -1 = unknown), quality (0..1, of the last estimate), age_s (float, seconds since bpm was measured, -1 = unknown), moving (int, 1 = head moving, estimates paused) | 2 Hz, `muse_direct` with `heart_rate.enabled` |
| `/nc/eeg/delta` `/nc/eeg/theta` `/nc/eeg/alpha` `/nc/eeg/beta` `/nc/eeg/gamma` | relative power (float 0..1, the band's share of 1–45 Hz power; the five sum to 1; -1 = unknown) | 10 Hz (`eeg.send_rate_hz`) while the phase is `watching`, `muse_direct` with `eeg.enabled`; nothing while choosing. Delta and gamma mostly carry eye and muscle activity on a Muse. See [EEG band powers](#eeg-band-powers-layer-c). |
The engine's output comes in three groups, plus progress and health:

- **aim, per wall**: `/nc/aimTile`, the screen the gaze is on, and `/nc/aimUv`,
  where it falls on the wall it faces;
- **absolute**: `/nc/pose`, the head's yaw, pitch and roll;
- **state**: `/nc/state`, `/nc/state/target`, `/nc/state/selected`: the
  interaction state, the target aimed at and the last selection;
- **progress**: `/nc/progress/*`, how far each pending state change has got.

Surface IDs (strings) name the selection targets: the wall index as in
`/nc/aimTile` (`0` left, `1` middle, `2` right), then `.area` when the columns are
split (`.0` top, `.1` bottom): `"1"`, `"2.1"`. `"-1"` = none.

| Address | Arguments | When |
|---|---|---|
| `/nc/aimTile` | tile (int: `0` left, `1` front = middle screen, `2` right, `-1` off the screens) | 30 Hz while tracking (with each `/nc/pose`, just before `/nc/aimUv`). See [aimTile, aimUv](#aimtile-aimuv) |
| `/nc/aimUv` | u, v (floats) | 30 Hz while tracking (with each `/nc/pose`). See [aimTile, aimUv](#aimtile-aimuv) |
| `/nc/pose` | yaw, pitch, roll (degrees) | 30 Hz while tracking. + = right / up / right ear down. yaw is -180 to 180, 0 = middle screen |
| `/nc/state` | `disconnected` `idle` `calibrating` `active` `selected` `resetting` | on change, and every second |
| `/nc/state/target` | surface (string, `"-1"` = none), age_s (float: seconds since that surface was last selected, `-1` = not this session) | on change, after a selection, and every second. The target with hysteresis: what a nod would select |
| `/nc/state/selected` | surface (string), age_s (float: seconds since). `"-1" -1` = nothing selected this session | on a selection, when a new visitor starts (`idle`), and every second |
| `/nc/progress/calibration` | 0.0 to 1.0 | 30 Hz, always (0 unless `calibrating`): calibrating → active |
| `/nc/progress/dwell` | 0.0 to 1.0 | 30 Hz, always (0 unless `active`): time facing the target; 1.0 = a nod would be accepted |
| `/nc/progress/putdown` | 0.0 to 1.0 | 30 Hz, always: as still as the stand for `idle_still_s` → `idle` (drops to 0 when the headset moves) |
| `/nc/progress/recentre` | 0.0 to 1.0 | 30 Hz, always (0 unless `resetting`): head settling after a shake |
| `/nc/progress/hold` | 0.0 to 1.0 | 30 Hz, always (0 unless `selected`): selected → active |
| `/nc/phase` | `choosing` / `watching` | on change, and every second |
| `/nc/event` | name [args] | `engine_started`, `engine_stopped`, `calibrated`, `calibration_slow`, `nod`, `shake`, `reset`, `selected <surface>`, `nod_ignored <watching\|no_target\|dwell>`, `setup <name>` |
| `/nc/calib/imu` | backend, bias_source (`idle` `worn` `vqf` `none`), bias_dps (float), since_s (float, -1 = not calibrated), yaw_corrected_deg (float: re-anchoring + shake resets since calibration; large = drift), clipped (int: gyro samples at full scale since calibration) | on calibration, `/cmd/snapshot`, and every 5 s |
| `/nc/calib/room` | from_room (0/1), room_hash (string), left, middle, right screen centre yaws, then column bounds lo, left\|middle, middle\|right, hi (degrees) | same |
| `/nc/setup` | name, then yaw ranges left lo hi, middle lo hi, right lo hi, then column centres left middle right, split_pitch, max_pitch (degrees), then areas (`full` / `split`) | on a switch, every second, and with `/nc/calib/*` |

Camera, re-published by the engine on the same port (only while the camera bench sends to `camera.listen_port`, default 7004):

| Address | Arguments | When |
|---|---|---|
| `/nc/cam/state` | `idle` `active` `selected` (`idle` when the camera is lost; `selected` is sent as `active` while watching) | on change, and every second |
| `/nc/cam/state/target` | surface, age_s, as `/nc/state/target` (`.0`/`.1` areas only when the bench runs with `--halves`) | on change, and every second |
| `/nc/cam/state/selected` | surface, age_s, as `/nc/state/selected` (cleared when the camera goes `idle`) | when a dwell selects (not while watching) |
| `/nc/cam/progress/dwell` | 0.0 to 1.0 | every camera frame while a target is highlighted; 0 when the target goes |
| `/nc/cam/pose` | yaw, pitch, roll (degrees, yaw -180 to 180, roll = 0) | every camera frame while someone is aiming |
| `/nc/cam/aimTile` | tile, as `/nc/aimTile` | after each `/nc/cam/pose` |
| `/nc/cam/aimUv` | u, v, as `/nc/aimUv` | after each `/nc/cam/aimTile` |
| `/nc/cam/event` | name [args] | `camera_connected`, `camera_lost` (nothing for `camera.stale_after_s`, 3 s), `selected <surface>`, `selected_ignored watching` |
| `/nc/cam/calib` | x y z, aim x y z (room frame, m), bearing, tilt (deg), eye_height (m), split, pitch_offset | on change, and every 5 s (for the viewer) |

TouchDesigner → engine (default `127.0.0.1:7001`):

| Address | Effect |
|---|---|
| `/nc/cmd/start`, `/nc/cmd/recalibrate` | start calibration now |
| `/nc/cmd/reset` | zero yaw now (the visitor faces the middle screen) |
| `/nc/cmd/idle` | back to attract mode |
| `/nc/cmd/phase` `choosing\|watching` | allow or block selections |
| `/nc/cmd/restart_stream` | restart muselsl (not counted as a failure) |
| `/nc/cmd/ping` [args] | replies `/nc/pong` [args] |
| `/nc/cmd/snapshot` | re-send state, phase, target and selection now (and the camera's) |
| `/nc/cmd/setup` [name] | switch selection setup (sends `/nc/state/target -1 -1`, then re-classifies; yaw and calibration are kept). Unknown name: a warning, no change. No name: re-read `config/selection_setups.toml` and re-apply the active setup |

TouchDesigner tips: string messages (`/state`, `/state/target`,
`/state/selected`, `/event`) need an **OSC In DAT**; numeric ones (`/aimTile`, `/aimUv`,
`/pose`, `/progress/*`, `/status`) work well in an **OSC In CHOP**. Every
`/progress/*` is sent all the time (0 when not under way), so a CHOP channel
never stays stuck at its last value. `/state`, `/state/target`,
`/state/selected` and `/phase` repeat every second, so a TouchDesigner that
starts after the engine catches up by itself.

### aimTile, aimUv

Where the gaze ray (yaw and pitch, from the eyes) meets the wall the yaw faces.
Floor and ceiling are ignored (each wall is an infinite plane), so the gaze
always belongs to a wall.

- **u**: metres from the screen's left edge ÷ screen width, left to right as
  seen facing the wall (the left wall runs back to front, the right wall front
  to back). **v**: metres above the screen's bottom edge ÷ screen height.
- Both run 0 to 1 across the screen and carry on linearly past its edges:
  v = 1.5 is half a screen height above the top. v is clamped to -2..3 (it
  grows without bound as the pitch nears ±90°).
- **tile** (`/aimTile`) is 0..2 only while 0 ≤ u, v ≤ 1. Above or below a screen, in the
  3.7 cm corner gaps and on the back wall it is -1; u and v stay on the wall
  faced (u just under 0 or over 1 in a corner gap).
- u and v are proportional to distance on the wall, not to head angle. On the
  MIT Museum front screen, 10° of yaw gives u 0.65, 20° gives 0.81, the edge
  is about 30.5°; v = 1 (the top) is about 15° of pitch, v = 2 about 40°. v
  moves less per degree on the side walls (closer) than on the front wall, and
  less towards a wall's far ends.
- One unit of u and one of v are different lengths (front screen: about 6.3 m
  and 3 m); scale by the screen's aspect ratio for a round cursor.
- v depends on `eye_height_m` and `ceiling_m`, both still unconfirmed in the
  room files, and head pitch is not eye gaze: treat v as approximate until the
  room is measured.

## Recovery

| Failure | What happens |
|---|---|
| Headset drops out / out of range | samples stop → `disconnected` → muselsl is restarted with backoff (2, 4, 8 … 60 s) → on return, the visitor is recalibrated |
| muselsl crashes or stalls | same; its output is in the engine log as `muselsl:` lines |
| Repeated failures (5) | `/nc/status/error stream_unrecoverable` (show "call staff"), optional `muse.escalation_command` (e.g. restart Bluetooth), retries continue |
| Engine crashes | muselsl notices its parent is gone and exits, freeing the headset; on restart, a leftover muselsl in `run/muselsl.pid` is stopped |
| Headset taken off | as quiet as on its stand (gyro std < 1.6x its stand noise) for 10 s → `idle`; picking it up starts calibration |
| Headset knocked or straightened on its stand | starts calibration, but it settles as quiet as the stand → back to `idle`, so the stand pose is never taken for "straight ahead" (needs the stand noise, saved per headset) |

Restarting the engine itself after a crash, starting at login and nightly
reboots are handled by the operating system (milestone A5, once the host OS is
chosen). Logs: `logs/neurocinema.log` (rotated, 5 × 2 MB). No sensor data is
ever written to disk.

## Field-test checklist

- [ ] Axes correct (turn right → yaw +, look up → pitch +)
- [ ] Faced-target accuracy after 5+ minutes without a shake (drift)
- [ ] False selections while visitors talk, laugh and look around
- [ ] Shake reset lands within a few degrees of 0
- [ ] Time from putting the headset on to first selection
- [ ] Tall and short visitors, glasses, long hair, loose fit
- [ ] Each headset sat idle on its stand for 10 s once (status page: "Stand
      noise" shows a value, not "learning")
- [ ] `idle` triggers when the headset is put down, and not while a visitor
      watches still (tune `idle_floor_factor` with the status page's
      put-down check and stand noise, per headset)
- [ ] Calibrations log `from idle`: the headset rests on its stand, switched
      on, at least 10 s before the next visitor
- [ ] Recovery: headset switched off and on, out of range and back, muselsl killed, engine killed

## Code map

| Path | What |
|---|---|
| `src/neurocinema/fusion.py` | gravity + gyro → yaw / pitch / roll, bias tracking, calibration |
| `src/neurocinema/fusion_vqf.py` | optional VQF backend for "up" and the gyro bias (`imu.backend = "vqf"`) |
| `src/neurocinema/gestures.py` | nod and shake detection |
| `src/neurocinema/targets.py` | yaw/pitch → a target per column (or six, top/bottom, with `areas = "split"`), with hysteresis |
| `src/neurocinema/setups.py`, `config/selection_setups.toml` | named selection setups: the yaw range of each column |
| `src/neurocinema/room.py` | room and screens from `config/rooms/<room>.toml`: screen yaws for the targets, `/aimTile` and `/aimUv`, gaze hits for the viewer |
| `src/neurocinema/engine.py` | the state machine and OSC messages |
| `src/neurocinema/app.py` | main loop, status, commands |
| `src/neurocinema/supervisor.py`, `musestream.py` | running and restarting muselsl |
| `src/neurocinema/sources/` | LSL (headset) and simulator inputs |
| `src/neurocinema/ble.py`, `headsets.py` | in-process headset link, registry, swaps, battery, PPG and EEG streams (`muse_direct`) |
| `src/neurocinema/heartrate.py` | heart rate from the PPG (`/nc/heart`) |
| `src/neurocinema/eeg.py` | EEG relative band powers (`/nc/eeg/*`) and electrode contact |
| `src/neurocinema/statuspage.py`, `static/status.html` | local status page for staff |
| `src/neurocinema/sim/` | virtual head and keyboard control |
| `oscrec.py` | `nc-osc-record` / `nc-osc-play`: record the OSC output, replay it to TouchDesigner |
| `bench/imu/` | IMU-only recording and replay, to compare orientation backends on real data |
| `bench/eeg/` | raw EEG bench recording (staff only) and replay through `eeg.py`, to tune the contact check |
| `config/installation.toml` | every setting, documented (mirrors the code defaults) |

## Not done yet

- A4: live-reloading the config while running; a live debug plot.
- A5: OS integration (auto-start, supervisor service, nightly reboot).
- Swapping headsets without a restart: proof of concept (`muse_direct`), not yet tested on hardware.
- Layer C (EEG band powers during `watching`): done in code, on by default; hardware soak run,
  contact thresholds to tune with `bench/eeg` (`docs/layer-c-plan.md`).
