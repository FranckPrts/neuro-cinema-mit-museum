# Neurocinema: head-tracking engine

Layer A of the Neurocinema installation. A visitor wearing a Muse 2 faces one of
three screens (one full-height target per screen: left, middle, right). The
engine streams where they aim and how long they have faced a target;
TouchDesigner decides what was chosen, and when to re-centre (`/nc/cmd/reset`)
or calibrate for the next visitor (`/nc/cmd/recalibrate`). There is no nod
(removed in 0.16.0); a head shake can re-centre, off by default (0.24.0,
[Shake re-centre](#shake-re-centre)). Splitting each screen into a
**top** and **bottom** half (six targets) is parked, one setting away (see
[Selection areas](#selection-areas)). The engine reads the headset's accelerometer + gyroscope and sends everything to
TouchDesigner over OSC. It recovers from dropouts and crashes by
itself.

```
Muse 2 ──BLE (in-process, muselsl's Muse class)──► ACC + GYRO 52 Hz, PPG, EEG
                   │
                   ▼
               nc-engine ── fusion ─ targets ─ state machine
                   │  ▲
         OSC :7000 ▼  │ OSC :7001
                TouchDesigner
```

nc-engine is the hub: TouchDesigner only talks to it. Its messages are
`/nc/...`. The
contract for TouchDesigner is the OSC reference below (and
`docs/osc-contract.csv` locally).

With `muse_direct`, the headset's EEG goes out on its own `/nc/eeg/...`
namespace ([EEG](#eeg-layer-c)); EEG is never recorded.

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
| `bash scripts/nc-notify-setup.sh` | `.\scripts\nc-notify-setup.ps1` ([Staff alerts](#staff-alerts-ntfy)) |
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

muselsl imports `pylsl` even though the engine does not use LSL, so the LSL
library must be installed: if `pylsl` cannot find it, install it (macOS:
`brew install labstreaminglayer/tap/lsl`).

## Running

**Without a headset** (virtual head, keyboard controlled):

```bash
nc-engine --sim
```

Keys: arrows to turn and look up/down, `1 2 3` face left/middle/right (the
active selection setup's centres), `s` next selection setup, `t b`
look up/down (top/bottom with the split on), `o` take the headset off/put it on, `c` drop
the connection, `k` calibrate now (as TouchDesigner's `/nc/cmd/recalibrate`),
`v` hand over (`/nc/cmd/handover`), `r` re-centre (`/nc/cmd/reset`), `q` quit. The virtual head starts idle:
move it (or press `o` twice) to pick it up (`in_hands`), then press `k` and
keep still for 2 s. With the status page's calibration mode on "when the
headset is picked up" (or `interaction.auto_calibrate = true`) picking it up
calibrates by itself.

**Closest to the museum without hardware** (headset manager, status page,
battery, heart rate, and the same keys): `nc-engine --sim-headsets`, see
[Headset manager](#headset-manager-proof-of-concept).

**With the headset:**

```bash
nc-engine
```

The engine connects to the headsets in `[headsets] registry` itself and
reconnects as needed; see [Headset manager](#headset-manager-proof-of-concept).

**No headset at all** (heartbeat, status page and commands only):

```bash
nc-engine --no-headset
```

**See what is sent**, without TouchDesigner:

```bash
nc-monitor
```

It prints a line when something changes; values that are re-sent all the time
(pose, progress, heart rate, EEG) share a live status at the bottom.
`--raw` prints every message.

Port 7000 can only be bound by one program. To watch alongside
TouchDesigner, add a second destination in `config/local.toml`:

```toml
[osc]
destinations = ["127.0.0.1:7000", "127.0.0.1:7002"]
```

and run `nc-monitor --port 7002`.

## Everything together: engine, viewer, monitor

```bash
nc-engine                     # headset -> /nc/... on 7000
python viewer/nc_viewer.py    # receives it, http://127.0.0.1:8080
```

One OSC port can be received by one program, but any number can send to it.
To keep TouchDesigner on 7000, send the engine to more ports
(`[osc] destinations = ["127.0.0.1:7000", "127.0.0.1:7002", "127.0.0.1:7003"]`
in `config/local.toml`) and run `nc-monitor --port 7002` and
`python viewer/nc_viewer.py --osc-port 7003`.

In VS Code, "Tasks: Run Task" has these ready: each `Try: ...` task (headset,
sim, sim headsets, with the viewer and monitor) first runs
`scripts/nc-cleanup.sh`, which stops whatever this repo left running and shows
who still holds the ports. From a terminal: `bash scripts/nc-cleanup.sh`
(Windows: `.\scripts\nc-cleanup.ps1`).

In the viewer: the calibration card (top right) shows what the engine was
calibrated with; the viewer reads it, the room, the selection setup and the
headset from the engine's status page (8081) once a second, not from OSC, so
the status page must be on. `r` runs the room check (the error at each screen). Everything reads the room `[targets] room` picks
(`config/rooms/<room>.toml`), so measure the room there first. See `viewer/README.md`.

## Recording and replaying sessions (for TouchDesigner work)

`nc-osc-record` saves what the engine sends on OSC; `nc-osc-play` sends it
again later with the original timing, so TouchDesigner can be built and tested
without a headset or a visitor. Only the engine's OSC output is recorded (pose,
targets, state, events): no sensor samples, and never
EEG: `/nc/eeg/...` is dropped on arrival, even with `--filter /nc/eeg`.

1. Have the engine also send to 7005, in `config/local.toml` (then restart it):

   ```toml
   [osc]
   destinations = ["127.0.0.1:7000", "127.0.0.1:7002", "127.0.0.1:7003", "127.0.0.1:7005"]
   ```

2. Record, Ctrl-C to stop (files go to `recordings/osc/`, which git ignores):

   ```bash
   nc-osc-record --name aim-left-top
   ```

3. Play back to TouchDesigner (stop `nc-engine` first, or both send to 7000):

   ```bash
   nc-osc-play --latest                  # newest recording -> 127.0.0.1:7000
   nc-osc-play FILE --loop --speed 0.5   # loop, half speed
   nc-osc-play FILE --start 30 --end 90  # one stretch, in seconds
   nc-osc-play FILE --filter /nc/state   # only these addresses (or --exclude)
   nc-osc-play FILE --info               # addresses and timed events, to pick --start/--end
   nc-osc-play FILE --to 192.168.1.20:7000   # TouchDesigner on another machine
   ```

Files are JSON Lines, one message per line with its time and OSC type tags, so
playback sends exactly the same types; they are written as messages arrive.
`nc-osc-play` also reads the NeuroTheater `osc_recorder.py` JSON files.
The first line records the recorder's version (`nc_version`), the last the
engine's (`engine_version`, from `engine_started`); older files have neither
and still play.

## First session with the real headset

1. `muselsl list` and put the headset's name in `config/local.toml`
   (`[headsets] registry = ["A=Muse-41D2"]`, see
   [Headset manager](#headset-manager-proof-of-concept)).
2. Run `nc-engine` and `nc-monitor`. Put the headset on (`in_hands`), look at
   the centre of the middle screen, press **Calibrate now** on the status page
   (or send `/nc/cmd/recalibrate`) and keep still until `calibrated`.
3. **Check the axes.** Turn right: `yaw` must go **positive**. Look up: `pitch`
   must go **positive**. If not, set `imu.invert_yaw` / `imu.invert_pitch`. If
   pitch barely moves when looking up and down, the headset's forward axis is
   not `x`: try the others in `imu.forward_axis` (and recalibrate).
4. Pick the room: `[targets] room` in `config/local.toml`, `"onx"` (20 ft
   square test room, the default) or `"mit-museum"` (250 x 234 in). Each is a
   file in `config/rooms/` (room size, where the visitor stands, eye height,
   which walls have screens, the gaps between each screen and its wall's
   edges); measure and fill in the UNCONFIRMED values, or add a file for a new
   room. The "Measuring a new room" guide walks through the tape measurements
   and writes the file. Screens are centred on their walls (one gap,
   `screens.inset_m`, on every edge) unless `[screens.left]`,
   `[screens.middle]` or `[screens.right]` give that screen its own
   `top_m`, `bottom_m`, `left_m`, `right_m` (left and right as seen facing
   it); any gap left out is `inset_m`. The engine works out the screens' yaws and edges
   from it (`[targets] from_room = true`), and the viewer reads
   the same config, so both use the same room. It is read at startup:
   restart them to change rooms. `python -m neurocinema.room [name]` prints the
   angles. Each room also names the selection setup it starts
   with (`[selection] setup`: ONX `narrow-centre`, MIT Museum `room`, the
   screens' edges); every setup stays switchable while running. With the top/bottom split
   on (`areas = "split"`), set `split_pitch_deg` if the screens' divider is
   not at the calibration gaze height.
5. Check aim with real visitors (see the checklist below). `/nc/state/target`,
   `/nc/progress/dwell` and the `motion` value in `nc-monitor` help.

## Status page: calibrate, put down, re-centre

`nc-engine` serves a local page for staff at http://127.0.0.1:8081, whatever
the source (`[status_page]`; `host = "0.0.0.0"` to open it from a tablet). Its
Engine card shows what the engine is doing, when it last calibrated and where
the gyro bias came from, four buttons and a calibration-mode switch. Each one
sends the engine the same command TouchDesigner would, through the same code,
and shows on the OSC monitor under that address (the page names it on hover):

- **Calibrate now**: the visitor wears the headset, looks at the centre of the
  middle screen and keeps still for 2 s; that gaze becomes straight ahead and
  level. Picking the headset up does not calibrate (it goes `in_hands`):
  TouchDesigner starts calibration with `/nc/cmd/recalibrate`, or staff press
  this. Press it also when the height looks off.
- **Hand over**: ends the visitor's session at once (as TouchDesigner does at
  the end of a chapter with `/nc/cmd/handover`): the engine goes `in_hands`,
  uncalibrated, until the next calibration.
- **Headset is on its stand**: the engine goes idle. It notices by itself when
  the headset is as quiet as a stand for 10 s: gyro standard deviation over
  2 s below 1.8x that headset's own noise on the stand (learned while idle,
  10 s minimum; headsets differ several-fold, about 0.08 to 0.3 °/s, and the
  same headset's stand noise can double from one put-down to the next; the
  line never goes above 0.45 °/s, below a still head). Each headset's stand noise is saved in
  `run/stand-noise.json` (by Bluetooth name) and reused after a restart, so a
  headset only needs to sit idle on its stand for 10 s once; it is relearned
  each time it idles there. Until then a session does not end by itself: use
  this button. There is no tilt rule by default, as a headset left in an odd
  position made it brittle (`idle_tilt_deg` turns it back on). The card shows
  the numbers live, and whether the stand noise is saved or learned now.
  While idle and still it learns the gyro bias ("On the stand": 5 s minimum,
  10 s better), and the next calibration starts from it.
- **Re-centre**: the visitor faces the middle screen; this resets the
  left/right drift (`/nc/cmd/reset`).
- **Calibration starts: when TouchDesigner says so / when the headset is
  picked up**: the calibration mode. "TouchDesigner" (the museum) waits for
  `/nc/cmd/recalibrate` after a pickup; "picked up" (no TouchDesigner, bench
  work) calibrates by itself, as before `in_hands` existed. It lasts until the
  engine restarts; `interaction.auto_calibrate` sets the mode at startup. The
  page shows the current mode (it is not sent on OSC).
- **Head shake re-centres: Off / On**: [Shake re-centre](#shake-re-centre).
  Off by default and after a restart, unless `shake.recentre = true`. Next to
  it: when the last shake was seen, or "re-centring when still".

| Button | OSC command |
|---|---|
| Calibrate now | `/nc/cmd/recalibrate` |
| Hand over | `/nc/cmd/handover` |
| Headset is on its stand | `/nc/cmd/idle` |
| Re-centre | `/nc/cmd/reset` |
| Calibration starts: when TouchDesigner says so / when picked up | `/nc/cmd/auto_calibrate 0` / `1` |
| Head shake re-centres: Off / On | `/nc/cmd/shake_recentre 0` / `1` |

The card's **Worn** line is `/nc/worn` with the evidence behind it: on a head,
in hands, not worn or no data, the reason, what the pulse sensor says, how many
electrodes are ok, and "EEG and heart rate paused on OSC" while they are
muted (`osc.mute_when_not_worn`, off by default; [Not worn](#not-worn-nc-worn)).

**Calibration and setup** (`#calibration`, read only): the active selection
setup (column yaws and centres, pitch limits, full or split columns), the IMU
calibration (backend, where the gyro bias came from, when it last calibrated,
yaw corrected by `/nc/cmd/reset` since, gyro samples clipped since) and the room
(room file or `[targets]` yaws, screen centres, column bounds). These were
`/nc/setup`, `/nc/calib/imu` and `/nc/calib/room` on OSC before 0.22.0; the
JSON is `"calibration"` in `GET /api/engine`, which the 3D viewer polls.

**OSC monitor**: http://127.0.0.1:8081/osc lists every OSC address the engine
sends (to `osc.destinations`) and receives (commands on 7001),
with its last value, age, rate and count. The dot is freshness (green = sent
within 2 s, grey = never); a red or amber bar flags what the value says
(disconnected, -1 = unknown, EEG bands unknown...), so a fresh
`/nc/state disconnected` is green-dot, red-bar. The parked `/nc/status`,
`/nc/eeg/status` and `/nc/headset` are listed only with `osc.send_status = true`. Rows that
went quiet on purpose show "(not worn)" with a grey dot and no warning, instead
of amber: the EEG signal while `/nc/worn` is -1 (no data), and, with
`osc.mute_when_not_worn` on, every muted EEG and `/nc/heart` row while it is 0
or -1 ([Not worn](#not-worn-nc-worn)). JSON at `/api/osc`.
The EEG signal addresses arrive 64 times a second each; the page shows their
rate and last value only.

**EEG page**: http://127.0.0.1:8081/eeg shows the headset's EEG live for staff:
a sweep per electrode coloured by its quality verdict, the spectrum, band
powers and blinks ([The /eeg page](#the-eeg-page)). The in-use headset's card
on the status page also shows the four verdicts as chips (hover for the pooled
SD).

**Heart page**: http://127.0.0.1:8081/heart shows the PPG heart-rate
estimator at work: raw light levels, the window and autocorrelation behind the
last estimate, and five minutes of history ([The /heart page](#the-heart-page)).

**State diagram**: http://127.0.0.1:8081/diagram draws the engine's states with
the current one highlighted, the progress tags filling and command tags flashing
as TouchDesigner (or a status page button) sends them. Clicking a purple command
tag sends that command, after a confirm in a box on the page (the same as the
status page's buttons).

## Staff alerts (ntfy)

The engine can push alerts to staff phones and desktops through
[ntfy](https://ntfy.sh) (`[notify]`, off by default). Messages are sent from
their own thread and retried for `notify.retry_for_s` (10 min) when the
network is down.

### Every alert, and switching them off

This is the full list. Each alert has a switch of the same name in
`[notify.messages]`: all are on by default, and `false` turns one off on that
machine, e.g. in its `config/local.toml`:

```toml
[notify.messages]
engine_started = false        # no "Engine started" on this machine
```

The status page's Staff alerts panel lists the ones switched off. With
`test = false` its Send button is greyed out.

<!-- From MESSAGES in src/neurocinema/notify.py: `python -m neurocinema.notify` prints this table.
     tests/test_notify.py fails if it differs. -->
| `[notify.messages]` switch | Text | Sent when | Priority | Tags |
| --- | --- | --- | --- | --- |
| `swap_soon` | `{headline}` | headset alert turns `swap_soon` (battery or time left low); muse_direct only | 4 (high) | `battery` |
| `offline` | `{headline}` | headset alert turns `offline` (no headset in use for a while); muse_direct only | 5 (max) | `warning` |
| `all_good` | `All good again: {headline}` | back to `ok` for 30 s, after a swap_soon or offline that was sent | 3 (default) | `white_check_mark` |
| `engine_started` | `Engine v{version} started` | the engine starts, after a clean stop last time | 2 (low) | none |
| `engine_restarted` | `Engine v{version} restarted after an unexpected stop (last running {last_running})` | the engine starts and `run/engine.running` is still there (crash, power cut, killed) | 5 (max) | `rotating_light` |
| `engine_stopped` | `Engine stopped` | clean stop: Ctrl+C, Ctrl+Break, SIGTERM, `run/engine.stop` | 3 (default) | none |
| `engine_error` | `Engine stopped after an error ({error})` | the main loop raised an error | 5 (max) | `rotating_light` |
| `test` | `{text}` (title: `{title} test`) | Send on the status page (off = the page cannot send tests) | 3 (default) | `speech_balloon` |

- The title is `[notify] title` (e.g. "NeuroCinema Mac"). `{headline}` is the
  status page's headline, e.g. "Swap headset A soon (18 %, about 12 min left)"
  or "Offline: no headset in use".
- Priority is ntfy's: 5 (max) may override Do Not Disturb, 2 (low) arrives
  without a sound, 3 is the default. Tags with an emoji name show as icons.
- Headset alerts go out only when the alert changes; the same one is not sent
  again within 10 min, and `all_good` only takes back an alert that was sent.
- To add or change an alert: edit `MESSAGES` in `src/neurocinema/notify.py`, keep
  the switches in `NotifyMessagesConfig` (`config.py`) and
  `config/installation.toml` in step, and paste the output of
  `python -m neurocinema.notify` over the table above.

### Turning it on

To try it with a test topic, on macOS or Windows:

1. Add a `[notify]` section with a new random topic to `config/local.toml`
   (never `installation.toml`; anyone who knows the topic can read it on ntfy.sh):

   | macOS / Linux (bash) | Windows (PowerShell) |
   | --- | --- |
   | `bash scripts/nc-notify-setup.sh` | `.\scripts\nc-notify-setup.ps1` |

   It prints the topic. It leaves an existing `[notify]` section alone.

   **Mac and Windows PC on the same phone subscription:** both machines use
   the same topic, each with its own title, so one subscription gets both
   and each alert says which machine sent it. Set up the Mac first (its topic
   is in the Mac's `config/local.toml`, `[notify] topic`, with
   `title = "NeuroCinema Mac"`), then run this on the Windows machine, from the
   repo folder, with the Mac's topic in place of `nc-test-...`:

   ```powershell
   .\scripts\nc-notify-setup.ps1 --topic nc-test-... --title "NeuroCinema PC"
   ```

   and restart the engine there. The topic is not written here because this
   file is committed and anyone who knows a topic can read it.

   By hand instead: generate a topic with
   `python -c "import secrets; print('nc-test-' + secrets.token_urlsafe(12))"`
   (the same command in bash and PowerShell), then add:

   ```toml
   [notify]
   enabled = true
   server = "https://ntfy.sh"     # or a local server, see below
   topic = "nc-test-..."
   title = "NeuroCinema"          # e.g. "NeuroCinema PC" to tell machines apart
   status_url = ""                # e.g. "http://neurocinema.local:8081": tapping a notification opens it
   ```

2. Subscribe to the topic in the ntfy app (iOS / Android: + , then the topic
   name; for a self-hosted server, set its URL) or open `<server>/<topic>` in a
   browser and allow notifications (on a Windows desktop, Chrome or Edge can
   install it as an app; it notifies while the browser or that app runs).
3. Restart the engine; the phone gets "Engine v0.x.y started". Open the status page
   and press **Send** under **Staff alerts (ntfy)** at the bottom. The line
   under it says when it went out, or why not.

Without internet (or to test offline), run ntfy on the machine and point
`server` at it (`--server http://localhost:2586` in the setup scripts):

| | macOS | Windows (PowerShell) |
| --- | --- | --- |
| install | `brew install ntfy` | `scoop install ntfy`, or the `ntfy_<version>_windows_amd64.zip` from [the releases](https://github.com/binwiederhier/ntfy/releases), with `ntfy.exe` on the Path |
| run | `ntfy serve --listen-http :2586 --base-url http://localhost:2586` | `ntfy serve --listen-http :2586 --base-url http://localhost:2586` |

http://localhost:2586/<topic> in a browser shows the messages.

Stopping: Ctrl+C (or Ctrl+Break on Windows), SIGTERM and the cleanup scripts
stop the engine cleanly and send "Engine stopped". Windows has no SIGTERM
for console programs, so `nc-cleanup.ps1` first creates `run\engine.stop`,
which the engine checks once a second (any script can do the same). Closing
the engine's console window, or Task Manager's End task, kills it at once:
the next start reports it as "restarted after an unexpected stop".

Limits: phones only get alerts while the museum network reaches the internet
(on iOS, instant push only comes through ntfy.sh, also for a self-hosted
server's upstream). Without internet, the status page with its alert sound on
is the alert channel: it beeps (three tones, then every 5 min) on swap soon,
offline and when it loses contact with the engine, and remembers the sound
setting across reloads (one tap on "Tap to turn alerts back on" after a
reload, as browsers require). A crash is only reported when the engine starts
again; restarting it automatically (launchd) is a separate task.

## Headset manager (proof of concept)

`source.kind = "muse_direct"` (the default, and the only headset source)
connects to the headset inside the engine (muselsl's `Muse` class, no
`muselsl stream`, no LSL), so the engine can read
the battery and switch headsets without a restart. The status page then also
shows the headsets, their battery and the swap buttons. That is not on OSC by
default (`/nc/headset` is parked: `osc.send_status`); the 3D viewer reads it
from the status page.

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

Swap: switch the old headset off, switch a charged one on, tap its row on
the page, pick it up, put it back on its stand (the page shows these as steps,
the current one lit). The engine only uses a headset once it sees it move:
gyro above `headsets.confirm_dps` (40 °/s) for `confirm_hold_s` (0.2 s), not
counting the first `confirm_ignore_s` (0.5 s) of the link, whose first readings
can spike. So the wrong one is never locked in, and headsets outside `registry`
are never connected. After every swap (each "Use this headset" tap, the same
letter again included; not a reconnect after a dropout), the engine waits for
the headset to lie still on its stand for `interaction.swap_stand_s` (5 s; 10 s
for a headset whose stand noise is not known yet) to learn its gyro bias there:
until then a pickup is ignored, so it neither goes to `in_hands` nor calibrates
by itself (the page says "Put headset E back on its stand"). Calibrate now still
works, and after `interaction.swap_stand_timeout_s` (20 s) it stops waiting. Status has three states: all good, swap soon (under 20 % or 30 min
left), offline (no headset in use for 60 s). Settings are in `[headsets]`.

Not verified on hardware yet: muselsl's battery reading (raw / 512) against
the Muse app, how often the Muse sends battery telemetry (the engine asks once
after 60 s if none arrived), and bleak running on a background thread on macOS.
The older `muse` source (a supervised `muselsl stream` read over LSL) was
removed on 2026-12-07; `source.kind = "muse"` or a `[muse]` section in a
config file now stops the engine with an error saying so.

## EEG (Layer C)

With `[eeg] enabled = true` (the default) and `source.kind = "muse_direct"`,
the engine reads the headset's four EEG electrodes (TP9 and TP10 behind the
ears, AF7 and AF8 on the forehead) at 256 Hz and, whenever a headset is in
use, on a head or on its stand, sends to TouchDesigner (on the stand it is
noise: gate on `/nc/worn`, see [Not worn](#not-worn-nc-worn)):

- each electrode's **signal** (band-passed 1–45 Hz, microvolts, 64 Hz);
- a **quality verdict** per electrode (0 off, 1 bad, 2 ok, 3 good);
- the **head average** of the relative band powers, one address per band
  (`/nc/eeg/delta` ... `/nc/eeg/gamma`), and of the absolute powers in dB
  (`/nc/eeg/delta_db` ... `/nc/eeg/gamma_db`).

Per-electrode band powers (relative and in dB) and detected **blinks** are on
the [/eeg page](#the-eeg-page) only (their OSC addresses were removed in
0.22.0). The 2 Hz `/nc/eeg/status` line is parked (`osc.send_status`, off by
default); the /eeg page and the status page show the same.

See the [OSC reference](#osc-reference). With any other source EEG is skipped,
with a note in the log. EEG roughly quadruples the Bluetooth notifications next
to the IMU, and a hardware soak run has not yet shown the gestures do not
suffer (`docs/layer-c-plan.md`, step 2): if they do, set `enabled = false` in
`[eeg]`. All the settings are in `[eeg]`, `[eeg.bands]`, `[eeg.quality]` and
`[eeg.blink]` of `config/installation.toml`, one line each.

Try it without hardware: `nc-engine --sim-headsets`, pick a headset on
http://127.0.0.1:8081 and open http://127.0.0.1:8081/eeg. The simulated
headsets stream an EEG-like signal: pink noise, a 10 Hz alpha rhythm, a little
mains at `line_hz`, and a blink every few seconds.

**How the values are made** (`src/neurocinema/eeg.py`, scipy.signal):

1. **Signal**: each electrode through one causal Butterworth band-pass,
   1–45 Hz (`band_lo_hz`, `band_hi_hz`; high-pass order 4, low-pass order 8 so
   60 Hz loses 27 dB) and a notch at the mains (`line_hz`), its state carried
   from packet to packet. It removes the ~800 µV offset, slow drift and mains;
   the highest band stops at 44 Hz, so nothing of interest is lost. The
   low-pass alone takes only 10 dB off 50 Hz, hence the notch.
   - **Mains frequency**: `line_hz` is 60 (Americas, the default) or 50
     (Europe and most of the rest of the world). Set it per machine in
     `config/local.toml` and restart the engine:
     ```toml
     [eeg]
     line_hz = 50.0
     ```
     It moves the notch, the line marked on the /eeg spectrum and the
     simulated headsets' mains.
   - `raw_filter = "none"` sends the true raw microvolts instead, with the
     offset; quality and blinks still use the band-passed signal.
   - On OSC the signal is thinned to 64 Hz (`raw_decimate = 4`) behind a
     28 Hz low-pass that stops aliasing: plenty for a waveform, a quarter of
     the messages. `raw_decimate` 2 or 1 sends 128 or 256 Hz. The engine
     itself (quality, spectrum, blinks) always works on all 256 samples.
2. **Spectrum**: Welch on the unfiltered signal, linearly detrended. Hann
   window of `psd_window_s` (2 s, 0.5 Hz bins), 50 % overlap, over the last
   `psd_span_s` (4 s), redone `update_hz` (4) times a second. Kept up to 64 Hz,
   so the /eeg page shows the room's mains line.
3. **Bands** (`[eeg.bands]`): delta 1–4, theta 4–8, alpha 8–13, beta 13–30,
   gamma 30–44 Hz, lower edge included. Each is the spectrum summed over the
   band times the bin width:
   - absolute in µV² (shown in dB on the /eeg page);
   - relative to the five bands' total (they sum to 1).
   The head average is the mean of the relative powers over the electrodes rated
   ok or good; when there is none, over every electrode that is on (bad and off
   included), so it keeps streaming instead of going to `-1`. Off a head that is
   noise: gate on `/nc/worn`. All `0` (unknown) only with no data, while the
   window fills, or when every electrode is a flat line.
4. **Quality verdict**: see [Tuning EEG signal quality and blinks](#tuning-eeg-signal-quality-and-blinks).
5. **Blinks**: on AF7 and AF8 together, see the same section.

Everything is `-1` (or, for the signal, 0.0 once and then nothing) with no
headset in use; on the stand everything streams, as noise
([Not worn](#not-worn-nc-worn)). The
bands are all `0` (unknown: they never send `-1`) until 2 s of signal have
arrived, after 1 s without data, and after a packet lost on every electrode,
until 2 s have arrived after the hole. A known set of relative bands sums to 1,
so five zeros can only mean unknown.
The /eeg page shows "moving" while the head turns faster than
`motion_dps` (15 °/s; `moving` on the parked `/nc/eeg/status`): nothing is
paused, but band values then mostly show the movement.

**What the bands mean, and don't**: relative values are shares, not levels, so
no per-visitor baseline is needed, and one band rising pushes the others down.
They are not evenly spread (delta usually the largest, gamma a few percent), so
scale each one on its own in TouchDesigner. On a Muse, delta mostly reflects
blinks, eye and head movement, and gamma mostly jaw and forehead muscles: they
say little about brain state. Those artifacts are deliberately not filtered out
(`docs/layer-c-design-notes.md`).

### Receiving EEG in TouchDesigner

- **Signal** (`/nc/eeg/tp9` ... `/nc/eeg/tp10`): an **OSC In CHOP** on port
  7000 with **Queued** on, so the samples that arrive between two frames are
  not dropped (they come in bursts at the engine's loop rate). Then a
  **Trail CHOP** of 3 s for a waveform. 64 values a second per electrode.
- **Quality and bands** (`/nc/eeg/quality`, `/nc/eeg/delta` ...
  `/nc/eeg/gamma`, `/nc/eeg/delta_db` ... `/nc/eeg/gamma_db`): an OSC In
  CHOP; each value becomes a channel.
- **Worn** (`/nc/worn`): gate the EEG and heart rate on it. While it is 0 the
  signal and bands still stream, but they are the stand's noise; while it is
  -1 the signal CHOP holds a flat 0.0 and the bands all 0: "no data", not a flat
  brain. See below.

### Not worn: /nc/worn

`/nc/worn` says whether the headset is on a head, on change and every second:

| worn | reason | when |
|---|---|---|
| `-1` | `no data` | no headset data (`disconnected`) |
| `0` | `on its stand` (or `waiting for its stand after a swap`) | `idle` |
| `1` | `calibrating`, `tracking`, `pulse` or `eeg contact` | `calibrating`, `active`; or `in_hands` with a pulse found by the PPG or at least two electrodes ok or good |
| `2` | `in hands` | `in_hands` without a pulse or EEG contact: picked up, maybe not on a head yet |

The engine state decides; the pulse sensor and EEG contact only tell a head
from hands in `in_hands`, and never end a session.

**By default (`osc.mute_when_not_worn = false`, since v0.17.0) every sensor
address streams whatever `/nc/worn` says**, and receivers gate on it:

- **The raw signal and the bands are only meaningful while
  `/nc/worn` is 1: gate on `/nc/worn` alone.** `/nc/eeg/quality` cannot tell
  a stand from a head: on the stand an electrode can read ok or even good
  (bench stand check, measured on headset E, 2026-12-08). On the stand (0) they are noise,
  and **the bands look like real data** (relative values that sum to 1): with
  no electrode ok or good the head average falls back to all of them and keeps
  streaming.
- **`/nc/heart`**: never -1. While the bpm is unknown it sends a placeholder,
  `heart_rate.unknown_bpm` (60), with **`age_s` -1** and quality 0: `age_s` -1
  is the only flag (a real 60 bpm has `age_s` 0 or more; quality is of the last
  attempt and cannot tell). Off a head it was always unknown (no false bpm in
  the stand check), but it is also unknown about half the time on a head: a
  bpm with `age_s` 0 or more means a head, the placeholder means nothing either way.
- **When `/nc/worn` goes to -1** (no data), no samples arrive, so the signal
  sends **0.0 once** per address, rather than leaving TouchDesigner frozen on
  the last real value; then the signal has nothing to send, and the bands and
  `/nc/heart` go on as unknown (bands all 0, `/nc/heart` as `60 0 -1 0` from then on: pulse history cleared).

**With `osc.mute_when_not_worn = true`** (the fallback, if the stand's noise is
a problem for TouchDesigner), while `/nc/worn` is 0 or -1 the engine stops
sending what it measures there:

- the EEG signal (`/nc/eeg/tp9` ... `/nc/eeg/tp10`, `/nc/eeg/aux`) sends **0.0
  once** per address, then nothing;
- the bands (`/nc/eeg/delta` ... `/nc/eeg/gamma`, and their `_db`) send **0 once** and
  `/nc/heart` its placeholder **once** (`60 0 -1 0`), then nothing.

An OSC In CHOP keeps the last value it got, so TouchDesigner then holds a flat
line (signal and bands at 0, heart rate at the 60 placeholder) instead of a random frozen value;
**`/nc/worn` is what says the flat line means "not worn"**. `/nc/eeg/quality`
and `/nc/engineHeartbeat` go on (and `/nc/eeg/status`, `/nc/status`,
`/nc/headset` when `osc.send_status` streams them), so staff see the contact
while putting the headset on. `in_hands` (2) streams
everything. When a visitor's session ends (back to `idle`, or
`/nc/cmd/handover`) the EEG and pulse history is cleared, so the next head
starts afresh (in both modes).

Every page says so too: the viewer's headset card ("on its stand", dots and
heart dimmed), the status page's **Worn** line ("paused on OSC" only while
muted), a "Not worn" banner on `/eeg`, "(not worn)" rows on `/osc` instead of
stale ones, and `NOT WORN` in `nc-monitor`'s live line.

### The /eeg page

http://127.0.0.1:8081/eeg, for staff (also linked from the status page and
`/osc`; works offline, plain canvas). From top to bottom:

- **Header**: headset, a streaming dot, sample rate, packet age, head still or
  moving, blinks in the last minute.
- **Not worn banner**: while `/nc/worn` is 0 or -1, "Not worn (reason): EEG
  is still sent to TouchDesigner, but it is not from a head" (or, with
  `osc.mute_when_not_worn`, "not sent ... until the headset is picked up") and
  the sweeps dimmed. The page always draws what the headset measures
  ([Not worn](#not-worn-nc-worn)).
- **One row per electrode**: a 3 s oscilloscope sweep of the band-passed
  signal, mean removed, on a shared fixed scale (± and − buttons; "lane = ±N µV").
  The trace is coloured by its verdict: green good, yellow ok, red bad, grey
  off. Next to it:
  - the verdict and the pooled SD, on a small scale with the off, ok and bad
    thresholds marked;
  - five relative band bars.
  Detected blinks are shaded on the AF7 and AF8 rows.
- **Power spectrum**: one line per electrode, 1–64 Hz in dB, the bands shaded
  behind it, mains marked.
- **Head average**: the five bands, relative or dB.

**Switching an electrode off.** Click an electrode's name (TP9, AF7, AF8,
TP10) to leave it out, for example one that keeps reading good while plainly
not touching the skin. Until it is clicked again, or the headset in use
changes:

- it is left out of the head average (`/nc/eeg/delta` ...) and of the count
  of good electrodes;
- its signal address (`/nc/eeg/<electrode>`) is not sent, and it reads -1 in
  `/nc/eeg/quality`;
- blinks stop while AF7 or AF8 is off (a blink needs both).

Its row stays on the page, greyed and struck through, with its verdict still
worked out, so staff can see when it is worth switching back on. The engine
log notes each switch. The page posts `POST /api/eeg/electrode` with
`{"electrode": "AF8", "enabled": false}`.

The page reads `GET /api/eeg?since=<seq>&session=<n>&state=<k>` ten times a
second: the new samples since the last call (the page keeps its own 3 s buffer)
and the latest verdicts, bands, spectrum, blinks and status, which are left out
(`null`) when unchanged since state `k`. The page stops polling while paused or
in a background tab, and redraws its side panels and spectrum only when the
state changes, so it can stay open all day.

### Tuning EEG signal quality and blinks

**What the verdict measures**: every 250 ms (`quality.epoch_s`), the standard
deviation of each electrode's band-passed (1–45 Hz) signal; the **median** of
those over the last 3 s (`quality.window_s`) is the pooled SD. Using the median
means one blink or electrode pop, a minority of the epochs, does not flip the
verdict. The pooled SD is then classed:

| Pooled SD | Verdict |
|---|---|
| below `off_below_uv` (1.5 µV) | 0 **off**: flat, not touching the skin |
| at or above `bad_from_uv` (22.5 µV) | 1 **bad**: noisy |
| at or above `ok_from_uv` (15 µV) | 2 **ok** |
| otherwise | 3 **good** |

A worse verdict must hold `worsen_s` (0.5 s, two epochs) before it is
reported, a better one `improve_s` (1 s). Changes to or from off apply at once.
An epoch spent mostly at the ends of the converter's range (railed) counts as
flat; this rule is ours.

**Where the defaults come from**: the BrainWaves project
(github.com/makebrainwaves/BrainWaves at commit 2085710):
- the method is in `src/renderer/utils/eeg/pipes.ts` (`parseMuseSignalQuality`);
- the thresholds are in `src/renderer/constants/constants.ts`;
- the blink detector is in `src/renderer/utils/eeg/exploreSignal.ts` (`ExploreSession.detect`).

They are empirical, from their tests on a real Muse. They raised the bad
threshold by 50 % after good TP9/TP10 contact read as noisy. They are not a
validated standard.

**Blinks** (`[eeg.blink]`), on AF7 and AF8. In their own words, an MNE-style
1–10 Hz EOG heuristic, not a validated classifier. Shown on the /eeg page only
(no OSC since 0.22.0), not wired to anything else.
- **Thresholds**: each electrode's signal is filtered to 1–10 Hz (the blink
  trace) and above 20 Hz (the muscle trace). A threshold per electrode,
  max(6 × SD of the blink trace, 3 × SD of the raw signal) over the last 2 s, is
  relearned while both electrodes are ok or good and quiet:
  - raw variance below `bad_from_uv`²;
  - muscle variance below 0.35 × the raw variance.
- **Pauses**: not quiet for 0.75 s stops detection; an electrode off stops it
  for 2 s.
- **A blink** starts when both blink traces pass their thresholds with the same
  sign. It counts if:
  - it lasts 100–400 ms;
  - the two traces correlate at 0.8 or more;
  - their peaks are within 3× of each other;
  - muscle energy is below 0.3 × blink energy;
  - (our addition, `min_amplitude_ratio`) the raw signal moved by at least the
    threshold. This stops the undershoot of a slow eye movement from counting.
- **Amplitude**: the larger raw peak-to-peak of AF7 and AF8 during the blink.
- **After each candidate**: 250 ms without detection.

**One set for every headset, on purpose**: all our headsets are Muse 2s with
the same amplifier and µV scale. Differences come from the wearer (hair, sweat,
fit) and from sensor wear, not from the unit, so there are no per-headset
settings.

**Symptom → setting**. Watch the pooled SD on /eeg with a well-fitted headset,
and retune with several visitors, not one. The EEG bench
(`bench/eeg/README.md`) records raw EEG under known conditions (staff only,
with consent) and suggests `ok_from_uv` and `bad_from_uv` from it.

| Symptom | Setting |
|---|---|
| Good contact shown as bad or ok | raise `quality.bad_from_uv` and `quality.ok_from_uv`, just above the pooled SD of well-fitted headsets (keep bad ≈ 1.5 × ok) |
| Verdict flickers | longer `quality.window_s` or `quality.worsen_s` |
| A lifted electrode not shown as off | raise `quality.off_below_uv` |
| Real blinks missed | lower `blink.blink_sd_factor` (6) and `blink.raw_sd_factor` (3) |
| Eye movements or jaw clenches counted as blinks | raise those factors, raise `blink.min_correlation` or `blink.min_amplitude_ratio`, lower `blink.max_muscle_ratio` |
| Traces drift or wander | raise `band_lo_hz` (display and quality only; bands use the unfiltered signal) |

**Never stored**: EEG is not written to disk, logged, or recorded by
`nc-osc-record` (it drops everything under `/nc/eeg/`). The status page and
`/eeg` hold the last few seconds in memory only. The engine logs only counts:
once a minute, per stream, how many samples arrived, IMU gaps, EEG chunks lost
and lost electrode packets, for the hardware soak run.

Not verified on hardware yet:
- the Bluetooth load (IMU loss and timing with EEG on);
- that preset p50 (PPG on) streams EEG on this firmware, and whether it carries
  AUX (`aux = true`);
- the quality and blink thresholds on our headsets;
- how often packets are lost.

## The /heart page

http://127.0.0.1:8081/heart, for staff (also linked from every status page
and the viewer's headset card; works offline, plain canvas). It shows how
`/nc/heart` is made (`src/neurocinema/heartrate.py`, `[heart_rate]` in the
config): every `update_every_s` (1 s) the last `window_s` (8 s) of one PPG
channel is band-passed 0.6–4 Hz and autocorrelated; the beat period is the
shortest-lag peak within 85 % of the highest one between 60/`max_bpm` and
60/`min_bpm` s, and its lag-corrected height is the quality. Each of these is
an **attempt**. From top to bottom:

- **Header**: headset, a streaming dot, PPG rate (64 Hz expected), packet age,
  head still or moving (gyro °/s), the pulse check (worn, not worn, waiting).
- **Not worn banner**, as on `/eeg`.
- **Now**: the heart rate in large type (amber while held, grey when unknown),
  and what is happening:

  | Phase | Meaning |
  |---|---|
  | measuring | the last attempt was accepted (quality ≥ `min_quality`) |
  | held | the last good bpm is kept, up to `hold_s` (15 s); the page counts it down |
  | paused | head turning faster than `motion_dps`: no estimate for one window; the page counts down |
  | filling | the window is not full yet, or has a gap over 0.5 s |
  | rejected | the last attempt's quality was too low, or it found no pulse peak |
  | no data | no PPG for over 1 s |

  Below it, the last attempt's quality against `min_quality`, the channel in
  use, and the `/nc/heart` values as sent (with a note when the bpm is the
  `age_s` -1 placeholder, or when it is muted).
- **Raw PPG**: the last 10 s of ambient, infrared and red, each lane scaled
  to its own range, the channel in use highlighted and the last attempt's
  window shaded; under them the gyro range with the `motion_dps` line.
- **What the estimator saw**: the last attempt's band-passed window, with a tick
  every estimated beat period.
- **Autocorrelation**: its height against bpm, the chosen beat period (its
  height is the quality), the highest peak when it is a different one (two
  beats), and the `min_quality` line.
- **History** (5 min): each attempt's bpm (filled: accepted; red ring:
  rejected; grey ring: worked out while the head moved, never used), the
  heart rate reported after each one, head-moving stretches, the quality with
  `min_quality`, and a strip with the pulse check.
- **Settings**: `[heart_rate]`, read-only.

While the head moves, the page still gets a **would-be** estimate every
second, for the page only: nothing sent or decided changes. It shows whether
`motion_dps` pauses more than it needs to.

**Trying another channel.** Click ambient, infrared or red to estimate from it,
for testing (the switch is not polished: it is meant for the first hardware
checks). It holds until "back to config channel" or until the headset in use
changes; the engine log notes each switch. The page posts
`POST /api/heart/channel` with `{"channel": "red"}` (`null`: the config's).

The page reads `GET /api/heart?since=<seq>&session=<n>&state=<k>` ten times a
second: new PPG samples, a small live part (phase, bpm, what `/nc/heart`
sends), and, once per attempt, the attempt with its window, autocorrelation and
the history (`null` when unchanged since `k`). Like `/eeg` it holds a few
seconds and the last five minutes of attempts in memory only, and stops polling
while paused or in a background tab. A visitor's session ending or the headset
changing clears it.

## Interaction

| State | Meaning | Leaves when |
|---|---|---|
| `disconnected` | no data from the headset | data returns (to `in_hands` if a visitor was mid-session, otherwise `idle`) |
| `idle` | headset not worn (attract mode) | strong motion (someone picks it up: `in_hands`), or `/cmd/start` / `/cmd/recalibrate` (`calibrating`) |
| `in_hands` | off its stand and moving, nobody calibrated (visitors pass it on between chapters) | `/cmd/recalibrate` or `/cmd/start` (`calibrating`); lying on its stand for `idle_still_s`, 10 s (`idle`, with `/progress/putdown`) |
| `calibrating` | "look at the middle screen and keep still" | 2 s of stillness (→ `active`). Only for a calibration the engine started by itself (calibrating on pickup): back to `idle` if that stillness was as quiet as the headset's stand (handled on the stand, then left there) |
| `active` | tracking: `/aimTile`, `/aimUv` and `/pose` are calibrated for this visitor; `/state/target` and `/progress/dwell` update | headset off (`idle`), `/cmd/handover` (`in_hands`), `/cmd/recalibrate` or `/cmd/start` (`calibrating`, a new visitor). `/cmd/reset` zeroes yaw and stays `active` |

- Calibration starts only when TouchDesigner says so (`/nc/cmd/recalibrate`
  or `/nc/cmd/start`), never because the headset moved: visitors hand it on
  between chapters. `/nc/cmd/handover` ends a visitor's session at once (e.g.
  at the end of a chapter), as `idle` does: the target drops and the app
  clears its EEG and heart-rate history.
- `/nc/cmd/recalibrate` (or `/nc/cmd/start`) from `active` also ends the
  session: TouchDesigner may start the next visitor with a calibration straight
  away, without a handover first. A reconnect in the middle of a visit still
  resumes it in `in_hands`.
- **Calibration mode** (shown on the status page; not on OSC since 0.22.0): for running without
  TouchDesigner, `/nc/cmd/auto_calibrate 1` (or the status page's switch, or
  `interaction.auto_calibrate = true` at startup) makes `in_hands` go straight
  on to `calibrating`: picking it up, a mid-session reconnect and a handover
  calibrate by themselves, at the first 2 s of stillness. Such a calibration is
  checked against the stand: if it was as quiet as the headset's stand, it is
  rejected and the engine goes back to `idle`. A calibration someone asked for
  (`/nc/cmd/recalibrate`, `/nc/cmd/start`, Calibrate now) is never rejected
  that way: a very still head can be as quiet as a stand (headset E: 0.39 °/s
  worn against a 0.41 °/s line).
- The engine does not select (since 0.16.0: no nods, no
  `/nc/state/selected`). TouchDesigner decides what was chosen from
  `/nc/state/target` and `/nc/progress/dwell`, which rises from 0 to 1 over
  `min_dwell_s` (1 s) of facing the same target and stays at 1 until the
  target changes.
- Yaw is integrated from the gyro and drifts. `/nc/cmd/reset` (the visitor
  faces the middle screen) and a calibration zero it, so TouchDesigner (or
  staff, with Re-centre) chooses when; with shake re-centre on, the visitor can
  too.

### Shake re-centre

Off by default (0.24.0; shake detection was removed in 0.16.0 and only its
re-centre came back). Switched by the status page's **Head shake re-centres**
buttons or `/nc/cmd/shake_recentre 0|1` while running, by `shake.recentre` at
startup. While `active`, a head shake (left-right-left: the yaw rate swings at
least `min_lobes` = 3 times, each above `peak_dps`, more yaw than pitch) drops
the target (`/nc/state/target -1`); once the head has been still for
`settle_s` (0.3 s; `timeout_s`, 3 s, at the latest) yaw is zeroed exactly as by
`/nc/cmd/reset`: `/nc/event reset`, and the target comes back. The state stays
`active` (no `resetting`), nothing selects, and a nod does nothing. A shake fast
enough to clip the gyro (245 °/s) still re-centres: the zeroing after it erases
the yaw lost while clipped. In the simulator `h` shakes the head. Settings in
`[shake]` (`config/installation.toml`).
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
  `/nc/state/target` are unchanged; only which angles
  map to which column changes.

### Selection areas

`[targets] areas` says how each column is divided:

- `"full"` (default): one full-height target per column. Surface IDs `"0"`
  `"1"` `"2"` (left, middle, right).
- `"split"` (parked): top and bottom halves divided by pitch at
  `split_pitch_deg`, with a `pitch_hysteresis_deg` dead band: six targets, surface IDs `"0.0"` (left top)
  to `"2.1"` (right bottom).

To turn the split back on, set it for every setup in `config/local.toml` (or
`config/installation.toml`):

```toml
[targets]
areas = "split"
```

or for one selection setup only, with `areas = "split"` in its table in
`config/selection_setups.toml`. A setup's `split_pitch_deg` is kept either way
and only divides with `"split"`. The status page's calibration card (and so
the viewer) gets the active setup's `areas`, so the viewer draws three or six
regions. Other shapes would be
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
those two estimates differ: yaw, targets and re-centring are shared.
`bench/imu/` replays headset recordings through both to compare them. VQF can
only follow a gyro bias up to `imu.vqf_bias_clip_dps`
per axis (10 °/s; headset C has about 6 °/s on one axis). Above it pitch is
off by a few degrees, and the engine logs a warning at calibration.

## OSC reference

Engine → TouchDesigner (default `127.0.0.1:7000`):

| Address | Arguments | When |
|---|---|---|
| `/nc/engineHeartbeat` | uptime_s (float) | 1 Hz, always. No heartbeat for ~3 s means the engine is down. The engine's, not the wearer's heart rate (that is `/nc/heart`); was `/nc/heartbeat` before v0.13.0. |
| `/nc/status` | connected (0/1), packet_age_ms (int, -1 = never), rate_hz (float), motion_dps (float, -1 = unknown) | parked: `osc.send_status` (off by default since 0.22.0; true streams it at 2 Hz). The status page shows the same |
| `/nc/headset` | label (string, `""` = none), battery_percent (float, -1 = unknown), minutes_left (float, -1 = unknown), phase (`no_headset` `connecting` `confirming` `active` `reconnecting`), alert (`ok` `swap_soon` `offline`) | parked: `osc.send_status` (true: 2 Hz, `muse_direct` only). The status page shows the same |
| `/nc/heart` | bpm (float; never -1: while unknown, the placeholder `heart_rate.unknown_bpm`, 60), quality (0..1, of the last estimate; 0 with the placeholder), age_s (float, seconds since bpm was measured; **-1 = unknown: bpm is the placeholder**), moving (int, 1 = head moving, estimates paused) | 2 Hz, `muse_direct` with `heart_rate.enabled`, whatever `/nc/worn` says; `/nc/worn` → -1: `60 0 -1 0` from then on (pulse history cleared). Off a head bpm stays unknown (no false bpm measured), but it is also unknown about half the time on a head. With `osc.mute_when_not_worn`: while `/nc/worn` is 0 or -1, `60 0 -1 0` once, then nothing ([not worn](#not-worn-nc-worn)) |
| `/nc/eeg/tp9` `/nc/eeg/af7` `/nc/eeg/af8` `/nc/eeg/tp10` (`/nc/eeg/aux` with `eeg.aux`) | µV (float), band-passed 1–45 Hz unless `eeg.raw_filter = "none"` | 64 Hz each (`eeg.raw_decimate` = 4; 2 or 1: 128 or 256 Hz), in bursts at the loop rate, while a headset is in use; on the stand (`/nc/worn` 0) it is noise: gate on `/nc/worn`; when `/nc/worn` goes to -1: 0.0 once, then nothing (a flat line in TouchDesigner). With `osc.mute_when_not_worn`: while `/nc/worn` is 0 or -1, 0.0 once, then nothing ([not worn](#not-worn-nc-worn)). `muse_direct` with `eeg.enabled` and `eeg.send_raw`. See [EEG](#eeg-layer-c). |
| `/nc/eeg/quality` | tp9, af7, af8, tp10 (int each): 0 off, 1 bad, 2 ok, 3 good; all -1 = no headset; one -1 = switched off on /eeg | 4 Hz (`eeg.update_hz`), also while not worn |
| `/nc/eeg/delta` `/nc/eeg/theta` `/nc/eeg/alpha` `/nc/eeg/beta` `/nc/eeg/gamma` | relative power (float 0..1), head average over the ok and good electrodes, or over every electrode that is on when none is ok or good; one value per address (one CHOP channel per band); all five 0 = unknown (no data, filling, or all flat; never -1) | 4 Hz; streams on the stand too (noise, sums to 1): gate on `/nc/worn` (not on `/nc/eeg/quality`, which reads ok or good on the stand too). With `osc.mute_when_not_worn`: while `/nc/worn` is 0 or -1, 0 once, then nothing ([not worn](#not-worn-nc-worn)). Delta and gamma mostly carry eye and muscle activity on a Muse. Per-electrode bands (`/nc/eeg/bands/*`) and `/nc/eeg/bands` were removed in 0.22.0, `/nc/eeg/blink` too: they are on the /eeg page |
| `/nc/eeg/delta_db` `/nc/eeg/theta_db` `/nc/eeg/alpha_db` `/nc/eeg/beta_db` `/nc/eeg/gamma_db` | absolute power, dB (float, 10 log10 uV^2, can be negative), head average over the same electrodes as `/nc/eeg/delta` ...; one value per address; all five 0 = unknown (no data, filling, or all flat; never -1) | 4 Hz, with the relative bands; same gating and muting. Unlike the relative values it does not sum to 1: it rises with overall signal (bad contact, muscle, movement), so gate on `/nc/worn` and read it with `/nc/eeg/quality`. New in 0.23.0 (the per-electrode `/nc/eeg/bands/<electrode>/db` stays removed) |
| `/nc/eeg/status` | streaming (0/1), rate_hz (float, samples per second per electrode), packet_age_ms (int, -1 = never), good_count (int, electrodes ok or good), moving (0/1, head turning faster than `eeg.motion_dps`), label (string, `""` = none) | parked: `osc.send_status` (true: 2 Hz, also while not worn). The /eeg page shows the same |

The engine's output comes in three groups, plus progress and health:

- **aim**: `/nc/aimTile`, the screen the gaze is on, and `/nc/aimUv`,
  where it falls across the three screens taken as one strip;
- **absolute**: `/nc/pose`, the head's yaw, pitch and roll;
- **state**: `/nc/state`, `/nc/state/target`: the interaction state and the
  target aimed at; `/nc/worn`,
  whether the headset is on a head (while it is not, EEG and heart rate go
  quiet: [Not worn](#not-worn-nc-worn));
- **progress**: `/nc/progress/*`, how far each pending state change has got.
  A change that completes sends 1.0 for one frame, then 0.

Surface IDs (strings) name the selection targets: the wall index as in
`/nc/aimTile` (`0` left, `1` middle, `2` right), then `.area` when the columns are
split (`.0` top, `.1` bottom): `"1"`, `"2.1"`. `"-1"` = none.

| Address | Arguments | When |
|---|---|---|
| `/nc/aimTile` | tile (int: `0` left, `1` front = middle screen, `2` right, `-1` off the screens) | 30 Hz whenever connected; while disconnected (also from boot) a resting 0 0 0 = straight ahead at the middle screen, 1 Hz with the snapshot; in every state (calibrated for this visitor only while `/nc/state` is `active`: gate on it) (with each `/nc/pose`, just before `/nc/aimUv`). See [aimTile, aimUv](#aimtile-aimuv) |
| `/nc/aimUv` | u, v (floats; u 0..1 across all three screens as one strip, v 0..1 up a screen) | 30 Hz whenever connected; while disconnected (also from boot) a resting 0 0 0 = straight ahead at the middle screen, 1 Hz with the snapshot; in every state (calibrated for this visitor only while `/nc/state` is `active`: gate on it) (with each `/nc/pose`). See [aimTile, aimUv](#aimtile-aimuv) |
| `/nc/pose` | yaw, pitch, roll (degrees) | 30 Hz whenever connected; while disconnected (also from boot) a resting 0 0 0 = straight ahead at the middle screen, 1 Hz with the snapshot; in every state (calibrated for this visitor only while `/nc/state` is `active`: gate on it). Before the first calibration pitch and roll are 0 and yaw counts from connection. + = right / up / right ear down. yaw is -180 to 180, 0 = middle screen |
| `/nc/state` | `disconnected` `idle` `in_hands` `calibrating` `active` | on change, and every second (`resetting` was removed in 0.16.0) |
| `/nc/state/target` | surface (string, `"-1"` = none) | on change, and every second. The target aimed at, with hysteresis. Since 0.16.0 no age argument, and no `/nc/state/selected`: the engine does not select |
| `/nc/progress/calibration` | 0.0 to 1.0 | 30 Hz, always (0 unless `calibrating`): calibrating → active |
| `/nc/progress/dwell` | 0.0 to 1.0 | 30 Hz, always (0 unless `active`): time facing the current target / `min_dwell_s` (1 s), held at 1.0 until the target changes |
| `/nc/progress/putdown` | 0.0 to 1.0 | 30 Hz, always: as still as the stand for `idle_still_s` → `idle`, from `active` or `in_hands` (drops to 0 when the headset moves) |
| `/nc/phase` | `choosing` / `watching` | on change, and every second. Echoes `/nc/cmd/phase`; nothing in the engine depends on it since the camera relay was removed (0.22.0) |
| `/nc/worn` | worn (int: `-1` no data, `0` on its stand, `1` on a head, `2` in hands), reason (string) | on change, every second, and on `/cmd/snapshot`. EEG and `/nc/heart` stream whatever it says (since v0.17.0): gate on 1 alone. When it goes to -1 the EEG signal sends 0.0 once. With `osc.mute_when_not_worn`: while 0 or -1, signal 0.0, bands 0 and heart `60 0 -1 0` once, then nothing. See [Not worn](#not-worn-nc-worn) |
| `/nc/event` | name [args] | `engine_started <version>` (version string e.g. `0.12.3`, since 0.12.3; older engines send no arg), `engine_stopped`, `calibrated`, `calibration_slow`, `reset` (also after a head shake, with shake re-centre on), `setup <name>` (`nod`, `shake`, `selected`, `nod_ignored` were removed in 0.16.0) |

Removed in 0.22.0: `/nc/auto_calibrate` (the status page shows the calibration mode), and `/nc/setup`, `/nc/calib/imu`, `/nc/calib/room` (the status page's [Calibration and setup](#status-page-calibrate-put-down-re-centre) card, `"calibration"` in `GET /api/engine`).

TouchDesigner → engine (default `127.0.0.1:7001`):

| Address | Effect |
|---|---|
| `/nc/cmd/start`, `/nc/cmd/recalibrate` | start calibration now (from any state with data; the only way out of `in_hands` to `calibrating`). From `active` it ends the visitor's session (a new visitor) |
| `/nc/cmd/handover` | end the visitor's session now (`active` → `in_hands`); ignored in other states |
| `/nc/cmd/auto_calibrate` `0\|1` | calibration mode: 0 = wait for `/nc/cmd/recalibrate` (default), 1 = calibrate by itself on pickup (no TouchDesigner). Until the engine restarts |
| `/nc/cmd/reset` | zero yaw now (the visitor faces the middle screen); from `idle` or `in_hands` only while a calibration is held |
| `/nc/cmd/shake_recentre` `0\|1` | 1 = a head shake while `active` re-centres (as `/nc/cmd/reset`, after the head settles), 0 = off (default). Until the engine restarts; not echoed on OSC (status page). Since 0.24.0 |
| `/nc/cmd/idle` | back to attract mode |
| `/nc/cmd/phase` `choosing\|watching` | set the phase, echoed on `/nc/phase`; nothing in the engine depends on it since 0.22.0 |
| `/nc/cmd/restart_stream` | reconnect the current headset |
| `/nc/cmd/ping` [args] | replies `/nc/pong` [args] |
| `/nc/cmd/snapshot` | re-send state, phase, target and worn now (and the resting pose and aim while disconnected) |
| `/nc/cmd/setup` [name] | switch selection setup (sends `/nc/state/target -1`, then re-classifies; yaw and calibration are kept). Unknown name: a warning, no change. No name: re-read `config/selection_setups.toml` and re-apply the active setup |

TouchDesigner tips: string messages (`/state`, `/state/target`,
`/event`) need an **OSC In DAT**; numeric ones (`/aimTile`, `/aimUv`,
`/pose`, `/progress/*`, `/eeg/delta` ...) work well in an **OSC In CHOP**. Every
`/progress/*` is sent all the time (0 when not under way), so a CHOP channel
never stays stuck at its last value. `/state`, `/state/target`
and `/phase` repeat every second, so a TouchDesigner that
starts after the engine catches up by itself.

### aimTile, aimUv

Where the gaze ray (yaw and pitch, from the eyes) meets the wall the yaw faces.
Floor and ceiling are ignored (each wall is an infinite plane), so the gaze
always belongs to a wall.

- **u** runs across the left, front and right screens as **one continuous
  strip**, for a single render spanning all three: 0 = the left screen's left
  end, 1 = the right screen's right end. It does not restart from one screen
  to the next. Each screen takes its share by width (MIT Museum: left
  0–0.326, front 0.326–0.674, right 0.674–1; the front screen is wider). The
  corner gaps between screens (MIT Museum 3.7 cm each side; per screen when the
  room file gives its own gaps) are left out: u holds at the join while the
  gaze crosses one. With off-centre screens, straight ahead is no longer u 0.5.
- Past the strip's ends u carries on in metres along the walls and round the
  back wall, below 0 on the left side and above 1 on the right, flipping
  between the two straight behind the visitor (yaw 180°).
- **v**: metres above the screen's bottom edge ÷ screen height, each screen's
  own (they differ when the room file gives screens their own top and bottom
  gaps). It runs 0 to 1 across the screen and carries on linearly
  past its edges: v = 1.5 is half a screen height above the top. v is clamped
  to -2..3 (it grows without bound as the pitch nears ±90°).
- **tile** (`/aimTile`) is 0..2 while the gaze is on that wall's screen. Above
  or below a screen, in the corner gaps and on the back wall it is -1; u and v
  are still sent.
- u and v are proportional to distance on the screens, not to head angle. In
  the MIT Museum room, 10° of yaw gives u 0.55, 20° gives 0.61, the front
  screen's right edge (u 0.674) is about 30.5°, 60° gives 0.87 and 90° 0.97;
  v = 1 (the top) is about 15° of pitch, v = 2 about 40°. Both move less per
  degree on the side walls (closer) than on the front wall, and less towards
  a wall's far ends.
- One unit of u and one of v are different lengths (MIT Museum: u spans the
  strip's 18 m, v a screen's 3 m); scale by the strip's aspect ratio for a
  round cursor.
- v depends on `eye_height_m` and `ceiling_m`, both still unconfirmed in the
  room files, and head pitch is not eye gaze: treat v as approximate until the
  room is measured.

## Recovery

| Failure | What happens |
|---|---|
| Headset drops out / out of range | no samples for `headsets.stale_after_s` (2 s) → `disconnected`, status page phase `reconnecting` → the same headset is retried every `headsets.reconnect_interval_s` (5 s) → on return mid-session, `in_hands` until TouchDesigner recalibrates |
| No headset in use for 60 s | status page alert `offline` (staff notification if `[notify]` is on) |
| Engine crashes | the Bluetooth link closes with the process; on restart the engine reconnects to the registry's headsets |
| Headset taken off | as quiet as on its stand (gyro std < 1.8x its stand noise, at most 0.45 °/s) for 10 s → `idle`; picking it up → `in_hands` |
| Headset knocked or straightened on its stand | → `in_hands`, then back to `idle` after 10 s as quiet as the stand. Calibrating on pickup: the calibration settles as quiet as the stand → rejected, back to `idle`, so the stand pose is never taken for "straight ahead" (needs the stand noise, saved per headset) |

Restarting the engine itself after a crash, starting at login and nightly
reboots are handled by the operating system (milestone A5, once the host OS is
chosen). Logs: `logs/neurocinema.log` (rotated, 5 × 2 MB). A fault that keeps
repeating is written in full once, then counted in one line every 10 minutes
(`logthrottle.py`), so it cannot push the history out. While Bluetooth scans
fail (Bluetooth off), they are retried less often, up to once a minute. No
sensor data is ever written to disk.

## Field-test checklist

- [ ] Axes correct (turn right → yaw +, look up → pitch +)
- [ ] Faced-target accuracy after 5+ minutes without a re-centre (drift)
- [ ] Target and dwell steady while visitors talk, laugh and look around
- [ ] Re-centre (`/nc/cmd/reset`) lands within a few degrees of 0
- [ ] Time from putting the headset on to a steady target
- [ ] Tall and short visitors, glasses, long hair, loose fit
- [ ] Each headset sat idle on its stand for 10 s once (status page: "Stand
      noise" shows a value, not "learning")
- [ ] `idle` triggers when the headset is put down, and not while a visitor
      watches still (tune `idle_floor_factor` with the status page's
      put-down check and stand noise, per headset)
- [ ] Calibrations log `from idle`: the headset rests on its stand, switched
      on, at least 10 s before the next visitor
- [ ] Recovery: headset switched off and on, out of range and back, engine killed

## Versioning

Every pushed commit carries its own version, `MAJOR.MINOR.PATCH`, tagged
`vX.Y.Z`. The version is written in one place only: `__version__` in
`src/neurocinema/__init__.py` (`pyproject.toml` reads it). The engine log,
the status, OSC and EEG pages (top bar, and `GET /api/version`), the viewer,
`/nc/event engine_started <version>`, the ntfy "Engine started" message and
OSC recordings all show it. What changed in each version: [CHANGELOG.md](CHANGELOG.md),
with OSC and config changes under their own heading.

- **MINOR** (0.x.0): a milestone (a new sensor, page or subsystem) or any change
  a receiver can see: an OSC address, type or meaning changed or removed, an
  engine state or transition changed, a default that changes behaviour, a config
  key renamed or removed.
- **PATCH** (0.x.y): every other push: fixes, tuning, docs, tests, tooling,
  small additive features.
- **1.0.0**: engine logic locked: the OSC contract (the OSC reference above),
  the engine states and the config schema are frozen; after it, 1.x only adds.
  Thresholds and tuning values may still change.
- **2.0.0**: ready for the museum (installed, auto-starting, staff-operable,
  soak-tested on site).

A bump touches only `__init__.py` and `CHANGELOG.md`.

## Code map

| Path | What |
|---|---|
| `src/neurocinema/__init__.py`, `CHANGELOG.md` | the version (the only copy) and what changed in each |
| `src/neurocinema/fusion.py` | gravity + gyro → yaw / pitch / roll, bias tracking, calibration |
| `src/neurocinema/fusion_vqf.py` | optional VQF backend for "up" and the gyro bias (`imu.backend = "vqf"`) |
| `src/neurocinema/targets.py` | yaw/pitch → a target per column (or six, top/bottom, with `areas = "split"`), with hysteresis |
| `src/neurocinema/setups.py`, `config/selection_setups.toml` | named selection setups: the yaw range of each column |
| `src/neurocinema/room.py` | room and screens from `config/rooms/<room>.toml`: screen yaws for the targets, `/aimTile` and `/aimUv` (u across the screens as one strip), gaze hits for the viewer |
| `src/neurocinema/engine.py` | the state machine and OSC messages |
| `src/neurocinema/app.py` | main loop, status, commands |
| `src/neurocinema/logthrottle.py` | keeps a repeating fault from filling the log |
| `src/neurocinema/sources/` | simulator and no-headset inputs |
| `src/neurocinema/ble.py`, `headsets.py` | in-process headset link, registry, swaps, battery, PPG and EEG streams (`muse_direct`) |
| `src/neurocinema/heartrate.py` | heart rate from the PPG (`/nc/heart`) |
| `src/neurocinema/eeg.py` | EEG: band-pass, spectrum and band powers, quality verdict (`/nc/eeg/*`), blinks, the /eeg page's feed |
| `src/neurocinema/statuspage.py`, `static/status.html`, `osc.html`, `eeg.html` | local status page for staff, the OSC monitor and the EEG page |
| `src/neurocinema/notify.py` | staff alerts through ntfy: headset alerts, engine started / stopped / restarted, status page test, `scripts/nc-notify-setup.*` turns them on |
| `src/neurocinema/sim/` | virtual head and keyboard control |
| `oscrec.py` | `nc-osc-record` / `nc-osc-play`: record the OSC output, replay it to TouchDesigner |
| `bench/imu/` | IMU-only recording and replay, to compare orientation backends on real data |
| `bench/eeg/` | raw EEG bench recording (staff only) and replay through `eeg.py`, to tune the quality thresholds |
| `config/installation.toml` | every setting, documented (mirrors the code defaults) |

## Parked and decided

- **Camera relay** (`/nc/cam/*`, engine port 7004, `[camera]`, `--no-camera`):
  removed in 0.22.0; the museum setup is headset + viewer + monitor. A
  `[camera]` section in a config now stops the engine with an error saying so.
  `bench/camera` stays in the repo as a parked tool, but its `--osc` output has
  no receiver in the engine any more.
- **Status lines on OSC** (`/nc/status`, `/nc/eeg/status`, `/nc/headset`):
  parked in 0.22.0, off by default; `osc.send_status = true` streams them again
  at 2 Hz. The status page and /eeg page show the same.
- **Phone as a Bluetooth-to-WiFi relay** (Muse SDK app or Mind Monitor on a
  phone): decided against (research 2026-11-12). The headset stays on the direct
  in-process link (`muse_direct`). A Mind Monitor OSC input could be added later
  as a fallback or a range test. If range or Mac Bluetooth becomes a real
  problem in the room, the relay to build is a small Linux computer near the
  stand running this code, not a phone.
- **muselsl + LSL source** (`source.kind = "muse"`): removed on 2026-12-07 in
  favour of `muse_direct`.

## Not done yet

- A4: live-reloading the config while running; a live debug plot.
- A5: OS integration (auto-start, supervisor service, nightly reboot).
- Swapping headsets without a restart: proof of concept (`muse_direct`), not yet tested on hardware.
- Layer C (EEG signal, quality, bands and blinks): done in code, on by default; hardware soak run,
  quality and blink thresholds to tune with `bench/eeg` (`docs/layer-c-plan.md`).
- EEG timing: samples are stamped by arrival, which carries Bluetooth jitter, and the headset's
  crystal drifts from the computer's (~70 ppm, ~170 ms after 40 min, as measured by the BrainWaves
  project, `src/renderer/utils/eeg/muse.ts` `createMuseClock`). Fine for live display and bands; if
  EEG ever has to be aligned with events, rebuild sample times from the packet counter with a
  minimum-arrival floor, as they do.
