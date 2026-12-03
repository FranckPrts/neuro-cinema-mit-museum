# EEG bench: record raw EEG under known conditions, tune the contact check

Records the Muse's raw EEG (four electrodes, 256 Hz) and IMU while a
participant follows spoken prompts, then replays it through the engine's own
EEG code (`src/neurocinema/eeg.py`) to show, per condition and electrode,
what the engine decides and why, and to suggest contact thresholds.

**This is raw EEG.** Staff-only bench sessions, with the participant's
consent, under a code (`P01`), never during visits. `nc-engine` never records
EEG. Recordings go to `bench/eeg/recordings/`, which git ignores; keep them off
shared drives.

## Recording (about 5.5 minutes)

1. **Stop `nc-engine`**: a Muse accepts one Bluetooth connection, and the
   recorder connects to it the way the engine does (`muse_direct`, same preset,
   same timestamps).
2. Run, with the headset's label from `[headsets] registry`:

   ```bash
   python bench/eeg/record.py --participant P01 --headset E
   ```

   Lift the headset off its stand when asked (that confirms it), then **put it
   back on the stand**: the session starts there. Follow the voice:

   | Phase | Seconds | What to do | What it shows |
   |---|---|---|---|
   | stand | 30 | headset on its stand | what "no contact" looks like on this headset |
   | put_on | 30 | put it on and settle it | (skipped in the analysis) |
   | open | 45 | still, eyes open, middle screen | the baseline |
   | closed | 45 | still, eyes closed, relaxed | alpha should rise: the pipeline works |
   | blinks | 20 | blink at each prompt | delta on AF7 / AF8, must stay "good" |
   | clench | 24 | clench / relax at the prompts | gamma, mostly TP9 / TP10, must stay "good" |
   | look | 40 | look around the screens | head movement |
   | watch | 60 | watch the middle screen, relaxed | the real use |
   | off | 30 | take it off, back on the stand | "no contact" again |

   While it records, the bottom line shows the engine's live verdict per
   electrode with its std and mains ratio, e.g. `TP9 OFF  412uV 0.3x`.

   `--quick` runs a 2-minute version; `--no-voice` prints the prompts only;
   `--fake-headset` tries it all without a Muse.

3. Analyse:

   ```bash
   python bench/eeg/analyse.py bench/eeg/recordings/P01_20261202-091500
   ```

## Reading the analysis

**Per phase and electrode**: the share of 2 s windows the engine called good,
poor or off, then what that came from:

- **std** (µV, after removing the slow drift): below `contact_min_std_uv` =
  flat (off); above `contact_max_std_uv` = floating (off). Worn, a Muse
  electrode is typically 5 to 50 µV, more with blinks and clenches.
- **mains** (the 60 Hz power divided by the 1–45 Hz power): above
  `contact_max_line_ratio` = poor. Electrodes that touch the skin badly pick
  up mains; a dry electrode under hair (TP9 / TP10) often does.
- **railed**: share of samples pinned at the ends of the range (±1000 µV);
  over 5 % = off.

Then **band powers** per phase (the median share), with `unknown` = windows
with no usable electrode, and the head's turn rate. Eyes closed should show
more alpha than eyes open; if not, the contact is suspect.

**The suggestion** widens the thresholds just enough that every worn phase
reads good (the worst worn std and mains ratio, plus a margin; never below
100 µV and 0.5x, so one calm session does not shut out the next visitor), then
checks the stand: a `WARNING` means the stand and a head would look the same
with those values. The analysis is replayed with the suggestion, so you see
what it changes. Try your own values:

```bash
python bench/eeg/analyse.py SESSION --set contact_max_line_ratio=3 --set contact_max_std_uv=400
```

When the values look right on a few people and headsets, put them in
`[eeg]` in `config/installation.toml` (for everyone) or `config/local.toml`
(this machine), and restart the engine.

## Tips for useful sessions

- Record **each headset** once, and **two or three people** with different
  hair; TP9 / TP10 behind the ears vary most.
- Record in the **room itself**: mains pickup depends on the cables and
  screens around.
- Note anything odd in the participant code's session (`P01-hair`, `E-wet`),
  not names.
- Wetting the ear pads a little is a fair test of how much is contact.

Tests: `python -m pytest bench/eeg`.
