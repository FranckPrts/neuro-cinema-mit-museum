from dataclasses import asdict
from pathlib import Path

import pytest

from neurocinema.config import Config, ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_installation_toml_mirrors_defaults():
    # Without the room step, which fills the screen yaws from config/rooms/<room>.toml.
    # The selection setup is left to the room file ([selection] setup).
    site = asdict(load_config([ROOT / "config" / "installation.toml"], apply_room=False))
    assert site == asdict(Config())


def test_later_files_override(tmp_path):
    a = tmp_path / "a.toml"
    a.write_text("[targets]\nfrom_room = false\nleft_yaw_deg = -50\n")
    b = tmp_path / "b.toml"
    b.write_text("[targets]\nleft_yaw_deg = -45.5\n[gestures.nod]\npeak_dps = 40\n")
    cfg = load_config([a, b])
    assert cfg.targets.left_yaw_deg == -45.5
    assert cfg.gestures.nod.peak_dps == 40.0
    assert cfg.gestures.shake.peak_dps == 70.0


@pytest.mark.parametrize("text", [
    "[targets]\nleft_yaw = -40\n",                 # typo
    "[imu]\nforward_axis = 'q'\n",
    "[targets]\nfrom_room = false\nleft_yaw_deg = 10\n",  # left must be left of middle
    "[targets]\nleft_yaw_deg = -45\n",            # yaws come from the room
    "[targets]\nroom_file = 'nowhere.toml'\n",
    "[osc]\ndestinations = ['localhost']\n",
    "[interaction]\nmin_dwell_s = 'long'\n",
    "[gestures.nod]\nfirst_sign = 2\n",
    "[imu]\nbackend = 'kalman'\n",
    "[imu]\nvqf_bias_from = 'magic'\n",
    "[targets]\nareas = 'grid'\n",
])
def test_bad_config_is_rejected(tmp_path, text):
    p = tmp_path / "bad.toml"
    p.write_text(text)
    with pytest.raises(ConfigError):
        load_config([p])


def test_screen_yaws_and_edges_come_from_the_room():
    t = load_config([ROOT / "config" / "installation.toml"]).targets
    # The default room, config/rooms/onx.toml: 16.5 ft square room, visitor
    # 2 ft from the back wall, screens on the front and both side walls.
    assert t.room == "onx"
    assert (t.left_yaw_deg, t.middle_yaw_deg, t.right_yaw_deg) == pytest.approx((-52.9, 0.0, 52.9), abs=0.1)
    assert t.bounds() == pytest.approx((-102.8, -29.6, 29.6, 102.8), abs=0.1)


def test_room_is_picked_by_name(tmp_path):
    # MIT Museum: 250 in front wall, 234 in deep, same visitor spot as ONX.
    cfg = tmp_path / "c.toml"
    cfg.write_text("[targets]\nroom = 'mit-museum'\n")
    t = load_config([ROOT / "config" / "installation.toml", cfg]).targets
    assert (t.left_yaw_deg, t.middle_yaw_deg, t.right_yaw_deg) == pytest.approx((-53.4, 0.0, 53.4), abs=0.1)
    assert t.bounds() == pytest.approx((-100.2, -30.7, 30.7, 100.2), abs=0.1)
    onx = load_config([ROOT / "config" / "installation.toml"]).targets
    assert t.room_hash != onx.room_hash


def test_every_room_starts_with_full_height_columns_and_the_split_can_return(tmp_path):
    from neurocinema.setups import load_setups, startup_name
    from neurocinema.targets import Target, TargetTracker

    def tracker(*texts):
        files = [ROOT / "config" / "installation.toml"]
        for i, text in enumerate(texts):
            files.append(tmp_path / f"{i}.toml")
            files[-1].write_text(text)
        t = load_config(files).targets
        setups = load_setups(t)
        assert all(s.areas == t.areas for s in setups.values())
        return TargetTracker(t, setups[startup_name(t, setups)])

    for room in ("onx", "mit-museum"):
        tr = tracker(f"[targets]\nroom = '{room}'\n")
        tr.update(0.0, 0, 10)
        assert tr.current == Target("middle")
        assert not tr.update(0.1, 0, -10)
        tr = tracker(f"[targets]\nroom = '{room}'\nareas = 'split'\n")
        tr.update(0.0, 0, 10)
        assert tr.current == Target("middle", "top")
        tr.update(0.1, 0, -10)
        assert tr.current == Target("middle", "bottom")


def test_each_room_picks_its_startup_setup(tmp_path):
    from neurocinema.setups import load_setups, startup_name

    def start(*texts):
        files = [ROOT / "config" / "installation.toml"]
        for i, text in enumerate(texts):
            files.append(tmp_path / f"{i}.toml")
            files[-1].write_text(text)
        t = load_config(files).targets
        setups = load_setups(t)
        assert {"room", "narrow-centre"} <= set(setups)  # both available in every room
        return startup_name(t, setups)

    assert start() == "narrow-centre"                                   # ONX
    assert start("[targets]\nroom = 'mit-museum'\n") == "room"         # MIT Museum: screen edges
    assert start("[targets]\nroom = 'mit-museum'\nsetup = 'narrow-centre'\n") == "narrow-centre"
    assert start("[targets]\nsetup = 'room'\n") == "room"               # config beats the room


def test_room_file_setup_must_be_a_string(tmp_path):
    room = tmp_path / "r.toml"
    room.write_text("[selection]\nsetup = 3\n")
    cfg = tmp_path / "c.toml"
    cfg.write_text(f"[targets]\nroom_file = '{room}'\n")
    with pytest.raises(ConfigError):
        load_config([cfg])


def test_unknown_room_is_rejected(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[targets]\nroom = 'nowhere'\n")
    with pytest.raises(ConfigError, match="mit-museum"):  # lists the known rooms
        load_config([cfg])


def test_every_room_file_loads():
    from neurocinema.room import load_room, screen_layout

    rooms = sorted((ROOT / "config" / "rooms").glob("*.toml"))
    assert {p.stem for p in rooms} >= {"onx", "mit-museum"}
    for p in rooms:
        screen_layout(load_room(p))


def test_room_change_moves_the_screens(tmp_path):
    room = tmp_path / "room.toml"
    room.write_text("[room]\nwidth_m = 8.0\n")  # a wider room: side walls further out
    cfg = tmp_path / "c.toml"
    cfg.write_text(f"[targets]\nroom_file = '{room}'\n")
    t = load_config([cfg]).targets
    assert t.right_yaw_deg > 60 and t.bounds()[2] > 40


def test_targets_follow_the_room_screen_edges():
    from neurocinema.targets import TargetTracker

    tr = TargetTracker(load_config([ROOT / "config" / "installation.toml"]).targets)
    col = lambda yaw: (tr.reset(), tr.update(0.0, yaw, 5.0), tr.current and tr.current.column)[2]
    assert col(25) == "middle" and col(34) == "right" and col(-34) == "left"
    assert col(98) == "right" and col(108) is None  # side screens end at the back corners (102.8)


def test_removed_selected_hold_s_says_what_replaced_it(tmp_path):
    f = tmp_path / "local.toml"
    f.write_text("[interaction]\nselected_hold_s = 2.0\n")
    with pytest.raises(ConfigError, match="nod_cooldown_s"):
        load_config([f])


def test_in_hands_settings_load(tmp_path):
    f = tmp_path / "local.toml"
    f.write_text("[interaction]\nauto_calibrate = true\nnod_cooldown_s = 1.5\n")
    cfg = load_config([f])
    assert cfg.interaction.auto_calibrate and cfg.interaction.nod_cooldown_s == 1.5
    f.write_text("[interaction]\nnod_cooldown_s = -1\n")
    with pytest.raises(ConfigError, match="nod_cooldown_s"):
        load_config([f])


def test_notify_is_off_by_default_and_validated(tmp_path):
    assert Config().notify.enabled is False
    f = tmp_path / "local.toml"
    f.write_text("[notify]\nenabled = true\ntopic = 'nc-test-Ab_9'\nserver = 'http://localhost:2586'\n")
    n = load_config([f]).notify
    assert n.enabled and n.topic == "nc-test-Ab_9" and n.retry_for_s == 600.0
    f.write_text("[notify]\ntopic = 'has space'\n")  # off: not checked
    load_config([f])
    for bad in ("enabled = true\ntopic = ''\n",
                "enabled = true\ntopic = 'has space'\n",
                f"enabled = true\ntopic = '{'x' * 65}'\n",
                "enabled = true\ntopic = 'ok'\nserver = 'ntfy.sh'\n",
                "timeout_s = 0\n",
                "retry_for_s = -1\n",
                "tokn = 'x'\n",
                "[notify.messages]\nengine_startd = false\n",
                "[notify.messages]\noffline = 'no'\n"):
        f.write_text(bad if bad.startswith("[") else "[notify]\n" + bad)
        with pytest.raises(ConfigError):
            load_config([f])


def test_notify_messages_switch(tmp_path):
    f = tmp_path / "local.toml"
    f.write_text("[notify.messages]\nengine_started = false\n")
    m = load_config([f]).notify.messages
    assert m.engine_started is False and m.offline is True
