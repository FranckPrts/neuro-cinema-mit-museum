"""/worn: is the headset on a head? EEG / heart stream anyway (or are muted, osc.mute_when_not_worn)."""

import pytest
from test_eeg import app_harness, eeg_messages, run_app

from neurocinema.app import WORN_IN_HANDS, WORN_NO_DATA, WORN_OFF, WORN_ON, worn_verdict
from neurocinema.eeg import OSC_NAMES
from neurocinema.engine import State


@pytest.mark.parametrize("state,connected,pulse,eeg_good,expected", [
    (State.DISCONNECTED, False, None, None, (WORN_NO_DATA, "no data")),
    (State.IDLE, False, True, 4, (WORN_NO_DATA, "no data")),  # no data beats everything
    (State.IDLE, True, True, 4, (WORN_OFF, "on its stand")),  # the state decides, not the sensors
    (State.CALIBRATING, True, None, None, (WORN_ON, "calibrating")),
    (State.ACTIVE, True, False, 0, (WORN_ON, "tracking")),
    (State.IN_HANDS, True, None, None, (WORN_IN_HANDS, "in hands")),
    (State.IN_HANDS, True, False, 1, (WORN_IN_HANDS, "in hands")),  # one electrode alone is not enough
    (State.IN_HANDS, True, True, 0, (WORN_ON, "pulse")),
    (State.IN_HANDS, True, None, 2, (WORN_ON, "eeg contact")),
])
def test_verdict(state, connected, pulse, eeg_good, expected):
    assert worn_verdict(state, connected, pulse, eeg_good) == expected


def test_verdict_after_a_swap_says_so():
    assert worn_verdict(State.IDLE, True, None, None, awaiting_stand=True) == (
        WORN_OFF, "waiting for its stand after a swap")


def worn_messages(out):
    return [args for _, a, args in out.messages if a == "/nc/worn"]


def test_on_its_stand_sends_flat_signal_and_unknowns_once_then_nothing():
    clock, _driver, worker, app, out = app_harness(mute=True)
    run_app(clock, worker, app, 6.0)
    assert app.engine.state == State.IDLE  # the swapped-in headset waits for its stand
    assert worn_messages(out)[-1] == (WORN_OFF, "waiting for its stand after a swap")
    for name in OSC_NAMES:
        assert eeg_messages(out, f"/{name}") == [(0.0,)]  # once: TD holds a flat line
        assert eeg_messages(out, f"/bands/{name}")[-1] == (0.0,) * 5  # unknown bands: 0, never -1
    assert out.last("/eeg/alpha") == (0.0,)
    assert out.last("/heart") == (60.0, 0.0, -1.0, 0)  # placeholder bpm, never -1; age_s -1 marks it
    out.messages.clear()
    run_app(clock, worker, app, 3.0)
    assert all(eeg_messages(out, f"/{n}") == [] for n in OSC_NAMES)
    assert eeg_messages(out, "/bands") == [] and eeg_messages(out, "/alpha") == []
    assert eeg_messages(out, "/blink") == [] and out.last("/heart") is None
    assert eeg_messages(out, "/quality")  # contact still shows (and /eeg/status, paced by the wall clock)
    assert app._page_status(clock.t)["worn"] == {
        "value": WORN_OFF, "reason": "waiting for its stand after a swap", "muted": True}


def test_streams_come_back_when_worn_and_go_flat_again_when_put_down():
    clock, _driver, worker, app, out = app_harness(mute=True)
    run_app(clock, worker, app, 6.0)
    app.handle_command("start", (), clock.t)  # calibrating: on a head
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    assert worn_messages(out)[0] == (WORN_ON, "calibrating")
    for name in OSC_NAMES:
        assert len(eeg_messages(out, f"/{name}")) == pytest.approx(2 * 64, rel=0.1)
    assert eeg_messages(out, "/bands")
    app.handle_command("idle", (), clock.t)
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    assert worn_messages(out)[0] == (WORN_OFF, "on its stand")
    assert all(eeg_messages(out, f"/{n}") == [(0.0,)] for n in OSC_NAMES)


def test_in_hands_streams_and_eeg_contact_tells_a_head_from_hands():
    clock, driver, worker, app, out = app_harness(mute=True)
    run_app(clock, worker, app, 6.0)
    app.engine._set_state(State.IN_HANDS, clock.t, "test")
    out.messages.clear()
    run_app(clock, worker, app, 1.0)
    assert worn_messages(out)[-1] == (WORN_ON, "eeg contact")  # the fake head has good contact
    assert eeg_messages(out, "/tp9")
    with driver.lock:
        driver.head.set_worn(False, clock.t)
    run_app(clock, worker, app, 4.0)
    assert worn_messages(out)[-1] == (WORN_IN_HANDS, "in hands")
    out.messages.clear()
    run_app(clock, worker, app, 1.0)
    assert eeg_messages(out, "/tp9")  # in hands keeps streaming
    assert not app._page_status(clock.t)["worn"]["muted"]


def test_a_session_that_ends_clears_the_eeg_and_heart_history():
    clock, _driver, worker, app, _out = app_harness()
    run_app(clock, worker, app, 6.0)
    app.handle_command("start", (), clock.t)
    run_app(clock, worker, app, 1.0)
    assert app._eeg_state is not None
    session = app.eeg_feed._session
    resets = []
    app.heart.reset = lambda: resets.append("heart")
    app.eeg.reset = lambda: resets.append("eeg")
    app.handle_command("idle", (), clock.t)
    app.step()
    assert app.eeg_feed._session == session + 1  # the /eeg page starts a fresh sweep
    assert sorted(resets) == ["eeg", "heart"]


def test_muting_is_off_by_default():
    from neurocinema.config import Config
    assert Config().osc.mute_when_not_worn is False


def test_without_muting_the_streams_carry_on_on_the_stand():
    clock, _driver, worker, app, out = app_harness(mute=False)
    run_app(clock, worker, app, 6.0)
    assert app.engine.state == State.IDLE
    assert worn_messages(out)[-1][0] == WORN_OFF  # still reported
    out.messages.clear()
    run_app(clock, worker, app, 1.0)
    assert len(eeg_messages(out, "/tp9")) > 50
    assert eeg_messages(out, "/bands/tp9") and eeg_messages(out, "/alpha")
    app._next_status = 0.0  # the 2 Hz block is paced by the wall clock: run it now
    app.step()
    assert out.last("/heart") is not None
    assert not app._page_status(clock.t)["worn"]["muted"]


def test_without_muting_a_disconnect_leaves_the_signal_flat_once_and_heart_unknown():
    clock, _driver, worker, app, out = app_harness(mute=False)
    run_app(clock, worker, app, 6.0)
    assert len(eeg_messages(out, "/tp9")) > 50  # streaming on the stand
    out.messages.clear()
    app.source.submit("release")
    run_app(clock, worker, app, 3.0)
    assert worn_messages(out)[0] == (WORN_NO_DATA, "no data")
    for name in OSC_NAMES:
        assert eeg_messages(out, f"/{name}") == [(0.0,)]  # once: no samples to send after it
    app._next_status = 0.0  # the 2 Hz block is paced by the wall clock: run it now
    app.step()
    assert out.last("/heart") == (60.0, 0.0, -1.0, 0)  # the heart window was cleared: unknown (placeholder), from the regular send
    assert eeg_messages(out, "/bands")[-1] == (0.0,) * 5  # bands carry on as unknown (0)
    assert len(eeg_messages(out, "/bands")) > 3
    out.messages.clear()
    run_app(clock, worker, app, 2.0)
    assert all(eeg_messages(out, f"/{n}") == [] for n in OSC_NAMES)  # no second 0.0


def test_muted_a_disconnect_keeps_the_once_then_nothing_behaviour():
    clock, _driver, worker, app, out = app_harness(mute=True)
    run_app(clock, worker, app, 6.0)  # on its stand: already muted
    out.messages.clear()
    app.source.submit("release")
    run_app(clock, worker, app, 3.0)
    assert worn_messages(out)[0] == (WORN_NO_DATA, "no data")
    assert all(eeg_messages(out, f"/{n}") == [] for n in OSC_NAMES)  # 0.0 was sent on the stand already
    assert eeg_messages(out, "/bands") == [] and out.last("/heart") is None
