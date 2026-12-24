"""Guard clips: what goes into one, where it is kept, and how it is served."""
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hearth.api import create_app, parse_tokens
from hearth.bus import EventBus
from hearth.capture import RingBuffer
from hearth.clips import ClipRecorder
from hearth.config import default_categories
from hearth.events import SoundEvent
from hearth.guard import GuardLogic, GuardWorker
from hearth.ogg import opus_encoder
from hearth.store import Store
from conftest import FakeOgg, FakeYamnet, silence, tone, wait_for

RATE = 16000
AT = datetime(2026, 11, 22, 21, 12, 3, tzinfo=timezone.utc)
AUTH = {"Authorization": "Bearer tok-ha"}


def ramp(seconds):
    """Every sample is its own index, so a clip shows exactly which stretch it holds."""
    return np.arange(int(seconds * RATE), dtype=np.float32)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def recorder(tmp_path, ring, encode=None, clock=None, before=2.0, after=1.0):
    saved = []
    rec = ClipRecorder(ring, str(tmp_path / "clips"), encode or FakeOgg(), lambda i, p: saved.append((i, p)),
                       before, after, clock=clock or Clock())
    return rec, saved


def test_clip_holds_the_seconds_before_and_after_the_event(tmp_path):
    ring = RingBuffer(10)
    ring.write(ramp(5))
    rec, saved = recorder(tmp_path, ring)
    e = SoundEvent("glass_break", 0.4, AT, index=4 * RATE)
    path = rec.save(e)
    assert saved == [(e.id, path)] and path == str(tmp_path / "clips/2026/11/22" / f"{e.id}.ogg")
    clip = FakeOgg.decode(open(path, "rb").read())
    assert clip[0] == 2 * RATE and clip[-1] == 5 * RATE - 1      # 2 s before, and the 1 s after (all there is)


def test_waits_for_the_after_part_unless_the_microphone_has_gone_quiet(tmp_path):
    ring, clock = RingBuffer(10), Clock()
    ring.write(ramp(3))
    rec, saved = recorder(tmp_path, ring, clock=clock)
    rec.start()
    try:
        rec.on_event(SoundEvent("alarm", 0.5, AT, index=3 * RATE))
        assert not wait_for(lambda: saved, timeout=0.6)          # the 1 s after the event has not arrived yet
        ring.write(ramp(1))
        assert wait_for(lambda: saved)
        rec.on_event(SoundEvent("alarm", 0.5, AT, index=4 * RATE))
        assert not wait_for(lambda: len(saved) == 2, timeout=0.6)
        clock.t = 10.0                                           # nothing more is coming: save what there is
        assert wait_for(lambda: len(saved) == 2)
    finally:
        rec.stop()
        rec.join(2)


def test_pending_clips_are_saved_on_stop(tmp_path):
    ring = RingBuffer(10)
    ring.write(ramp(2))
    rec, saved = recorder(tmp_path, ring)
    rec.start()
    rec.on_event(SoundEvent("alarm", 0.5, AT, index=2 * RATE))
    rec.stop()
    rec.join(2)
    assert len(saved) == 1


def test_a_broken_encoder_loses_the_clip_and_writes_nothing(tmp_path):
    ring = RingBuffer(10)
    ring.write(ramp(5))
    rec, saved = recorder(tmp_path, ring, encode=FakeOgg(fail=True))
    assert rec.save(SoundEvent("alarm", 0.5, AT, index=4 * RATE)) is None
    assert saved == [] and not os.path.exists(tmp_path / "clips")


def test_clip_longer_than_the_ring_is_a_config_error(tmp_path):
    with pytest.raises(ValueError, match="ring_seconds"):
        recorder(tmp_path, RingBuffer(30), before=20.0, after=10.0)


def test_guard_event_carries_where_in_the_ring_it_was_heard():
    bus, events, model = EventBus(), [], FakeYamnet()
    bus.subscribe(SoundEvent, events.append)
    ring = RingBuffer(10)
    worker = GuardWorker(ring.cursor(), model, GuardLogic(default_categories(), model.labels), bus,
                         enabled=lambda: True)
    worker.start()
    try:
        ring.write(np.concatenate([silence(3.0), tone(1.0, 1.0), silence(1.0)]))
        assert wait_for(lambda: events)
    finally:
        worker.stop()
        worker.join(2)
    e = events[0]
    assert len(e.id) == 32 and 3 * RATE < e.index <= 4 * RATE + 15600   # its window reached into the burst


@pytest.mark.skipif(shutil.which("opusenc") is None, reason="opus-tools not installed")
def test_real_encoder_makes_ogg_opus():
    data = opus_encoder()(tone(1.0, 0.3))
    assert data[:4] == b"OggS" and b"OpusHead" in data[:100]


# -- storage and API ------------------------------------------------------------

def test_database_from_0_1_0_gains_clip_columns_and_keeps_old_events(tmp_path):
    path = str(tmp_path / "hearth.sqlite")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE sound_events (id INTEGER PRIMARY KEY, at TEXT NOT NULL, category TEXT NOT NULL, "
               "score REAL NOT NULL)")
    db.execute("INSERT INTO sound_events(at, category, score) VALUES ('2026-11-21T22:04:53.000000Z', 'glass_break', 0.59)")
    db.commit()
    db.close()
    store = Store(path)
    old = store.sound_events()[0]
    assert old["id"] == "1" and old["clip_path"] is None
    store.add_sound_event(AT, "alarm", 0.33, "ab" * 16)
    assert [r["id"] for r in store.sound_events()] == ["ab" * 16, "1"]


def api(tmp_path):
    store = Store(":memory:")
    c = TestClient(create_app(store, parse_tokens("ha:tok-ha")))
    e = SoundEvent("glass_break", 0.41, AT)
    store.add_sound_event(e.at, e.category, e.score, e.id)
    clip = tmp_path / "clips" / f"{e.id}.ogg"
    clip.parent.mkdir()
    clip.write_bytes(b"OggS-not-really")
    store.set_clip_path(e.id, str(clip))
    store.add_sound_event(datetime(2026, 11, 22, 20, tzinfo=timezone.utc), "alarm", 0.3, "cd" * 16)   # no clip
    return c, store, e, clip


def test_sounds_list_says_which_events_have_a_clip_and_hides_paths(tmp_path):
    c, _, e, _ = api(tmp_path)
    events = c.get("/api/v1/sounds", headers=AUTH).json()["events"]
    assert [(x["id"], x["has_clip"]) for x in events] == [(e.id, True), ("cd" * 16, False)]
    assert all("clip_path" not in x for x in events)
    since = c.get("/api/v1/sounds", params={"start": "2026-11-22T21:00:00Z", "end": "2026-11-22T22:00:00Z"},
                  headers=AUTH).json()["events"]
    assert [x["id"] for x in since] == [e.id]


def test_clip_is_served_as_ogg_and_can_be_deleted(tmp_path):
    c, store, e, clip = api(tmp_path)
    url = f"/api/v1/sounds/{e.id}/clip"
    assert c.get(url).status_code == 401
    r = c.get(url, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/ogg" and r.content == b"OggS-not-really"
    assert r.headers["content-disposition"].endswith('.ogg"')
    assert c.get(f"/api/v1/sounds/{'cd' * 16}/clip", headers=AUTH).status_code == 404
    assert c.get("/api/v1/sounds/..%2Fhearth.sqlite/clip", headers=AUTH).status_code in (404, 422)
    assert c.delete(url).status_code == 401
    assert c.delete(url, headers=AUTH).json() == {"deleted": True}
    assert not clip.exists() and store.sound_event(e.id)["clip_path"] is None
    assert c.get(url, headers=AUTH).status_code == 404
    assert store.sound_event(e.id)["category"] == "glass_break"          # the event itself is kept


def test_mqtt_sound_event_names_its_clip_id(tmp_path):
    from hearth.config import Mqtt
    from hearth.mqtt import MqttLink
    from hearth.state import State
    from conftest import FakeMqtt

    bus, client = EventBus(), FakeMqtt()
    MqttLink(Mqtt(), bus, State(bus, str(tmp_path / "s.json")), ["glass_break"], client=client).start()
    e = SoundEvent("glass_break", 0.41, AT)
    bus.publish(e)
    assert json.loads(client.last("hearth/sound/event"))["id"] == e.id
