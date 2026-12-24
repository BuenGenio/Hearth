"""Each new summary becomes an entry in the Last summary sensor's activity."""

import json
from typing import Any

from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_capture_events,
)
from pytest_homeassistant_custom_component.components.recorder.common import (
    async_wait_recording_done,
)
from pytest_homeassistant_custom_component.typing import WebSocketGenerator
import pytest

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from custom_components.hearth.activity import MAX_BYTES, MAX_TEXT, WHERE, summary_message

from .conftest import SEGMENTS_URL

SENSOR = "sensor.hearth_last_summary"
HOUR = {
    "text": "You planned the shopping:\nmilk and eggs.",
    "kind": "hourly",
    "window_start": "2026-11-22T21:00:00Z",
    "window_end": "2026-11-22T22:00:00Z",
    "model": "tux-brain",
    "segments": 4,
}
NEXT = {**HOUR, "text": "Teeth, then bed.", "window_start": "2026-11-22T22:00:00Z",
        "window_end": "2026-11-22T23:00:00Z"}


@pytest.fixture
def mock_recorder_before_hass(async_test_recorder: Any) -> None:
    """The recorder (for the one test that uses it) must exist before hass."""


@pytest.fixture
def summary_sensor(hass: HomeAssistant, entity_registry: er.EntityRegistry) -> str:
    """The sensor MQTT discovery makes from the hub's config."""
    return entity_registry.async_get_or_create(
        "sensor", "mqtt", "hearth_last_summary", suggested_object_id="hearth_last_summary"
    ).entity_id


def publish(hass: HomeAssistant, attributes: dict[str, Any]) -> None:
    """The hub publishes the attributes, then the state (the window's end)."""
    current = hass.states.get(SENSOR)
    hass.states.async_set(SENSOR, current.state if current else "unknown", attributes)
    hass.states.async_set(SENSOR, attributes["window_end"].replace("Z", "+00:00"), attributes)


async def test_message_has_the_hours_the_summary_and_where_the_transcript_is(
    hass: HomeAssistant,
) -> None:
    """Times are local; long text is cut to fit the recorder."""
    await hass.config.async_set_time_zone("UTC")
    message = summary_message(HOUR)
    assert message.startswith("Hourly summary, 22 Nov 21:00 – 22 Nov 22:00: You planned")
    assert "shopping: milk and eggs." in message  # one line: the dialog folds newlines anyway
    assert message.endswith("(Transcript: Calendar > Hearth Transcripts.)")
    assert len(summary_message({**HOUR, "text": "x" * 20000})) < MAX_TEXT + 200


def segment(at: str, text: str) -> dict[str, Any]:
    """One transcript line of the hub."""
    return {"id": at, "started_at": f"2026-11-22T{at}Z", "ended_at": f"2026-11-22T{at}Z",
            "text": text}


LINES = [segment("21:05:10.000000", "and\neggs"), segment("21:05:02.000000", "we need milk")]


async def test_message_has_the_transcript_after_the_summary(hass: HomeAssistant) -> None:
    """Lines are in order, with local times, on one line each."""
    await hass.config.async_set_time_zone("Europe/Berlin")
    message = summary_message(HOUR, LINES)
    assert message.endswith(
        "milk and eggs. Transcript: 22:05:02 we need milk | 22:05:10 and eggs"
    )
    assert WHERE not in message


@pytest.mark.parametrize("text", ["plain words " * 20, "привіт " * 30, '"quoted\\" ' * 30])
async def test_transcript_is_cut_to_what_the_recorder_keeps(
    hass: HomeAssistant, text: str
) -> None:
    """The entry stays under the recorder's 32768 bytes and says what was left out."""
    lines = [segment(f"21:{n // 60:02}:{n % 60:02}.000000", text) for n in range(600)]
    message = summary_message({**HOUR, "text": "щ" * 20000}, lines)
    assert len(json.dumps(message, ensure_ascii=False).encode()) <= MAX_BYTES + 2
    assert message.endswith("more lines: Calendar > Hearth Transcripts.)")
    assert int(message.rsplit("(", 1)[1].split()[0]) + message.count(" | ") + 1 == 600


@pytest.mark.usefixtures("summary_sensor", "loaded_entry")
async def test_entry_has_the_lines_of_its_hours(hass: HomeAssistant, aioclient_mock) -> None:
    """The hub is asked for exactly the summary's window."""
    aioclient_mock.get(SEGMENTS_URL, json={"segments": LINES})
    entries = async_capture_events(hass, "logbook_entry")
    publish(hass, HOUR)
    await hass.async_block_till_done()
    assert len(entries) == 1
    assert "we need milk" in entries[0].data["message"]
    query = aioclient_mock.mock_calls[0][1].query
    assert query["start"].startswith("2026-11-22T21:00:00")
    assert query["end"].startswith("2026-11-22T22:00:00")


@pytest.mark.usefixtures("summary_sensor", "loaded_entry")
async def test_hub_failure_still_logs_the_summary(hass: HomeAssistant, aioclient_mock) -> None:
    """Without the hub the entry points at the calendar instead."""
    aioclient_mock.get(SEGMENTS_URL, status=500)
    entries = async_capture_events(hass, "logbook_entry")
    publish(hass, HOUR)
    await hass.async_block_till_done()
    assert len(entries) == 1
    assert entries[0].data["message"].endswith(f"milk and eggs. {WHERE}")


@pytest.mark.usefixtures("summary_sensor", "loaded_entry")
async def test_two_hubs_never_mix_transcripts(hass: HomeAssistant, aioclient_mock) -> None:
    """The sensor does not say which hub it is, so no lines are read."""
    from .conftest import DOMAIN, STATUS

    other = MockConfigEntry(
        domain=DOMAIN, data={"url": "http://other.test:8377", "api_token": "t"}
    )
    other.add_to_hass(hass)
    aioclient_mock.get("http://other.test:8377/api/v1/status", json=STATUS)
    aioclient_mock.get("http://other.test:8377/api/v1/segments", json={"segments": []})
    aioclient_mock.get("http://other.test:8377/api/v1/sounds", json={"events": []})
    assert await hass.config_entries.async_setup(other.entry_id)
    await hass.async_block_till_done()
    aioclient_mock.clear_requests()
    entries = async_capture_events(hass, "logbook_entry")
    publish(hass, HOUR)
    await hass.async_block_till_done()
    assert [e.data["message"].endswith(WHERE) for e in entries] == [True]
    assert aioclient_mock.mock_calls == []


@pytest.mark.usefixtures("summary_sensor", "loaded_entry")
async def test_each_new_summary_is_logged_once(hass: HomeAssistant, aioclient_mock) -> None:
    """Attribute updates, replays and unknown states add nothing."""
    aioclient_mock.get(SEGMENTS_URL, json={"segments": []})
    entries = async_capture_events(hass, "logbook_entry")
    publish(hass, HOUR)
    await hass.async_block_till_done()
    assert len(entries) == 1
    assert entries[0].data["entity_id"] == SENSOR
    assert "milk and eggs" in entries[0].data["message"]
    state_change = hass.states.get(SENSOR)
    assert entries[0].context.id == state_change.context.id  # same cause as the state change

    hass.states.async_set(SENSOR, "unavailable", HOUR)  # hub went away
    publish(hass, HOUR)  # and replayed its last summary on reconnect
    hass.states.async_set(SENSOR, "unknown", {})
    await hass.async_block_till_done()
    assert len(entries) == 1

    publish(hass, NEXT)
    await hass.async_block_till_done()
    assert [e.data["message"].split(": ", 1)[1][:5] for e in entries] == ["You p", "Teeth"]


@pytest.mark.usefixtures("loaded_entry")
async def test_other_sensors_are_ignored(
    hass: HomeAssistant, entity_registry: er.EntityRegistry
) -> None:
    """Only the MQTT sensor with the hub's unique id counts."""
    entries = async_capture_events(hass, "logbook_entry")
    other = entity_registry.async_get_or_create("sensor", "template", "hearth_last_summary")
    hass.states.async_set(other.entity_id, "2026-11-22T22:00:00+00:00", HOUR)
    hass.states.async_set(SENSOR, "2026-11-22T22:00:00+00:00", HOUR)  # not registered
    await hass.async_block_till_done()
    assert entries == []


async def test_restart_does_not_log_the_last_summary_again(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
    summary_sensor: str,
    config_entry: MockConfigEntry,
    aioclient_mock,
) -> None:
    """After a restart the broker's retained summary is not new."""
    from .conftest import SOUNDS_URL, STATUS, STATUS_URL

    hass_storage["hearth.activity"] = {
        "version": 1,
        "key": "hearth.activity",
        "data": {"last": "hourly|2026-11-22T22:00:00+00:00"},
    }
    aioclient_mock.get(STATUS_URL, json=STATUS)
    aioclient_mock.get(SEGMENTS_URL, json={"segments": []})
    aioclient_mock.get(SOUNDS_URL, json={"events": []})
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    entries = async_capture_events(hass, "logbook_entry")
    hass.states.async_set(SENSOR, "2026-11-22T22:00:00+00:00", HOUR)
    await hass.async_block_till_done()
    assert entries == []
    publish(hass, NEXT)
    await hass.async_block_till_done()
    assert len(entries) == 1


async def test_entry_shows_in_the_sensors_activity(
    recorder_mock: Any,
    hass: HomeAssistant,
    hass_ws_client: WebSocketGenerator,
    summary_sensor: str,
    loaded_entry: MockConfigEntry,
    aioclient_mock,
) -> None:
    """The logbook Home Assistant's Activity dialog reads has the summary's text."""
    pytest.importorskip("hass_frontend")  # the logbook needs the frontend
    assert await async_setup_component(hass, "logbook", {})
    aioclient_mock.get(SEGMENTS_URL, json={"segments": LINES})
    start = dt_util.utcnow()
    publish(hass, HOUR)
    await hass.async_block_till_done()
    await async_wait_recording_done(hass)
    client = await hass_ws_client()
    await client.send_json(
        {
            "id": 1,
            "type": "logbook/get_events",
            "start_time": start.isoformat(),
            "entity_ids": [SENSOR],
        }
    )
    response = await client.receive_json()
    assert response["success"]
    messages = [row.get("message") for row in response["result"]]
    assert any(
        m and "milk and eggs" in m and "we need milk" in m for m in messages
    ), response["result"]
