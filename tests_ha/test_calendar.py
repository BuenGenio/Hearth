"""Calendars: transcripts grouped into conversations, Guard events one by one."""

from datetime import datetime, timedelta
from http import HTTPStatus

from aiohttp import ClientConnectionError
from freezegun.api import FrozenDateTimeFactory
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker
from pytest_homeassistant_custom_component.typing import ClientSessionGenerator
import pytest

from homeassistant.const import STATE_OFF, STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant

from custom_components.hearth.calendar import conversations

from .conftest import SEGMENTS_URL, SOUNDS_URL, TOKEN


def seg(n: int, start: str, end: str, text: str) -> dict:
    return {
        "id": f"00000000-0000-4000-8000-{n:012d}",
        "source": "hub",
        "started_at": start,
        "ended_at": end,
        "text": text,
        "language": "en",
        "backend": "localai",
        "created_at": end,
        "has_audio": False,
    }


SEGMENTS = [
    seg(1, "2026-11-22T20:00:00.000000Z", "2026-11-22T20:00:05.000000Z", "We need milk and eggs tomorrow."),
    seg(2, "2026-11-22T20:03:00.000000Z", "2026-11-22T20:03:04.000000Z", "And call the plumber."),
    seg(3, "2026-11-22T20:30:00.000000Z", "2026-11-22T20:30:03.000000Z", "Time to clean teeth."),
]
SOUND = {
    "id": "ab" * 16,
    "at": "2026-11-22T21:12:03.023000Z",
    "category": "glass_break",
    "score": 0.33,
    "has_clip": True,
}


def test_segments_within_five_minutes_are_one_conversation() -> None:
    """A gap of more than five minutes starts a new entry."""
    first, second = conversations(SEGMENTS)
    assert first.summary == "We need milk and eggs tomorrow."
    assert first.description.splitlines()[1].endswith("And call the plumber.")
    assert (first.end - first.start) == timedelta(minutes=3, seconds=4)
    assert second.summary == "Time to clean teeth."
    assert first.uid == SEGMENTS[0]["id"]


async def _events(
    hass_client: ClientSessionGenerator, entity_id: str
) -> list[dict]:
    client = await hass_client()
    response = await client.get(
        f"/api/calendars/{entity_id}",
        params={"start": "2026-11-22T00:00:00Z", "end": "2026-11-23T00:00:00Z"},
    )
    assert response.status == HTTPStatus.OK
    return await response.json()


@pytest.mark.usefixtures("loaded_entry")
async def test_transcripts_calendar_for_the_calendar_card(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """The Calendar card's request becomes one range query on the hub."""
    aioclient_mock.get(SEGMENTS_URL, json={"segments": SEGMENTS})
    events = await _events(hass_client, "calendar.hearth_transcripts")
    assert [e["summary"] for e in events] == [
        "We need milk and eggs tomorrow.",
        "Time to clean teeth.",
    ]
    _, url, _, headers = aioclient_mock.mock_calls[0]
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert url.query["limit"] == "10000"
    assert url.query["start"] == "2026-11-21T23:55:00.000000Z"  # five minutes early
    assert url.query["end"] == "2026-11-23T00:00:00.000000Z"


@pytest.mark.usefixtures("loaded_entry")
async def test_sounds_calendar_lists_guard_events(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Each Guard event is an entry that says whether it has a clip."""
    aioclient_mock.get(
        SOUNDS_URL,
        json={"events": [SOUND, {**SOUND, "id": "7", "category": "alarm", "has_clip": False}]},
    )
    events = await _events(hass_client, "calendar.hearth_sounds")
    assert [e["summary"] for e in events] == ["Glass break", "Alarm"]
    assert "Media > Hearth" in events[0]["description"]
    assert "No clip" in events[1]["description"]
    assert events[0]["uid"] == SOUND["id"]


@pytest.mark.usefixtures("loaded_entry")
async def test_calendar_card_gets_an_error_when_the_hub_is_down(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A hub that does not answer is an error (Home Assistant answers 500), not an empty day."""
    aioclient_mock.get(SOUNDS_URL, exc=ClientConnectionError("refused"))
    client = await hass_client()
    response = await client.get(
        "/api/calendars/calendar.hearth_sounds",
        params={"start": "2026-11-22T00:00:00Z", "end": "2026-11-23T00:00:00Z"},
    )
    assert response.status == HTTPStatus.INTERNAL_SERVER_ERROR


async def test_state_shows_the_latest_entry(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    freezer: FrozenDateTimeFactory,
) -> None:
    """The newest entry of the last day is in the attributes; a dead hub is unavailable."""
    freezer.move_to(datetime.fromisoformat("2026-11-22T21:20:00+00:00"))
    from .conftest import STATUS, STATUS_URL

    aioclient_mock.get(STATUS_URL, json=STATUS)
    aioclient_mock.get(SEGMENTS_URL, json={"segments": SEGMENTS})
    aioclient_mock.get(SOUNDS_URL, json={"events": [SOUND]})
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()

    transcripts = hass.states.get("calendar.hearth_transcripts")
    assert transcripts.state == STATE_OFF
    assert transcripts.attributes["message"] == "Time to clean teeth."
    assert transcripts.attributes["description"].endswith("Time to clean teeth.")
    assert hass.states.get("calendar.hearth_sounds").attributes["message"] == "Glass break"

    aioclient_mock.clear_requests()
    aioclient_mock.get(SEGMENTS_URL, exc=ClientConnectionError("refused"))
    aioclient_mock.get(SOUNDS_URL, exc=ClientConnectionError("refused"))
    freezer.tick(timedelta(minutes=2))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()
    assert hass.states.get("calendar.hearth_transcripts").state == STATE_UNAVAILABLE
