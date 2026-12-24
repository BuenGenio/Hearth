"""Guard clips: browsing in Media, playing through Home Assistant, deleting."""

from http import HTTPStatus

from aiohttp import ClientConnectionError
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker
from pytest_homeassistant_custom_component.typing import ClientSessionGenerator
import pytest

from homeassistant.components import media_source
from homeassistant.components.media_player import BrowseError
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.setup import async_setup_component

from custom_components.hearth.const import DOMAIN

from .conftest import HUB, SOUNDS_URL, TOKEN

CLIP_ID = "ab" * 16
SOUNDS = {
    "events": [
        {"id": CLIP_ID, "at": "2026-11-22T21:12:03.023000Z", "category": "glass_break", "score": 0.33, "has_clip": True},
        {"id": "cd" * 16, "at": "2026-11-21T22:04:53.000000Z", "category": "alarm", "score": 0.59, "has_clip": True},
        {"id": "7", "at": "2026-11-21T10:00:00.000000Z", "category": "scream", "score": 0.4, "has_clip": False},
    ]
}
OGG = b"OggS\x00fake-opus-bytes"


@pytest.fixture
async def media(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> MockConfigEntry:
    """Media source set up next to a loaded hub."""
    assert await async_setup_component(hass, "media_source", {})
    await hass.async_block_till_done()
    return loaded_entry


async def test_browse_days_then_clips(
    hass: HomeAssistant, media: MockConfigEntry, aioclient_mock: AiohttpClientMocker
) -> None:
    """Media > Hearth lists days with clips; a day lists its clips, oldest first."""
    await hass.config.async_set_time_zone("UTC")
    aioclient_mock.get(SOUNDS_URL, json=SOUNDS)
    root = await media_source.async_browse_media(hass, f"media-source://{DOMAIN}")
    assert root.title == "Hearth"
    assert [c.title for c in root.children] == ["2026-11-22", "2026-11-21"]

    day = await media_source.async_browse_media(hass, f"media-source://{DOMAIN}/{media.entry_id}/day/2026-11-22")
    # the mock answers every range with all three; the day still lists only clips
    assert [c.title for c in day.children] == ["22:04:53 Alarm (0.59)", "21:12:03 Glass break (0.33)"]
    assert day.children[1].can_play and day.children[1].media_content_type == "audio/ogg"
    assert day.children[1].media_content_id == f"media-source://{DOMAIN}/{media.entry_id}/{CLIP_ID}"


async def test_browse_with_the_hub_down(
    hass: HomeAssistant, media: MockConfigEntry, aioclient_mock: AiohttpClientMocker
) -> None:
    """An unreachable hub is a browse error, not an empty folder."""
    aioclient_mock.get(SOUNDS_URL, exc=ClientConnectionError("refused"))
    with pytest.raises(BrowseError):
        await media_source.async_browse_media(hass, f"media-source://{DOMAIN}")


async def test_resolve_and_play_through_home_assistant(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    hass_client_no_auth: ClientSessionGenerator,
    media: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """The player gets a Home Assistant path; the hub token stays on the server."""
    play = await media_source.async_resolve_media(
        hass, f"media-source://{DOMAIN}/{media.entry_id}/{CLIP_ID}", None
    )
    assert play.mime_type == "audio/ogg"
    assert play.url == f"/api/hearth/clips/{media.entry_id}/{CLIP_ID}"

    aioclient_mock.get(f"{HUB}/api/v1/sounds/{CLIP_ID}/clip", content=OGG)
    anonymous = await hass_client_no_auth()
    assert (await anonymous.get(play.url)).status == HTTPStatus.UNAUTHORIZED
    client = await hass_client()
    response = await client.get(play.url)
    assert response.status == HTTPStatus.OK
    assert response.content_type == "audio/ogg"
    assert await response.read() == OGG
    assert TOKEN not in str(response.headers)
    assert aioclient_mock.mock_calls[-1][3]["Authorization"] == f"Bearer {TOKEN}"


async def test_clip_view_errors(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    media: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Unknown hub or clip is 404; a hub failure is 502."""
    client = await hass_client()
    assert (await client.get(f"/api/hearth/clips/nope/{CLIP_ID}")).status == HTTPStatus.NOT_FOUND
    bad = await client.get(f"/api/hearth/clips/{media.entry_id}/..%2F..")
    assert bad.status in (HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND)
    assert aioclient_mock.call_count == 0  # nothing malformed reaches the hub
    aioclient_mock.get(f"{HUB}/api/v1/sounds/{'cd' * 16}/clip", status=404, json={"detail": "no clip"})
    assert (await client.get(f"/api/hearth/clips/{media.entry_id}/{'cd' * 16}")).status == HTTPStatus.NOT_FOUND
    aioclient_mock.get(f"{HUB}/api/v1/sounds/{CLIP_ID}/clip", status=500, text="boom")
    assert (await client.get(f"/api/hearth/clips/{media.entry_id}/{CLIP_ID}")).status == HTTPStatus.BAD_GATEWAY


async def test_resolve_rejects_bad_identifiers(hass: HomeAssistant, media: MockConfigEntry) -> None:
    """Only '<loaded entry>/<event id>' resolves."""
    for ident in (f"{media.entry_id}/../x", f"other/{CLIP_ID}", media.entry_id):
        with pytest.raises(media_source.Unresolvable):
            await media_source.async_resolve_media(hass, f"media-source://{DOMAIN}/{ident}", None)


@pytest.mark.usefixtures("loaded_entry")
async def test_delete_clip_action(hass: HomeAssistant, aioclient_mock: AiohttpClientMocker) -> None:
    """hearth.delete_clip calls DELETE on the hub; a malformed id never reaches it."""
    aioclient_mock.delete(f"{HUB}/api/v1/sounds/{CLIP_ID}/clip", json={"deleted": True})
    await hass.services.async_call(DOMAIN, "delete_clip", {"event_id": CLIP_ID}, blocking=True)
    assert aioclient_mock.call_count == 1
    with pytest.raises(Exception):  # schema rejects it before any request
        await hass.services.async_call(DOMAIN, "delete_clip", {"event_id": "../hearth"}, blocking=True)
    assert aioclient_mock.call_count == 1
    aioclient_mock.delete(f"{HUB}/api/v1/sounds/{'cd' * 16}/clip", status=404, json={"detail": "no clip for this event"})
    with pytest.raises(HomeAssistantError):
        await hass.services.async_call(DOMAIN, "delete_clip", {"event_id": "cd" * 16}, blocking=True)
