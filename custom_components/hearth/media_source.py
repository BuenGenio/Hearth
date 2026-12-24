"""Guard clips as a media source: Media > Hearth > day > clip.

The browser never sees the hub or its token. A clip resolves to a path on Home
Assistant (signed by Home Assistant for the player), and HearthClipView fetches
it from the hub with the config entry's token.
"""

from datetime import datetime, timedelta
import re

from aiohttp import web

from homeassistant.components.http import HomeAssistantView
from homeassistant.components.media_player import BrowseError, MediaClass
from homeassistant.components.media_source import (
    BrowseMediaSource,
    MediaSource,
    MediaSourceItem,
    PlayMedia,
    Unresolvable,
)
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from . import HearthConfigEntry
from .api import HearthApiError, HearthError
from .calendar import fetch_sounds
from .const import CLIP_URL, DOMAIN, EVENT_ID_PATTERN

EVENT_ID = re.compile(EVENT_ID_PATTERN)
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
CLIP_TYPE = "audio/ogg"
DAYS_BACK = 90  # how far back the day list reaches


async def async_get_media_source(hass: HomeAssistant) -> MediaSource:
    """Set up the Hearth media source."""
    return HearthMediaSource(hass)


def _entry(hass: HomeAssistant, entry_id: str) -> HearthConfigEntry | None:
    entry = hass.config_entries.async_get_entry(entry_id)
    if entry is None or entry.domain != DOMAIN or entry.state is not ConfigEntryState.LOADED:
        return None
    return entry


class HearthMediaSource(MediaSource):
    """Guard clips, by hub and day."""

    name = "Hearth"

    def __init__(self, hass: HomeAssistant) -> None:
        """Keep hass for finding the hubs."""
        super().__init__(DOMAIN)
        self.hass = hass

    async def async_resolve_media(self, item: MediaSourceItem) -> PlayMedia:
        """A clip identifier is '<entry id>/<event id>'."""
        entry_id, _, event_id = (item.identifier or "").partition("/")
        if not EVENT_ID.fullmatch(event_id) or _entry(self.hass, entry_id) is None:
            raise Unresolvable(f"no Hearth clip {item.identifier!r}")
        return PlayMedia(
            CLIP_URL.format(entry_id=entry_id, event_id=event_id), CLIP_TYPE
        )

    async def async_browse_media(self, item: MediaSourceItem) -> BrowseMediaSource:
        """Hubs (when there is more than one), then days, then clips."""
        entries = self.hass.config_entries.async_loaded_entries(DOMAIN)
        if not entries:
            raise BrowseError("No Hearth hub is set up")
        if not item.identifier:
            if len(entries) == 1:
                return await self._days(entries[0], root=True)
            return self._folder(
                None,
                "Hearth",
                [self._folder(e.entry_id, e.title) for e in entries],
            )
        entry_id, _, day = item.identifier.partition("/day/")
        entry = _entry(self.hass, entry_id)
        if entry is None:
            raise BrowseError(f"Unknown Hearth hub {entry_id!r}")
        if not day:
            return await self._days(entry)
        if not DAY.fullmatch(day):
            raise BrowseError(f"Bad day {day!r}")
        return await self._clips(entry, day)

    def _folder(
        self,
        identifier: str | None,
        title: str,
        children: list[BrowseMediaSource] | None = None,
    ) -> BrowseMediaSource:
        return BrowseMediaSource(
            domain=DOMAIN,
            identifier=identifier,
            media_class=MediaClass.DIRECTORY,
            media_content_type="",
            title=title,
            can_play=False,
            can_expand=True,
            children=children,
            children_media_class=MediaClass.DIRECTORY
            if identifier is None or "/day/" not in identifier
            else MediaClass.MUSIC,
        )

    async def _sounds(
        self, entry: HearthConfigEntry, start: datetime, end: datetime
    ) -> list[dict]:
        try:
            sounds = await fetch_sounds(entry.runtime_data, start, end)
        except HearthError as err:
            raise BrowseError(f"Hearth hub did not answer: {err}") from err
        return [s for s in sounds if s.get("has_clip")]

    async def _days(
        self, entry: HearthConfigEntry, root: bool = False
    ) -> BrowseMediaSource:
        now = dt_util.now()
        sounds = await self._sounds(entry, now - timedelta(days=DAYS_BACK), now)
        days = sorted(
            {f"{dt_util.as_local(dt_util.parse_datetime(s['at'])):%Y-%m-%d}" for s in sounds},
            reverse=True,
        )
        children = [
            self._folder(f"{entry.entry_id}/day/{day}", day) for day in days
        ]
        return self._folder(None if root else entry.entry_id, "Hearth", children)

    async def _clips(self, entry: HearthConfigEntry, day: str) -> BrowseMediaSource:
        start = dt_util.start_of_local_day(datetime.strptime(day, "%Y-%m-%d").date())
        sounds = await self._sounds(entry, start, start + timedelta(days=1))
        children = []
        for sound in sorted(sounds, key=lambda s: s["at"]):
            at = dt_util.as_local(dt_util.parse_datetime(sound["at"]))
            name = str(sound["category"]).replace("_", " ").capitalize()
            children.append(
                BrowseMediaSource(
                    domain=DOMAIN,
                    identifier=f"{entry.entry_id}/{sound['id']}",
                    media_class=MediaClass.MUSIC,
                    media_content_type=CLIP_TYPE,
                    title=f"{at:%H:%M:%S} {name} ({float(sound['score']):.2f})",
                    can_play=True,
                    can_expand=False,
                )
            )
        return self._folder(f"{entry.entry_id}/day/{day}", day, children)


class HearthClipView(HomeAssistantView):
    """Serves a clip from the hub to a signed-in (or signed-URL) Home Assistant user."""

    url = CLIP_URL
    name = "api:hearth:clip"

    def __init__(self, hass: HomeAssistant) -> None:
        """Keep hass for finding the hub."""
        self.hass = hass

    async def get(
        self, request: web.Request, entry_id: str, event_id: str
    ) -> web.Response:
        """Fetch the clip with the hub token and pass it on."""
        entry = _entry(self.hass, entry_id)
        if entry is None or not EVENT_ID.fullmatch(event_id):
            raise web.HTTPNotFound
        try:
            data = await entry.runtime_data.clip(event_id)
        except HearthApiError as err:
            if err.status == 404:
                raise web.HTTPNotFound from err
            raise web.HTTPBadGateway from err
        except HearthError as err:
            raise web.HTTPBadGateway from err
        return web.Response(
            body=data,
            content_type=CLIP_TYPE,
            headers={"Cache-Control": "private, max-age=3600"},
        )
