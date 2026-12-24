"""Calendars of what the hub heard, for the Calendar card on any dashboard.

- Transcripts: segments less than CONVERSATION_GAP apart are one entry, with
  every line and its time in the description.
- Sounds: one entry per Guard event; its clip plays under Media > Hearth.

Each calendar's state shows its most recent entry of the last day, so a
Markdown card can show the latest one with state_attr(..., 'description').
"""

from datetime import datetime, timedelta
from typing import Any

from homeassistant.components.calendar import CalendarEntity, CalendarEvent
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util

from . import HearthConfigEntry
from .api import HearthClient, HearthError
from .const import DOMAIN, SEGMENTS_PAGE, SOUNDS_PAGE

SCAN_INTERVAL = timedelta(minutes=1)
PARALLEL_UPDATES = 1

CONVERSATION_GAP = timedelta(minutes=5)
SOUND_LENGTH = timedelta(minutes=1)  # long enough to see on the calendar
RECENT = timedelta(days=1)
TITLE_CHARS = 60
MAX_PAGES = 20


async def async_setup_entry(
    hass: HomeAssistant,
    entry: HearthConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the two calendars of one hub."""
    async_add_entities(
        [TranscriptCalendar(entry), SoundCalendar(entry)], update_before_add=True
    )


def _when(value: str) -> datetime:
    parsed = dt_util.parse_datetime(value)
    if parsed is None:
        raise HearthError(f"bad time from the hub: {value!r}")
    return dt_util.as_local(parsed)


def _shorten(text: str, limit: int = TITLE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def conversations(segments: list[dict[str, Any]]) -> list[CalendarEvent]:
    """Group transcript segments into conversations, oldest first."""
    events: list[CalendarEvent] = []
    group: list[dict[str, Any]] = []
    group_end: datetime | None = None

    def close() -> None:
        start = _when(group[0]["started_at"])
        lines = [f"{_when(s['started_at']):%H:%M:%S}  {s['text']}" for s in group]
        events.append(
            CalendarEvent(
                start=start,
                end=max(group_end, start + timedelta(seconds=1)),
                summary=_shorten(group[0]["text"]),
                description="\n".join(lines),
                uid=group[0]["id"],
            )
        )

    for seg in sorted(segments, key=lambda s: s["started_at"]):
        start, end = _when(seg["started_at"]), _when(seg["ended_at"])
        if group and start - group_end > CONVERSATION_GAP:
            close()
            group, group_end = [], None
        group.append(seg)
        group_end = end if group_end is None else max(group_end, end)
    if group:
        close()
    return events


def sound_events(sounds: list[dict[str, Any]]) -> list[CalendarEvent]:
    """One calendar entry per Guard event, oldest first."""
    events = []
    for sound in sorted(sounds, key=lambda s: s["at"]):
        start = _when(sound["at"])
        name = str(sound["category"]).replace("_", " ").capitalize()
        clip = (
            "Clip: Media > Hearth."
            if sound.get("has_clip")
            else "No clip for this event."
        )
        events.append(
            CalendarEvent(
                start=start,
                end=start + SOUND_LENGTH,
                summary=name,
                description=f"Score {float(sound['score']):.2f}. {clip}\nEvent id: {sound['id']}",
                uid=str(sound["id"]),
            )
        )
    return events


async def fetch_segments(
    client: HearthClient, start: datetime, end: datetime
) -> list[dict[str, Any]]:
    """Every segment starting in [start, end), page by page (oldest first)."""
    out: list[dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        page = await client.segments(start, end, SEGMENTS_PAGE)
        out.extend(page)
        if len(page) < SEGMENTS_PAGE:
            break
        start = _when(page[-1]["started_at"]) + timedelta(microseconds=1)
    return out


async def fetch_sounds(
    client: HearthClient, start: datetime, end: datetime
) -> list[dict[str, Any]]:
    """Every Guard event in [start, end), page by page (newest first)."""
    out: list[dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        page = await client.sounds(start, end, SOUNDS_PAGE)
        out.extend(page)
        if len(page) < SOUNDS_PAGE:
            break
        end = _when(page[-1]["at"])
    return out


class HearthCalendar(CalendarEntity):
    """Base: reads one kind of history from the hub."""

    _attr_has_entity_name = True

    def __init__(self, entry: HearthConfigEntry, key: str) -> None:
        """Name the calendar after `key` and attach it to the hub's device."""
        self._client = entry.runtime_data
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_translation_key = key
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Hearth",
            manufacturer="Hearth",
            model="Hub API",
            entry_type=DeviceEntryType.SERVICE,
            configuration_url=self._client.url,
        )
        self._event: CalendarEvent | None = None

    @property
    def event(self) -> CalendarEvent | None:
        """The most recent entry of the last day."""
        return self._event

    async def _events(self, start: datetime, end: datetime) -> list[CalendarEvent]:
        raise NotImplementedError

    async def async_get_events(
        self, hass: HomeAssistant, start_date: datetime, end_date: datetime
    ) -> list[CalendarEvent]:
        """Entries between two times, for the Calendar card."""
        try:
            return await self._events(start_date, end_date)
        except HearthError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="cannot_connect",
                translation_placeholders={"url": self._client.url, "error": str(err)},
            ) from err

    async def async_update(self) -> None:
        """Refresh the latest entry."""
        now = dt_util.now()
        try:
            events = await self._events(now - RECENT, now + timedelta(seconds=1))
        except HearthError:
            self._attr_available = False
            return
        self._attr_available = True
        self._event = events[-1] if events else None


class TranscriptCalendar(HearthCalendar):
    """What was said while recording was on, one entry per conversation."""

    def __init__(self, entry: HearthConfigEntry) -> None:
        """Set up the transcripts calendar."""
        super().__init__(entry, "transcripts")

    async def _events(self, start: datetime, end: datetime) -> list[CalendarEvent]:
        # Reach back so a conversation that began just before `start` is whole.
        segments = await fetch_segments(self._client, start - CONVERSATION_GAP, end)
        return [e for e in conversations(segments) if e.end > start]


class SoundCalendar(HearthCalendar):
    """Guard events."""

    def __init__(self, entry: HearthConfigEntry) -> None:
        """Set up the sounds calendar."""
        super().__init__(entry, "sounds")

    async def _events(self, start: datetime, end: datetime) -> list[CalendarEvent]:
        return sound_events(await fetch_sounds(self._client, start, end))
