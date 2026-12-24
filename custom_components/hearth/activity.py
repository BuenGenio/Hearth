"""Each new summary as an entry in the Last summary sensor's activity (logbook).

The sensor comes from MQTT discovery. Its state is only a time, and the text is
an attribute that the Activity dialog does not show. An activity entry's
message is shown there (as "Event"), so each new summary is logged against the
sensor, in the context of the state change that brought it.

The transcript lines the summary covers go in after it, read from the hub (the
owner's choice, 2026-11-24). Home Assistant keeps the logbook in its database
and its backups, so those lines live there too until the recorder purges them,
even after they are deleted on the hub. The recorder drops an entry over 32 kB;
lines that do not fit are counted and left to the Transcripts calendar.
"""

import json
import logging
from typing import Any

from homeassistant.const import (
    EVENT_LOGBOOK_ENTRY,
    EVENT_STATE_CHANGED,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import (
    Context,
    Event,
    EventStateChangedData,
    HomeAssistant,
    callback,
)
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .api import HearthError
from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)

SUMMARY_UNIQUE_ID = "hearth_last_summary"  # fixed by the hub's MQTT discovery
MAX_TEXT = 8000
MAX_BYTES = 30000  # the recorder drops event data over 32 kB, so leave room for the rest
WHERE = "(Transcript: Calendar > Hearth Transcripts.)"
STORE_VERSION = 1


def _time(value: Any) -> str:
    parsed = dt_util.parse_datetime(str(value)) if value else None
    return f"{dt_util.as_local(parsed):%d %b %H:%M}" if parsed else "?"


def _size(text: str) -> int:
    """Bytes the text takes in the recorder's JSON."""
    return len(json.dumps(text, ensure_ascii=False).encode()) - 2


def transcript_text(segments: list[dict[str, Any]], budget: int) -> str:
    """The lines with their local times, oldest first, as many as fit in `budget` bytes."""
    lines = []
    for seg in sorted(segments, key=lambda s: s["started_at"]):
        at = dt_util.parse_datetime(seg["started_at"])
        time = f"{dt_util.as_local(at):%H:%M:%S}" if at else "?"
        lines.append(f"{time} {' '.join(str(seg['text']).split())}")
    out = "Transcript: "
    budget -= _size(out) + 100  # for the note about what was left out
    for n, line in enumerate(lines):
        part = line if n == 0 else f" | {line}"
        budget -= _size(part)
        if budget < 0:
            return f"{out} … ({len(lines) - n} more lines: Calendar > Hearth Transcripts.)"
        out += part
    return out


def summary_message(
    attributes: dict[str, Any], segments: list[dict[str, Any]] | None = None
) -> str:
    """The entry's text: the kind of summary, its hours, the summary, the transcript.

    With no segments (none, or the hub did not answer) it says where they are.
    """
    text = " ".join(str(attributes["text"]).split())
    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 1].rstrip() + "…"
    kind = str(attributes.get("kind") or "").capitalize() or "Summary"
    start, end = _time(attributes.get("window_start")), _time(attributes.get("window_end"))
    message = f"{kind} summary, {start} – {end}: {text} "
    if not segments:
        return message + WHERE
    return message + transcript_text(segments, MAX_BYTES - _size(message))


async def async_window_segments(
    hass: HomeAssistant, attributes: dict[str, Any]
) -> list[dict[str, Any]]:
    """The transcript lines a summary covers; none if the hub cannot say.

    The sensor does not say which hub it belongs to, so with more than one hub
    loaded nothing is read: the lines could be another room's.
    """
    from .calendar import fetch_segments  # noqa: PLC0415 - calendar imports this package

    entries = hass.config_entries.async_loaded_entries(DOMAIN)
    start, end = (
        dt_util.parse_datetime(str(attributes.get(key)))
        for key in ("window_start", "window_end")
    )
    if len(entries) != 1 or start is None or end is None:
        return []
    try:
        return await fetch_segments(entries[0].runtime_data, start, end)
    except (HearthError, KeyError) as err:
        _LOGGER.warning("No transcript for the summary's activity entry: %s", err)
        return []


async def async_setup_activity(hass: HomeAssistant) -> None:
    """Log every new summary once, even across restarts and MQTT replays."""
    store: Store[dict[str, str]] = Store(hass, STORE_VERSION, f"{DOMAIN}.activity")
    logged = (await store.async_load() or {}).get("last")
    registry = er.async_get(hass)

    @callback
    def is_summary_sensor(data: EventStateChangedData) -> bool:
        entity_id = data["entity_id"]
        if not entity_id.startswith("sensor."):
            return False
        entry = registry.async_get(entity_id)
        return (
            entry is not None
            and entry.platform == "mqtt"
            and entry.unique_id == SUMMARY_UNIQUE_ID
        )

    async def log_entry(
        entity_id: str, attributes: dict[str, Any], context: Context
    ) -> None:
        segments = await async_window_segments(hass, attributes)
        hass.bus.async_fire(
            EVENT_LOGBOOK_ENTRY,
            {
                "name": "Hearth",
                "message": summary_message(attributes, segments),
                "domain": DOMAIN,
                "entity_id": entity_id,
            },
            context=context,
        )

    @callback
    def on_change(event: Event[EventStateChangedData]) -> None:
        nonlocal logged
        old, new = event.data["old_state"], event.data["new_state"]
        if (
            new is None
            or new.state in (STATE_UNKNOWN, STATE_UNAVAILABLE)
            or (old is not None and old.state == new.state)  # attributes only
            or not new.attributes.get("text")
        ):
            return
        key = f"{new.attributes.get('kind')}|{new.state}"
        if key == logged:  # the hub or the broker replayed the last one
            return
        logged = key
        store.async_delay_save(lambda: {"last": key}, 1)
        hass.async_create_task(
            log_entry(new.entity_id, dict(new.attributes), event.context),
            "hearth summary activity",
        )

    hass.bus.async_listen(EVENT_STATE_CHANGED, on_change, event_filter=is_summary_sensor)
