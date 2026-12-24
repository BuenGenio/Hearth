"""Constants for the Hearth integration."""

from typing import Final

DOMAIN: Final = "hearth"

DEFAULT_URL: Final = "http://homeassistant-host.local:8377"

# Seconds. Summaries call an LLM on the hub synchronously, so they get far longer.
REQUEST_TIMEOUT: Final = 15.0
SUMMARY_TIMEOUT: Final = 330.0

# The hub's own page limits (docs/openapi.json).
SEGMENTS_PAGE: Final = 10000
SOUNDS_PAGE: Final = 1000

# A Guard event id: 32 hex digits, or a row number for events from before clips.
EVENT_ID_PATTERN: Final = r"[0-9a-f]{32}|[0-9]{1,12}"
CLIP_URL: Final = "/api/hearth/clips/{entry_id}/{event_id}"

SERVICE_SEARCH: Final = "search"
SERVICE_GET_TRANSCRIPT: Final = "get_transcript"
SERVICE_SUMMARISE: Final = "summarise"
SERVICE_LATEST_SUMMARY: Final = "latest_summary"
SERVICE_DELETE_CLIP: Final = "delete_clip"

ATTR_QUERY: Final = "query"
ATTR_LIMIT: Final = "limit"
ATTR_START: Final = "start"
ATTR_END: Final = "end"
ATTR_HOURS: Final = "hours"
ATTR_KIND: Final = "kind"
ATTR_EVENT_ID: Final = "event_id"
