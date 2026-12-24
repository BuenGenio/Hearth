"""Guard clips: the audio around each Guard event, kept so it can be replayed.

This is the one place audio is written while recording is OFF. A clip runs from
`before` seconds ahead of the detecting window to `after` seconds past it, read
from the RAM ring once that much has been captured (or once waiting is pointless:
a muted or unplugged microphone adds nothing to the ring). It is encoded to
Ogg Opus in memory; if that fails the clip is lost, never stored as WAV.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from datetime import timezone
from typing import Callable

from .capture.ring import RingBuffer
from .events import SoundEvent
from .ogg import Encoder, write_atomic

log = logging.getLogger(__name__)
GRACE = 2.0     # extra seconds to wait for the ring before saving what is there


class ClipRecorder(threading.Thread):
    def __init__(self, ring: RingBuffer, directory: str, encode: Encoder, on_saved: Callable[[str, str], None],
                 before: float = 10.0, after: float = 10.0, clock=time.monotonic) -> None:
        super().__init__(name="clips", daemon=True)
        if before < 0 or after < 0 or before + after + GRACE > ring.capacity / ring.rate:
            raise ValueError(f"guard clips: before + after ({before + after:g} s) must leave "
                             f"{GRACE:g} s of the {ring.capacity / ring.rate:g} s ring (audio.ring_seconds)")
        self.ring, self.directory, self.encode, self.on_saved = ring, directory, encode, on_saved
        self.before, self.after, self.clock = int(before * ring.rate), int(after * ring.rate), clock
        self._pending: deque[tuple[float, SoundEvent]] = deque()
        self._cond = threading.Condition()
        self._halt = False

    def on_event(self, e: SoundEvent) -> None:
        if e.index is None:
            return
        with self._cond:
            self._pending.append((self.clock() + self.after / self.ring.rate + GRACE, e))
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._halt = True
            self._cond.notify()

    def run(self) -> None:
        while True:
            with self._cond:
                if not self._halt:
                    self._cond.wait(0.25)
                halt = self._halt
                total, now = self.ring.total, self.clock()
                due = [p for p in self._pending if halt or now >= p[0] or total >= p[1].index + self.after]
                for p in due:
                    self._pending.remove(p)
            for _, e in due:
                self.save(e)
            if halt:
                return

    def save(self, e: SoundEvent) -> str | None:
        _, samples = self.ring.read(max(0, e.index - self.before), e.index + self.after)
        if not len(samples):
            return None
        try:
            data = self.encode(samples)
        except Exception as err:  # noqa: BLE001 - a lost clip must not stop the next one
            log.error("guard clip for %s (%s) not saved: %s", e.category, e.id, err)
            return None
        path = os.path.join(self.directory, e.at.astimezone(timezone.utc).strftime("%Y/%m/%d"), e.id + ".ogg")
        try:
            write_atomic(path, data)
        except OSError:
            log.exception("could not write guard clip %s", path)
            return None
        self.on_saved(e.id, path)
        log.info("guard clip saved: %s, %.1f s", e.category, len(samples) / self.ring.rate)
        return path
