"""Ogg Opus encoding. Every recording Hearth writes to disk goes through here.

Audio is handed to `opusenc` on a pipe and the Ogg comes back on another, so
no WAV is ever written. Without a working `opusenc` nothing is stored.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Callable

import numpy as np

Encoder = Callable[[np.ndarray], bytes]


class OggError(Exception):
    pass


def opus_encoder(bitrate_kbps: int = 32) -> Encoder | None:
    """An encoder for 16 kHz mono float32, or None when `opusenc` is missing."""
    exe = shutil.which("opusenc")
    if exe is None:
        return None
    from .stt import wav_bytes

    def encode(samples: np.ndarray) -> bytes:
        p = subprocess.run([exe, "--quiet", "--bitrate", str(bitrate_kbps), "-", "-"],
                           input=wav_bytes(samples), capture_output=True, timeout=120)
        if p.returncode != 0 or not p.stdout.startswith(b"OggS"):
            raise OggError(p.stderr.decode(errors="replace")[:200] or f"opusenc exited {p.returncode}")
        return p.stdout

    return encode


def write_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
