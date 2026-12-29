"""Pinned upstream files used by preset providers."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


@dataclass(frozen=True)
class Asset:
    """A single published file. Only fetch it on explicit request."""

    url: str
    size: int
    sha256: str

    def _valid(self, data: bytes) -> bool:
        return (
            len(data) == self.size and hashlib.sha256(data).hexdigest() == self.sha256
        )

    def read(self, *, download: bool) -> bytes:
        """Verify cached bytes before use and replace a bad file only after verification."""
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        filename = self.url.rsplit("/", 1)[1]
        path = root / "frequensolve" / "presets" / self.sha256 / filename
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            if not download:
                raise FileNotFoundError(
                    f"{filename} is not cached. Use download=True to fetch "
                    f"{self.size:,} bytes from {self.url}."
                ) from None
        else:
            if self._valid(data):
                return data
            if not download:
                raise ValueError(
                    f"Invalid cached {filename}. Use download=True to fetch it again."
                )

        with urlopen(self.url, timeout=60) as response:
            data = response.read(self.size + 1)
        if not self._valid(data):
            raise ValueError(f"Size or SHA-256 mismatch for {self.url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            temporary = Path(staging) / filename
            temporary.write_bytes(data)
            temporary.replace(path)
        return data
