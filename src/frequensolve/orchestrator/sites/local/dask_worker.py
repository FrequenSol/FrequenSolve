"""Shutdown handling for workers owned by a FrequenSolve local site."""

from __future__ import annotations

import asyncio
from typing import Any

from dask.distributed import Nanny, Worker


class _LocalWorker(Worker):
    """Stop heartbeat requests before Dask closes the worker RPC pool."""

    _heartbeat_task: asyncio.Task[Any] | None = None

    async def heartbeat(self) -> None:
        self._heartbeat_task = asyncio.current_task()
        try:
            await super().heartbeat()
        finally:
            self._heartbeat_task = None

    async def close(self, *args: Any, **kwargs: Any) -> Any:
        callback = self.periodic_callbacks.get("heartbeat")
        if callback is not None:
            callback.stop()
        heartbeat = self._heartbeat_task
        if heartbeat is asyncio.current_task():
            # Dask can call close() from inside heartbeat() when a worker is missing.
            self._heartbeat_task = None
        elif heartbeat is not None:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
        return await super().close(*args, **kwargs)


class LocalSiteNanny(Nanny):
    """Keep Dask's normal worker process supervision with safe heartbeat teardown."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["worker_class"] = _LocalWorker
        super().__init__(*args, **kwargs)
