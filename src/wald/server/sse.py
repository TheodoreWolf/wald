"""Thread-safe invalidation events shared by the two listeners."""

import asyncio
import json
from contextlib import contextmanager, suppress
from threading import Lock


class SSEBroker:
    def __init__(self):
        self._lock = Lock()
        self._subscribers = {}

    @contextmanager
    def subscribe(self, *, experiment_id=None, dev_run_id=None, project=None):
        filters = dict(experiment_id=experiment_id, dev_run_id=dev_run_id, project=project)
        queue = asyncio.Queue(maxsize=128)
        with self._lock:
            self._subscribers[queue] = asyncio.get_running_loop(), filters
        try:
            yield queue
        finally:
            with self._lock:
                del self._subscribers[queue]

    @staticmethod
    def _deliver(queue, event):
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(event)

    def publish(self, event: str, data: dict):
        with self._lock:
            for queue, (loop, filters) in self._subscribers.items():
                if all(v is None or data.get(k) == v for k, v in filters.items()):
                    with suppress(RuntimeError):  # A subscriber's loop may have closed.
                        loop.call_soon_threadsafe(self._deliver, queue, (event, data))

    async def stream(self, *, ping_interval=15, **filters):
        with self.subscribe(**filters) as queue:
            yield "event: ping\ndata: {}\n\n"
            while True:
                try:
                    event, data = await asyncio.wait_for(queue.get(), ping_interval)
                except asyncio.TimeoutError:
                    event, data = "ping", {}
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
