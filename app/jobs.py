"""Background re-indexing: never two runs at once, and no request is lost.

An upload that lands while a run is in progress sets a flag; the running thread checks it
before finishing and does one more pass. The check and the "I'm done" step happen under
the same lock, otherwise a request arriving in between would be dropped.
"""

import threading
from collections.abc import Callable

ProgressFn = Callable[[int], None]


class Reindexer:
    def __init__(self, work: Callable[[ProgressFn], None]):
        self._work = work
        self._lock = threading.Lock()
        self._running = False
        self._pending = False
        self.status = {"status": "idle", "progress": 100, "message": ""}

    def request(self) -> None:
        """Re-index now, or once more after the current run if one is already going. Blocks while it works."""
        with self._lock:
            self._pending = True
            if self._running:
                return
            self._running = True

        try:
            while True:
                with self._lock:
                    if not self._pending:
                        self._running = False
                        self.status.update(status="idle", progress=100)
                        return
                    self._pending = False
                self.status.update(status="indexing", progress=0, message="")
                self._work(self._progress)
        except Exception as exc:
            with self._lock:
                self._running = False
                self._pending = False
            self.status.update(status="error", message=str(exc))

    def _progress(self, pct: int) -> None:
        self.status["progress"] = pct
