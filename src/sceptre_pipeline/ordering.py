"""Restore arrival order between N parallel parse workers and one ordered consumer.

The parse stage is stateless and shards across cores, so batches finish out of
order. Everything downstream — the per-stream context map, the packet-counter
gap detector, the window accumulator — is order-dependent. This ring is the
seam between the two: workers ``publish(seq, payload)`` as they finish, and the
assembly thread ``consume()``s strictly in sequence order.

A fixed-size ring rather than a heap, because the ring doubles as backpressure:
a worker whose slot is still occupied blocks until the consumer catches up,
which pushes loss back to the lossy input queue where it is counted, instead of
growing memory without limit.

**No deadlock.** A worker holding sequence S waits only while
``S - next_seq >= size``. The worker holding the LOWEST in-flight sequence
therefore always satisfies ``S == next_seq``, and writes to the very slot the
consumer is waiting on — which is empty by construction, since the consumer has
already taken everything before it. So some worker can always make progress,
provided ``size >= workers + 1``.
"""

from __future__ import annotations

import threading
from typing import Any

MISSING: Any = object()
"""Returned by ``consume`` when the wait timed out (poll the age trigger and
retry) — distinct from a legitimately published ``None`` payload."""


class ReorderRing:
    """Fixed-size ordered handoff from many producers to one consumer."""

    def __init__(self, size: int) -> None:
        if size < 2:
            raise ValueError("size must be >= 2")
        self._size = size
        self._slots: list[Any] = [None] * size
        self._ready: list[bool] = [False] * size
        self._next = 0  # the sequence number the consumer wants next
        self._cond = threading.Condition()

    @property
    def size(self) -> int:
        return self._size

    def publish(
        self,
        seq: int,
        payload: Any,
        stop: threading.Event | None = None,
        poll: float = 0.1,
    ) -> bool:
        """Place ``payload`` at ``seq``, blocking while the ring is too far behind.

        Returns False only if ``stop`` was set while waiting, in which case the
        payload was NOT published (the pipeline is shutting down anyway).
        """
        with self._cond:
            while seq - self._next >= self._size:
                if stop is not None and stop.is_set():
                    return False
                self._cond.wait(poll)
            index = seq % self._size
            self._slots[index] = payload
            self._ready[index] = True
            # both consumer (waiting for its slot) and producers (waiting for
            # the window to advance) sleep on this condition
            self._cond.notify_all()
            return True

    def consume(self, timeout: float | None = None) -> Any:
        """Take the payload for the next sequence number, or ``MISSING`` on timeout."""
        with self._cond:
            if not self._cond.wait_for(
                lambda: self._ready[self._next % self._size], timeout
            ):
                return MISSING
            index = self._next % self._size
            payload = self._slots[index]
            self._slots[index] = None
            self._ready[index] = False
            self._next += 1
            self._cond.notify_all()
            return payload

    @property
    def next_seq(self) -> int:
        with self._cond:
            return self._next

    def pending(self) -> int:
        """How many published-but-unconsumed slots are held right now."""
        with self._cond:
            return sum(self._ready)
