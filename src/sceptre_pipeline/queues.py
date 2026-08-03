"""Bounded, lossy BATCH queue between the receive thread and the parse workers.

Batches, not packets, for a reason measured rather than assumed: with the GIL,
``Condition.notify()`` on every ``put`` was nearly free, so a per-packet queue
cost ~1100 ns. Without the GIL two hot threads hammering one mutex produce real
lock contention and cache-line ping-pong, and the in-situ cost of the consumer
stage rose from 6682 to ~12300 ns/packet. Handing over 64 packets at a time
amortizes the handshake to ~12 ns/packet and is load-bearing for throughput, not
a latency nicety.

Sequence numbers are assigned by ``claim()`` — when a WORKER takes a batch — not
by ``put()``. Because the pop and the increment happen under one lock, sequence
order equals pop order equals arrival order. Crucially, batches evicted by
overflow are dropped BEFORE any worker claims them, so they never consume a
sequence number: the sequence stays contiguous and the ordered consumer
downstream can simply wait for ``next_seq`` without needing to learn about gaps.
Assigning sequence numbers at ``put()`` would make every drop stall the pipeline
forever.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

SHUTDOWN: Any = object()
"""End-of-stream sentinel enqueued by the receive thread as its FINAL act.

Deliberately distinct from ``None``: ``claim`` returns ``None`` on timeout (the
age-poll hook), so a consumer can always tell "nothing arrived, poll the age
trigger" apart from "drain, flush and exit".

Safety note: ``put`` evicts the OLDEST item on overflow, so a SHUTDOWN already
in the queue could in principle be evicted. It cannot happen here because
SHUTDOWN is only ever enqueued last — nothing is put after it, so nothing can
push it out.
"""


class BatchQueue:
    """Thread-safe bounded FIFO of packet batches that drops the OLDEST when full.

    ``put`` is non-blocking and lossy: on overflow the oldest batch is evicted
    and counted, and the newest is always kept — the freshest IQ is the useful
    IQ. Deliberately not built on ``deque(maxlen=...)``, which drops silently
    (no count) and gives waiting consumers no wake signal.
    """

    def __init__(self, maxsize: int) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = maxsize
        self._items: deque[Any] = deque()
        self._cond = threading.Condition()
        self._next_seq = 0
        self._dropped_batches = 0
        self._dropped_packets = 0

    def put(self, batch: Any) -> None:
        """Append ``batch``; if full, evict the oldest and count what it cost."""
        with self._cond:
            if len(self._items) >= self._maxsize:
                evicted = self._items.popleft()
                self._dropped_batches += 1
                self._dropped_packets += _packet_count(evicted)
            self._items.append(batch)
            self._cond.notify()

    def claim(self, timeout: float | None = None) -> tuple[int, Any] | None:
        """Atomically take the next batch AND its sequence number.

        Returns ``(seq, batch)``, or ``None`` if nothing arrives within
        ``timeout``. The pop and the sequence increment share one lock, which is
        what makes sequence order identical to arrival order across any number
        of competing workers.
        """
        with self._cond:
            if not self._cond.wait_for(lambda: len(self._items) > 0, timeout):
                return None
            batch = self._items.popleft()
            seq = self._next_seq
            self._next_seq += 1
            return seq, batch

    @property
    def dropped(self) -> int:
        """Packets lost to overflow (packets, not batches, to match the
        pre-existing ``pipeline stopped: queue_dropped=`` counter)."""
        with self._cond:
            return self._dropped_packets

    @property
    def dropped_batches(self) -> int:
        with self._cond:
            return self._dropped_batches

    @property
    def claimed(self) -> int:
        """Total batches handed to workers so far (== next sequence number)."""
        with self._cond:
            return self._next_seq

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


def _packet_count(batch: Any) -> int:
    """How many packets a queue item represents (0 for the SHUTDOWN sentinel)."""
    if batch is SHUTDOWN:
        return 0
    try:
        return len(batch)
    except TypeError:
        return 0
