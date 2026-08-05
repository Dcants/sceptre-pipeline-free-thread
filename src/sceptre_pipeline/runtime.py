"""Runtime wiring — the staged, free-threaded pipeline.

```
  receive thread ──batches──▶ BatchQueue ──▶ N parse workers (stateless)
                                                   │
                                            ReorderRing (restores order)
                                                   │
                                      assembly thread (ordered, stateful)
                                                   │ closed windows
                                            convert queue
                                                   │
                                    convert + emit thread (join/astype/view)
```

Why four stages rather than the obvious two: the old design put ~80% of the work
on one consumer thread, so removing the GIL could only ever buy ~1.7x (Amdahl).
Header parse and body slicing are ~47% of that work and are perfectly stateless,
so they shard across cores. What remains ordered — the per-stream context map,
the packet-counter gap detector, the window accumulator — stays on exactly one
thread, which is what makes the whole thing correct.

**Ordering** is the load-bearing invariant. Sequence numbers are assigned by
``BatchQueue.claim`` (pop and increment under one lock), so sequence order equals
arrival order; ``ReorderRing`` then hands batches to the assembly thread strictly
in that order. Everything downstream of the ring may assume packets arrive in the
order the socket delivered them.

**Shutdown is ordered too**, and deterministic on every exit path:

1. ``stop()`` sets the Event (or the source hits EOF).
2. The source enqueues its partial batch, then ``SHUTDOWN`` — always last.
3. A worker claims ``SHUTDOWN``, gives it a sequence number like any batch, and
   publishes it to the ring, so it arrives at assembly strictly AFTER every
   preceding batch.
4. ``run()``'s ``finally`` sets stop, joins the source, joins the workers (which
   guarantees no further publishes), then releases the assembly thread, then
   sends ``SHUTDOWN`` to the convert thread. Each join happens only once the
   stage feeding it can no longer produce.

The final flush therefore runs after every real packet has been assembled, on
EOF and live Ctrl-C alike.
"""

from __future__ import annotations

import logging
import os
import queue as _queue
import threading
from typing import TYPE_CHECKING, Any

from .buffer import convert_unit
from .interpreter import _RateLimitedLog
from .ordering import MISSING, ReorderRing
from .parsing import PacketParser
from .queues import SHUTDOWN

if TYPE_CHECKING:
    from .buffer import BufferRouter, Emit
    from .interpreter import Interpreter
    from .queues import BatchQueue
    from .sources import PacketSource

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_S = 0.1
DEFAULT_CONVERT_QUEUE_SIZE = 32
_JOIN_TIMEOUT_S = 10.0


def default_parse_workers() -> int:
    """One worker per four cores, capped at THREE. Measured, not reasoned.

    Parse totals only ~3174 ns/packet, so it stops being the bottleneck almost
    immediately; every worker past that point contends on ``BatchQueue``'s claim
    lock and the reorder ring instead of doing work. Sweeps on two very
    different hosts agree the peak is low, and that overshooting it costs real
    throughput (median of 3 runs, in-memory source, MS/s):

        workers      1      2      3      4      5      6     8    16    32
        192-core   246.1  473.4  620.2  540.4  507.0  491.9  456.7 361.6 264.3
        16-core    169.1  287.4    --   286.1    --     --     --    --    --

    Three is the peak on the 192-core box and 13% better than four. On the
    16-core box 2-4 are flat within noise, so three costs nothing there. Past
    the peak the extra threads land on distant NUMA nodes and every ring-slot
    touch becomes a cross-socket cache-line transfer, which is why the 192-core
    curve falls away steeply rather than merely plateauing.

    Raising this cap is the intuitive move on a big machine and it is WRONG: an
    uncapped ``cpu_count // 4`` asks 192 cores for 48 workers, which measures
    around 220 MS/s against 620 here. The ``// 4`` term still scales the count
    down on small hosts (8 cores -> 2, 4 cores -> 1) and leaves the other three
    quarters of the machine to the SDR software, the network stack, and the
    ordered assembly/convert threads. Override deliberately with
    ``--parse-workers``, and re-measure on your own packet mix before trusting it.
    """
    return max(1, min(3, (os.cpu_count() or 4) // 4))


class Pipeline:
    """Wire a batching source to the staged interpret/buffer/emit stages.

    ``stop`` MUST be the same ``threading.Event`` the source was constructed
    with, so a single ``set()`` unwinds the source and every stage. The router
    already holds the emit callback, so no emit is passed.
    """

    def __init__(
        self,
        source: "PacketSource",
        batch_queue: "BatchQueue",
        interpreter: "Interpreter",
        router: "BufferRouter",
        stop: threading.Event,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
        parse_workers: int | None = None,
        ring_size: int | None = None,
        convert_queue_size: int = DEFAULT_CONVERT_QUEUE_SIZE,
    ) -> None:
        if poll_interval <= 0:
            # a non-positive timeout makes Condition.wait_for degenerate to a
            # non-blocking check, busy-spinning every stage at 100% CPU
            raise ValueError("poll_interval must be > 0")
        self._source = source
        self._queue = batch_queue
        self._interpreter = interpreter
        self._router = router
        self._stop = stop
        self._poll_interval = poll_interval

        self._workers = max(1, parse_workers or default_parse_workers())
        # the ring must hold at least one slot per in-flight worker plus the one
        # the consumer is waiting on, or a worker could block on a slot nobody
        # will ever free (see ordering.ReorderRing for the no-deadlock argument)
        self._ring = ReorderRing(max(ring_size or 0, 64, 4 * self._workers))
        self._parsers = [PacketParser() for _ in range(self._workers)]
        self._convert_queue: _queue.Queue = _queue.Queue(maxsize=convert_queue_size)
        # closed windows go to the convert thread instead of being joined and
        # byteswapped on the ordered thread. A bounded queue means a slow
        # consumer applies backpressure up the chain to the lossy input queue,
        # where the loss is counted, rather than growing memory here.
        router.set_deliver(self._convert_queue.put)
        # released by run()'s finally once every worker is joined, so the
        # assembly thread can exit knowing no further publish can arrive
        self._finish = threading.Event()
        self._log = _RateLimitedLog()

        self.convert_errors = 0
        self.emit_errors = 0
        self.assembly_errors = 0

    # -- stages ------------------------------------------------------------- #

    def _parse_worker(self, parser: PacketParser) -> None:
        """Claim batches, parse them statelessly, publish in sequence order.

        Once a batch is claimed its sequence number is committed, so this loop
        MUST publish something for it on every path — a hole in the sequence
        would stall the assembly thread permanently. Hence the bare except:
        a crashed parse degrades to an empty batch, counted and logged, never
        to a stalled pipeline.
        """
        claim = self._queue.claim
        publish = self._ring.publish
        stop = self._stop
        poll = self._poll_interval

        while True:
            claimed = claim(timeout=poll)
            if claimed is None:  # timeout
                if stop.is_set():
                    break
                continue
            seq, batch = claimed
            if batch is SHUTDOWN:
                # flows in-band so assembly sees it after every earlier batch
                publish(seq, SHUTDOWN, stop=stop, poll=poll)
                break
            try:
                parsed = parser.parse_batch(batch)
            except Exception:
                parsed = []
                if self._log.should_log("parse-worker-guard"):
                    logger.exception(
                        "parse worker raised past its own guard; %d packets dropped",
                        len(batch) if hasattr(batch, "__len__") else -1,
                    )
            if not publish(seq, parsed, stop=stop, poll=poll):
                break  # stopping; the ring no longer needs this batch

    def _assembly_loop(self) -> None:
        """The single ordered, stateful thread. Everything here assumes order."""
        ring = self._ring
        interpreter = self._interpreter
        router = self._router
        poll = self._poll_interval
        try:
            while True:
                payload = ring.consume(timeout=poll)
                if payload is MISSING:  # nothing ready: poll the age trigger
                    router.maybe_flush_on_age()
                    if self._finish.is_set():
                        break
                    continue
                if payload is SHUTDOWN:
                    break
                for parsed in payload:
                    try:
                        # assemble guards internally and does not raise by
                        # design, but a bug in the guard itself must not kill
                        # the ordered stage
                        record = interpreter.assemble(parsed)
                    except Exception as exc:
                        self.assembly_errors += 1
                        if self._log.should_log("assemble-guard"):
                            logger.warning(
                                "interpreter.assemble raised past its own guard; "
                                "packet dropped: %s",
                                exc,
                            )
                        continue
                    if record:
                        router.push(record)
                router.maybe_flush_on_age()
        finally:
            # the final partial window of EVERY stream, still on this thread so
            # ordering holds right to the end; delivery is the convert thread's
            try:
                router.flush_all()
            except Exception:
                logger.exception("final flush failed")

    def _convert_loop(self) -> None:
        """Join, byteswap and emit closed windows — off the ordered thread.

        A flush is a multi-megabyte join plus a byteswap; leaving it on the
        assembly thread would stall ordering for milliseconds at a time and back
        the queue up in bursts. One thread, so emission stays ordered.
        """
        while True:
            pending = self._convert_queue.get()
            if pending is SHUTDOWN:
                return
            try:
                unit = convert_unit(pending)
            except Exception as exc:
                self.convert_errors += 1
                if self._log.should_log("convert"):
                    logger.warning("dropping window: conversion failed: %s", exc)
                continue
            try:
                self._router._emit(unit)
            except Exception as exc:
                self.emit_errors += 1
                if self._log.should_log("emit"):
                    logger.warning("downstream emit raised; window delivered "
                                   "but consumer failed: %s", exc)

    # -- lifecycle ---------------------------------------------------------- #

    def run(self) -> None:
        """Run the pipeline, blocking the calling thread until it finishes.

        Unwinds within one ``poll_interval`` of a ``stop()`` from any thread.
        Every join in the ``finally`` happens only after the stage feeding it can
        no longer produce, which is what makes shutdown deterministic rather than
        timeout-dependent.
        """
        convert = threading.Thread(
            target=self._convert_loop, name="sceptre-convert", daemon=True
        )
        assembly = threading.Thread(
            target=self._assembly_loop, name="sceptre-assembly", daemon=True
        )
        workers = [
            threading.Thread(
                target=self._parse_worker,
                args=(parser,),
                name=f"sceptre-parse-{index}",
                daemon=True,
            )
            for index, parser in enumerate(self._parsers)
        ]

        convert.start()
        assembly.start()
        for worker in workers:
            worker.start()
        self._source.start()

        try:
            # poll rather than a bare join so a main-thread KeyboardInterrupt
            # stays responsive on every platform
            while assembly.is_alive() and not self._stop.is_set():
                assembly.join(timeout=self._poll_interval)
        finally:
            self._stop.set()  # releases workers blocked in claim/publish
            self._source.stop()
            for worker in workers:
                worker.join(timeout=_JOIN_TIMEOUT_S)
            # no worker survives to publish, so the assembly thread can safely
            # conclude that an empty ring means end of stream
            self._finish.set()
            assembly.join(timeout=_JOIN_TIMEOUT_S)
            # assembly's finally has already queued the final windows
            self._convert_queue.put(SHUTDOWN)
            convert.join(timeout=_JOIN_TIMEOUT_S)
            self._log_counters()

    def stop(self) -> None:
        """Signal every stage to stop; idempotent and safe from any thread.

        Only sets the Event — ``run()``'s ``finally`` performs the ordered
        teardown, the final flush and the counter log.
        """
        self._stop.set()

    # -- reporting ---------------------------------------------------------- #

    def stats(self) -> dict[str, int]:
        """Aggregated counters. Call after ``run()`` returns for exact totals.

        Parse-worker counters are summed here rather than shared as one integer
        because free-threading removed the GIL's implicit atomicity: ``+=`` from
        several threads on one counter silently loses updates.
        """
        parse_errors = sum(parser.errors for parser in self._parsers)
        parse_dropped = sum(parser.dropped for parser in self._parsers)
        oversized = sum(parser.oversized for parser in self._parsers)
        return {
            "queue_dropped": self._queue.dropped,
            "queue_dropped_batches": self._queue.dropped_batches,
            "batches_claimed": self._queue.claimed,
            "parse_errors": parse_errors,
            "parse_dropped": parse_dropped,
            "parse_oversized": oversized,
            "interpreter_errors": self._interpreter.errors + self.assembly_errors,
            "interpreter_dropped": self._interpreter.dropped,
            "router_dropped": self._router.dropped,
            "convert_errors": self.convert_errors,
            "emit_errors": self.emit_errors,
        }

    def _log_counters(self) -> None:
        stats = self.stats()
        logger.info(
            "pipeline stopped: queue_dropped=%d (%d batches) parse_errors=%d "
            "parse_dropped=%d interpreter_errors=%d interpreter_dropped=%d "
            "router_dropped=%d convert_errors=%d emit_errors=%d "
            "[%d parse workers, ring=%d]",
            stats["queue_dropped"],
            stats["queue_dropped_batches"],
            stats["parse_errors"],
            stats["parse_dropped"],
            stats["interpreter_errors"],
            stats["interpreter_dropped"],
            stats["router_dropped"],
            stats["convert_errors"],
            stats["emit_errors"],
            self._workers,
            self._ring.size,
        )
