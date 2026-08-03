"""The guarantees that make parallel parsing safe: order, determinism, liveness.

Parsing runs on N threads; everything downstream of the reorder ring assumes
packets arrive in the order the socket delivered them. If that ever breaks, the
damage is silent and awful — the counter-gap detector fires spuriously, windows
stitch across discontinuities, and emitted IQ is subtly wrong rather than
obviously broken. So these tests pin the invariants directly rather than
inferring them from throughput.

The load-bearing test is ``test_emitted_units_identical_across_worker_counts``:
worker count must be a pure performance knob with NO observable effect on output.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from conftest import (
    build_context_packet,
    build_data_packet,
    encode_iq_float32,
    standard_context_fields,
)

from sceptre_pipeline.buffer import BufferRouter
from sceptre_pipeline.interpreter import Interpreter
from sceptre_pipeline.ordering import MISSING, ReorderRing
from sceptre_pipeline.queues import BatchQueue
from sceptre_pipeline.runtime import Pipeline
from sceptre_pipeline.sources import ReplaySource

JOIN_TIMEOUT_S = 60.0


# --- ReorderRing unit behaviour --------------------------------------------


def test_ring_consumes_in_sequence_order_despite_publish_order() -> None:
    ring = ReorderRing(size=8)
    for seq in (3, 1, 0, 2):  # published wildly out of order
        ring.publish(seq, f"batch{seq}")
    assert [ring.consume(timeout=0.1) for _ in range(4)] == [
        "batch0", "batch1", "batch2", "batch3",
    ]


def test_ring_consume_blocks_until_the_missing_sequence_arrives() -> None:
    ring = ReorderRing(size=8)
    ring.publish(1, "second")
    # sequence 0 is missing, so 1 must NOT be handed over early
    assert ring.consume(timeout=0.05) is MISSING
    ring.publish(0, "first")
    assert ring.consume(timeout=0.5) == "first"
    assert ring.consume(timeout=0.5) == "second"


def test_ring_publish_returns_false_when_stopped_while_full() -> None:
    """A worker blocked on a full ring must be released by the stop Event,
    or shutdown would hang waiting to join it."""
    ring = ReorderRing(size=2)
    stop = threading.Event()
    ring.publish(0, "a")
    ring.publish(1, "b")

    result: dict = {}

    def late_publisher() -> None:
        # seq 2 is outside the window until the consumer advances
        result["ok"] = ring.publish(2, "c", stop=stop, poll=0.01)

    thread = threading.Thread(target=late_publisher, daemon=True)
    thread.start()
    time.sleep(0.1)
    assert thread.is_alive(), "publish should have blocked on a full ring"
    stop.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), "stop did not release a blocked publisher"
    assert result["ok"] is False


def test_ring_rejects_degenerate_size() -> None:
    with pytest.raises(ValueError):
        ReorderRing(size=1)


# --- end-to-end determinism -------------------------------------------------


def _run_capture(path, parse_workers: int, batch_size: int) -> list[dict]:
    """Replay a whole capture through the staged pipeline; return emitted units."""
    emitted: list = []
    lock = threading.Lock()

    def emit(unit: dict) -> None:
        with lock:
            emitted.append(unit)

    stop = threading.Event()
    queue = BatchQueue(maxsize=8192)  # deep enough that nothing is dropped
    interpreter = Interpreter()
    router = BufferRouter(emit=emit, max_samples=100_000, max_age_s=1e9)
    source = ReplaySource(path, queue, stop, batch_size=batch_size)
    pipeline = Pipeline(
        source, queue, interpreter, router, stop, parse_workers=parse_workers
    )

    thread = threading.Thread(target=pipeline.run, daemon=True)
    thread.start()
    thread.join(timeout=JOIN_TIMEOUT_S)
    assert not thread.is_alive(), f"pipeline hung with {parse_workers} workers"
    assert pipeline.stats()["queue_dropped"] == 0, "test lost packets; results unusable"
    return emitted


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_emitted_units_identical_across_worker_counts(
    single_frequency_path, workers
) -> None:
    """Worker count is a performance knob and MUST NOT change the output.

    Compares against the single-worker run byte for byte — sample data, sample
    order, window boundaries, timestamps and stream ids alike.
    """
    reference = _run_capture(single_frequency_path, parse_workers=1, batch_size=16)
    actual = _run_capture(single_frequency_path, parse_workers=workers, batch_size=16)

    assert len(actual) == len(reference), "different number of windows emitted"
    for index, (got, want) in enumerate(zip(actual, reference)):
        assert got["num_samples"] == want["num_samples"], f"window {index} size differs"
        assert got["stream_id"] == want["stream_id"]
        assert got["start_timestamp"] == want["start_timestamp"], (
            f"window {index} start timestamp differs — packets were reordered"
        )
        assert np.array_equal(got["samples"], want["samples"]), (
            f"window {index} sample DATA differs — this is a reordering bug"
        )


def test_sample_stream_is_contiguous_and_complete(single_frequency_path) -> None:
    """Concatenating every emitted window must reproduce the capture exactly."""
    reference = _run_capture(single_frequency_path, parse_workers=1, batch_size=64)
    parallel = _run_capture(single_frequency_path, parse_workers=8, batch_size=64)

    joined_reference = np.concatenate([u["samples"] for u in reference])
    joined_parallel = np.concatenate([u["samples"] for u in parallel])
    # 3066 data packets x 1020 samples, pinned in test_runtime.py
    assert joined_reference.size == 3_127_320
    assert np.array_equal(joined_parallel, joined_reference), (
        "the parallel pipeline produced a different sample stream"
    )


def test_context_change_lands_at_the_same_boundary(change_frequency_path) -> None:
    """A retune must split windows at the same packet regardless of worker count.

    This is the sharpest ordering probe available: the flush boundary is decided
    by the ORDER a context packet arrives in relative to the data around it.
    """
    reference = _run_capture(change_frequency_path, parse_workers=1, batch_size=8)
    parallel = _run_capture(change_frequency_path, parse_workers=8, batch_size=8)

    def rf_profile(units: list[dict]) -> list[tuple[float, int]]:
        return [(u["context"]["rf_hz"], u["num_samples"]) for u in units]

    assert rf_profile(parallel) == rf_profile(reference)
    # and the retune really is exercised
    assert len({rf for rf, _ in rf_profile(reference)}) == 2


# --- liveness under failure --------------------------------------------------


def test_a_crashing_parse_worker_does_not_stall_the_pipeline() -> None:
    """A worker that dies mid-batch would leave a hole in the sequence and stall
    the ordered consumer forever. It must degrade to a lost batch instead."""
    emitted: list = []
    stop = threading.Event()
    queue = BatchQueue(maxsize=256)
    interpreter = Interpreter()
    router = BufferRouter(emit=emitted.append, max_samples=1_000_000, max_age_s=1e9)

    from sceptre_pipeline.sources import PacketSource

    class _NoopSource(PacketSource):
        def start(self) -> None: ...
        def stop(self) -> None: ...

    pipeline = Pipeline(
        _NoopSource(), queue, interpreter, router, stop,
        parse_workers=1, poll_interval=0.02,
    )

    # PacketParser is slotted (one per worker, allocated on the hot path), so
    # subclass rather than patch the instance
    from sceptre_pipeline.parsing import PacketParser

    class _FlakyParser(PacketParser):
        __slots__ = ("calls",)

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def parse_batch(self, batch):
            self.calls += 1
            if self.calls == 2:  # blow up on exactly one batch
                raise RuntimeError("simulated parse worker crash")
            return super().parse_batch(batch)

    pipeline._parsers[0] = _FlakyParser()

    queue.put([build_context_packet(fields=standard_context_fields())])
    queue.put([build_data_packet(payload=encode_iq_float32([1 + 1j]), counter=0)])
    queue.put([build_data_packet(payload=encode_iq_float32([2 + 2j]), counter=1)])
    from sceptre_pipeline.queues import SHUTDOWN

    queue.put(SHUTDOWN)

    thread = threading.Thread(target=pipeline.run, daemon=True)
    thread.start()
    thread.join(timeout=15.0)
    assert not thread.is_alive(), "a crashing parse worker stalled the pipeline"
    # the surviving packet still made it through
    assert sum(u["num_samples"] for u in emitted) == 1


def test_saturated_queue_drops_without_stalling_the_sequence() -> None:
    """Overflow must lose batches but never a sequence number — a gap would
    leave the ordered consumer waiting forever."""
    emitted: list = []
    stop = threading.Event()
    queue = BatchQueue(maxsize=4)  # tiny: guarantees overflow
    interpreter = Interpreter()
    router = BufferRouter(emit=emitted.append, max_samples=1_000_000, max_age_s=1e9)

    from sceptre_pipeline.queues import SHUTDOWN
    from sceptre_pipeline.sources import PacketSource

    class _NoopSource(PacketSource):
        def start(self) -> None: ...
        def stop(self) -> None: ...

    pipeline = Pipeline(
        _NoopSource(), queue, interpreter, router, stop,
        parse_workers=2, poll_interval=0.02,
    )

    queue.put([build_context_packet(fields=standard_context_fields())])
    for counter in range(200):
        queue.put([build_data_packet(
            payload=encode_iq_float32([complex(counter, counter)]),
            counter=counter & 0xF,
        )])
    queue.put(SHUTDOWN)

    thread = threading.Thread(target=pipeline.run, daemon=True)
    thread.start()
    thread.join(timeout=15.0)
    assert not thread.is_alive(), "a saturated queue stalled the pipeline"
    assert pipeline.stats()["queue_dropped"] > 0, "test did not force an overflow"
