"""BatchQueue: drop-oldest semantics, SHUTDOWN sentinel, and claim sequencing.

The sequencing tests are the important ones. The staged pipeline's entire
ordering guarantee rests on two properties of ``claim``:

1. sequence order equals arrival order, even under concurrent claimers, and
2. sequence numbers are CONTIGUOUS — dropped batches never consume one.

If (2) ever broke, the ordered consumer would wait forever for a sequence number
that no worker will ever publish, and the pipeline would silently stall.
"""

from __future__ import annotations

import threading
import time

from sceptre_pipeline.queues import SHUTDOWN, BatchQueue


def test_fifo_order() -> None:
    q = BatchQueue(maxsize=8)
    for i in range(5):
        q.put([i])
    assert [q.claim(timeout=0.1)[1] for _ in range(5)] == [[0], [1], [2], [3], [4]]


def test_overflow_evicts_oldest_counts_dropped_keeps_newest() -> None:
    q = BatchQueue(maxsize=3)
    for i in range(5):
        q.put([i, i])  # two packets per batch
    assert q.dropped_batches == 2
    assert q.dropped == 4  # counted in PACKETS, matching the old counter
    assert [q.claim(timeout=0.1)[1] for _ in range(3)] == [[2, 2], [3, 3], [4, 4]]
    assert q.claim(timeout=0.05) is None  # queue now empty


def test_claim_timeout_returns_none_promptly() -> None:
    q = BatchQueue(maxsize=3)
    t0 = time.monotonic()
    assert q.claim(timeout=0.05) is None
    assert time.monotonic() - t0 < 1.0


def test_claim_wakes_on_put_from_another_thread() -> None:
    q = BatchQueue(maxsize=3)

    def producer() -> None:
        time.sleep(0.05)
        q.put([b"payload"])

    thread = threading.Thread(target=producer)
    thread.start()
    try:
        assert q.claim(timeout=2.0)[1] == [b"payload"]
    finally:
        thread.join()


def test_shutdown_sentinel_is_distinct_from_timeout_none() -> None:
    assert SHUTDOWN is not None
    q = BatchQueue(maxsize=2)
    q.put(SHUTDOWN)
    assert q.claim(timeout=0.1)[1] is SHUTDOWN


def test_shutdown_sentinel_counts_no_dropped_packets() -> None:
    """SHUTDOWN has no __len__ contract; evicting it must not corrupt counters."""
    q = BatchQueue(maxsize=1)
    q.put(SHUTDOWN)
    q.put([b"a", b"b"])
    assert q.dropped == 0  # the sentinel represents zero packets
    assert q.dropped_batches == 1


def test_dropped_starts_at_zero_and_len_tracks_contents() -> None:
    q = BatchQueue(maxsize=4)
    assert q.dropped == 0
    assert len(q) == 0
    q.put([b"a"])
    q.put([b"b"])
    assert len(q) == 2  # batches, not packets


# --- sequencing: the ordering guarantee ------------------------------------


def test_sequence_numbers_are_assigned_in_claim_order() -> None:
    q = BatchQueue(maxsize=8)
    for i in range(4):
        q.put([i])
    claims = [q.claim(timeout=0.1) for _ in range(4)]
    assert [seq for seq, _ in claims] == [0, 1, 2, 3]
    # sequence order and arrival order are the same thing
    assert [batch[0] for _, batch in claims] == [0, 1, 2, 3]


def test_dropped_batches_do_not_consume_sequence_numbers() -> None:
    """The invariant the ordered consumer depends on: no gaps in the sequence.

    Sequence numbers come from claim(), not put(), so batches evicted by
    overflow are gone before any of them is ever numbered.
    """
    q = BatchQueue(maxsize=2)
    for i in range(10):  # 8 of these are evicted
        q.put([i])
    assert q.dropped_batches == 8

    seqs = []
    while (claimed := q.claim(timeout=0.05)) is not None:
        seqs.append(claimed[0])
    assert seqs == [0, 1], "sequence must stay contiguous from 0 despite 8 drops"


def test_concurrent_claims_produce_contiguous_unique_sequences() -> None:
    """Many workers claiming at once must still carve up one gapless sequence."""
    total = 400
    q = BatchQueue(maxsize=total)
    for i in range(total):
        q.put([i])

    seen: list[tuple[int, int]] = []
    lock = threading.Lock()

    def worker() -> None:
        while True:
            claimed = q.claim(timeout=0.05)
            if claimed is None:
                return
            seq, batch = claimed
            with lock:
                seen.append((seq, batch[0]))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(seen) == total
    seqs = sorted(seq for seq, _ in seen)
    assert seqs == list(range(total)), "sequence numbers must be unique and gapless"
    # and each sequence number carries the batch that arrived in that position
    for seq, value in seen:
        assert seq == value, "claim order must match arrival order"


def test_claimed_counter_tracks_sequence() -> None:
    q = BatchQueue(maxsize=4)
    assert q.claimed == 0
    q.put([1])
    q.put([2])
    q.claim(timeout=0.1)
    assert q.claimed == 1
    q.claim(timeout=0.1)
    assert q.claimed == 2
