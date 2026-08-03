# Free-threaded staged ingest pipeline — design

**Date:** 2026-08-03
**Status:** approved; amended after end-to-end baseline measurement (see §1a)
**Target host:** Ubuntu 24.04.4 LTS, 192 cores, Sceptre and pipeline co-resident
**Dev host:** Windows 11, 16 cores — ratios transfer, absolute numbers do not
**Goal:** raise sustained ingest throughput past the ~90 MS/s single-core ceiling
by running the pipeline on free-threaded CPython 3.14t, with the stateless work
sharded across cores.

## 1. Measured baseline

All figures are ns per 8192-byte packet (1020 complex-float32 samples each),
measured on this machine (16 logical cores, Windows 11) by replaying the real
`recordings/single_frequency.pkl` capture through each stage in isolation.

| Stage | 3.12 (GIL) | 3.14t (no GIL) | Ordered? |
|---|---|---|---|
| `recv`, blocking, batched | — | ~2200–2500 | serial (one socket) |
| `recv` with `settimeout(0.5)` | — | ~4700 | serial |
| raw queue put+get | 1110 | 746 | — |
| `parse_header` | 2830 | 2271 | **stateless** |
| `trim_data` | 619 | 903 | **stateless** (given `bytes_per_sample`) |
| interpreter context + counter gap | ~1000 | ~944 | **ordered** |
| `router.push` incl. amortized flush | 5001 | 2564 | **ordered** |
| **Thread B total** | **9448** | **6682** | |

Two conclusions drive the design.

**The observed 90 MS/s is fully explained.** On 3.12 Thread B costs 9448 ns and
Thread A roughly 1500–2000 ns; the GIL serializes them, giving ~11 µs/packet
≈ 93 MS/s. The measured pipeline matches the reported number, so the model is
trustworthy for predicting the redesign.

**A plain two-thread split is worth only ~1.7x.** Thread B holds ~80% of the
work, so Amdahl caps the "Thread A receives while Thread B processes" design at
Thread B's own cost: 6682 ns → ~153 MS/s. Reaching the hardware limit requires
splitting Thread B itself. `parse_header` + `trim` is 3174 ns — 47% of Thread B —
and is stateless, so it shards cleanly.

**The wall.** A single receive thread saturates at ~400–450 kpkt/s when batched
(~410–460 MS/s equivalent); loopback measurements vary run to run, so the design
targets the conservative end. Putting three threads on one socket reaches
~447 kpkt/s but delivers packets out of order — **rejected**, because the
counter-gap detector and window accumulator both assume arrival order.

**`settimeout` is a 33% tax.** CPython's `sock_call_ex` calls `internal_select()`
before every operation on a socket with a positive timeout — an extra syscall per
packet. The current `LiveSource` sets `settimeout(0.5)` so it can observe its stop
Event. Measured cost: 1539 ns/packet, 4669 vs 3130 ns. Thread A must not use it.

## 1a. End-to-end baseline (measured after the spec was drafted)

Running the **unmodified** pipeline against a real UDP load (`udp_blast.py`,
2 senders, steady-state window) on the 16-core dev box:

| Build | Throughput | Where loss occurs |
|---|---|---|
| 3.13, GIL on | **32 MS/s** (range 23–41) | kernel socket buffer — `raw_queue.dropped == 0` |
| 3.14t, GIL off | **83 MS/s** | `raw_queue.dropped` = 336k in 3 s |

Two findings amend the design:

**Thread A was being starved, not merely serialized.** Under the GIL, Thread A
only ran while inside the recv syscall, so overflow happened in the *kernel*,
invisible to every counter the pipeline has. This is why the GIL run reports zero
queue drops while delivering a third of the throughput. Free-threading alone
therefore buys 2.6x here — more than the 1.7x predicted in §1 — but see below.

**Per-packet queue operations get WORSE without the GIL.** Thread B costs
6682 ns/packet measured in isolation but ~12300 ns/packet in situ. The gap is
contention on the shared `Condition` and `deque`: with the GIL, `notify()` on
every `put` was cheap; without it, two hot threads hammering one mutex produce
real lock contention and cache-line ping-pong. This *strengthens* the case for
batching — one queue operation per 64 packets rather than per packet — and it is
the single most important reason the naive port underperforms its microbenchmark.

**Consequence for §2:** the batch queue is not merely a latency optimization, it
is load-bearing for throughput. Any design that keeps a per-packet handoff
between two free-threaded stages will underperform.

## 1b. Linux receive fast path

The target is Ubuntu, which makes `recvmmsg(2)` available: one syscall receives
up to `vlen` datagrams. Receive is currently the largest per-packet cost
(~2200–2500 ns, essentially all syscall), so batching it should cut Thread A to a
few hundred ns/packet and move the bottleneck to the ordered assembly stage.

The receive stage is therefore built behind a small interface with two
implementations:

- `PortableReceiver` — non-blocking drain + `select()` when dry (§2). Works
  everywhere; the only option on Windows. This is what gets verified on the dev
  box.
- `MmsgReceiver` — `recvmmsg` via `ctypes`, `MSG_DONTWAIT`, into a preallocated
  slab of `vlen × 65536` bytes with a reusable `iovec`/`mmsghdr` array.
  Selected automatically when the symbol resolves and the platform is Linux;
  `--receiver portable|mmsg|auto` forces the choice.

**Zero-copy split:** `MmsgReceiver` hands the slab plus per-message lengths to
the batch queue without copying. The per-packet `bytes()` copy happens in the
**parse workers**, where it is sharded across cores instead of serialized on
Thread A. Slabs are recycled through a free pool once a worker has copied out of
them, so memory stays bounded and independent of window length.

**Verification risk, stated plainly:** `MmsgReceiver` cannot be exercised on the
Windows dev box. It ships behind runtime detection with automatic fallback to
`PortableReceiver`, and is covered by tests that run only on Linux. It must be
validated on the target host (or in a Linux container) before being trusted; the
portable path is the default until it is.

## 1c. Worker pool sizing

`--parse-workers` defaults to `min(4, (os.cpu_count() or 4) // 4)`, floor 1.
Parse totals only ~3174 ns/packet, so beyond three or four workers it stops being
the bottleneck and additional threads add reorder-ring contention for nothing. On
a 192-core host the remaining cores are better left to Sceptre.

## 2. Architecture

```
  Thread A — RECEIVE (1)                     non-blocking drain; select() only
  ┌────────────────────────────┐             when the socket is dry, so the hot
  │ recv until empty or 64 pkts│             path pays no per-packet syscall
  └─────────────┬──────────────┘
                │ batch (list[bytes])
        bounded batch queue                  lossy: drop-OLDEST + count
                │
  ┌─────────────▼──────────────┐
  │ PARSE WORKERS (N, default 3)│            claim batch + seq atomically;
  │ parse_header + body slice   │            stateless, no shared mutable state
  └─────────────┬──────────────┘
                │ parsed batch {seq}
          reorder ring (size K)              restores arrival order
                │
  ┌─────────────▼──────────────┐
  │ Thread C — ASSEMBLY (1)     │            per-stream context, counter gap,
  │ ordered, stateful           │            window accumulation
  └─────────────┬──────────────┘
                │ closed window {chunks, labels}
         bounded convert queue
                │
  ┌─────────────▼──────────────┐
  │ Thread D — CONVERT + EMIT(1)│            join + astype + view + on_emit
  └────────────────────────────┘
```

Predicted ceiling: `max(recv ~2500, parse 3174/3 ≈ 1060, assembly ~2700)`
≈ 2700–3300 ns/packet ≈ **300–380 MS/s theoretical**. Realistic end-to-end
expectation after coordination overhead: **200–280 MS/s**, i.e. 2.2–3.1x today.
The benchmark, not this estimate, is the acceptance criterion.

### Thread A — receive

A non-blocking socket has `sock_timeout == 0`, so CPython skips
`internal_select()` and `recv` runs at full blocking speed. The loop drains until
the socket returns `BlockingIOError` or the batch is full, enqueues the batch,
and only calls `select.select([sock], (), (), poll_interval)` when there is
nothing to read. This buys three things at once: no per-packet syscall tax at
high rates, a stop-Event check every `poll_interval` when idle, and bounded batch
latency at low rates (a partial batch is enqueued as soon as the socket dries up,
rather than waiting for 64 packets). Measured cost: ~9% below plain blocking
recv, versus 33% for `settimeout`.

### Ordering contract

Sequence numbers are assigned **when a worker claims a batch**, not when Thread A
enqueues one:

```python
with self._claim_lock:
    batch = queue.popleft()      # may raise Empty
    seq = self._next_seq
    self._next_seq += 1
```

Because the pop and the increment happen under one lock, sequence order equals
queue-pop order equals arrival order. Critically, batches dropped by the lossy
queue are dropped *before* any worker claims them, so they never consume a
sequence number — the sequence stays **contiguous**, and the ordered consumer can
simply wait for `next_seq` without needing to learn about gaps.

The reorder buffer is a ring of K slots indexed by `seq % K`. A worker writes its
result into its slot and signals; Thread C waits for `ring[next_seq % K]` to be
ready, consumes it, marks the slot empty, and signals workers. A worker blocks if
its slot is still occupied — that is correct backpressure, and it pushes loss back
to the lossy input queue where it is counted.

**No deadlock:** the worker holding the lowest in-flight sequence always writes to
the slot Thread C is waiting on, which is by construction empty (Thread C has
consumed everything before it). So progress is always possible provided
`K >= N + 1`; the default is `K = max(64, 4N)`.

### Shutdown contract

Uniform across live Ctrl-C and replay EOF:

1. `stop()` sets the Event.
2. Thread A's `select()` returns within `poll_interval`; it enqueues its partial
   batch, then enqueues `SHUTDOWN`, then exits.
3. A worker claims `SHUTDOWN`, assigns it a sequence number like any batch, and
   writes a shutdown marker into its ring slot. Remaining workers exit once the
   Event is set and the queue is drained.
4. Thread C consumes in sequence order, so the marker arrives strictly **after**
   every preceding batch. On seeing it: `router.flush_all()`, enqueue the
   resulting windows, enqueue `SHUTDOWN` to the convert queue, exit.
5. Thread D drains, converts, emits, sees `SHUTDOWN`, exits.
6. `run()`'s `finally` joins all threads and logs aggregated counters.

`Pipeline.run()` keeps its current external contract: it blocks on the calling
thread and unwinds within one `poll_interval` of a `stop()` from any thread. It
joins Thread C in a `join(timeout=poll_interval)` loop so a main-thread
KeyboardInterrupt stays responsive on Windows.

### Free-threading correctness

This is where the GIL was doing unpaid work. Every rule below is a real
lost-update or torn-state risk once the GIL is gone.

- **Counters with multiple writers.** `interpreter.errors += 1` is currently safe
  only because it has one writer and the GIL makes `+=` atomic. With N parse
  workers, `+=` on a shared int loses updates. Each worker gets its **own**
  counter object; totals are summed after join. Same for `dropped`.
- **`_RateLimitedLog`.** Its `_counts` dict is read-modify-written per call. Each
  worker gets its own limiter instance; the shared module-level `_module_log` in
  `interpreter.py` is replaced by per-worker instances so no dict is written from
  two threads.
- **`_UNSUPPORTED_WORDS_LOGGED`** (module-level `set`) is mutated from parse
  workers. Guard it with a small lock — it is off the hot path (once per distinct
  bad format word).
- **Per-stream state stays on Thread C only.** `Interpreter._contexts`,
  `_last_counter`, and every `IngestBuffer` are touched by exactly one thread.
  This is what makes the ordered-assembly stage the correctness anchor.
- **`ThroughputMeter`** now runs on Thread D, still single-threaded; `summary()`
  is called from the main thread only after every thread is joined. Its docstring
  must be updated to say Thread D rather than Thread B.

### Module changes

| Module | Change |
|---|---|
| `sources.py` | `LiveSource`/`ReplaySource` produce **batches**; non-blocking drain + `select`; blocking-socket hot path |
| `queues.py` | `BoundedBatchQueue` (drop-oldest, counted) + atomic claim-with-sequence |
| `ordering.py` *(new)* | the reorder ring |
| `parsing.py` *(new)* | stateless `parse_batch()` — `parse_header` + body slice, no shared state |
| `interpreter.py` | keeps only the ordered/stateful half; per-worker limiters and counters |
| `buffer.py` | `flush()` splits into *close window* (Thread C) and *convert+emit* (Thread D) |
| `runtime.py` | the staged `Pipeline` — thread lifecycle, joins, aggregated counters |
| `metrics.py` | threading docstring updated; no logic change |
| `__main__.py` | new tuning flags: `--parse-workers`, `--batch-size`; GIL warning |

`pyproject.toml` moves to `requires-python = ">=3.14"`. The code still *runs*
correctly on a GIL build — it is just slower — so the CLI logs a prominent
warning when `sys._is_gil_enabled()` is true rather than refusing to start. That
keeps the suite runnable on stock interpreters; say the word if you would rather
it hard-fail.

### Record/emit contracts are unchanged

The interpreter's `record` dict, the `metadata` dict, and the emitted
`{samples, context, start_timestamp, num_samples, stream_id, ...}` unit keep
exactly today's shapes. Downstream consumers and the great majority of the 227
existing tests are unaffected by the rewrite. Replacing the per-packet dicts with
slotted structs would save allocations, but the assembly stage already fits under
the recv cost without it — deliberately out of scope.

## 3. Error handling

Unchanged in policy, redistributed across threads:

- A parse failure in a worker is caught per packet, counted on that worker's
  `errors`, and the packet dropped — a bad datagram must never kill a worker.
- A worker that dies unexpectedly would stall the sequence forever, so each
  worker runs its whole body in a `try/except` that, on an unexpected exit,
  writes a **poison marker** into its held slot. Thread C treats the marker as an
  empty batch, counts it, and keeps going. Silence is not an option.
- Thread C keeps the existing defense-in-depth guard around stateful processing.
- An `on_emit` that raises is caught on Thread D, counted, and logged
  rate-limited; it must not stop conversion of later windows.
- Every existing drop counter survives and is reported in the same
  `pipeline stopped: ...` line, with worker counters summed.

## 4. Testing

1. **The 227 existing tests must stay green** — they already pass unmodified on
   3.14t and are the primary regression net for the record/emit contracts.
2. **Ordering test:** feed a known packet sequence through many workers with
   randomized per-batch delays; assert the emitted windows are byte-identical to
   the single-threaded pipeline's output. This is the test that would catch a
   reorder-ring bug.
3. **Determinism test:** the same capture through 1, 2, 4, and 8 workers must
   produce identical emitted units.
4. **Shutdown tests:** stop during a partial batch, during a full ring, and at
   replay EOF; assert no lost windows and that every thread joins.
5. **Lossy-path test:** a saturated queue drops oldest batches, counts them, and
   the sequence stays contiguous (no stall).
6. **Poison-marker test:** inject a worker that raises; assert the pipeline keeps
   running and counts it.
7. **Benchmark** (`scripts/bench_pipeline.py`) reporting end-to-end MS/s, run
   against the baseline before the rewrite and after.

## 4a. Measured results (implementation complete)

All on the 16-core Windows dev box, 3 senders, steady-state windows, medians of
repeated runs. **Ratios transfer to the target host; absolute numbers do not.**

**Full stack, through a real socket:**

| Configuration | Throughput |
|---|---|
| Original pipeline, 3.13 GIL | 32 MS/s |
| Original pipeline, 3.14t | 83 MS/s |
| **Staged pipeline, 3.14t** | **154 MS/s** |

That is 1.9x over the same-build baseline and 4.8x over the GIL baseline — but
it is **not** the pipeline's ceiling. Zero queue drops were recorded, and adding
senders made throughput *fall* (4 senders → 131, 6 → 112, 8 → 85 MS/s): on 16
cores the load generator competes with the pipeline's own seven threads. The
dev box cannot saturate this design.

**Processing chain in isolation** (`--source memory`: pre-built batches, no
socket, no sender processes), which is what the 192-core host will expose:

| Parse workers | Throughput | Notes |
|---|---|---|
| 1 | 145 MS/s | parse and assembly serialized on the ring |
| 2 | **261 MS/s** | 1.80x — parse sharding working |
| 3 | 262 MS/s | plateau |
| 4 | 262 MS/s | plateau (the default) |
| 6 | 251 MS/s | ring contention costs ~4% |

**The bottleneck has moved, as designed.** Parse is no longer binding past two
workers; the single ordered assembly thread is, at ~3890 ns/packet. The default
of `min(4, cores//4)` sits safely on the plateau.

**What this predicts for the target host:** with no sender contention and
`recvmmsg` amortizing the receive syscall, the full stack should approach the
processing ceiling rather than sit at half of it. The remaining constraint will
be the assembly thread.

**Next lever, if more is needed:** assembly builds two dicts per packet (the
record and its metadata). Replacing them with slotted structs is the obvious
next step and was deliberately deferred — it was unnecessary while parse was the
bottleneck, and it is the change most likely to disturb the emitted-unit
contract that the 244-test suite pins.

## 4c. §1b was wrong: recvmmsg loses on Linux

The Linux fast path was built, verified in a container, benchmarked — and then
**demoted from the default**, because the premise behind it did not survive
measurement.

| Receiver (Linux, 8 KiB packets, 3 senders) | Throughput |
|---|---|
| portable (non-blocking drain) | **1097 kpkt/s** (912 ns/pkt) |
| mmsg (`recvmmsg`, vlen 64) | 899 kpkt/s (1113 ns/pkt) |

`recvmmsg` runs at **0.82x** the portable drain. Two reasons:

1. §1b assumed receive is dominated by syscall overhead. That is true on
   Windows (~2200–3200 ns/packet) but not on Linux, where `recv` costs 912 ns —
   roughly three times cheaper. Batching the syscall saves proportionally far
   less.
2. `sock.recv()` allocates and fills a `bytes` object in one step, whereas the
   mmsg path must copy each datagram out of the reusable slab afterwards. That
   extra copy exceeds the syscall saving.

**The larger correction:** on Linux, receive costs ~912 ns/packet against
~3890 ns for the ordered assembly stage. Receive is about **4x faster than it
needs to be** and is not the bottleneck at all, so further optimizing it — by
either strategy — buys nothing. The §1b claim that it was "likely the biggest
single lever available" was wrong.

`MmsgReceiver` is kept, tested (9 Linux-only tests) and reachable via
`--receiver mmsg`, because the balance depends on packet size, kernel and CPU:
with many small datagrams the syscall term grows and it should win.
`scripts/bench_receiver.py` settles it on any given host.

Caveat: measured inside Docker Desktop's Linux VM on the 16-core Windows dev
box, not on bare-metal Ubuntu. The mechanism is platform-independent, but the
192-core host should be re-measured with `bench_receiver.py`.

## 4b. Deviations from this spec, and why

- **No zero-copy slab pool for `MmsgReceiver`** (§1b said there would be one).
  Datagrams are copied out of the reusable slab into `bytes` inside the
  receiver. The pool would save ~350 ns/packet of memcpy but makes slab lifetime
  depend on how long a window holds its chunks. Once the syscall is amortized
  the receive thread is no longer the bottleneck, so the copy buys simplicity
  for something not needed.
- **A failing `on_emit` no longer propagates out of `run()`.** It is caught on
  the convert thread, counted on `emit_errors`, and logged. A consumer bug on
  one window must not stop later windows, and a long-running ingest process
  should not die at shutdown because a consumer threw. Visible via `stats()`
  and the shutdown log. This is a deliberate contract change from the
  single-threaded pipeline; `tests/test_runtime.py` pins the new behaviour.
- **`decode_context` now runs before the `max_streams` check** rather than
  after, because it moved to the parse workers. The outcome is identical (the
  packet is dropped and counted either way); only wasted work under a
  spoofed-stream flood differs, and it stays bounded.

## 5. Risks and non-goals

- **Loopback benchmark variance is high** (measured single-thread recv ranged
  308–446 kpkt/s across runs, with sender processes competing for the same
  cores). Report medians of repeated runs; do not quote a single figure.
- **Localhost, not a NIC.** These ceilings characterize Windows loopback. A real
  SDR over a physical interface will have a different receive cost profile.
- **Partial-batch latency on a stalled stream.** If the stream stops mid-batch,
  the `select()` timeout flushes the partial batch within `poll_interval` — this
  is why the drain loop selects rather than blocking indefinitely.
- **Non-goals:** multi-socket receive, `SO_REUSEPORT` sharding (no Windows
  equivalent), removing per-packet dicts, and GPU/SIMD parsing.
