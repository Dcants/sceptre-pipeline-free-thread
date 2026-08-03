#!/usr/bin/env python3
"""End-to-end pipeline throughput benchmark.

Runs the real pipeline against a real UDP load (``udp_blast.py`` replaying a
recorded capture) and reports sustained MS/s.

Throughput is measured over a STEADY-STATE window, not for the whole run: the
meter's sample counter is read once after the warm-up and once at the end, and
the rate is the delta over the delta. That keeps sender spin-up and pipeline
start-up out of the number, which a whole-run average would fold in and
understate.

Emitted units go to a no-op consumer so the figure measures the pipeline rather
than console I/O.

    python scripts/bench_pipeline.py --duration 10 --senders 3

Drops are expected and wanted when hunting the ceiling: they mean the offered
load exceeded capacity, which is exactly the condition under which the reported
rate IS the capacity.
"""

from __future__ import annotations

import argparse
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from sceptre_pipeline.__main__ import _build_runtime, build_parser
    from sceptre_pipeline.metrics import ThroughputMeter
except ImportError:  # not installed; run straight from the source tree
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from sceptre_pipeline.__main__ import _build_runtime, build_parser
    from sceptre_pipeline.metrics import ThroughputMeter

try:
    from sceptre_pipeline.runtime import default_parse_workers
except ImportError:  # benchmarking a pre-staged pipeline for an A/B baseline
    def default_parse_workers() -> int:  # type: ignore[misc]
        return 0

BLASTER = PROJECT_ROOT / "scripts" / "udp_blast.py"
SAMPLES_PER_PACKET = 1020


class MemorySource:
    """Feed pre-built batches straight into the queue — no socket, no senders.

    Isolates the part of the pipeline that actually scales with cores (parse
    workers, reorder ring, assembly, convert) from two things that muddy a
    UDP benchmark on a small machine: the receive syscall, and the load
    generator competing for the same CPUs.

    The producer deliberately outruns the queue. Overflow is drop-oldest and
    counted, so emitted samples measure CONSUMER capacity, which is the number
    this benchmark exists to find.
    """

    def __init__(self, packets, batch_queue, stop, batch_size=64):
        self._queue = batch_queue
        self._stop = stop
        self._batches = [
            list(packets[i : i + batch_size])
            for i in range(0, len(packets), batch_size)
        ]
        self._thread = None
        self.failed = False

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="bench-memory-source", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        from sceptre_pipeline.queues import SHUTDOWN

        try:
            put = self._queue.put
            while not self._stop.is_set():
                for batch in self._batches:
                    if self._stop.is_set():
                        break
                    put(batch)
        finally:
            self._queue.put(SHUTDOWN)


def run_memory_once(args: argparse.Namespace) -> dict[str, float] | None:
    """Measure the processing chain with the socket and senders taken out."""
    import pickle

    from sceptre_pipeline.buffer import BufferRouter
    from sceptre_pipeline.interpreter import Interpreter
    from sceptre_pipeline.queues import BatchQueue
    from sceptre_pipeline.runtime import Pipeline

    # pickle is safe here: a locally produced capture with the fixed schema
    with args.capture.open("rb") as handle:
        packets = [p[3] for p in pickle.load(handle)["packets"]]

    stop = threading.Event()
    queue_ = BatchQueue(maxsize=args.queue_size)
    interpreter = Interpreter()
    meter = ThroughputMeter(null_emit)
    router = BufferRouter(
        emit=meter, max_samples=args.max_samples, max_age_s=args.max_age_s
    )
    source = MemorySource(packets, queue_, stop, batch_size=args.batch_size or 64)
    pipeline = Pipeline(
        source, queue_, interpreter, router, stop,
        parse_workers=args.parse_workers,
    )

    meter.start()
    runner = threading.Thread(target=pipeline.run, name="bench-pipeline", daemon=True)
    runner.start()
    try:
        time.sleep(args.warmup)
        t0, s0 = time.monotonic(), meter.total_samples
        time.sleep(args.duration)
        t1, s1 = time.monotonic(), meter.total_samples
    finally:
        pipeline.stop()
        runner.join(timeout=15.0)

    elapsed, samples = t1 - t0, s1 - s0
    if samples <= 0 or elapsed <= 0:
        return None
    stats = pipeline.stats()
    return {
        "ms_per_s": samples / elapsed / 1e6,
        "mb_per_s": samples * 8 / elapsed / 1e6,
        "kpkt_per_s": samples / SAMPLES_PER_PACKET / elapsed / 1000,
        "samples": samples,
        "elapsed": elapsed,
        "drops": {"queue_dropped": stats["queue_dropped"]},
    }


def null_emit(unit: dict[str, Any]) -> None:
    """Discard the unit — we are measuring the pipeline, not the consumer."""


def pipeline_stats(pipeline: Any) -> dict[str, int]:
    """Best-effort drop counters, tolerating either pipeline generation.

    The staged pipeline exposes ``stats()``; the original keeps its collaborators
    private, so fall back to reading them directly rather than failing the run.
    """
    getter = getattr(pipeline, "stats", None)
    if callable(getter):
        try:
            return dict(getter())
        except Exception:
            pass
    stats: dict[str, int] = {}
    for attr, keys in (
        ("_raw_queue", ("dropped",)),
        ("_interpreter", ("errors", "dropped")),
        ("_router", ("dropped",)),
    ):
        obj = getattr(pipeline, attr, None)
        if obj is None:
            continue
        name = attr.lstrip("_")
        for key in keys:
            value = getattr(obj, key, None)
            if isinstance(value, int):
                stats[f"{name}_{key}"] = value
    return stats


def run_once(args: argparse.Namespace, run_index: int) -> dict[str, float] | None:
    """One measured run. Returns the steady-state metrics, or None if no data."""
    port = args.port + run_index
    cli = [
        "--live", "--host", "127.0.0.1", "--port", str(port),
        "--max-samples", str(args.max_samples),
        "--max-age-s", str(args.max_age_s),
        "--queue-size", str(args.queue_size),
    ]
    parser = build_parser()
    # the staged pipeline adds tuning flags the original never had; pass them
    # only when this generation of the CLI actually accepts them, so one bench
    # script drives both and the A/B stays honest
    supported = {
        option for action in parser._actions for option in action.option_strings
    }
    for flag, value in (("--parse-workers", args.parse_workers), ("--batch-size", args.batch_size)):
        if value is not None and flag in supported:
            cli += [flag, str(value)]
    parsed = parser.parse_args(cli)

    meter = ThroughputMeter(null_emit)
    runtime = _build_runtime(parsed, emit=meter)
    pipeline = runtime.pipeline

    meter.start()
    runner = threading.Thread(target=pipeline.run, name="bench-pipeline", daemon=True)
    runner.start()
    time.sleep(0.5)  # let the socket bind before the load starts

    total = args.warmup + args.duration + 1.0
    blaster = subprocess.Popen(
        [
            sys.executable, str(BLASTER),
            "--host", "127.0.0.1", "--port", str(port),
            "--capture", str(args.capture),
            "--duration", str(total),
            "--senders", str(args.senders),
            "--rate", str(args.rate),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL if args.quiet else None,
    )

    try:
        time.sleep(args.warmup)
        t0 = time.monotonic()
        s0 = meter.total_samples
        d0 = pipeline_stats(pipeline)

        time.sleep(args.duration)
        t1 = time.monotonic()
        s1 = meter.total_samples
        d1 = pipeline_stats(pipeline)
    finally:
        blaster.terminate()
        blaster.wait()
        pipeline.stop()
        runner.join(timeout=15.0)

    elapsed = t1 - t0
    samples = s1 - s0
    if samples <= 0 or elapsed <= 0:
        return None
    ms_per_s = samples / elapsed / 1e6
    return {
        "ms_per_s": ms_per_s,
        "mb_per_s": samples * 8 / elapsed / 1e6,
        "kpkt_per_s": samples / SAMPLES_PER_PACKET / elapsed / 1000,
        "samples": samples,
        "elapsed": elapsed,
        "drops": {key: d1.get(key, 0) - d0.get(key, 0) for key in set(d0) | set(d1)},
    }


def build_bench_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_pipeline",
        description="Measure sustained end-to-end pipeline throughput under real UDP load.",
    )
    parser.add_argument("--duration", type=float, default=8.0, help="steady-state measurement window, seconds (default: %(default)s)")
    parser.add_argument("--warmup", type=float, default=2.5, help="seconds to discard before measuring (default: %(default)s)")
    parser.add_argument("--runs", type=int, default=3, help="repeat count; the median is reported (default: %(default)s)")
    parser.add_argument("--senders", type=int, default=3, help="load-generator processes (default: %(default)s)")
    parser.add_argument("--rate", type=float, default=0.0, help="packets/sec per sender; 0 = max (default: %(default)s)")
    parser.add_argument("--port", type=int, default=5300, help="base UDP port; each run uses port+n (default: %(default)s)")
    parser.add_argument("--capture", type=Path, default=PROJECT_ROOT / "recordings" / "single_frequency.pkl")
    parser.add_argument("--max-samples", type=int, default=625_000)
    parser.add_argument("--max-age-s", type=float, default=1.0)
    parser.add_argument("--queue-size", type=int, default=32768)
    parser.add_argument("--parse-workers", type=int, default=None, help="staged pipeline only; ignored by the original")
    parser.add_argument("--batch-size", type=int, default=None, help="staged pipeline only; ignored by the original")
    parser.add_argument("--quiet", action="store_true", help="suppress load-generator output")
    parser.add_argument(
        "--source",
        choices=("udp", "memory"),
        default="udp",
        help=(
            "udp: full stack through a real socket. memory: feed pre-built "
            "batches directly, isolating the parse/assemble/convert chain from "
            "the receive syscall and from load-generator CPU (default: %(default)s)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_bench_parser().parse_args(argv)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")

    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"python {sys.version.split()[0]}  GIL={'ON' if gil else 'OFF'}  "
          f"cores={os.cpu_count()}  parse_workers="
          f"{args.parse_workers or default_parse_workers()}")
    if args.source == "memory":
        print(f"load: in-memory batches (no socket, no senders), "
              f"capture={args.capture.name}, "
              f"{args.runs} run(s) x {args.duration:g}s after {args.warmup:g}s warmup")
    else:
        print(f"load: {args.senders} sender(s), capture={args.capture.name}, "
              f"{args.runs} run(s) x {args.duration:g}s after {args.warmup:g}s warmup")
    print()

    results = []
    for index in range(args.runs):
        result = (
            run_memory_once(args) if args.source == "memory" else run_once(args, index)
        )
        if result is None:
            print(f"  run {index + 1}: NO SAMPLES (is the port free? did the blaster start?)")
            continue
        results.append(result)
        drops = ", ".join(f"{k}={v:,}" for k, v in sorted(result["drops"].items()) if v)
        print(f"  run {index + 1}: {result['ms_per_s']:7.2f} MS/s  "
              f"{result['mb_per_s']:7.1f} MB/s  {result['kpkt_per_s']:6.1f} kpkt/s"
              + (f"   [{drops}]" if drops else ""))
        time.sleep(1.0)

    if not results:
        print("\nno successful runs")
        return 1

    rates = [r["ms_per_s"] for r in results]
    median = statistics.median(rates)
    print()
    print(f"MEDIAN: {median:.2f} MS/s   ({median * 8:.0f} MB/s, "
          f"{median * 1e6 / SAMPLES_PER_PACKET / 1000:.0f} kpkt/s)")
    if len(rates) > 1:
        print(f"range:  {min(rates):.2f} - {max(rates):.2f} MS/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
