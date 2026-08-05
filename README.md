# sceptre-pipeline

Live ingestion pipeline for a Sceptre SDR that streams IQ data over UDP using a
VITA-49.2 subset (VRL disabled, no VRT trailer on context packets). The runtime goal:

> **UDP packets → interpret → accumulate → emit `{numpy array + typed context dict}`**
> to downstream consumers (FFT / recording / audio / rfml / etc.).

## Choose your deployment

| Your situation | Prerequisites | The one command |
|---|---|---|
| Linux server or VM | Docker Engine or Podman | `SCEPTRE_PORT=5000 docker compose up live` |
| Any OS, internet available | Python ≥ 3.14 (**free-threaded 3.14t** for full speed) | in a venv: `pip install .` then `python -m sceptre_pipeline --live --host 0.0.0.0 --port 5000` from the src folder of this project |
| Air-gapped, Python installed | Python ≥ 3.14 + a prepared `wheelhouse/` | `pip install --no-index --find-links wheelhouse .` |
| No Python on the target | A build machine running the same OS | `python scripts/build_binary.py`, copy `dist/sceptre-pipeline` |

> **Docker Desktop (Windows/macOS) cannot run live capture.** Its user-space
> network forwarder does not deliver externally-arriving UDP to published
> container ports — packets from the SDR silently vanish. This is
> architectural, not a firewall or configuration issue. Containers are for
> **Linux hosts only**; the same image and compose file run under Docker
> Engine or Podman (e.g. on RHEL). On Windows and macOS, run live capture
> natively (rows 2–4 above).

## Architecture

Four stages on **free-threaded CPython 3.14t**, so interpretation actually uses
more than one core:

```
                 ┌──────────────────────────────┐
 UDP socket ──►  │ RECEIVE thread               │   non-blocking drain; select()
 or .pkl replay  │ batches 64 packets at a time │   only when the socket is dry
                 └──────────────┬───────────────┘
                                │ batch of raw packet bytes
                          bounded BatchQueue     (lossy: drop-oldest + count)
                                │
                 ┌──────────────▼───────────────┐
                 │ N PARSE WORKERS (stateless)  │   header parse, context decode,
                 │ default min(4, cores//4)     │   body slice — shards across cores
                 └──────────────┬───────────────┘
                                │ parsed batch, tagged with a sequence number
                          ReorderRing            (restores arrival order)
                                │
                 ┌──────────────▼───────────────┐
                 │ ASSEMBLY thread (ordered)    │   per-stream context, counter-gap
                 │ exactly one, always          │   detection, window accumulation
                 └──────────────┬───────────────┘
                                │ closed window (chunks not yet joined)
                          bounded convert queue
                                │
                 ┌──────────────▼───────────────┐
                 │ CONVERT + EMIT thread        │   join, byteswap, view, on_emit
                 └──────────────┬───────────────┘
                                ▼
                 {"samples": np.ndarray (complex64),
                  "context": {rf_hz, sample_rate_hz, ...},
                  "start_timestamp", "num_samples"}
```

Why four stages rather than the obvious two: the old design put ~80% of the work
on a single consumer thread, so removing the GIL alone could never buy more than
about 1.7x. Header parsing and body slicing are ~47% of that work and are
perfectly stateless, so they shard. What *cannot* shard — the per-stream context
map, the packet-counter gap detector, the window accumulator — stays on exactly
one thread.

**Packet order is preserved end to end.** Sequence numbers are assigned when a
worker *claims* a batch (pop and increment under one lock), so sequence order
equals arrival order; the reorder ring then feeds the assembly thread strictly in
that order. Everything downstream may assume packets arrive in the order the
socket delivered them. `tests/test_staged_ordering.py` proves emitted windows are
byte-identical across 1, 2, 4 and 8 parse workers — worker count is a pure
performance knob.

Emitted units go to a pluggable `on_emit(unit)` callback, so a queue-backed sink
can drop in later — see [Extending the pipeline](#extending-the-pipeline).

## Performance

Medians of repeated runs. **Ratios transfer between machines; absolute numbers
do not** — measure on your own hardware.

**Linux, free-threaded 3.14t** (in a container on the dev box) — the most
representative comparison:

| Pipeline | Under UDP load | Saturated? |
|---|---|---|
| Previous two-thread design | **85.9 MS/s** | **yes** — 1.1M queue drops |
| This pipeline | **113.7 MS/s** | **no** — zero drops, load-limited |
| This pipeline, processing chain only | **246 MS/s** | this host's ceiling |

The old design saturating at ~86 MS/s is its genuine ceiling. This one never
saturated under the same load, so its 113.7 MS/s is a floor, not a limit: the
`--source memory` figure of **246 MS/s** — no socket, no load generator
competing for cores — is what the design sustains *on this box*, i.e. **~2.9x**.
That figure is a property of a 16-core laptop, not of the design; a real server
runs away from it (see the 192-core numbers below).

**Windows, 16-core dev box:**

| Configuration | Throughput |
|---|---|
| Previous two-thread pipeline, GIL build | 32 MS/s |
| Previous two-thread pipeline, 3.14t | 83 MS/s |
| **This pipeline, 3.14t** | **154 MS/s** |
| This pipeline, processing chain only | **262 MS/s** |

**Linux, 192-core server:**

| Configuration | Throughput |
|---|---|
| GIL forced on (`PYTHON_GIL=1`), same image | 68.85 MS/s |
| Free-threaded, 4 parse workers | 540 MS/s |
| **Free-threaded, 3 parse workers (the default)** | **620 MS/s** |

Same image, same load, one variable changed — **7.64x from free-threading
alone**. This is the cleanest evidence in the project that the design does what
it claims, and it is a single command to reproduce (see below).

Parse-worker sweep on that host, median of 3 runs, `--source memory`:

| workers | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| MS/s | 246 | 473 | **620** | 540 | 507 | 492 | 457 | 362 | 264 |

Where the gain comes from differs by machine. On the Windows dev box parse
sharding does the work (145 MS/s at one parse worker → 262 at two). In a
container on that same box one worker already reaches 232 MS/s, so there the
win is mostly from running the stages concurrently at all, and the ordered
assembly thread binds early. **That is a property of a small host, not of the
design** — on a 192-core server parse sharding delivers 2.5x by itself
(246 → 620 MS/s), and assembly does not become the bottleneck until far
higher rates.

Past the peak, extra workers do not merely stop helping — throughput **falls**,
steeply, as the threads spread across NUMA nodes and every reorder-ring slot
touch becomes a cross-socket cache-line transfer. `default_parse_workers`
carries both sweeps and caps at three for this reason; raising that cap on a
large machine is the intuitive move and it is exactly backwards.

> **Benchmarking caution — read this before trusting any number.** A source that
> cannot saturate the pipeline measures the source, not the pipeline. The
> Sceptre's built-in signal generator tops out near **123 MS/s** regardless of
> the sample rate you configure: it stamps the declared rate into the VITA-49
> context packet and then delivers slower than real time. The `capture:` line
> reports 100% (every sample arrived — just late), while wall-clock throughput
> stays flat, so raising the configured rate to 1000 or 10000 MS/s looks like
> success and proves nothing. Compare `pipeline throughput:` (wall-clock) against
> `capture:` (sample-time completeness); they answer different questions. To load
> the pipeline properly use `bench_pipeline.py --senders N` or `--source memory`.

Reproduce either on your own hardware:

```sh
python scripts/bench_pipeline.py --senders 3            # full stack over UDP
python scripts/bench_pipeline.py --source memory        # processing chain only
python scripts/bench_pipeline.py --source memory --parse-workers 3
python scripts/bench_receiver.py                        # receive strategies head to head

# Is free-threading actually doing anything? Same code, one variable:
python scripts/bench_pipeline.py --source memory --quiet
PYTHON_GIL=1 python scripts/bench_pipeline.py --source memory --quiet
```

The second of those should collapse to a fraction of the first and print a
`GIL ENABLED` warning. If the two agree, free-threading is not active — check
the startup banner, which reports the build flag and the live GIL state on
every run.

### Receive strategy

`--receiver` selects how datagrams come off the socket. The default (`auto`)
is the portable non-blocking drain **on every platform, Linux included**, which
is a measured choice rather than an oversight:

| Receiver (Linux, 8 KiB packets) | Throughput |
|---|---|
| portable | 1097 kpkt/s (912 ns/pkt) |
| `recvmmsg` | 899 kpkt/s (1113 ns/pkt) |

Batching the syscall was expected to win, and it does not. Linux `recv` is
~3x cheaper than Windows `recvfrom` and already allocates its `bytes` in one
step, so the syscall saving is smaller than the extra slab copy costs. More to
the point, at 912 ns/packet receive is roughly **4x faster than the assembly
stage needs**, so it is not the bottleneck on Linux at all.

`--receiver mmsg` remains available and tested; with many small datagrams the
syscall term grows and it should win. Settle it on your own hardware with
`scripts/bench_receiver.py` rather than trusting either default.

## Multiple streams

Multistream support is automatic — you don't need multiple listeners or any
extra configuration. The Sceptre VITA-49 format multiplexes streams on a single
UDP port: every packet carries a `stream_id` in its header, and the pipeline
demuxes on that field — per-stream context, a separate accumulation buffer per
stream, and each emitted unit tagged with its `stream_id`. The only related
knob is `--max-streams` (default 64), a safety cap on how many distinct stream
IDs are tracked so a flood of bogus IDs can't grow memory without limit;
packets on streams beyond the cap are dropped and counted.

## Linux server: run it in a container

The `live` service uses **host networking** — the container binds the host's
network stack directly, so no ports are published and nothing sits between the
NIC and the socket. From the repo folder:

```sh
docker compose up live                                   # every interface, port 5000
SCEPTRE_PORT=6000 docker compose up live                 # every interface, custom port
SCEPTRE_HOST=192.0.2.10 SCEPTRE_PORT=6000 docker compose up live   # one interface, custom port
```

With host networking, `SCEPTRE_HOST` is the IP the app itself binds (host
networking and port publishing are mutually exclusive — there is no publish
address anymore).

You'll see one line per emitted unit as data flows. **Ctrl-C stops it cleanly**
(final flush + throughput summary), as does `docker compose stop live`.

To record the raw packets while listening (the capture saves into
`./recordings/` — mounted at `/data/recordings` in the container — when you
stop):

```sh
docker compose run --rm live --live --host 0.0.0.0 --port 5000 --record
```

If your engine needs root, prefix commands with `sudo` — or add yourself to the
docker group once (`sudo usermod -aG docker $USER`, then log out and back in).
Podman runs the same compose file rootless via `podman compose`.

### Validate the image on a new machine

```sh
docker build --target test .
```

Builds the image and runs the full test suite inside it — the build fails if
anything is broken.

### Replay a capture in the container (no SDR needed)

```sh
docker compose run --rm replay        # replays recordings/single_frequency.pkl
docker compose run --rm replay --replay /data/recordings/change_frequency.pkl --pace
```

Your `./recordings/` folder is mounted at `/data/recordings` inside the
container; `--pace` plays back at the recorded packet timing.

## Any OS: install with pip (internet available)

`pyproject.toml` is the dependency manifest — there is no `requirements.txt`.
Runtime dependencies are stdlib + numpy only.

```sh
# bash
python -m venv .venv && . .venv/bin/activate && pip install .
```

```powershell
# PowerShell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install .
```

Then go live (Ctrl-C stops it cleanly; add `--record` to save the raw packets
into `./recordings/`):

```sh
python -m sceptre_pipeline --live --host 0.0.0.0 --port 5000
```

Or replay a shipped capture first — no SDR needed:

```sh
python -m sceptre_pipeline --replay recordings/single_frequency.pkl
```

## Air-gapped: offline wheelhouse install

`wheelhouse/` is a per-deployment artifact: it is gitignored, never committed,
and **must be regenerated for each deployment bundle you prepare** — don't
reuse one from a previous bundle.

1. On an internet-connected machine, from the repo folder:

   ```sh
   python scripts/build_wheelhouse.py
   ```

   downloads numpy wheels for Windows x86_64, Linux x86_64/aarch64, and macOS
   arm64/x86_64 for CPython 3.14 in **both** the free-threaded (`cp314t`) and
   stock (`cp314`) ABIs — a `cp314` numpy will not install on a free-threaded
   interpreter — plus the hatchling build toolchain, into `wheelhouse/`, and
   prints a per-platform report.

2. Copy the repo **including `wheelhouse/`** to the target machine (USB drive,
   media transfer, etc.).

3. On the target:

   ```sh
   pip install --no-index --find-links wheelhouse .
   ```

`--no-index` guarantees nothing touches the network — the build backend and
numpy both resolve from the wheelhouse.

## No Python on the target: standalone binary

```sh
pip install -e '.[dev]'          # brings in PyInstaller
python scripts/build_binary.py
```

produces a self-contained `dist/sceptre-pipeline` (`dist\sceptre-pipeline.exe`
on Windows) that needs no Python on the machine that runs it. PyInstaller
cannot cross-compile — **build on the same OS you will deploy to.** Binaries
are per-machine deployment artifacts and are never committed.

The binary is unsigned, so the first run may be blocked:

- **Windows SmartScreen:** click "More info" → "Run anyway" (or right-click
  the `.exe` → Properties → tick "Unblock").
- **macOS Gatekeeper:** right-click the binary → Open → Open (or clear the
  quarantine flag: `xattr -d com.apple.quarantine sceptre-pipeline`).

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `SCEPTRE_HOST` | all interfaces | Compose `live` service: the IP the app binds on the host's network stack |
| `SCEPTRE_PORT` | `5000` | Compose `live` service: UDP port to listen on |

These drive the compose file; the CLI itself takes `--host`/`--port` directly.
The container accepts the exact same flags as the local CLI —
`docker compose run --rm replay --help` lists them all.

## Extending the pipeline

Every emitted window goes to a plain callable — the `emit` seam. The CLI's
one-line-per-unit printer is just one such callback; pass your own consumer to
`BufferRouter(emit=...)` using the same object graph the CLI wires. Save this
as `power_meter.py` and run
`python power_meter.py recordings/single_frequency.pkl`:

```python
"""Custom consumer at the emit seam: mean power per emitted window."""

import sys
import threading

import numpy as np

from sceptre_pipeline.buffer import BufferRouter
from sceptre_pipeline.interpreter import Interpreter
from sceptre_pipeline.queues import BatchQueue
from sceptre_pipeline.runtime import Pipeline
from sceptre_pipeline.sources import ReplaySource


def power_meter(unit):
    """Called once per emitted window; unit["samples"] is a complex64 array."""
    samples = unit["samples"]
    context = unit.get("context") or {}
    power_db = 10 * np.log10(np.mean(np.abs(samples) ** 2))
    print(
        f"stream {unit['stream_id']}: {unit['num_samples']} samples "
        f"@ rf={context.get('rf_hz')} Hz -> mean power {power_db:.1f} dB"
    )


def main(capture_path):
    stop = threading.Event()
    raw_queue = BatchQueue(maxsize=512)  # capacity in BATCHES
    router = BufferRouter(emit=power_meter, max_samples=625_000, max_age_s=1.0)
    source = ReplaySource(capture_path, raw_queue, stop)
    Pipeline(source, raw_queue, Interpreter(), router, stop).run()


if __name__ == "__main__":
    main(sys.argv[1])
```

Each `unit` dict carries `samples` (a complex64 `np.ndarray`), `context`
(`rf_hz`, `sample_rate_hz`, `bandwidth_hz`, …), `stream_id`, `num_samples`,
and `start_timestamp`. Units arrive **in order**, on the pipeline's single
convert/emit thread: return quickly, and hand heavy work to your own
queue/thread rather than blocking here — a slow consumer applies backpressure
all the way up to the lossy input queue, where the loss is counted. A callback
that raises is caught, counted on `emit_errors` and logged; it will not stop
later windows, but it will not be retried either. For live ingest, swap
`ReplaySource(...)` for `LiveSource(host, port, raw_queue, stop)`.

## Local development

Free-threaded CPython 3.14t (developed on 3.14.6t / numpy 2.5):

```sh
uv python install 3.14t
uv venv --python 3.14t && uv pip install -e '.[dev]'

# Replay a recorded capture offline (no SDR needed):
python -m sceptre_pipeline --replay recordings/single_frequency.pkl

# Ingest live from the SDR, optionally recording the raw packets:
python -m sceptre_pipeline --live --host 0.0.0.0 --port 5000 --record

# Capture raw UDP to a pickle without running the pipeline:
python receiver/recieve_udp.py --port 5000 --duration 5
```

- **Runtime dependencies are stdlib + numpy only.** `pytest` and PyInstaller
  are dev-only; the shipped library imports nothing but the standard library
  and numpy (enforced by a test).
- Run the test suite with `pytest`. The two captures in `recordings/`
  (`single_frequency.pkl`, `change_frequency.pkl`) are the empirical ground
  truth for the wire format — the interpreter and buffer are developed and
  tested entirely offline against them via `ReplaySource`.
- Wire-format details (header layout, CIF walk, payload trimming, endianness)
  live in `docs/implementation-plan.md`, Appendix A — it overrides the PDF
  where they conflict.

## Platform & tuning notes

- **Linux UDP buffer:** the live source requests an 8 MB `SO_RCVBUF`, but the
  kernel clamps the grant to `net.core.rmem_max` (~208 KiB by default) and the
  pipeline logs a "SO_RCVBUF clamped" warning when that happens. Raise it:

  ```sh
  sudo sysctl -w net.core.rmem_max=16777216
  echo 'net.core.rmem_max=16777216' | sudo tee /etc/sysctl.d/99-sceptre.conf  # persist across reboots
  ```

  The user-space queue is bounded separately — `--queue-size` (default 512
  **batches**, i.e. ~32768 packets at the default `--batch-size 64`) sets how
  much downstream stall it absorbs before dropping oldest.
- **Linux containers:** the container writes recordings as uid 1000
  (`appuser`); if your user has a different uid, run `chmod a+w recordings`
  once, or add `--user "$(id -u):$(id -g)"` to `docker compose run`.
- **Docker Desktop (Windows/macOS):** cannot deliver externally-arriving UDP
  to containers, so live capture on these platforms must run natively — see
  [Choose your deployment](#choose-your-deployment).
