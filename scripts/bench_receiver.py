#!/usr/bin/env python3
"""Compare receive strategies under saturating UDP load.

Receive is the largest per-packet cost in this pipeline and is almost entirely
syscall overhead, so how datagrams are pulled off the socket sets the ceiling
for everything downstream. This measures the two implementations head to head:

  portable  non-blocking drain, one recv() syscall per datagram (any OS)
  mmsg      Linux recvmmsg(2), ONE syscall per batch of up to vlen datagrams

Run it on the deployment host — the ratio is what matters, and it depends on
the kernel and CPU, not on anything in this repo.

    python scripts/bench_receiver.py --duration 5 --senders 3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from sceptre_pipeline.sources import MmsgReceiver, PortableReceiver
except ImportError:  # not installed; run straight from the source tree
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from sceptre_pipeline.sources import MmsgReceiver, PortableReceiver

SAMPLES_PER_PACKET = 1020
RCVBUF = 32 * 1024 * 1024

BLASTER = """
import socket, time
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
sock.connect(("127.0.0.1", {port}))
payload = bytes({size})
send = sock.send
deadline = time.monotonic() + {dur}
while time.monotonic() < deadline:
    for _ in range(4000):
        try: send(payload)
        except OSError: pass
"""


def measure(kind: str, port: int, args: argparse.Namespace) -> float | None:
    if kind == "mmsg":
        if not MmsgReceiver.available():
            print(f"{kind:<10} unavailable on this platform")
            return None
        receiver = MmsgReceiver(vlen=args.batch_size, bufsize=args.packet_size + 64)
    else:
        receiver = PortableReceiver(bufsize=args.packet_size + 64)

    receiver.bind("127.0.0.1", port, RCVBUF)
    src = BLASTER.format(port=port, size=args.packet_size, dur=args.duration + 4.0)
    blasters = [
        subprocess.Popen([sys.executable, "-c", src],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(args.senders)
    ]
    try:
        # wait for the stream to start, then discard the ramp-up
        deadline = time.monotonic() + 5.0
        out: list = []
        while not out and time.monotonic() < deadline:
            if receiver.drain(args.batch_size, out) == 0:
                receiver.wait(0.05)
        if not out:
            print(f"{kind:<10} NO PACKETS")
            return None
        time.sleep(0.5)

        packets = 0
        batch: list = []
        t0 = time.monotonic()
        end = t0 + args.duration
        while time.monotonic() < end:
            count = receiver.drain(args.batch_size, batch)
            if count:
                packets += count
                batch.clear()
            else:
                receiver.wait(0.01)
        elapsed = time.monotonic() - t0
        pps = packets / elapsed
        print(
            f"{kind:<10} {pps/1000:9.1f} kpkt/s  {pps*args.packet_size/1e6:8.1f} MB/s  "
            f"{1e9/pps:7.0f} ns/pkt  -> {pps*SAMPLES_PER_PACKET/1e6:7.1f} MS/s equivalent"
        )
        return pps
    finally:
        for blaster in blasters:
            blaster.terminate()
        for blaster in blasters:
            blaster.wait()
        receiver.close()
        time.sleep(0.3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench_receiver",
        description="Compare portable vs recvmmsg receive throughput.",
    )
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--senders", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--packet-size", type=int, default=8192)
    parser.add_argument("--port", type=int, default=5600)
    args = parser.parse_args(argv)

    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"python {sys.version.split()[0]}  GIL={'ON' if gil else 'OFF'}  "
          f"platform={sys.platform}")
    print(f"{args.senders} sender(s), {args.packet_size} B packets, "
          f"batch={args.batch_size}, {args.duration:g}s\n")

    portable = measure("portable", args.port, args)
    mmsg = measure("mmsg", args.port + 1, args)
    if portable and mmsg:
        print(f"\nrecvmmsg is {mmsg/portable:.2f}x the portable drain")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
