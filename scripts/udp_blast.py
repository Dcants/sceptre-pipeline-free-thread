#!/usr/bin/env python3
"""Replay a recorded capture onto a UDP port as fast as possible — the load
generator for pipeline benchmarking.

Stands in for Sceptre pointed at localhost: it sends the REAL recorded VITA-49
packets (8192-byte data packets interleaved with their context packets), in
order, looping until the duration expires. Because the packets are real, the
pipeline does exactly the work it does in production.

A single Python sender tops out around 200 kpkt/s — below what the receiver can
absorb — so ``--senders N`` forks N sender processes. Each rewrites the
``stream_id`` in every packet it sends to a distinct value, which is what keeps
the load coherent: the pipeline demuxes them into N independent streams, each
with its own context and its own unbroken packet-counter sequence. Senders that
all shared one stream_id would interleave into a permanent counter gap, flushing
a window per packet and measuring nothing but numpy.

    python scripts/udp_blast.py --port 5000 --duration 10 --senders 3
"""

from __future__ import annotations

import argparse
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAPTURE = PROJECT_ROOT / "recordings" / "single_frequency.pkl"

# VITA-49 stream_id sits in the second 32-bit word, immediately after word0,
# on every packet type this pipeline handles (1 = IF data, 4 = IF context).
STREAM_ID_OFFSET = 4
STREAM_ID_END = 8


def load_packets(capture: Path) -> list[bytes]:
    """Load raw packet payloads from a recording, in capture order.

    pickle is safe here for the same reason it is in ``sources.ReplaySource``:
    only locally produced captures with the recorder's fixed schema are replayed.
    """
    with capture.open("rb") as handle:
        return [packet[3] for packet in pickle.load(handle)["packets"]]


def retag(packets: list[bytes], stream_id: int) -> list[bytes]:
    """Rewrite every packet's stream_id so one sender owns one logical stream."""
    tag = stream_id.to_bytes(4, "big")
    out = []
    for packet in packets:
        if len(packet) >= STREAM_ID_END:
            out.append(packet[:STREAM_ID_OFFSET] + tag + packet[STREAM_ID_END:])
        else:
            out.append(packet)
    return out


def blast(
    host: str,
    port: int,
    capture: Path,
    duration: float,
    stream_id: int | None,
    rate_pps: float,
) -> int:
    """Send the capture on a loop until ``duration`` elapses. Returns packets sent."""
    packets = load_packets(capture)
    if stream_id is not None:
        packets = retag(packets, stream_id)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    # connect() once so the hot loop calls send() and skips per-packet address
    # resolution; measurably cheaper than sendto() in a tight loop
    sock.connect((host, port))
    send = sock.send

    sent = 0
    deadline = time.monotonic() + duration
    interval = 1.0 / rate_pps if rate_pps > 0 else 0.0
    next_send = time.monotonic()

    try:
        while time.monotonic() < deadline:
            for packet in packets:
                if interval:
                    next_send += interval
                    delay = next_send - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                try:
                    send(packet)
                except OSError:
                    # a full send buffer / transient refusal is expected when
                    # saturating loopback; drop it and keep the rate up
                    pass
                sent += 1
            if time.monotonic() >= deadline:
                break
    finally:
        sock.close()
    return sent


def spawn(args: argparse.Namespace) -> int:
    """Fork ``--senders`` sender processes and wait for them."""
    children = [
        subprocess.Popen(
            [
                sys.executable, __file__,
                "--host", args.host,
                "--port", str(args.port),
                "--capture", str(args.capture),
                "--duration", str(args.duration),
                "--rate", str(args.rate),
                "--_child", str(args.base_stream_id + index if args.senders > 1 else -1),
            ],
        )
        for index in range(args.senders)
    ]
    return max((child.wait() for child in children), default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="udp_blast",
        description="Replay a recorded capture onto a UDP port to load-test the pipeline.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="destination host (default: %(default)s)")
    parser.add_argument("--port", type=int, default=5000, help="destination UDP port (default: %(default)s)")
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE, help="capture to replay (default: %(default)s)")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds to send for (default: %(default)s)")
    parser.add_argument(
        "--senders", type=int, default=1,
        help="sender processes; >1 gives each its own stream_id (default: %(default)s)",
    )
    parser.add_argument(
        "--rate", type=float, default=0.0,
        help="target packets/sec per sender; 0 = as fast as possible (default: %(default)s)",
    )
    parser.add_argument(
        "--base-stream-id", type=int, default=0x1000,
        help="first stream_id assigned when --senders > 1 (default: %(default)s)",
    )
    parser.add_argument("--_child", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.senders < 1:
        return build_parser().error("--senders must be >= 1")
    if not args.capture.exists():
        print(f"capture not found: {args.capture}", file=sys.stderr)
        return 1

    if args._child is None:
        if args.senders > 1:
            return spawn(args)
        args._child = -1  # single sender: leave the recorded stream_id alone

    stream_id = None if args._child < 0 else args._child
    start = time.monotonic()
    sent = blast(args.host, args.port, args.capture, args.duration, stream_id, args.rate)
    elapsed = time.monotonic() - start
    label = "recorded" if stream_id is None else f"0x{stream_id:08x}"
    print(
        f"blast[{label}]: sent {sent:,} packets in {elapsed:.2f} s "
        f"= {sent / elapsed / 1000:.1f} kpkt/s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
