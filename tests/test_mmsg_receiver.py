"""Linux recvmmsg receiver: correctness of the ctypes syscall wrapper.

Receive is the largest per-packet cost and is almost entirely syscall overhead,
so ``recvmmsg`` — one syscall for up to ``vlen`` datagrams — is the biggest
single lever on a Linux host. It is also hand-rolled ctypes over a struct
layout, which is exactly the kind of code that "looks right" and silently
returns garbage, so these tests check the bytes.

Skipped everywhere except Linux. The portable receiver is the fallback and is
covered by the platform-independent tests.
"""

from __future__ import annotations

import socket
import sys
import threading
import time

import pytest

from sceptre_pipeline.queues import SHUTDOWN, BatchQueue
from sceptre_pipeline.sources import (
    LiveSource,
    MmsgReceiver,
    PortableReceiver,
    make_receiver,
)

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="recvmmsg is Linux-only"
)

DEFAULT_RCVBUF = 4 * 1024 * 1024


def _send(host: str, port: int, payloads: list[bytes]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        for payload in payloads:
            sender.sendto(payload, (host, port))


def _drain_until(receiver, expected: int, timeout: float = 5.0) -> list[bytes]:
    out: list[bytes] = []
    deadline = time.monotonic() + timeout
    while len(out) < expected and time.monotonic() < deadline:
        if receiver.drain(64, out) == 0:
            receiver.wait(0.05)
    return out


def test_mmsg_is_available_on_linux() -> None:
    assert MmsgReceiver.available() is True


def test_auto_prefers_the_portable_receiver_even_on_linux() -> None:
    """Measured, not assumed: recvmmsg runs at 0.82x the portable drain on Linux
    with 8 KiB packets, because recv() there is ~3x cheaper than on Windows and
    already allocates its bytes in one step. Opt in explicitly if your packet
    size or kernel changes the balance."""
    receiver = make_receiver("auto")
    try:
        assert isinstance(receiver, PortableReceiver)
    finally:
        receiver.close()


def test_auto_uses_portable_when_addresses_are_needed() -> None:
    receiver = make_receiver("auto", with_addr=True)
    try:
        assert isinstance(receiver, PortableReceiver)
    finally:
        receiver.close()


def test_mmsg_is_still_selectable_explicitly() -> None:
    receiver = make_receiver("mmsg")
    try:
        assert isinstance(receiver, MmsgReceiver)
    finally:
        receiver.close()


def test_mmsg_rejects_being_combined_with_recording() -> None:
    with pytest.raises(ValueError):
        make_receiver("mmsg", with_addr=True)


def test_mmsg_receives_exact_payloads_and_lengths() -> None:
    """The real risk: a wrong struct offset yields plausible-looking garbage."""
    receiver = MmsgReceiver(vlen=32)
    try:
        host, port = receiver.bind("127.0.0.1", 0, DEFAULT_RCVBUF)
        payloads = [
            b"",                       # zero-length datagram
            b"a",                      # single byte
            b"x" * 1499,               # odd length
            bytes(range(256)) * 4,     # full byte range, 1024 B
            b"\xff" * 8192,            # the real packet size
        ]
        _send(host, port, payloads)
        received = _drain_until(receiver, len(payloads))

        assert len(received) == len(payloads), "lost datagrams"
        assert received == payloads, "payload bytes or lengths are wrong"
        assert all(isinstance(item, bytes) for item in received)
    finally:
        receiver.close()


def test_mmsg_drain_on_empty_socket_returns_zero() -> None:
    receiver = MmsgReceiver(vlen=8)
    try:
        receiver.bind("127.0.0.1", 0, DEFAULT_RCVBUF)
        out: list[bytes] = []
        assert receiver.drain(8, out) == 0  # EAGAIN, not an exception
        assert out == []
    finally:
        receiver.close()


def test_mmsg_drain_respects_max_packets() -> None:
    receiver = MmsgReceiver(vlen=64)
    try:
        host, port = receiver.bind("127.0.0.1", 0, DEFAULT_RCVBUF)
        _send(host, port, [f"p{i:03d}".encode() for i in range(20)])
        time.sleep(0.2)
        out: list[bytes] = []
        got = receiver.drain(5, out)
        assert got <= 5 and len(out) == got
    finally:
        receiver.close()


def test_mmsg_slab_reuse_does_not_corrupt_earlier_batches() -> None:
    """Datagrams are copied out of the reusable slab; if they were handed over
    as views instead, the NEXT drain would overwrite them."""
    receiver = MmsgReceiver(vlen=8)
    try:
        host, port = receiver.bind("127.0.0.1", 0, DEFAULT_RCVBUF)
        _send(host, port, [b"A" * 100] * 4)
        first = _drain_until(receiver, 4)
        _send(host, port, [b"B" * 100] * 4)
        _drain_until(receiver, 4)
        assert all(item == b"A" * 100 for item in first), (
            "the first batch was corrupted by the second drain"
        )
    finally:
        receiver.close()


def test_live_source_end_to_end_over_mmsg() -> None:
    queue = BatchQueue(maxsize=64)
    stop = threading.Event()
    source = LiveSource("127.0.0.1", 0, queue, stop, receiver="mmsg", batch_size=8)
    source.start()
    try:
        assert source.ready.wait(2.0), "LiveSource never bound its socket"
        host, port = source.bound_address
        payloads = [f"packet-{i:03d}".encode() for i in range(24)]
        _send(host, port, payloads)

        collected: list[bytes] = []
        deadline = time.monotonic() + 5.0
        while len(collected) < len(payloads) and time.monotonic() < deadline:
            claimed = queue.claim(timeout=0.2)
            if claimed is None:
                continue
            batch = claimed[1]
            if batch is SHUTDOWN:
                break
            collected.extend(batch)
        assert collected == payloads, "mmsg LiveSource lost or reordered packets"
    finally:
        source.stop()
