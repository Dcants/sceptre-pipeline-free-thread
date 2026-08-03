"""Packet sources (the receive thread): live UDP socket or offline pickle replay.

A source pushes BATCHES of raw packet bytes onto the bounded ``BatchQueue`` —
dumb and fast; it never parses. Batching is load-bearing: see ``queues`` for the
measurement showing that per-packet handoffs get *worse* once the GIL is gone.

Receive strategy, measured rather than assumed:

* ``settimeout(0.5)`` — what this module used to do — costs **1539 ns/packet**,
  because CPython's ``sock_call_ex`` runs ``internal_select()`` before every
  operation on a socket with a positive timeout. That is a third of the entire
  receive budget spent on an extra syscall per packet.
* A NON-BLOCKING socket has ``sock_timeout == 0``, so that pre-select is skipped
  entirely and ``recv`` runs at full blocking speed. We then pay one ``select``
  only when the socket is actually dry — which is exactly when there is CPU to
  spare. Measured at ~91% of plain blocking recv, versus 67% for ``settimeout``.

That single change also gives prompt shutdown (the stop Event is observed every
``poll_interval`` while idle) and bounded batch latency at low packet rates (a
partial batch is enqueued the moment the socket dries up, instead of waiting for
64 packets that may be a hundred milliseconds away).
"""

from __future__ import annotations

import ctypes
import logging
import pickle
import select
import socket
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from .queues import SHUTDOWN, BatchQueue
from .recorder import Recorder

logger = logging.getLogger(__name__)

_JOIN_TIMEOUT_S = 2.0

DEFAULT_RCVBUF_BYTES = 8 * 1024 * 1024
"""Default SO_RCVBUF request. The OS default (~64 KiB Windows / ~208 KiB
Linux) holds only 8-25 packets at the stream's ~5 MB/s, so any downstream stall
drops packets in the kernel where ``BatchQueue.dropped`` cannot count them."""

DEFAULT_BATCH_SIZE = 64
"""Packets per queue handoff. Amortizes the queue's lock and condition-variable
handshake from ~750 ns/packet to ~12 ns/packet."""

DEFAULT_POLL_INTERVAL_S = 0.1

MSG_DONTWAIT = 0x40  # Linux


# recvmmsg(2) struct layout. Defined at module scope because a ctypes
# Structure's ``_fields_`` may be assigned exactly once per class — building
# them inside MmsgReceiver.__init__ works for the first instance and raises
# "_fields_ is final" for every one after it. ctypes inserts the ABI's
# alignment padding automatically (notably the 4 bytes after msg_namelen).
class _IOVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


class _MsgHdr(ctypes.Structure):
    _fields_ = [
        ("msg_name", ctypes.c_void_p),
        ("msg_namelen", ctypes.c_uint32),
        ("msg_iov", ctypes.c_void_p),
        ("msg_iovlen", ctypes.c_size_t),
        ("msg_control", ctypes.c_void_p),
        ("msg_controllen", ctypes.c_size_t),
        ("msg_flags", ctypes.c_int),
    ]


class _MMsgHdr(ctypes.Structure):
    _fields_ = [("msg_hdr", _MsgHdr), ("msg_len", ctypes.c_uint)]


class PacketSource(ABC):
    """A producer of raw packet BATCHES running in its own thread."""

    @abstractmethod
    def start(self) -> None:
        """Start producing batches on a background thread."""

    @abstractmethod
    def stop(self) -> None:
        """Signal the source to stop and join its thread."""


# --------------------------------------------------------------------------- #
# Receivers                                                                     #
# --------------------------------------------------------------------------- #


class Receiver(ABC):
    """How a live source pulls datagrams. Two implementations; see module docs."""

    @abstractmethod
    def bind(self, host: str, port: int, rcvbuf_bytes: int) -> tuple[str, int]:
        """Bind and return the actual (host, port); resolves port 0 for tests."""

    @abstractmethod
    def drain(self, max_packets: int, out: list) -> int:
        """Append up to ``max_packets`` datagrams without blocking. Returns the count."""

    @abstractmethod
    def wait(self, timeout: float) -> None:
        """Block until the socket is readable or ``timeout`` elapses."""

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def granted_rcvbuf(self) -> int | None: ...


class _SocketReceiver(Receiver):
    """Shared bind/SO_RCVBUF handling for both receive strategies."""

    def __init__(self, with_addr: bool = False, bufsize: int = 65535) -> None:
        self._with_addr = with_addr
        self._bufsize = bufsize
        self._sock: socket.socket | None = None
        self._granted: int | None = None

    @property
    def granted_rcvbuf(self) -> int | None:
        return self._granted

    @property
    def sock(self) -> socket.socket | None:
        return self._sock

    def bind(self, host: str, port: int, rcvbuf_bytes: int) -> tuple[str, int]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock = sock
        self._configure_rcvbuf(sock, rcvbuf_bytes)
        sock.bind((host, port))
        # non-blocking: this is what removes CPython's per-packet internal_select
        sock.setblocking(False)
        return sock.getsockname()

    def _configure_rcvbuf(self, sock: socket.socket, rcvbuf_bytes: int) -> int | None:
        """Request a large kernel receive buffer; read back and log the grant.

        Never fails the source: a refused or clamped set logs a warning and the
        loop keeps running with whatever the kernel granted. Linux caps the
        request at ``net.core.rmem_max`` (and reports a doubled value); Windows
        honors it directly.
        """
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf_bytes)
        except (OSError, OverflowError, TypeError) as exc:
            # CPython raises TypeError/OverflowError (not OSError) for values
            # outside C-int range (>= 2**31)
            logger.warning("could not set SO_RCVBUF to %d: %s", rcvbuf_bytes, exc)
        granted: int | None = None
        try:
            granted = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        except OSError as exc:
            logger.warning("could not read back SO_RCVBUF: %s", exc)
        # Linux getsockopt reports DOUBLE the effective buffer, so an honored
        # request reads back as 2x; other platforms echo the set value.
        honored_floor = rcvbuf_bytes * (2 if sys.platform.startswith("linux") else 1)
        if granted is not None and granted < honored_floor:
            logger.warning(
                "SO_RCVBUF clamped: requested %d, granted %d "
                "(on Linux, raise net.core.rmem_max to honor the request)",
                rcvbuf_bytes,
                granted,
            )
        elif granted is not None:
            logger.info("SO_RCVBUF requested %d, granted %d", rcvbuf_bytes, granted)
        self._granted = granted
        return granted

    def wait(self, timeout: float) -> None:
        if self._sock is None:
            return
        try:
            select.select([self._sock], (), (), timeout)
        except (OSError, ValueError):
            # socket closed underneath us during shutdown
            pass

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class PortableReceiver(_SocketReceiver):
    """Non-blocking drain. Works everywhere; the only option on Windows."""

    def drain(self, max_packets: int, out: list) -> int:
        sock = self._sock
        if sock is None:
            return 0
        bufsize = self._bufsize
        count = 0
        if self._with_addr:
            recvfrom = sock.recvfrom
            while count < max_packets:
                try:
                    out.append(recvfrom(bufsize))
                except (BlockingIOError, InterruptedError):
                    break
                count += 1
        else:
            recv = sock.recv
            while count < max_packets:
                try:
                    out.append(recv(bufsize))
                except (BlockingIOError, InterruptedError):
                    break
                count += 1
        return count


class MmsgReceiver(_SocketReceiver):
    """Linux ``recvmmsg(2)``: ONE syscall receives up to ``vlen`` datagrams.

    **Not the default, because measurement said so.** The reasoning that
    motivated it — receive is mostly syscall overhead, so amortize the syscall —
    holds on Windows but not on Linux, where ``recv`` is roughly three times
    cheaper (912 ns/packet vs ~2200-3200). Batching then saves less than the
    extra copy costs: ``recv`` allocates and fills a ``bytes`` in one step,
    whereas this path must copy each datagram out of the reusable slab. Measured
    at **0.82x** the portable drain on Linux with 8 KiB packets.

    It is kept, tested and available via ``--receiver mmsg`` because the balance
    depends on packet size, kernel and CPU — with many small datagrams the
    syscall term grows and this should win. Check on your own hardware with
    ``scripts/bench_receiver.py`` rather than trusting either default.

    The wider point: on Linux, receive costs ~912 ns/packet against ~3890 ns for
    the ordered assembly stage, so receive is roughly 4x faster than it needs to
    be and is not the bottleneck at all. Optimizing it further buys nothing.

    Datagrams are copied out of the slab rather than handed downstream as views
    into it; a zero-copy pool would tie slab lifetime to how long a window holds
    its chunks, for a saving on a stage that is not binding.
    """

    @staticmethod
    def available() -> bool:
        """True if this platform can use recvmmsg."""
        if not sys.platform.startswith("linux"):
            return False
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            return hasattr(libc, "recvmmsg")
        except OSError:
            return False

    def __init__(self, vlen: int = 64, bufsize: int = 65535) -> None:
        super().__init__(with_addr=False, bufsize=bufsize)
        if not self.available():
            raise OSError("recvmmsg is not available on this platform")
        self._vlen = vlen
        self._libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self._libc.recvmmsg.restype = ctypes.c_int
        self._libc.recvmmsg.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._slab = (ctypes.c_char * (vlen * bufsize))()
        self._view = memoryview(self._slab).cast("B")
        self._iovecs = (_IOVec * vlen)()
        self._msgs = (_MMsgHdr * vlen)()
        base = ctypes.addressof(self._slab)
        for index in range(vlen):
            self._iovecs[index].iov_base = base + index * bufsize
            self._iovecs[index].iov_len = bufsize
            hdr = self._msgs[index].msg_hdr
            hdr.msg_name = None
            hdr.msg_namelen = 0
            hdr.msg_iov = ctypes.addressof(self._iovecs[index])
            hdr.msg_iovlen = 1
            hdr.msg_control = None
            hdr.msg_controllen = 0
            hdr.msg_flags = 0

    def drain(self, max_packets: int, out: list) -> int:
        sock = self._sock
        if sock is None:
            return 0
        want = min(max_packets, self._vlen)
        received = self._libc.recvmmsg(
            sock.fileno(), ctypes.addressof(self._msgs), want, MSG_DONTWAIT, None
        )
        if received <= 0:
            return 0
        view = self._view
        bufsize = self._bufsize
        append = out.append
        for index in range(received):
            offset = index * bufsize
            append(bytes(view[offset : offset + self._msgs[index].msg_len]))
        return received


def make_receiver(
    kind: str = "auto", with_addr: bool = False, vlen: int = DEFAULT_BATCH_SIZE
) -> Receiver:
    """Choose a receive strategy.

    ``auto`` selects ``PortableReceiver`` on EVERY platform, Linux included.
    That is a measured decision, not an oversight — see ``MmsgReceiver`` for why
    the syscall-batching version loses on Linux. Pass ``mmsg`` explicitly to
    override, and use ``scripts/bench_receiver.py`` to check on your hardware.
    """
    if kind != "mmsg":
        return PortableReceiver(with_addr=with_addr)
    if with_addr:
        # recording needs the peer address per packet, which the mmsg path does
        # not populate; failing loudly beats silently losing addresses
        raise ValueError("--receiver mmsg cannot be combined with --record")
    try:
        return MmsgReceiver(vlen=vlen)
    except OSError:
        raise


# --------------------------------------------------------------------------- #
# Sources                                                                       #
# --------------------------------------------------------------------------- #


class LiveSource(PacketSource):
    """Receive UDP datagrams and fan them out to two independent sinks:

    1. ``batch_queue.put(batch)`` — bounded and lossy (the live path), and
    2. ``recorder.append(...)`` — lossless up to its hard cap, if provided.

    A ``batch_queue`` overflow can never cost the recorder a packet.
    """

    def __init__(
        self,
        host: str,
        port: int,
        batch_queue: BatchQueue,
        stop: threading.Event,
        recorder: Recorder | None = None,
        buffer_size: int = 65535,
        rcvbuf_bytes: int = DEFAULT_RCVBUF_BYTES,
        batch_size: int = DEFAULT_BATCH_SIZE,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
        receiver: str = "auto",
    ) -> None:
        self._host = host
        self._port = port
        self._queue = batch_queue
        self._stop = stop
        self._recorder = recorder
        self._buffer_size = buffer_size
        self._rcvbuf_bytes = rcvbuf_bytes
        self._batch_size = batch_size
        self._poll_interval = poll_interval
        self._receiver_kind = receiver
        self._receiver: Receiver | None = None
        self._thread: threading.Thread | None = None
        self.failed = False
        """Set True if the recv loop aborted on a socket error (e.g. bind failure)."""
        self.ready = threading.Event()
        """Set once the socket is bound (or binding failed); see bound_address."""
        self.bound_address: tuple[str, int] | None = None
        """The actual (host, port) bound — resolves port 0 for tests."""
        self.granted_rcvbuf: int | None = None
        """SO_RCVBUF the kernel actually granted (None until the socket opens)."""
        self.packets = 0
        """Datagrams handed to the queue (single-writer: this thread)."""

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="sceptre-live-source", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_S)

    def _run(self) -> None:
        recording = self._recorder is not None
        # Constructing the receiver can fail before the socket exists (e.g.
        # --receiver mmsg on a non-Linux host). That must surface exactly like a
        # bind failure -- failed=True, ready set, SHUTDOWN enqueued -- because
        # anything waiting on `ready` (the CLI's bind watchdog) would otherwise
        # wait forever on a thread that has already died.
        try:
            receiver = make_receiver(
                self._receiver_kind, with_addr=recording, vlen=self._batch_size
            )
        except (OSError, ValueError):
            self.failed = True
            logger.exception("could not create the '%s' receiver", self._receiver_kind)
            self.ready.set()
            self._queue.put(SHUTDOWN)
            return
        self._receiver = receiver
        batch: list = []
        try:
            try:
                self.bound_address = receiver.bind(
                    self._host, self._port, self._rcvbuf_bytes
                )
                self.granted_rcvbuf = receiver.granted_rcvbuf
            finally:
                self.ready.set()
            logger.info(
                "LiveSource listening on %s:%s via %s",
                *self.bound_address,
                type(receiver).__name__,
            )

            queue = self._queue
            batch_size = self._batch_size
            stop = self._stop
            recorder = self._recorder
            while not stop.is_set():
                count = receiver.drain(batch_size, batch)
                if count:
                    if recording:
                        now = time.time_ns()
                        for data, addr in batch:
                            recorder.append(now, addr, data)
                        batch = [item[0] for item in batch]
                    self.packets += count
                    queue.put(batch)
                    batch = []
                else:
                    # nothing to read: this is the ONLY place we pay a select,
                    # and it doubles as the stop-Event poll
                    receiver.wait(self._poll_interval)
        except OSError:
            self.failed = True
            logger.exception("LiveSource socket error; source stopped")
        finally:
            # hand over whatever is half-collected, THEN signal end-of-stream so
            # the ordered assembly stage flushes after every real packet
            if batch:
                if recording and batch and isinstance(batch[0], tuple):
                    batch = [item[0] for item in batch]
                self._queue.put(batch)
            self._queue.put(SHUTDOWN)
            receiver.close()
            if self._recorder is not None:
                logger.info(
                    "LiveSource stopped (queue drops: %d; recorder: %d packets, "
                    "%d bytes, capped=%s)",
                    self._queue.dropped,
                    len(self._recorder),
                    self._recorder.total_bytes,
                    self._recorder.capped,
                )
            else:
                logger.info(
                    "LiveSource stopped (queue drops so far: %d)", self._queue.dropped
                )


class ReplaySource(PacketSource):
    """Replay a recorded ``.pkl`` capture into the batch queue.

    With ``pace=True``, sleeps by the recorded ``ts_ns`` deltas (interruptible
    via the stop Event) and emits each packet as its own batch so pacing is not
    quantised by the batch size. Enqueues ``SHUTDOWN`` when exhausted.
    """

    def __init__(
        self,
        path: Path | str,
        batch_queue: BatchQueue,
        stop: threading.Event,
        pace: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._path = Path(path)
        self._queue = batch_queue
        self._stop = stop
        self._pace = pace
        self._batch_size = batch_size
        self._thread: threading.Thread | None = None
        self.failed = False
        """Set True if replay aborted (missing/corrupt capture). SHUTDOWN is
        still always enqueued; this only lets the CLI exit nonzero."""

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="sceptre-replay-source", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_S)

    def _run(self) -> None:
        batch: list[bytes] = []
        try:
            # pickle is safe here: only locally produced captures with the fixed
            # recorder schema are replayed (see recorder module docstring).
            with self._path.open("rb") as file:
                capture = pickle.load(file)
            packets = capture["packets"]

            prev_ts_ns: int | None = None
            for packet in packets:
                if self._stop.is_set():
                    break
                ts_ns = packet[0]
                if self._pace and prev_ts_ns is not None:
                    delta_s = (ts_ns - prev_ts_ns) / 1e9
                    # Event.wait doubles as an interruptible sleep
                    if delta_s > 0:
                        if batch:  # never hold packets across a pacing sleep
                            self._queue.put(batch)
                            batch = []
                        if self._stop.wait(delta_s):
                            break
                prev_ts_ns = ts_ns
                batch.append(packet[3])
                if len(batch) >= self._batch_size:
                    self._queue.put(batch)
                    batch = []
        except Exception:
            self.failed = True
            logger.exception("ReplaySource failed replaying %s", self._path)
        finally:
            if batch:
                self._queue.put(batch)
            # ALWAYS signal end-of-stream — even on a bad/corrupt capture —
            # so the pipeline flushes and exits instead of polling forever.
            self._queue.put(SHUTDOWN)
