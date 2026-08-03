"""Per-worker batch parsing — the stage that shards interpretation across cores.

The stateless primitives (``parse_packet``, ``ParsedPacket``) live in
``interpreter`` alongside the header/context decoders they are built from. This
module adds the only thing a parse WORKER needs on top of them: private
counters and a private rate limiter.

Why private, specifically: with the GIL, ``self.errors += 1`` was atomic, so a
counter shared by several threads still added up. Free-threading removes that
guarantee — a shared ``+=`` silently loses updates, and a shared limiter dict
loses log-budget entries the same way. So each worker gets its OWN
``PacketParser``, and the totals are summed once at shutdown, when every worker
has been joined and no concurrent writer remains.
"""

from __future__ import annotations

import logging
from typing import Any

from .interpreter import (
    KIND_UNKNOWN,
    ParsedPacket,
    _RateLimitedLog,
    parse_packet,
)

logger = logging.getLogger(__name__)

__all__ = ["PacketParser", "ParsedPacket", "parse_packet"]


class PacketParser:
    """One parse worker's private parsing state. Never shared between threads.

    ``errors`` counts datagrams whose parse raised; ``dropped`` counts packet
    types this pipeline does not handle; ``oversized`` counts datagrams longer
    than their declared ``packet_size`` (glued packets / jumbo frames), whose
    trailing bytes are ignored rather than ingested as samples.
    """

    __slots__ = ("errors", "dropped", "oversized", "_log")

    def __init__(self) -> None:
        self.errors = 0
        self.dropped = 0
        self.oversized = 0
        self._log = _RateLimitedLog()

    def parse_batch(self, batch: Any) -> list[ParsedPacket]:
        """Parse a whole batch, dropping and counting the packets that fail.

        Never raises. One malformed datagram must not cost the rest of the
        batch, and an exception escaping a worker would leave a hole in the
        sequence that stalls the ordered consumer permanently.
        """
        out: list[ParsedPacket] = []
        append = out.append
        for raw in batch:
            try:
                parsed = parse_packet(raw)
            except Exception as exc:
                self.errors += 1
                if self._log.should_log("unparseable"):
                    # the guard must never raise: a stray queue item may have
                    # no __len__ at all, so size it defensively
                    try:
                        size = len(raw)
                    except TypeError:
                        size = -1
                    logger.warning(
                        "dropping unparseable datagram (%d bytes): %s", size, exc
                    )
                continue

            if parsed.kind == KIND_UNKNOWN:
                self.dropped += 1
                if self._log.should_log("unknown-packet-type"):
                    logger.warning(
                        "unhandled packet type %d; dropping packet",
                        parsed.hdr.packet_type,
                    )
                continue

            if parsed.oversized:
                self.oversized += 1
                if self._log.should_log("trim-length-mismatch"):
                    logger.warning(
                        "datagram longer than its declared packet_size "
                        "(%d words); ignoring the trailing bytes",
                        parsed.hdr.packet_size,
                    )
            append(parsed)
        return out
