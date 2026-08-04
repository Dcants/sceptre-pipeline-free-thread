#!/usr/bin/env bash
# Locate WHERE a live Sceptre capture loses packets.
#
# The pipeline's own counters can only see loss that reaches Python. At
# 85 MS/s the stream is ~680 MB/s / 83k datagrams/s, and every layer below
# Python — NIC ring, IP fragment reassembly, UDP socket buffer — can drop
# silently first. Raising throughput is pointless until you know which layer
# is actually binding, and free-threading can only ever help the Python layer.
#
# Usage:  sudo ./scripts/diagnose_loss.sh <iface> <udp-port> [seconds]
#   e.g.  sudo ./scripts/diagnose_loss.sh eth0 5000 30
#
# Run it WHILE the pipeline is ingesting. It snapshots every layer's error
# counters, waits, snapshots again, and reports the deltas.

set -uo pipefail

IFACE="${1:-}"
PORT="${2:-5000}"
DURATION="${3:-30}"

if [[ -z "$IFACE" ]]; then
    echo "usage: $0 <iface> <udp-port> [seconds]" >&2
    echo "       interfaces: $(ls /sys/class/net | tr '\n' ' ')" >&2
    exit 2
fi

have() { command -v "$1" >/dev/null 2>&1; }

hr() { printf '%s\n' "----------------------------------------------------------------"; }

# ---------------------------------------------------------------------------
# Static configuration — the things that set the ceiling before a byte arrives
# ---------------------------------------------------------------------------
echo "=============================================================="
echo " STATIC CONFIG  (iface=$IFACE port=$PORT)"
echo "=============================================================="

MTU=$(cat "/sys/class/net/$IFACE/mtu" 2>/dev/null || echo "?")
echo "MTU on $IFACE                : $MTU"
if [[ "$MTU" != "?" && "$MTU" -lt 9000 ]]; then
    echo "  ^^ 8192-byte datagrams FRAGMENT into 6 IP fragments at this MTU."
    echo "     At 83k datagrams/s that is ~500k frames/s and 6x the reassembly"
    echo "     work. Jumbo frames (MTU 9000) carry one datagram per frame."
fi

RMEM_MAX=$(sysctl -n net.core.rmem_max 2>/dev/null || echo "?")
echo "net.core.rmem_max           : $RMEM_MAX"
if [[ "$RMEM_MAX" != "?" && "$RMEM_MAX" -lt 8388608 ]]; then
    BUF_MS=$(awk -v b="$RMEM_MAX" 'BEGIN{printf "%.2f", (b/680000000)*1000}')
    echo "  ^^ BELOW the 8 MiB the pipeline requests, so SO_RCVBUF IS CLAMPED."
    echo "     That is ${BUF_MS} ms of buffering at 680 MB/s. Fix:"
    echo "       sudo sysctl -w net.core.rmem_max=134217728"
fi

echo "net.ipv4.ipfrag_high_thresh : $(sysctl -n net.ipv4.ipfrag_high_thresh 2>/dev/null || echo '?')"
echo "net.ipv4.ipfrag_time        : $(sysctl -n net.ipv4.ipfrag_time 2>/dev/null || echo '?')"
echo "net.core.netdev_max_backlog : $(sysctl -n net.core.netdev_max_backlog 2>/dev/null || echo '?')"

if have ethtool; then
    echo
    echo "NIC ring buffer:"
    ethtool -g "$IFACE" 2>/dev/null | sed 's/^/  /' || echo "  (unavailable)"
    echo "Link speed: $(cat "/sys/class/net/$IFACE/speed" 2>/dev/null || echo '?') Mb/s"
    echo "  (85 MS/s needs >= 5440 Mb/s of payload; 10G link minimum)"
fi

# ---------------------------------------------------------------------------
# Counter snapshots
# ---------------------------------------------------------------------------
snap_nic()  { ethtool -S "$IFACE" 2>/dev/null | grep -Ei 'drop|miss|err|fifo|nobuf|no_buf' || true; }
snap_udp()  { netstat -su 2>/dev/null || ss -su 2>/dev/null || true; }
snap_ip()   { nstat -az 2>/dev/null | grep -Ei 'reasm|frag' || netstat -s 2>/dev/null | grep -Ei 'reasm|frag' || true; }
snap_sock() { ss -uanpm 2>/dev/null | grep -A1 ":$PORT" || true; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

snap_nic > "$TMP/nic.before"
snap_udp > "$TMP/udp.before"
snap_ip  > "$TMP/ip.before"

echo
echo "=============================================================="
echo " SAMPLING FOR ${DURATION}s  — make sure the pipeline is INGESTING now"
echo "=============================================================="

# Watch the socket's receive queue while we wait. A Recv-Q that sits near the
# socket buffer size means Python is not draining fast enough (the ONE case
# where free-threading is the right lever). A Recv-Q near zero while packets
# are still being lost means the loss is below the socket.
echo
echo "Socket receive-queue depth (should stay near 0 if Python keeps up):"
PEAK_RECVQ=0
for _ in $(seq 1 "$DURATION"); do
    Q=$(ss -uan 2>/dev/null | awk -v p=":$PORT" '$5 ~ p {print $2; exit}')
    Q=${Q:-0}
    [[ "$Q" =~ ^[0-9]+$ ]] || Q=0
    (( Q > PEAK_RECVQ )) && PEAK_RECVQ=$Q
    sleep 1
done
echo "  peak Recv-Q over ${DURATION}s : $PEAK_RECVQ bytes"

snap_nic > "$TMP/nic.after"
snap_udp > "$TMP/udp.after"
snap_ip  > "$TMP/ip.after"

# ---------------------------------------------------------------------------
# Deltas — this is the actual answer
# ---------------------------------------------------------------------------
delta_report() {
    local label="$1" before="$2" after="$3"
    echo
    hr
    echo "$label"
    hr
    # numeric-aware diff: print any line whose trailing number grew
    awk '
      NR==FNR { for (i=NF;i>=1;i--) if ($i ~ /^[0-9]+$/) { b[$1" "i]=$i; break } next }
      {
        for (i=NF;i>=1;i--) if ($i ~ /^[0-9]+$/) {
          k=$1" "i
          if (k in b && $i+0 > b[k]+0) printf "  +%-12d  %s\n", $i-b[k], $0
          break
        }
      }
    ' "$before" "$after" | sort -rn -k1 | head -25
    echo "  (nothing listed == no growth on this layer)"
}

echo
echo "=============================================================="
echo " RESULTS — which layer grew its error counters"
echo "=============================================================="

delta_report "LAYER 1: NIC / driver  (rx_missed, rx_no_buffer, fifo_errors)" \
             "$TMP/nic.before" "$TMP/nic.after"
echo "  MEANING: growth here = the NIC could not DMA into the ring fast"
echo "           enough. Raise ring size (ethtool -G $IFACE rx 4096), check"
echo "           IRQ affinity/RSS. Python is NOT involved."

delta_report "LAYER 2: IP fragment reassembly  (ReasmFails, ReasmTimeout)" \
             "$TMP/ip.before" "$TMP/ip.after"
echo "  MEANING: growth here = 8192-byte datagrams are fragmenting and the"
echo "           kernel is losing fragments. Fix with jumbo frames (MTU 9000"
echo "           end to end) or raise net.ipv4.ipfrag_high_thresh."
echo "           Python is NOT involved."

delta_report "LAYER 3: UDP socket  (RcvbufErrors, InErrors, receive errors)" \
             "$TMP/udp.before" "$TMP/udp.after"
echo "  MEANING: RcvbufErrors growth = the socket buffer overflowed, i.e."
echo "           Python did not drain it in time. THIS is the one layer"
echo "           free-threading can help — but first confirm SO_RCVBUF was"
echo "           actually granted (see net.core.rmem_max above), because a"
echo "           clamped 208 KiB buffer overflows on scheduling jitter alone,"
echo "           no matter how fast the consumer is."

echo
hr
echo "LAYER 4: the pipeline itself"
hr
echo "  Read these from the pipeline's own log at shutdown:"
echo "    'SO_RCVBUF requested ... granted ...'  <- was the buffer clamped?"
echo "    'pipeline stopped: queue_dropped=N (M batches) ...'"
echo "    'capture efficiency ...'               <- delivered vs declared rate"
echo
echo "  queue_dropped > 0  => Python IS the bottleneck. Free-threading is the"
echo "                        right lever; check it is actually on."
echo "  queue_dropped == 0 => Python kept up with everything it was GIVEN."
echo "                        Any missing samples were lost in layers 1-3 and"
echo "                        no amount of CPU parallelism will recover them."
echo
echo "  Confirm the interpreter really is free-threaded (inside the container):"
echo "    docker compose exec live python -c \\"
echo "      \"import sys,sysconfig;print('build_ft=',sysconfig.get_config_var('Py_GIL_DISABLED'));\\"
echo "import numpy;print('gil_on_after_numpy=',sys._is_gil_enabled())\""
echo
echo "  Both must be: build_ft= 1   and   gil_on_after_numpy= False"
echo "  (importing an incompatible C extension re-enables the GIL AT RUNTIME,"
echo "   which the Dockerfile's build-time assert cannot catch.)"
