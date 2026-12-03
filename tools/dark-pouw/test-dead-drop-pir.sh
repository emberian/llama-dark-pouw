#!/bin/sh
# Two llama-dark-pouw-worker --dead-drop processes as mirrors of one board: one client writes sealed job outputs and
# closes the epoch, a later client picks its slot up with one PIR query per mirror, and a mirror that flips one bit of
# b* is refused before any secret-key read.
#   tools/dark-pouw/test-dead-drop-pir.sh <build-dir> [--security 80|128] [--slots B] [--record 4096|16384]
set -eu
B=$(cd "${1:?usage: test-dead-drop-pir.sh <build-dir> [client options]}" && pwd)
shift
O=$(mktemp -d /tmp/dpw-drop.XXXXXX)
stop() { # name
    if [ -s "$O/$1.pid" ]; then
        kill "$(cat "$O/$1.pid")" 2>/dev/null || true
        wait "$(cat "$O/$1.pid")" 2>/dev/null || true
        rm -f "$O/$1.pid"
    fi
}
cleanup() {
    stop a
    stop b
    if [ "${DPW_E2E_KEEP:-0}" = 1 ]; then echo "kept $O"; else rm -rf "$O"; fi
}
trap cleanup EXIT
worker() { # name [args]
    name=$1
    shift
    rm -f "$O/$name.port"
    "$B/bin/llama-dark-pouw-worker" --dead-drop --verbose --port-file "$O/$name.port" "$@" 2> "$O/$name.log" &
    echo $! > "$O/$name.pid"
    i=0
    while [ ! -s "$O/$name.port" ]; do
        i=$((i + 1))
        [ $i -lt 600 ] || { cat "$O/$name.log"; echo "worker did not start"; exit 1; }
        python3 -c 'import time; time.sleep(0.1)'
    done
}
mirrors() { echo "127.0.0.1:$(cat "$O/a.port"),127.0.0.1:$(cat "$O/b.port")"; }
T="$B/bin/llama-dark-pouw-test-dead-drop-pir"

worker a
worker b
"$T" --mirrors "$(mirrors)" --phase put "$@"
"$T" --mirrors "$(mirrors)" --phase get "$@"
grep "dark-pouw drop:" "$O/a.log"
stop b
worker b --inject-fault-call 1
"$T" --mirrors "$(mirrors)" --epoch 2 --expect-reject "$@"
grep -q "injected a bit flip" "$O/b.log"
echo "dead-drop PIR e2e PASS ($B)"
