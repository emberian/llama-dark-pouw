#!/bin/sh
# Miner-blind remote custodians (DPD2): the MLWE-hooked run with DPW_CUSTODIAN_ENDPOINTS must decrypt through the
# three stub custodian processes (GEN/PREP/WEIGHT/DEC/ZRL over dark-custodian-channel) - this process never holds a
# custodian secret key share, partial decryption or share triple - and generate the exact greedy tokens of the
# in-process three-custodian run (both decrypt the same message exactly; only the masks differ).
#   tools/dark-pouw/test-miner-blind-e2e.sh <build-dir> <model.gguf>
set -eu
B=${1:?usage: test-miner-blind-e2e.sh <build-dir> <model.gguf>}
M=${2:?usage: test-miner-blind-e2e.sh <build-dir> <model.gguf>}
O=$(mktemp -d /tmp/dpw-blind-e2e.XXXXXX)
PSK="$O/psk"
python3 -c "open('$PSK','wb').write(bytes([0x42])*32)"
PSK_HEX=$(python3 -c "print('42'*32)")
P="The sky is blue because"

# three stub custodians, each holding only its own share
PIDS=""
for i in 0 1 2; do
    "$B/bin/llama-dark-pouw-test-custodian-tcp" --custodian --dpd2 "$i" "$O/port$i" "$O/log$i" "$PSK_HEX" &
    PIDS="$PIDS $!"
done
for i in 0 1 2; do
    t=0
    while [ ! -s "$O/port$i" ] && [ $t -lt 300 ]; do sleep 0.1; t=$((t+1)); done
done
trap 'for p in $PIDS; do kill $p 2>/dev/null || true; done' EXIT
EPS="127.0.0.1:$(cat "$O/port0"),127.0.0.1:$(cat "$O/port1"),127.0.0.1:$(cat "$O/port2")"

run() { # prefix mode
    if [ "$2" = remote ]; then
        LLAMA_MUL_MAT_HOOK_LIB="$B/bin/libdark-pouw-hook.so" \
        DPW_CUSTODIAN_ENDPOINTS="$EPS" DPW_CUSTODIAN_PSK_FILE="$PSK" \
        DPW_LAYERS=0 DPW_HEAD=0 DPW_SETTLE=1 DPW_CHECK=8 DPW_SEED=20261202 DPW_SECURITY=80 DPW_L=127 \
        DPW_STATS="$O/stats_$1.json" \
        "$B/bin/llama-completion" -m "$M" -ngl 0 -t 8 -c 256 -p "$P" -n 4 --temp 0 -no-cnv > "$O/out_$1.txt" 2> "$O/log_$1.txt"
    else
        LLAMA_MUL_MAT_HOOK_LIB="$B/bin/libdark-pouw-hook.so" \
        DPW_LAYERS=0 DPW_HEAD=0 DPW_SETTLE=1 DPW_CHECK=8 DPW_SEED=20261202 DPW_SECURITY=80 DPW_L=127 \
        DPW_STATS="$O/stats_$1.json" \
        "$B/bin/llama-completion" -m "$M" -ngl 0 -t 8 -c 256 -p "$P" -n 4 --temp 0 -no-cnv > "$O/out_$1.txt" 2> "$O/log_$1.txt"
    fi
}

run inproc local
run remote remote

python3 - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
rem = json.load(open(f"{o}/stats_remote.json"))
loc = json.load(open(f"{o}/stats_inproc.json"))
rc = rem["remote_custodians"]
assert rc["decrypts"] > 0, "no remote custodian decrypts ran"
assert rc["in_process_share_triples"] == 0
# the settlements still all pass before any decryption
assert rem["settlement_failures"] == 0 and loc["settlement_failures"] == 0
ta = open(f"{o}/out_inproc.txt").read()
tb = open(f"{o}/out_remote.txt").read()
assert ta == tb, "remote-custodian tokens differ from the in-process run"
print(f"[ok] miner_blind_e2e decrypts={rc['decrypts']} out_ids={rc['out_ids']} tokens_match=true")
EOF

# the custodians saw only their own frames; the client quit them cleanly
for i in 0 1 2; do
    grep -q "gen " "$O/log$i"
    grep -q "hints" "$O/log$i"
    grep -q "dec out=" "$O/log$i"
    grep -q "share out=" "$O/log$i"
done

echo "miner-blind remote custodian e2e PASS ($B)"
