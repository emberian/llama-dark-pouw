#!/bin/sh
# Bit-exact parity of the LPN sibling-group pipeline: the same seeded run with DPW_OVERLAP=1 must produce the same
# ticket chain, tickets and text as the serial DPW_OVERLAP=0 run. Works on the Metal build (sync driver: grouping,
# stashed inputs and delivery) and on a Vulkan/MoltenVK build (the solve is left in flight while the CPU runs).
#   tools/dark-pouw/test-lpn-overlap-parity.sh <build-dir> <model.gguf>
set -eu
B=${1:?usage: test-lpn-overlap-parity.sh <build-dir> <model.gguf>}
M=${2:?usage: test-lpn-overlap-parity.sh <build-dir> <model.gguf>}
O=$(mktemp -d /tmp/dpw-lpn-parity.XXXXXX)
trap 'rm -rf "$O"' EXIT
P="Explain in one sentence why the sky is blue."
run() {
    LLAMA_MUL_MAT_HOOK_LIB="$B/bin/libdark-pouw-hook.so" \
    DPW_SCHEME=lpn DPW_OVERLAP=$1 DPW_SEED=20261202 DPW_SECURITY=80 DPW_L=127 \
    DPW_LAYERS=0 DPW_HEAD=0 DPW_SETTLE=1 DPW_VERIFY_TILES=1 DPW_CHECK=8 \
    DPW_STATS="$O/stats$1.json" \
    "$B/bin/llama-completion" -m "$M" -ngl 0 -t 4 -c 256 -p "$P" -n 2 --temp 0 -no-cnv \
        > "$O/out$1.txt" 2> "$O/log$1.txt"
}
run 0
run 1
python3 - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
serial = json.load(open(f"{o}/stats0.json"))
over = json.load(open(f"{o}/stats1.json"))
# every field a serial run and a pipelined run must agree on bit for bit
keys = ["scheme", "calls", "best_ticket", "winners", "ticket_chain", "tile_verifies", "tile_failures",
        "settlements", "settlement_failures", "checks", "rel_err_mean", "rel_err_max", "rekeys",
        "weights_prepared", "security_bits", "L", "pad"]
for k in keys:
    a, b = serial.get(k), over.get(k)
    assert a == b, f"parity failure on {k}: serial={a} overlap={b}"
assert over["overlap"] is True and serial["overlap"] is False
assert over["overlap_groups"] > 0, "no sibling group formed: the parity run did not exercise the pipeline"
assert over["overlap_dropped"] == 0 and serial["overlap_dropped"] == 0
ta, tb = open(f"{o}/out0.txt").read(), open(f"{o}/out1.txt").read()
assert ta == tb, "generated text differs between DPW_OVERLAP=0 and DPW_OVERLAP=1"
print(f"[ok] lpn_overlap_parity groups={over['overlap_groups']} calls={over['overlap_calls']} "
      f"chain={over['ticket_chain'][:16]}... best={over['best_ticket']}")
EOF
echo "LPN overlap parity PASS ($B)"
