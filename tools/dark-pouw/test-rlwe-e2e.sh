#!/bin/sh
# End-to-end zero-custodian RLWE run (DPW_UNMASK=rlwe): the hooked inference must (1) route the sibling groups with
# one shared upload per group-call across every chunk layer (overlap_groups > 0), (2) settle every answer through the
# ClientSettledSketch and the public mask settlement with zero custodians and zero failures, reading the RLWE key only
# after both settlements (sk_reads == settlements / 2), and (3) generate the exact greedy tokens of the MLWE-hooked
# run (both quantize the same rows and decrypt the same exact integer product) and of the plain unhooked run.
#   tools/dark-pouw/test-rlwe-e2e.sh <build-dir> <model.gguf>
set -eu
B=${1:?usage: test-rlwe-e2e.sh <build-dir> <model.gguf>}
M=${2:?usage: test-rlwe-e2e.sh <build-dir> <model.gguf>}
O=$(mktemp -d /tmp/dpw-rlwe-e2e.XXXXXX)
trap 'rm -rf "$O"' EXIT
P="The sky is blue because"
HOOK="$B/bin/libdark-pouw-hook.so"

run() { # mode, out prefix
    if [ "$1" = plain ]; then
        "$B/bin/llama-completion" -m "$M" -ngl 0 -t 8 -c 256 -p "$P" -n 6 --temp 0 -no-cnv > "$O/out_$1.txt" 2> "$O/log_$1.txt"
    else
        LLAMA_MUL_MAT_HOOK_LIB="$HOOK" \
        DPW_UNMASK=${2} DPW_ZC_PARAMS=24,64 DPW_LAYERS=0 DPW_HEAD=0 DPW_SETTLE=1 DPW_CHECK=8 \
        DPW_SEED=20261202 DPW_STATS="$O/stats_$1.json" \
        "$B/bin/llama-completion" -m "$M" -ngl 0 -t 8 -c 256 -p "$P" -n 6 --temp 0 -no-cnv > "$O/out_$1.txt" 2> "$O/log_$1.txt"
    fi
}

run plain
run mlwe mlwe
run rlwe rlwe

python3 - "$O" <<'EOF'
import json, sys
o = sys.argv[1]
rlwe = json.load(open(f"{o}/stats_rlwe.json"))
mlwe = json.load(open(f"{o}/stats_mlwe.json"))
z = rlwe["zc"]
assert rlwe["scheme"] == "rlwe", "the rlwe run did not take the zero-custodian path"
assert z["custodians"] == 0, "custodians in a zero-custodian run"
assert z["settlements"] > 0 and z["settlement_failures"] == 0, "settlements failed"
# every read of the RLWE key came after its product + mask settlements (two settlements per decrypt)
assert z["sk_reads"] * 2 == z["settlements"], (z["sk_reads"], z["settlements"])
# sibling groups formed and every precomputed sibling was delivered
assert rlwe["overlap_groups"] > 0 and rlwe["overlap_dropped"] == 0, "no sibling-group upload reuse"
# one upload per group-call serves every chunk layer of every member
assert z["uploads"] < z["queries"], "the shared upload did not serve multiple chunk queries"
assert z["params"]["production"] is False, "the e2e runs insecure test parameters on purpose"
# the integer path is exact: same quantization, same weight, same product as the MLWE-hooked run
assert rlwe["rel_err_mean"] < 0.05 and rlwe["rel_err_max"] < 0.1, (rlwe["rel_err_mean"], rlwe["rel_err_max"])
ta = open(f"{o}/out_plain.txt").read()
tb = open(f"{o}/out_mlwe.txt").read()
tc = open(f"{o}/out_rlwe.txt").read()
assert tc == tb, "rlwe tokens differ from the MLWE-hooked run (both are the same exact integer product)"
assert tc == ta, "rlwe greedy tokens differ from the plain unhooked run"
print(f"[ok] rlwe_e2e groups={rlwe['overlap_groups']} calls={rlwe['calls']} chunks_max={z['chunks_max']} "
      f"settlements={z['settlements']} sk_reads={z['sk_reads']} rel_err={rlwe['rel_err_mean']:.4f}")
EOF
echo "zero-custodian rlwe e2e PASS ($B)"
