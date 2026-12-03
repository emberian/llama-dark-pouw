#!/bin/sh
# Two-process split: llama-completion (client: embeddings, norms, attention, nonlinearities, output head, keys) against
# llama-dark-pouw-worker (public weights and the matmuls) over TCP, for DPW_UNMASK=stream, DPW_UNMASK=rlwe and
# DPW_SCHEME=lpn on layer 0.
#   (1) honest: the split run generates the exact greedy tokens of the single-process run of the same mode and of the
#       unhooked run, every settlement passes, and the stream answers carry b* alone;
#   (2) tampered: with --inject-fault-call 5 the client aborts before decrypting, with no secret-key read on that query.
# stream and rlwe run on INSECURE small parameters here. DPW_E2E_PROFILES="ev80 std128" (or one of them) adds split
# runs of the stream mode at everyday80 and standard128 and prints their per-group wire bytes and times (minutes each).
#   tools/dark-pouw/test-split-worker-e2e.sh <build-dir> <model.gguf>
set -eu
B=$(cd "${1:?usage: test-split-worker-e2e.sh <build-dir> <model.gguf>}" && pwd)
M=${2:?usage: test-split-worker-e2e.sh <build-dir> <model.gguf>}
O=$(mktemp -d /tmp/dpw-split-e2e.XXXXXX)
cleanup() {
    if [ -s "$O/worker.pid" ]; then kill "$(cat "$O/worker.pid")" 2>/dev/null || true; fi
    if [ "${DPW_E2E_KEEP:-0}" = 1 ]; then echo "kept $O"; else rm -rf "$O"; fi
}
trap cleanup EXIT
P="The sky is blue because"
HOOK=$(ls "$B"/bin/libdark-pouw-hook.* | head -1)
THREADS=${DPW_E2E_THREADS:-8}

llama() { # name
    # --poll 0: idle ggml threads sleep instead of spinning against a worker on the same machine
    "$B/bin/llama-completion" -m "$M" -ngl 0 -t "$THREADS" --poll 0 -c 256 -p "$P" -n 6 --temp 0 -no-cnv > "$O/$1.out" 2> "$O/$1.log"
}
mode_env() { # mode
    case $1 in
        stream) echo "DPW_UNMASK=stream DPW_STREAM_PARAMS=64" ;;
        rlwe)   echo "DPW_UNMASK=rlwe DPW_ZC_PARAMS=24,64" ;;
        lpn)    echo "DPW_SCHEME=lpn" ;;
        ev80)   echo "DPW_UNMASK=stream" ;;
        std128) echo "DPW_UNMASK=stream DPW_SECURITY=128" ;;
    esac
}
hooked() { # name mode [VAR=value ...]
    name=$1
    mode=$2
    shift 2
    (
        export LLAMA_MUL_MAT_HOOK_LIB="$HOOK" DPW_LAYERS=0 DPW_HEAD=0 DPW_CHECK=8 DPW_SEED=20261203 DPW_STATS="$O/$name.json"
        for kv in $(mode_env "$mode") "$@"; do export "$kv"; done
        llama "$name"
    )
}
split() { # name mode [worker args ...]
    name=$1
    mode=$2
    shift 2
    rm -f "$O/port"
    "$B/bin/llama-dark-pouw-worker" --model "$M" --port-file "$O/port" --once "$@" 2> "$O/$name.worker.log" &
    echo $! > "$O/worker.pid"
    i=0
    while [ ! -s "$O/port" ]; do
        i=$((i + 1))
        [ $i -lt 600 ] || { cat "$O/$name.worker.log"; echo "worker did not start"; exit 1; }
        python3 -c 'import time; time.sleep(0.1)'
    done
    rc=0
    hooked "$name" "$mode" "DPW_WORKER_ENDPOINT=127.0.0.1:$(cat "$O/port")" || rc=$?
    wait "$(cat "$O/worker.pid")" || true
    rm -f "$O/worker.pid"
    return $rc
}

llama plain
for mode in stream rlwe lpn; do
    hooked "local_$mode" $mode || { tail -20 "$O/local_$mode.log"; exit 1; }
    split "split_$mode" $mode --mode "$([ $mode = rlwe ] && echo zc || echo $mode)" || { tail -20 "$O/split_$mode.log"; exit 1; }
    cmp "$O/plain.out" "$O/local_$mode.out" || { echo "$mode: single-process tokens differ from the unhooked run"; exit 1; }
    cmp "$O/local_$mode.out" "$O/split_$mode.out" || { echo "$mode: split tokens differ from the single-process run"; exit 1; }
    if split "fault_$mode" $mode --inject-fault-call 5; then echo "$mode: a tampered answer was accepted"; exit 1; fi
    grep -q "injected a bit flip" "$O/fault_$mode.worker.log" || { echo "$mode: the worker injected nothing"; exit 1; }
done

python3 - "$O" <<'PY'
import json, sys
o = sys.argv[1]
load = lambda n: json.load(open(f"{o}/{n}.json"))
for mode in ("stream", "rlwe", "lpn"):
    a, b, f = load(f"local_{mode}"), load(f"split_{mode}"), load(f"fault_{mode}")
    assert a["scheme"] == mode and b["scheme"] == mode
    assert a["split"]["miner"] == "in-process" if mode == "stream" else "split" not in a
    assert b["split"]["miner"] == "worker" and b["split"]["aborted"] is None and b["split"]["frame_bytes_received"] > 0
    assert a["calls"] == b["calls"] > 0 and a["rel_err_mean"] == b["rel_err_mean"] < 0.05, (a["rel_err_mean"], b["rel_err_mean"])
    if mode == "stream":
        s = b["stream"]
        assert s["settlements"] > 0 and s["settlement_failures"] == 0 and s["custodians"] == 0
        for g in b["split"]["groups"].values():
            assert g["bytes_down"] < g["bytes_down_with_scan"] < g["bytes_down_unpacked"]
    elif mode == "rlwe":
        z = b["zc"]
        assert z["settlements"] > 0 and z["settlement_failures"] == 0 and z["sk_reads"] * 2 == z["settlements"]
    else:
        assert b["settlements"] > 0 and b["settlement_failures"] == 0 and b["tile_failures"] == 0
    why = f["split"]["aborted"]
    assert why, f"{mode}: no abort recorded"
    if mode == "lpn":
        assert f["settlement_failures"] + f["tile_failures"] == 1 and "rejected" in why, why
    else:
        assert "before the" in why and "zc_sk_reads on this query = 0," in why, why
        assert (f["stream"] if mode == "stream" else f["zc"])["settlement_failures"] > 0
    print(f"[ok] {mode}: split == single process == plain over {b['calls']} calls, "
          f"{b['split']['frame_bytes_sent']} B up / {b['split']['frame_bytes_received']} B down; tampered query 5 refused: {why[:90]}...")
PY

if [ -n "${DPW_E2E_PROFILES:-}" ]; then
    for prof in $DPW_E2E_PROFILES; do
        split "split_$prof" $prof --mode stream || { tail -20 "$O/split_$prof.log"; exit 1; }
        cmp "$O/plain.out" "$O/split_$prof.out" || { echo "$prof: split tokens differ from the unhooked run"; exit 1; }
        python3 - "$O/split_$prof.json" $prof <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s, w = d["stream"], d["split"]
assert s["params"]["production"] and s["settlement_failures"] == 0
print(f"[ok] {sys.argv[2]}: ring_n={s['params']['ring_n']} ksk={s['upload_bytes_per_row']} B/row sessions={s['sessions']} "
      f"calls={d['calls']} sk_reads={s['sk_reads']} chunks_max={s['chunks_max']} delta_bits={s['delta_bits_max']} "
      f"rel_err={d['rel_err_mean']:.4f} client_sketch={s['client_sketch_mb']:.1f} MB sketch_build={s['ms']['sketch_build']/1e3:.1f} s "
      f"ksk_total={s['ksk_bytes']/1024:.0f} KiB")
for name, g in w["groups"].items():
    q, ms = g["queries"], g["ms"]
    print(f"     {name}: queries={q} rows={g['rows']} per query: up {g['bytes_up']/q/1024:.1f} KiB, b* {g['bytes_down']/q/1024:.1f} KiB "
          f"(with Y,Z {g['bytes_down_with_scan']/q/1024:.1f} KiB, unpacked LWE {g['bytes_down_unpacked']/q/1048576:.1f} MiB), ms: "
          + ", ".join(f"{k} {v/q:.1f}" for k, v in ms.items()))
PY
        cp "$O/split_$prof.json" "${DPW_E2E_JSON_DIR:-$O}/" 2>/dev/null || true
    done
fi
echo "split worker e2e PASS ($B)"
