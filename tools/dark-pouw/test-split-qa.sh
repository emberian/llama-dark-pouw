#!/bin/sh
# Question answering over a whole model, confidentially: llama-completion (client) against llama-dark-pouw-worker over TCP
# with DPW_UNMASK=stream at the production profile and every layer routed, against the unhooked run of the same prompt file
# (for a chat model: its template, with example turns that keep the answer short; see qa/). Both must print the same greedy
# tokens. Prints the answer of both runs, llama-completion's timing and the hook's statistics.
#   tools/dark-pouw/test-split-qa.sh <build-dir> <model.gguf> <prompt-file> [max tokens = 32] [client threads = 8] [worker threads = 8]
set -eu
B=$(cd "${1:?usage: test-split-qa.sh <build-dir> <model.gguf> <prompt-file> [max tokens] [client threads] [worker threads]}" && pwd)
M=${2:?usage: test-split-qa.sh <build-dir> <model.gguf> <prompt-file> [max tokens] [client threads] [worker threads]}
P=${3:?usage: test-split-qa.sh <build-dir> <model.gguf> <prompt-file> [max tokens] [client threads] [worker threads]}
N=${4:-32}
CT=${5:-8}
WT=${6:-8}
O=$(mktemp -d /tmp/dpw-split-qa.XXXXXX)
cleanup() {
    if [ -s "$O/worker.pid" ]; then kill "$(cat "$O/worker.pid")" 2>/dev/null || true; fi
    if [ "${DPW_E2E_KEEP:-0}" = 1 ]; then echo "kept $O"; else rm -rf "$O"; fi
}
trap cleanup EXIT
HOOK=$(ls "$B"/bin/libdark-pouw-hook.* | head -1)

# --poll 0: idle ggml threads sleep instead of spinning against a worker on the same machine
llama() { # name
    "$B/bin/llama-completion" -m "$M" -ngl 0 -t "$CT" --poll 0 -c 1024 -no-cnv -f "$P" -n "$N" --temp 0 > "$O/$1.out" 2> "$O/$1.log"
}

llama plain
rm -f "$O/port"
"$B/bin/llama-dark-pouw-worker" --model "$M" --port-file "$O/port" --once --mode stream --threads "$WT" 2> "$O/worker.log" &
echo $! > "$O/worker.pid"
i=0
while [ ! -s "$O/port" ]; do
    i=$((i + 1))
    [ $i -lt 600 ] || { cat "$O/worker.log"; echo "worker did not start"; exit 1; }
    python3 -c 'import time; time.sleep(0.1)'
done
rc=0
LLAMA_MUL_MAT_HOOK_LIB="$HOOK" DPW_UNMASK=stream DPW_STATS="$O/split.json" DPW_WORKER_ENDPOINT="127.0.0.1:$(cat "$O/port")" llama split || rc=$?
wait "$(cat "$O/worker.pid")" || true
rm -f "$O/worker.pid"

# the answer is what follows the echoed prompt (whose last, empty line is not echoed)
L=$(wc -l < "$P" | tr -d " ")
echo "unhooked: $(tail -n +$L "$O/plain.out" | tr '\n' ' ' | cut -c1-240)"
echo "split:    $(tail -n +$L "$O/split.out" | tr '\n' ' ' | cut -c1-240)"
[ $rc -eq 0 ] || { tail -20 "$O/split.log"; exit 1; }
cmp "$O/plain.out" "$O/split.out" || { echo "split tokens differ from the unhooked run"; exit 1; }
echo "unhooked: $(grep -hE 'prompt eval time|eval time' "$O/plain.log" | sed 's/.*print: *//' | tr '\n' ';')"
echo "split:    $(grep -hE 'prompt eval time|eval time' "$O/split.log" | sed 's/.*print: *//' | tr '\n' ';')"

python3 - "$O/split.json" "$O/split.log" <<'PY'
import json, re, sys
d = json.load(open(sys.argv[1]))
s, w = d["stream"], d["split"]
g = list(w["groups"].values())
layers = len({k.split(".")[1] for k in w["groups"]})
assert s["params"]["production"] and s["settlements"] > 0 and s["settlement_failures"] == 0, s
assert w["aborted"] is None, w["aborted"]
per_pass = sum(x["ms"]["roundtrip"] for x in g) / g[0]["queries"]
wait = sum(x["ms"]["miner_wait"] for x in g) / g[0]["queries"]
pack = sum(x["ms"]["miner_pack"] for x in g) / g[0]["queries"]
runs = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) runs", open(sys.argv[2]).read())
token_ms = float(runs.group(1)) / int(runs.group(2)) if runs and int(runs.group(2)) else 0.0
print(f"[ok] production stream, ring degree {s['params']['ring_n']}: {d['calls']} routed matmuls in {len(g)} sibling groups over {layers} layers, "
      f"{g[0]['queries']} queries per group, K-chunks (max) {s['chunks_max']}, {s['sessions']} sessions, {s['settlements']} settlements, "
      f"rel. error {d['rel_err_mean']:.4f} mean / {d['rel_err_max']:.4f} max")
print(f"     one pass {per_pass / 1e3:.2f} s of round trips = {per_pass / layers:.0f} ms per layer, of which waiting for the miner "
      f"{wait / layers:.0f} ms per layer (one pack of the layer takes {pack / layers:.0f} ms); decode {token_ms / 1e3:.2f} s per token = "
      f"{1e3 / token_ms if token_ms else 0.0:.3f} tokens/s; client sketch build {s['ms']['sketch_build'] / 1e3:.0f} s")
PY
echo "split Q&A PASS ($B): $(basename "$P"), prompt $(grep -hoE 'prompt eval time = +[0-9.]+ ms / +[0-9]+ tokens' "$O/split.log" | grep -oE '[0-9]+ tokens$')"
