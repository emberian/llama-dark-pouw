# llama-dark-pouw

[![License](https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square)](LICENSE)

Fork of PrismML's [`llama.cpp`](https://github.com/PrismML-Eng/llama.cpp) (`prism` line, published on [`emberian/llama-dark-pouw`](https://github.com/emberian/llama-dark-pouw/tree/dark-pouw)) adding **Dark-PoUW** encrypted proof-of-useful-work inference over ternary (`PTQ1_0`) weights. Untrusted GPU workers evaluate masked linear projections without seeing activations, and every product settles against registered weights before decryption on **Apple Silicon Metal**, **Linux Mesa RADV Vulkan**, and **CPU (AVX-VNNI / AArch64 NEON)**, bit-exact with [`hfhss`](https://github.com/emberian/hfhss).

- **Architecture, protocol details & full tables:** [`DARK_POUW_ARCHITECTURE.md`](DARK_POUW_ARCHITECTURE.md)
- **Hook & kernel sources:** [`tools/dark-pouw/`](tools/dark-pouw/)

Both `Compact-MLWE` and `LPN-PoUW` support **`Standard128`** (`DPW_SECURITY=128`, default here) and **`Everyday80`** (`DPW_SECURITY=80`, opt-in).

## Constructions

### Split Client and Untrusted GPU Worker (`llama-dark-pouw-worker`, `DPW_WORKER_ENDPOINT`)
`llama-dark-pouw-worker` holds only the public `PTQ1_0` GGUF weights on Metal or Vulkan and answers over one persistent binary TCP connection. With `DPW_WORKER_ENDPOINT=host:port` the hooked `llama-completion` keeps embeddings, norms, attention, KV cache, SwiGLU, the output head and all keys, and sends routed matmuls to the worker as ciphertexts. Three schemes run split: `DPW_UNMASK=stream`, `DPW_UNMASK=rlwe` and `DPW_SCHEME=lpn`. Each generates the same greedy tokens as in one process, including with a Metal client and a Vulkan worker across a LAN, and a bit flipped by the worker aborts the client before it decrypts.

### Zero-Custodian StreamReinsPIRe (`DPW_UNMASK=stream`, `stream-reinspire.{h,cpp}`)
One session key per row (`Everyday80` `n = 2048`, 54 KiB, the default for this mode; `DPW_SECURITY=128` for `Standard128`, 108 KiB), no hint stored by the worker, and an answer of packed `b*` alone, which the client checks with a private sketch before reading its secret. The worker computes the key-dependent part ahead of the queries. The matmul and the packing blocks run on the GPU (Metal and Vulkan; a Vulkan device counts a block when two runs agree, because one RADV iGPU returned a wrong one about once in 10000), the public Horner chains on the CPU; sessions waiting for the same weights are packed in one pass. Queries are native mod `q`, as in the `hfhss` Rust module, whose Lean states completeness and soundness of this direct relation; the C++ port is not itself verified.

### Dead-Drop Result Board (`llama-dark-pouw-worker --dead-drop`, `dead-drop.{h,cpp}`)
Finished jobs leave AEAD-sealed outputs in fixed 4 KiB or 16 KiB slots of an epoch; a client picks its slot up later with one StreamReinsPIRe query (60.8 KiB up and 54 KiB of `b*` for 1024 slots of 16 KiB at `Everyday80`) without telling the board holder which slot. Before reading its secret the client requires either byte-equal answers from two mirrors (sound if one is honest) or, when it holds the board, a secret sketch. A single mirror with neither is refused.

### GPU-Resident Exact `M31` `LPN-PoUW` (`DPW_SCHEME=lpn` / `--scheme lpn`)
Multiplies signed 8-bit activations against registered `PTQ1_0` weights directly over `GF(2^31 - 1)` with zero lattice rounding, zero multi-plane CRT lift, and no honest-call rekey schedule:
- **End-to-end GPU pipeline (`dark-pouw.metal`, `lpn_*.comp`):** Keeps `L^T`, `L^T W`, `Wprobe`, and packed `PTQ1_0` weights resident in VRAM for GPU mask expansion, decoded-shared-memory sparse-parity correction, slab prep, tiled 3-limb `GL(128, M31)` mining, and rank-128 exact denoise. All 25 Vulkan SPIR-V variants (`dot4` Vulkan 1.3 + scalar Vulkan 1.2/1.3) pass `spirv-val` with **0 ACO VGPR spills** on RDNA3.5 and chunked dispatch preventing AMDGPU TDR timeouts, matching CPU `mine_lpn_cpu` bit-for-bit across Metal, MoltenVK, and AMD Radeon Strix Halo RADV.
- **Sibling CPU/GPU overlap (`DPW_OVERLAP=1`) & hint footprint:** Pipelines consecutive projections sharing an input (`attn_qkv`+`attn_gate`, `ffn_gate`+`ffn_up`) via `gpu_lpn_solve_and_denoise_begin`/`_end` on Vulkan (`tools/dark-pouw/test-lpn-overlap-parity.sh` verifies bit-exact parity with `DPW_OVERLAP=0`). Pair-coheld settlement gives `< 2^-123` false-accept, and total 401-weight 27B hint cache is **`15.82 GiB`** (vs `59.3 GiB` for 3-custodian `Standard128` MLWE).

### Multi-Plane `Compact-MLWE` (`DPW_SCHEME=mlwe`, default)
Per-weight 2-bit packed ternary keys, parallel 3-custodian encryption noise sampling, deterministic Cauchy–Schwarz/Hölder activation bounds (Bernstein tails strictly on i.i.d. LWE noise), GPU-native compact `int16` hints, `DPW_OVERLAP=1` sibling CPU/GPU pipelining, branchless aligned rolled-Keccak ticket mining (`dpw_mine.comp` / `dark-pouw.metal`), multi-scale `block_admissible` structural rank checks (`128×128 >= 127`, all 12 off-diagonal `32×32 >= 24`, multi-scale Kronecker `16×16 >= 12`), and pre-decrypt GPU `dpw_lift` + zero-spill `dpw_settle_probe` (`p61 × M61` `<= 2^-180` under `Standard128`; 2-probe `p61` `<= 2^-121.9` under `Everyday80` with automatic `M61` fallback).

### Zero-Custodian RLWE (`DPW_UNMASK=rlwe`, `zero-custodian.{h,cpp}`)
Routes hooked `PTQ1_0` projections through a zero-custodian RLWE pipeline inside the `DPW_OVERLAP` group structure: one `zc_session` and one `CT_S` upload per sibling group shared across every member and `K`-chunk (`precompute_pad`/`apply_pad` split, generic across `K ∈ {5120, 6144, 10240, 17408}` and `N <= 248,320`), compact `5 * D` B/col signed-digit streaming hints under the `DPW_ZC_EXPAND_MB` LRU budget, and **`ClientSettledSketch`** (`TAU = 17`, `A_c V_W_Q5 == V_H mod Q5`, **`~0.12 ms` (`< 0.2 ms`)** thin settle at `K = 5120`, structurally counted `sk_reads == settlements / 2`). Verified end-to-end on 27B layer 0 (`tools/dark-pouw/test-rlwe-e2e.sh`: 70 calls, 14 sibling groups, 3,136 settlements, exact greedy token match against plain and MLWE).

### Miner-Blind Remote TCP Custodians (`DPW_CUSTODIAN_ENDPOINTS`, `DPD2` & `DPW_NONLIN=1`)
`DPW_CUSTODIAN_ENDPOINTS=h0:p0,h1:p1,h2:p2` with `DPW_CUSTODIAN_PSK_FILE` moves Compact-MLWE keygen (`GEN`), `(A S_p) mod Q` prep (`PREP`), weight registration (`WEIGHT`), and `DEC`+`ZRL` 3PC joint rounding across three remote custodian processes over `DPD2` encrypted/authenticated TCP frames (`dark-custodian-channel.{h,cpp}`, `dark-nonlin-client.cpp`). The hook holds an empty key struct, custodians verify the settlement digest before decrypting, and outputs either fold one `F_p61` share at a time or remain sealed at custodians by `out_id` (`llama-dark-pouw-test-custodian-tcp` and `tools/dark-pouw/test-miner-blind-e2e.sh` verify bit-exact parity with in-process 3PC). With `DPW_NONLIN=1`, sealed `RMS_NORM`, `SILU`, `SWIGLU`, and `SOFT_MAX` execute across three `dark_custodiand` processes over `DNL2`/`MAC2` frames.

## Measured Benchmarks

All figures below come from `Ternary-Bonsai-2.5-27B` and `Ternary-Bonsai-2-2B` runs recorded in [`DARK_POUW_ARCHITECTURE.md`](DARK_POUW_ARCHITECTURE.md).

| Workload & Hardware | Scheme / Profile | Measured Result | Verification / Notes |
| --- | --- | ---: | ---: |
| RX 6750 XT `ffn_gate` (`5120×17408`, `T=2048`) | MLWE Vulkan `dpw_mine` | **`61.87 ms` (`11.80 TOPS`)** | Stock `ggml` Vulkan: `66.26 ms` (`ffn_down` `62.80 ms` / `11.63 TOPS`) |
| RX 6750 XT 64-layer Bonsai-27B MTP (`DPW_SETTLE=1`) | `Standard128` (6pl, `D=2560`) | **`13.19 s/tok`** (`2.08×`) | `3,627/3,627` tiles & settlements pass (`68.4%` MTP, `0.800%` `rel_err`) |
| RTX 3090 Ti + 9950X3D 64-layer MTP (`-t 1 DPW_THREADS=16`) | `Everyday80` (`L=16`, `DPW_SETTLE=1`) | **`5.17 s/tok`** (`1.93×` vs `-t 16`) | Exact greedy match · all tiles & settlements pass |
| Strix Halo RDNA3.5 (Mesa 26.0.8) `LPN` (`5120×17408`) | `Standard128`, `T=64/128/256/512` | **`76.6 / 148.8 / 310.0 / 601.9 ms`** | `0` ACO VGPR spills · zero TDR · denoise `17.0–46.2 ms` · bit-exact |
| Strix Halo RDNA3.5 (Mesa 26.0.8) `MLWE` (`5120×17408`) | `Standard128` 6pl, `T=64/128/256/512` | **`32.1 / 18.8 / 31.3 / 57.8 ms/pl`** | `192.4 / 113.1 / 187.9 / 346.7 ms` 6pl · stock `ggml` `14.7–38.9 ms` |
| Apple M2 Max Metal `LPN` (`5120×17408`, `T=16 / 512 / 2048`) | `Standard128` | **`27.6 / 694.3 / 2,762 ms`** | `6.60× / 1.85× / 1.83×` faster GPU mine than 6pl MLWE · mask `28.9 / 325 / 1,295 ms` |
| Apple M2 Max Metal 64-layer Bonsai-27B MTP | `Everyday80` (`L=16`, 5pl, `100%` cached) | **`351.51 ms/call`** | `2,416/2,416` pass · `1.848%` `rel_err` · `11.65 GiB/custodian` |
| Apple M2 Max `DPW_UNMASK=rlwe` (`K=5120`, 27B layer 0) | Zero-custodian RLWE + `ClientSettledSketch` | **`~0.12 ms`** (`< 0.2 ms`) thin settle | `70` calls / `14` groups / `3,136` settlements · exact greedy match |
| Apple M2 Max, two processes, 27B layer 0, `DPW_UNMASK=stream` `Everyday80` | Metal worker + CPU client | **`5.2 s` per pass** · `13.9 MiB` `b*` down | Exact greedy match · `140` settlements · rel. error `0.026` |
| Same, `Standard128` | `n = 4096` | **`38 s` per pass** · `29.1 MiB` down | Exact greedy match · `224` settlements · rel. error `0.037` |
| Radeon 890M, two processes, 27B layer 0, `Everyday80` | RADV worker, GPU packing (CPU packing: `26-28 s`) | **`15.9 s` per pass** | Exact greedy match · a block counts when two runs agree (one run: `11.4-12.2 s`) |
| Same, `Standard128` (CPU packing: `137 s`) | `n = 4096` | **`94.5 s` per pass** | `224` settlements · same (one run: `69 s`) |
| Radeon 890M, two processes, all 24 layers of Bonsai-2-2B (429 MB), question answering | RADV worker, GPU packing, `Everyday80` | **`116 s` per token** (`0.009` tokens/s) | `The capital of France is Paris.` · exact greedy tokens of the unhooked run (43 tokens/s) · `1998` settlements · `6.2 s` per layer per pass |
| Same, second question | | **`116 s` per token** (`0.009` tokens/s) | `There are **six** r's in strawberry.` (the model's own count) · exact greedy tokens of the unhooked run · `3330` settlements · `5.5 s` per layer per pass |
| Apple M2 Max, same, all 24 layers of Bonsai-2-2B | Metal worker | **`36 s` per token** (`0.028` tokens/s) | Exact greedy match (`The capital of France is Paris.`) · `1998` settlements · `115 s` client sketch build |
| Dead-drop pickup, 1024 x 16 KiB, M2 Max | `Everyday80` / `Standard128` | **`~30 ms` / `~57 ms`** server | `60.8` / `114.8 KiB` up · `54 KiB` `b*` · tampered mirror refused, `sk_reads = 0` |
| Apple M2 Max client, RDNA3.5 worker, Wi-Fi LAN, `Everyday80` | `3.3 MiB` up / `13.9 MiB` down | `~29 s` per pass | Exact greedy match |
| Apple M2 Max 27B GGUF `DPW_SCHEME=lpn DPW_NONLIN=1` | Sealed LPN + 3-proc nonlin | **`3,068,928` MAC-auth elems** | Exact greedy match · `0` rekeys · SiLU `max_abs_err = 0.000090` |

## Run Locally

```sh
# 1. Build with Metal (macOS) or Vulkan (Linux: -DGGML_VULKAN=ON, needs glslc)
cmake -B build -DGGML_METAL=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j8

# 2. Verify CPU/GPU LPN-PoUW, Compact-MLWE, zero-custodian RLWE, and remote DPD2 TCP custodians
build/bin/llama-dark-pouw-test --lpn-gpu && build/bin/llama-dark-pouw-test-zc && build/bin/llama-dark-pouw-test-stream && build/bin/llama-dark-pouw-test-dead-drop-pir && build/bin/llama-dark-pouw-test-custodian-tcp

# 3. Run zero-download synthetic LPN benchmark (--security 128 or 80)
build/bin/llama-dark-pouw-bench --scheme lpn --synthetic 5120x17408,17408x5120,5120x34816 --security 128 -T 16,64 --no-cpu
```

Split client and worker:

```sh
build/bin/llama-dark-pouw-worker --model model.gguf --host 127.0.0.1 --port 7878 &
LLAMA_MUL_MAT_HOOK_LIB=$PWD/build/bin/libdark-pouw-hook.so DPW_UNMASK=stream DPW_WORKER_ENDPOINT=127.0.0.1:7878 DPW_LAYERS=0 \
    build/bin/llama-completion -m model.gguf -ngl 0 --poll 0 -p "The sky is blue because" -n 6 --temp 0 -no-cnv
tools/dark-pouw/test-split-worker-e2e.sh build model.gguf   # parity and tamper tests for all three split schemes
tools/dark-pouw/test-dead-drop-pir.sh build                  # two board mirrors, later pickup, tamper refusal
```

The link is neither authenticated nor encrypted: keep the worker on loopback or a private network, or forward it over SSH.

When loading `libdark-pouw-hook` against a GGUF model, pass `-t 1` with `DPW_THREADS=<cores>` so `ggml` worker threads do not spin-wait against the hook's thread pool. Additional end-to-end scripts: `tools/dark-pouw/test-rlwe-e2e.sh`, `tools/dark-pouw/test-miner-blind-e2e.sh`, and `tools/dark-pouw/test-lpn-overlap-parity.sh`.

## Directory Map (`tools/dark-pouw/`)

| Path | Role |
| --- | --- |
| `dark-pouw.{h,cpp}`, `dark-pouw-hook.cpp` | Core `Compact-MLWE` / `LPN-PoUW` protocol, `libdark-pouw-hook` (`DPW_SCHEME`, `DPW_UNMASK`, `DPW_OVERLAP`) |
| `stream-reinspire.{h,cpp}` | StreamReinsPIRe sessions, packing, and the client's pre-decrypt sketch |
| `stream-gpu.{h,cpp}`, `stream_*.comp`, `dark-pouw-stream.metal` | GPU packing blocks and mod-`q` scan |
| `dead-drop.{h,cpp}` | Result board, record sealing, and PIR pickup |
| `dpw-split.{h,cpp}`, `dark-pouw-worker.cpp` | Wire protocol, miner service (in process or as `llama-dark-pouw-worker`), GPU limb scan |
| `zero-custodian.{h,cpp}` | Zero-custodian RLWE sessions, `K`-chunked layers, streaming hints, and `< 0.2 ms` `ClientSettledSketch` |
| `dark-custodian-channel.{h,cpp}`, `dark-nonlin-client.{h,cpp}` | Remote `DPD2` TCP custodian transport and `DPW_NONLIN=1` `DNL2`/`MAC2` client |
| `dark-pouw-metal.mm`, `dark-pouw.metal`, `dark-pouw-vulkan.cpp`, `*.comp` | Apple Silicon Metal and Vulkan (`dot4` + scalar) kernels for MLWE and LPN |
| `dark-pouw-bench.cpp`, `test-*.cpp`, `test-*.sh` | Synthetic/GGUF benchmarks, bit-exact GPU/CPU parity suites, and end-to-end scripts |

## Assumptions & Scope

- **Custodian separation & transport:** By default (`DPW_CUSTODIAN_ENDPOINTS` unset), the three linear custodian roles run inside `libdark-pouw-hook`. Setting `DPW_CUSTODIAN_ENDPOINTS` moves Compact-MLWE keygen/hints/decryption (`DPD2`) off-process over a custom TurboSHAKE256 PSK channel (`dark-custodian-channel`, no external review; currently exercised against the 3-process stub custodians in `test-custodian-tcp` / `test-miner-blind-e2e.sh`, while `hfhss`'s `dark_custodiand` uses Unix sockets / X25519+AES-GCM-SIV). `DPW_SCHEME=lpn` and `DPW_UNMASK=rlwe` refuse `DPW_CUSTODIAN_ENDPOINTS`.
- **Split worker:** the worker sees public weights, ciphertexts and session keys only. `DPW_UNMASK=stream` and `rlwe` use no custodians; the transport adds no authentication, and all integrity comes from the client's settlement. Without `DPW_WORKER_ENDPOINT`, `rlwe` and `lpn` run their miner inside the client process, and `stream` runs the same miner service in process.
- **Routed vs. local tensors:** `libdark-pouw-hook` intercepts `PTQ1_0` linear projections (`blk.*`, `blk.64.nextn.eh_proj`, `output.weight`); F32 SSM/norm tensors run locally in the clear unless delegated via `DPW_NONLIN=1`.
- **Hardware & scheme trade-offs:** On Apple M2 Max Metal, GPU-resident single-plane `LPN` beats 6-plane `MLWE` across `T = 16..2048`. On Strix Halo RDNA3.5 (`5120×17408`), single-plane `LPN` beats 6-plane `Standard128` `MLWE` on GPU mine at `T = 64` (`2.51×`) and combined mine+denoise through `T = 256` (`3.75×` smaller hint cache), while 6-plane `MLWE` has higher raw `dot4` mine throughput at `T >= 128`.
- **Remotes:** `origin` points to upstream PrismML `llama.cpp`; Dark-PoUW commits publish exclusively to remote `ember` branch `dark-pouw`.

## Sibling Repositories

| Repository | Role | Live Page |
| --- | --- | --- |
| [**`dreggference`**](https://github.com/emberian/dreggference) | Solana SBF confidential AI inference channels (DRGCHN01) & PTJ1 single-column fraud court | [Explorer](https://emberian.github.io/dreggference/) |
| [**`hfhss`**](https://github.com/emberian/hfhss) | `StreamReinsPIRe-PTQ1`, `Dark-PoUW` / `LPN-PoUW`, `Ext2` 3PC, VDPF splines, `C127` GLU, and `ErasureReceipt`s | [Live Verifier](https://emberian.github.io/hfhss/) |
| **`llama-dark-pouw`** *(this repo)* | Metal & Vulkan GPU miner/runtime for `PTQ1_0` Matrix-LWE, `LPN-PoUW`, and zero-custodian RLWE over 27B ternary models | — |
| [**`dsig-v2`**](https://github.com/emberian/dsig-v2) | Native `Circle-P256`, `GF(2^64)` binary spine, `WRegion`/Law #1 coprocessors, `Radix8-Ajtai`/`TTRP-PikkuFold`, and Shielded Dark FBA | [Overview](https://emberian.github.io/dsig-v2/) |
| [**`panzk`**](https://github.com/emberian/panzk) | Pancake semantic zkVM, `Circle-P256` + `GF(2^64)` passkeys, `zkTLS` receipts, and zero-copy parsers | [Overview](https://emberian.github.io/panzk/) |
| [**`qsag`**](https://github.com/emberian/qsag) | Native `sol_keccak256` Solana PQ treasury, `Cut-the-Hash` signing, Beam `Hem` / `QSAGIVC2`, and 19-chain migration | [Overview](https://emberian.github.io/qsag/) |
| [**`keygate`**](https://github.com/emberian/keygate) | Non-possession credential broker, policy-gated Solana & channel signing, and PQ output guardrails | — |
| [**`zkml-research`**](https://github.com/emberian/zkml-research) | Open research notes, measurements, and verdicts on verifiable ML and encrypted inference | [Index](https://emberian.github.io/zkml-research/) |
| [**`aikwua`**](https://github.com/emberian/aikwua) | Survey and hiding PQ telemetry-chain proof demo for verifying AI datacenter compute | — |

## License

MIT ([`LICENSE`](LICENSE)), matching upstream `llama.cpp`.

---

Everything below is the upstream PrismML `llama.cpp` README.

# llama.cpp

> [!IMPORTANT]
> **This is the PrismML fork of llama.cpp**, the main line behind the [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) models (branch `prism`, developed as `prism-v7`). It tracks current mainline llama.cpp and adds the fork's low-bit formats and runtime features on top.
>
> **New here? Start with the [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) repo.** It downloads the right models and the correct prebuilt binaries for your hardware/backend automatically.
>
> **Which ternary model file to use:**
>
> - `*-PQ2_0.gguf` (fork group-128, ggml id 142): preferred on Metal, CUDA, HIP and CPU. About 6% smaller than group-64.
> - `*-Q2_0_g64.gguf` / 27B `*-Q2_g64.gguf` (official group-64, ggml id 42): runs on every backend here AND on mainline llama.cpp. If unsure, use this. Newer model releases name this file plain `*-Q2_0.gguf`.
> - `*-Q2_0.gguf` on OLDER model repos is the **deprecated legacy format** (group 128 stored as id 42). It does not load on these builds; the error tells you which file to get instead. If you must run it, use the frozen [`prism-v5`](https://github.com/PrismML-Eng/llama.cpp/tree/prism-v5) line and its final release [`prism-b9601`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b9601-68faa14).
>
> **Speculative decoding (dspark)** is supported via mainline's draft-dspark plus fork patches. Drafters published for older model releases need a one-time conversion with `gguf-dspark-to-dflash` (see [SPECULATIVE.md](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/SPECULATIVE.md) in Bonsai-demo); newer releases ship ready-to-use drafters.
>
> Do NOT build from `prism-v6` (stale mid-migration snapshot) and do NOT mix this fork's `ggml-*` libraries with a stock llama.cpp build.

---

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
