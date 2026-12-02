> [!NOTE]
> **This is `llama-dark-pouw`** (branch **`dark-pouw`** on [`emberian/llama-dark-pouw`](https://github.com/emberian/llama-dark-pouw/tree/dark-pouw), forked from the PrismML `llama.cpp` `prism` line). It adds **Dark-PoUW**: encrypted proof-of-useful-work inference where untrusted GPU miners execute real `PTQ1_0` ternary model matmuls over masked activations without ever seeing the prompt, verified before decryption on **Apple Silicon Metal**, **Linux Mesa RADV Vulkan**, and **CPU (AVX-VNNI / AArch64 NEON)**.
>
> **What ships in `tools/dark-pouw/` (bit-exact with [`emberian/hfhss`](https://github.com/emberian/hfhss)):**
> - **Single-plane exact `M31` `LPN-PoUW` (`--scheme lpn` / `DPW_SCHEME=lpn`)**: Multiplies signed 8-bit activations against registered `PTQ1_0` weights over `GF(2^31 - 1)` with GPU-resident mask expansion, decoded-shared-memory sparse-parity correction, GPU slab preparation, tiled 3-limb `GL(128, M31)` mining, and GPU rank-128 denoise (zero lattice rounding, zero 5/6-plane CRT lift, zero sample-count rekey schedule on honest calls), pair-coheld pre-unmask settlement (`< 2^-123`), sibling-projection CPU/GPU pipeline overlap (`DPW_OVERLAP=1`, bit-exact against serial `DPW_OVERLAP=0` via `tools/dark-pouw/test-lpn-overlap-parity.sh`; the Vulkan driver leaves the chunked solve in flight with `gpu_lpn_solve_and_denoise_begin`/`_end`), and `15.82 GiB` total hint cache across all `401/401` Bonsai-27B weights (vs `59.3 GiB` for 3-custodian `Standard128` MLWE). CPU, Metal, and Vulkan (scalar + packed-dot; all 25 SPIR-V shaders `spirv-val` clean, zero ACO VGPR spills on RDNA3.5, chunked against AMDGPU TDR, and live-verified bit-exact on Metal, MoltenVK, and AMD Radeon Strix Halo RADV RDNA3.5) match the Rust `mine_lpn_cpu` reference bit-for-bit.
> - **Multi-plane Compact-MLWE (`--scheme mlwe` default, `Standard128` default / `Everyday80` opt-in)**: Per-weight 2-bit packed ternary keys, parallel 3-custodian encryption noise sampling, deterministic Cauchy-Schwarz/Holder activation bounds (sub-Gaussian Bernstein tails strictly on i.i.d. LWE noise), GPU-native compact `int16` hints, sibling-projection CPU/GPU pipeline overlap (`DPW_OVERLAP=1`), branchless aligned rolled-Keccak ticket mining (`dpw_mine.comp` / `dark-pouw.metal`), multi-scale `block_admissible` structural rank checks (`full >= 127`, all 12 off-diagonal `32x32 >= 24`, multi-scale Kronecker `16x16 >= 12`), and pre-decrypt GPU `dpw_lift` + branchless lazily-reduced zero-spill `dpw_settle_probe` (`p61 x M61` `<= 2^-180` under `Standard128`; 2-probe `p61` `<= 2^-121.9` under `Everyday80` with auto `M61` fallback).
> - **Sealed 3-custodian nonlinear layers (`DPW_NONLIN=1`, `dark-nonlin-client.cpp`)**: Lifts settled shares into additive `Fp61` shares and routes `RMS_NORM`, `SILU`, `SWIGLU`, and `SOFT_MAX` across three separate `dark_custodiand` OS processes over `DNL2` / `MAC2` authenticated frames without reconstructing cleartext activations at the client.
>
> **Measured Metal & Vulkan Benchmarks (`Ternary-Bonsai-2.5-27B`, [`DARK_POUW_ARCHITECTURE.md`](DARK_POUW_ARCHITECTURE.md)):**
>
> | Workload & Hardware | Scheme / Profile | Measured Result | Verification / Notes |
> | --- | --- | ---: | --- |
> | **RADV RX 6750 XT single-plane `ffn_gate` (`5120x17408`, `T=2048`)** | MLWE Vulkan `dpw_mine` | **`61.87 ms` (`11.80 TOPS`)** | Faster than stock `ggml` Vulkan (`66.26 ms`); `ffn_down` `62.80 ms` (`11.63 TOPS`) |
> | **RADV RX 6750 XT full 64-layer Bonsai-27B MTP (`DPW_SETTLE=1`)** | `Standard128` (6pl, `D=2560`) | **`13.19 s/tok`** (`2.08x` vs `27.44 s`) | `3,627/3,627` tiles & pre-decrypt settlements pass (`68.4%` MTP, `0.800%` mean `rel_err`) |
> | **RADV RX 6750 XT Layer-0 `T=4` MTP (`DPW_VERIFY_TILES=1 DPW_SETTLE=1`)** | `Std128` / `Ev80 L=16` / `Ev80 L=1` | **`77.13` / `63.82` / `59.12 ms`** | Settle `13.83` / `9.01` / `9.53 ms` per call; bit-exact vs CPU |
> | **AMD Radeon Strix Halo (RADV RDNA3.5, Mesa 26.0.8) `LPN` (`5120x17408`)** | `Standard128`, `T=64/128/256/512` | **`76.6` / `148.8` / `310.0` / `601.9 ms`** | `0` ACO VGPR spills, zero TDR, bit-exact vs CPU; denoise `17.0` / `32.4` / `38.9` / `46.2 ms`, GPU mask `125.4` / `218.8` / `381.4` / `737.9 ms` (`5120x1280`: `27.2` / `43.3` / `47.9` / `56.7 ms`) |
> | **AMD Radeon Strix Halo (RADV RDNA3.5, Mesa 26.0.8) `MLWE` (`5120x17408`)** | `Standard128` 6pl, `T=64/128/256/512` | **`32.1` / `18.8` / `31.3` / `57.8 ms/pl`** | `192.4` / `113.1` / `187.9` / `346.7 ms` 6-plane mine; GPU denoise `18.9` / `30.8` / `36.7` / `39.3 ms/pl`; stock `ggml` Vulkan `14.7` / `31.6` / `28.4` / `38.9 ms` |
> | **Apple M2 Max Metal `LPN` vs `MLWE` (`T=16`, `Standard128`)** | `5120x17408` / `17408x5120` / `5120x34816` | **`27.6` / `33.5` / `53.6 ms`** | **`6.60x`** / **`9.11x`** / **`6.52x`** faster GPU mine than 6-plane MLWE; GPU mask `28.9` / `31.2` / `56.6 ms` (`11x-12x` vs CPU) |
> | **Apple M2 Max Metal `LPN` vs `MLWE` (`T=512`, `Standard128`)** | `5120x17408` / `17408x5120` / `5120x34816` | **`694.3` / `703.2` / `1385.7 ms`** | **`1.85x`** / **`2.08x`** / **`1.85x`** faster GPU mine than 6-plane MLWE; GPU mask `325` / `326` / `603 ms` (`26x-58x` vs CPU), denoise `55` / `56` / `109 ms` (`32x-34x`) |
> | **Apple M2 Max Metal `LPN` (`T=2048`, `Standard128`)** | `5120x17408` / `17408x5120` / `5120x34816` | **`2762` / `2860` / `5535 ms`** | **`1.83x`** faster than 6-plane MLWE (`5050 ms` on `5120x17408`); GPU mask `1.30` / `1.50` / `2.60 s`, rank-128 denoise `83` / `63` / `165 ms` |
> | **Apple M2 Max Metal full 64-layer Bonsai-27B MTP (`DPW_SETTLE=1`)** | `Everyday80` (`L=16`, 5pl, `D=1472`) | **`351.51 ms/call`** (`100%` cached) | `2,416/2,416` pass, `1.848%` mean `rel_err`, `401/401` weights in `11.37 GiB/custodian` |
> | **Apple M2 Max real 27B GGUF `DPW_SCHEME=lpn DPW_NONLIN=1`** | Sealed LPN + 3-proc nonlin | **`3,068,928` MAC-auth elems** | Exact greedy token match (`xml`), `0` rekeys; SiLU test `128` outputs `max_abs_err = 0.000090` |
>
> **Build & Verify in 3 Commands:**
> ```sh
> # 1. Build with Metal (macOS) or Vulkan (Linux: -DGGML_VULKAN=ON, needs glslc)
> cmake -B build -DGGML_METAL=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j8
>
> # 2. Run bit-exact CPU/GPU LPN-PoUW & Compact-MLWE verification + negative tamper tests
> build/bin/llama-dark-pouw-test --lpn-gpu
>
> # 3. Run zero-download synthetic LPN vs MLWE benchmark (128-bit or --security 80)
> build/bin/llama-dark-pouw-bench --scheme lpn --synthetic 5120x17408,17408x5120,5120x34816 --security 128 -T 16,64 --no-cpu
> ```
>
> **Honest Scope & Threat-Model Boundaries:**
> - **In-process linear custodians vs separate nonlinear daemons:** In `libdark-pouw-hook`, the 3 linear custodian roles currently execute inside the hook process, while `DPW_NONLIN=1` launches 3 separate `dark_custodiand` OS processes. Multi-host custodian separation lives in [`dreggference`](https://github.com/emberian/dreggference) (`dreggference-node`).
> - **Profile & scaling trade-offs:** `Standard128` (`>= 149.5b` cl / `>= 134.8b` qu MLWE; `>= 178.2b` ISD LPN) is the default; `Everyday80` (`>= 88.8b` cl / `>= 80.2b` qu MLWE; `>= 127.8b` ISD LPN) is explicit opt-in (`DPW_SECURITY=80`). On Apple M2 Max Metal, GPU-resident single-plane `LPN` outperforms 6-plane `MLWE` across `T = 16..2048`. On AMD Radeon Strix Halo (RADV RDNA3.5, Mesa 26.0.8) at `5120x17408`, single-plane `LPN` beats 6-plane `Standard128` `MLWE` on GPU mine at `T = 64` (`2.51x`) and combined mine+denoise through `T = 256` (`5.1x-6.7x` faster GPU denoise, `3.75x` smaller hint cache), while 6-plane `MLWE` has higher raw `dot4` mine throughput at `T >= 128` (`DARK_POUW_ARCHITECTURE.md`).
> - **Push hygiene:** This fork tracks upstream `llama.cpp` on `origin` and publishes Dark-PoUW exclusively on remote `ember` branch `dark-pouw`.
>
> **Constellation:**
> [`dreggference`](https://github.com/emberian/dreggference) ([Explorer](https://emberian.github.io/dreggference/)) |
> [`hfhss`](https://github.com/emberian/hfhss) ([Live Verifier](https://emberian.github.io/hfhss/)) |
> **`llama-dark-pouw`** |
> [`dsig-v2`](https://github.com/emberian/dsig-v2) ([Overview](https://emberian.github.io/dsig-v2/)) |
> [`panzk`](https://github.com/emberian/panzk) ([Overview](https://emberian.github.io/panzk/)) |
> [`qsag`](https://github.com/emberian/qsag) ([Overview](https://emberian.github.io/qsag/)) |
> [`keygate`](https://github.com/emberian/keygate)
>
> Everything below is the upstream README.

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
