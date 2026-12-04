# Dark-PoUW over PTQ1_0 with exact M31 LPN and Compact-MLWE

This tree adds an opt-in Dark-PoUW path to `llama.cpp` for ternary (`PTQ1_0`) weights:

- `tools/dark-pouw/` contains both masking schemes, CPU and GPU miners, verification tests, the benchmark and the inference hook.
- `include/llama.h`, `src/llama.cpp`, `src/llama-graph.cpp`: `llama_set_mul_mat_hook()` and the `LLAMA_MUL_MAT_HOOK_LIB` loader (57 lines). Without the hook nothing changes.

Build with:
- Metal (macOS Apple Silicon): `cmake -B build -DGGML_METAL=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j8`
- Vulkan (Linux Mesa RADV / macOS MoltenVK): `cmake -B build -DGGML_VULKAN=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j16` (`dark-pouw-vulkan.cpp`, `dpw_mine.comp`, `dpw_lift.comp`, `dpw_settle_probe.comp`, `lpn_pouw.comp`, `lpn_m31_gemm.comp`, `lpn_slab_gemm.comp`, `lpn_sparse_add.comp`, `lpn_probe_dots.comp`, `lpn_sparse_corr.comp`, `lpn_denoise_ops.comp`; needs `glslc`).

## Single-plane exact LPN

Select `DPW_SCHEME=lpn` for the inference hook or `--scheme lpn` for the benchmark. Both default to `mlwe`. The LPN path multiplies signed 8-bit activations by the registered integer PTQ1_0 weights over the prime field with `p = 2^31 - 1`. It admits a weight when `2 * 128 * max_j ||W_j||_1 < p`. Centering the settled field result then recovers every entry of the signed integer product exactly. Activation quantization, group-scale quantization, and the nonlinear service's fixed-point encoding still affect the floating-point model result.

### Masking and settlement

For each input width, the hook expands one public `L^T` of shape `1024 x K`. Each registered weight caches one public `L^T W` of shape `1024 x N`. Five unsigned 7-bit limbs pass through the GPU's signed `gpu_int8_gemm`, with exact modular recombination. The CPU implements the same operation. The hint occupies `4096 * N` bytes across all three custodians. At 4,147,712 routed output columns this is 15.82 GiB, compared with 59.3 GiB for the three compact Standard128 MLWE hints at `L=127`. The LPN hook retains the hint for each weight it uses. `DPW_HINT_MB` governs MLWE.

Each custodian adds `H_c L^T + S_c` to its input share, using fresh dense coefficients and exactly `t` distinct nonzero errors per row. Its private correction is `H_c (L^T W) + S_c W`. Successful calls reuse the public hint and settlement keys while drawing new masks. Successful operation has no sample-count rekey schedule.

Each pair of custodians holds four independent secret vectors `r` and the corresponding `W r`. Settlement checks the miner's result against probe products of the input messages before releasing any share. A miner colluding with one custodian must still satisfy the honest pair's four checks. For one incorrect product the acceptance bound is `p^-4 < 2^-123`. Settlement is serialized and the first failed product retires the key. Pair {1,2} adds a fresh `m12` to the product seen by custodian 0 and cancels it in custodian 1's share.

| K | Dual support floor | Standard128 t | Estimated ISD bits | Everyday80 t | Estimated ISD bits |
|---:|---:|---:|---:|---:|---:|
| 5120 | 913 | 437 | 178.2 | 291 | 127.8 |
| 6144 | 905 | 539 | 179.7 | 358 | 128.6 |
| 17408 | 864 | 1681 | 187.0 | 1119 | 134.1 |

The profiles bound the per-check probability of missing all errors by `2^-130` and `2^-85`, respectively, conditional on the dual support floor. The first-moment bound for a randomly drawn public basis falling below that floor is `2^-40`. The classical information-set decoding estimates above are the minimum reported by SDFqEstimator over GF(M31), attained by Lee-Brickell. Other tiled widths above 2048 use the support-floor calculation and a Prange work-factor check. Privacy assumes decisional sparse LPN with fresh secrets per row.

### Mining, GPU masking/correction, and sealed output

The header binds the activation and PTQ1_0 weight roots and all dimensions. For each 128-wide slab, rejection sampling draws invertible right and left noise blocks in GL(128, M31). The miner hashes each 16 x 16 product subtile. A proof opens the activation strip and the registered PTQ1_0 block, checks full-block, off-diagonal and unfolding ranks over M31, recomputes the product and compares its ticket. `DPW_VERIFY_TILES` controls the tile opening. Product settlement runs on every LPN call.

Both Metal (`tools/dark-pouw/dark-pouw.metal`, `dark-pouw-metal.mm`) and Vulkan (`tools/dark-pouw/lpn_*.comp`, `dark-pouw-vulkan.cpp`) execute the entire M31 LPN pipeline on GPU while keeping `L^T`, `L^T W`, `Wprobe`, and the packed `PTQ1_0` weights resident on GPU across batches:

- **GPU mask expansion and sparse-parity correction (`gpu_lpn_mask_and_correct`):** Samples per-custodian dense coefficients `H_c` (`T x 1024`) and sorted sparse error pairs `(pos, val)` in parallel on the host, then runs a single GPU submission chaining: (1) `lpn_m31_gemm` for `masked = (H_0 + H_1 + H_2) L^T + X mod M31`, (2) 3 sequential collision-free `lpn_sparse_add` passes for `S_0, S_1, S_2`, (3) `lpn_probe_dots` for all 12 settlement probe dots `masked * Wprobe^T`, (4) stacked `lpn_m31_gemm` for `H_all * (L^T W)` across all three custodians, and (5) weight-stationary shared-memory `lpn_sparse_corr` (decoding 4 columns x 5,120 `int8` trits*q into 20 KiB shared memory once per row block with binary-searched K-chunk slicing and 32-bit inner accumulation) for `S_all * W`.
- **GPU slab preparation (`gpu_lpn_prepare_slabs`):** Computes `A' = A + E_L E_R` and `P_l = A'_l F_{L,l}` over `M31` in two batched `lpn_slab_gemm` passes.
- **Tiled Metal & Vulkan miners (`lpn_pouw_t16` / `lpn_pouw_t64` and `lpn_pouw.comp`):** Metal uses `16 x 64` (`T < 64`, 128 threads) and `64 x 64` (`T >= 64`, 256 threads) tiled threadgroups with balanced `(10, 10, 11)`-bit 3-limb `half` operands (exact in IEEE-754 half and FP32 over 16-depth chunks: 3 MMAs for Half 1 + 9 MMAs for Half 2 = 12 MMAs vs 20 previously) and thread-per-subtile 12-round Keccak hashing. Vulkan dispatches 16-, 32-, and 64-row multi-tile workgroups (256 threads, `128`-column tiles, rolled limb/diagonal and Keccak-p12 loops, branchless aligned word hashing, pure 32-bit Mersenne folding, and chunked `vkQueueSubmit` batches via `tile_x_off`/`tile_y_off` push constants) across packed `dotPacked4x8AccSatEXT` (Vulkan 1.3) and scalar (Vulkan 1.2/1.3) pipelines with zero ACO VGPR spills and zero AMDGPU TDR timeouts.
- **GPU-resident exact denoise (`gpu_lpn_solve_and_denoise`):** Keeps `C'` resident on GPU after mining and subtracts `(sum_l P_l) F_R` plus `(A' - A) W` on GPU, switching to the exact rank-128 factorization `E_L (E_R W)` whenever `T > 128` so denoise weight traffic stays `O(128 K N)` even at `T = 512..2048`.

With `DPW_NONLIN=1`, the hook can lift a centered M31 result directly into three additive Fp61 shares. A masked field opening and a shared comparison supply the wrap bit. Direct FFN gate/up projections leave the clear ggml output buffer zeroed, and the nonlinear hook sends a separate DNL2 input frame to each custodian. Nonlinear output authentication uses the service's MAC2 pair-seed frames. Apple builds use CommonCrypto and other builds use OpenSSL libcrypto. The linear custodian roles run inside the hook process. The nonlinear service starts three separate processes. The fixed-point handoff multiplies each share by the rounded public scale for the requested fractional precision.

### Apple M2 Max measurements (GPU-resident LPN vs 6-plane MLWE)

Synthetic PTQ1_0 weights, Standard128, `L=127`, 16-row padding, 12 host threads, three repetitions. Kernel times come from Metal command buffers. The MLWE column sums the six plane kernels (`T = 16, 64, 512` from the 6-plane baseline; `T = 2048` measured on `5120 x 17408` = `5,050.1 ms`; at `T = 2048` on `17408 x 5120` and `5120 x 34816`, MLWE's unsplit single-plane Metal command buffer hits the macOS display-GPU watchdog timeout, whereas LPN's bounded-chunk Metal dispatch completes cleanly). `Old -> New` compares the prior host-masking baseline (`0eabd89d7`) against the GPU-resident LPN path.

| K x N | T | LPN mine (old -> new) | MLWE 6-pl mine | MLWE / LPN (old -> new) | LPN mask (old -> new) | LPN denoise (old -> new) | Prep / Settle |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5120 x 17408 | 16 | `48.10 ->` **27.61 ms** | 182.35 ms | `3.79x ->` **6.60x** | `352.6 ->` **28.86 ms** (12.2x) | `46.6 ->` **5.21 ms** (8.9x) | 11.04 / 1.23 ms |
| 5120 x 17408 | 64 | `173.00 ->` **94.15 ms** | 301.29 ms | `1.74x ->` **3.20x** | `1323.6 ->` **42.78 ms** (30.9x) | `191.3 ->` **24.62 ms** (7.8x) | 10.33 / 5.14 ms |
| 5120 x 17408 | 512 | `1406.97 ->` **694.32 ms** | 1286.69 ms | `0.91x ->` **1.85x** | `9154.4 ->` **325.36 ms** (28.1x) | `1834.0 ->` **55.00 ms** (33.3x) | 17.91 / 39.33 ms |
| 5120 x 17408 | 2048 | **2762.40 ms** | 5050.09 ms | **1.83x** | **1295.46 ms** (1167.9 GPU) | **82.80 ms** | 45.21 / 146.08 ms |
| 17408 x 5120 | 16 | `54.00 ->` **33.53 ms** | 305.42 ms | `5.66x ->` **9.11x** | `349.3 ->` **31.17 ms** (11.2x) | `40.3 ->` **6.19 ms** (6.5x) | 25.62 / 0.39 ms |
| 17408 x 5120 | 64 | `189.45 ->` **121.15 ms** | 503.36 ms | `2.66x ->` **4.15x** | `1138.9 ->` **43.94 ms** (25.9x) | `176.8 ->` **31.24 ms** (5.7x) | 26.01 / 1.31 ms |
| 17408 x 5120 | 512 | `1506.82 ->` **703.21 ms** | 1459.41 ms | `0.97x ->` **2.08x** | `8384.8 ->` **325.85 ms** (25.7x) | `1806.4 ->` **56.05 ms** (32.2x) | 35.55 / 8.58 ms |
| 17408 x 5120 | 2048 | **2859.84 ms** | timeout | - | **1501.48 ms** (1337.0 GPU) | **63.24 ms** | 114.90 / 46.89 ms |
| 5120 x 34816 | 16 | `102.85 ->` **53.59 ms** | 349.25 ms | `3.40x ->` **6.52x** | `691.1 ->` **56.63 ms** (12.2x) | `92.3 ->` **9.60 ms** (9.6x) | 16.31 / 2.18 ms |
| 5120 x 34816 | 64 | `372.99 ->` **178.56 ms** | 578.15 ms | `1.55x ->` **3.24x** | `2943.2 ->` **79.63 ms** (37.0x) | `381.3 ->` **47.30 ms** (8.1x) | 14.24 / 8.54 ms |
| 5120 x 34816 | 512 | `4182.41 ->` **1385.68 ms** | 2569.79 ms | `0.61x ->` **1.85x** | `35301.7 ->` **603.49 ms** (58.5x) | `3719.5 ->` **109.41 ms** (34.0x) | 17.68 / 62.56 ms |
| 5120 x 34816 | 2048 | **5534.91 ms** | timeout | - | **2598.49 ms** (2430.6 GPU) | **164.95 ms** | 43.66 / 288.33 ms |

The one-time hint GEMMs took 561 ms, 697 ms, and 985 ms on the GPU in the order shown above (hint buffers: 68, 20, and 136 MiB). Moving mask expansion, sparse-parity correction, slab preparation, and rank-128 denoise onto the GPU cut `T = 512` mask+correction by **25.7x-58.5x**, denoise by **32.2x-34.0x**, and total end-to-end call time by **10.4x-19.8x** (`5120 x 17408`: `12.6 s -> 1.14 s`; `17408 x 5120`: `11.8 s -> 1.14 s`; `5120 x 34816`: `43.4 s -> 2.19 s`), making even the entire end-to-end LPN call faster than MLWE's 6-plane mine alone at `T = 512`.

```sh
build/bin/llama-dark-pouw-bench --scheme lpn --synthetic 5120x17408,17408x5120,5120x34816 --security 128 -T 16,64,512,2048 --no-cpu -o lpn.json
build/bin/llama-dark-pouw-bench --scheme mlwe --synthetic --security 128 --planes 6 -T 16,64,512,2048 --no-cpu -o mlwe.json
build/bin/llama-dark-pouw-bench --scheme lpn -m model.gguf --tensors blk.0.ffn_down.weight --security 80 -T 16 --no-cpu
build/bin/llama-dark-pouw-test --lpn-gpu
```

The CPU test pins the combined root, prepared operand checksums, complete mined matrix checksum, best ticket, count and coordinates against a Rust `mine_lpn_cpu` vector from revision `7117f8d`. Live Metal and live Vulkan (Apple M2 Max MoltenVK Vulkan 1.2 scalar and AMD Radeon Strix Halo RADV RDNA3.5 Mesa 26.0.8 Vulkan 1.4 int8 dot4; all 25 Vulkan SPIR-V variants across dot4 Vulkan 1.3 and scalar Vulkan 1.2/1.3 compiled with `glslc -O` and verified clean by `spirv-val`, with 0 ACO scratch spills across all 15 active compute pipelines on RDNA3.5) matched the CPU reference word for word across `gpu_m31_gemm`, `lpn_prepare`, `lpn_weight::mask` + `settle` (both sealed `F_p61` shares and cleartext outputs at `rows = 3, 16, 64, 144`), `gpu_lpn_mine` at `16, 32, 64, 128, 144` rows, and rank-128 + row-path GPU denoise. On AMD Radeon Strix Halo (RADV RDNA3.5, Mesa 26.0.8), `5120 x 17408` LPN (`Standard128`) scales linearly without TDR across `T = 64, 128, 256, 512` (GPU mine `76.55 / 148.79 / 310.04 / 601.90 ms`, denoise `17.03 / 32.43 / 38.85 / 46.23 ms`, GPU mask `125.39 / 218.76 / 381.40 / 737.86 ms`, `gpu_bit_exact_vs_cpu = true` at every `T`), eliminating the prior `TM=128 NT=512` 7,904-spill cliff (`1392.47 ms` at `T = 128`) and `VK_ERROR_DEVICE_LOST` TDR at `T >= 256`. On MoltenVK Vulkan 1.2 scalar (`5120 x 17408`), GPU mask+correction runs in `59.25 ms` (`T = 16`) and `97.41 ms` (`T = 64`, `13.6x` faster than 12-core CPU) with bit-identical `best_ticket` (`606387362647082` and `266627292968750`) matching Metal and CPU. The negative tests cover altered openings, coordinates in padding, a stacked-H substitution, and a forged product that leaves both output destinations untouched.

The file `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` at revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf` passed the Everyday80 projection benchmark on `blk.0.ffn_down.weight`. In a one-token greedy run with `DPW_LAYERS=0 DPW_HEAD=0 DPW_SCHEME=lpn DPW_NONLIN=1`, all six routed projections passed tile and product verification, with zero rekeys. One sealed FFN handoff reached the nonlinear service, which authenticated 3,068,928 output elements across the model. Both stock and hooked inference emitted `xml` for the prompt `Hi`. The cold sealed run took 609 seconds with all 385 nonlinear calls delegated. A separate sealed projection-to-SiLU test checked all 128 outputs against floating-point SiLU with maximum absolute error 0.000090.


## 1. Compact-MLWE protocol

One matmul `Y = B W` (`B`: `M x K` Compact-MLWE ciphertext residues, `W`: `K x N` public scaled-ternary weights) is mined on CRT prime planes `p_t in {251, 241, 239, 233, 229, 227, 223}` (`6` planes at default `L = 127`, `5` planes at `L = 16` under `DPW_SECURITY=80` or `L <= 12` under `DPW_SECURITY=128`, `4` planes at `L = 1` under `DPW_SECURITY=80`). Per plane:

- **Commitment:** Merkle tree (TurboSHAKE256) over `16 x 128` strips of every `B` plane, concatenated with the cached weight Merkle tree (`job::commit_cached` over `128 x 16` strips of every `W` plane). `merkle::build_split` splices the cached weight subtrees directly with zero suffix copying, using 4-way AVX2 `keccak_p12_x4` (x86-64) and 2-way NEON `keccak_p12_x2` (AArch64).
- **Noise from the header:** `E_L (M x r)`, `E_R (r x K)`, `F_L (K x r)`, `F_R (r x N)`, `r = 128`, with `E_R` and `F_L` blocks rejection-sampled into `GL_r(F_p)` using LUT modular inverses and stack-allocated Gauss-Jordan checks (`is_invertible`).
- **Noised operands:** `A' = B + E_L E_R`, `B' = W + F_L F_R`. For every output tile `(i, j)` and K-slab `l` the miner forms `M_{i,l,j} = A'_{i,l} B'_{l,j} mod p` and hashes each `16 x 16` sub-tile: `ticket = TurboSHAKE256(0x13; sigma || eta || root || pad || t,i,l,j,su,sv || sub-tile)`. The smallest ticket wins.
- **Denoise:** `C = C' - (sum_l P_l) F_R - (A' - B) W` evaluated directly on the GPU in full-correction mode (`flags = DPW_F_Q`, reusing VRAM-resident `P_l` and `F_R` inside the same batched submission), or rank-`2r` `C = C' - (B F_L) F_R - E_L (E_R B')` for large batches (`T >= 128`).
- **Registered winning-tile verification (`verify_tile_registered`):** Before custodian decryption, `prove_tile_prepared` + `open_weight_block` generate the winning sub-tile proof (`5,516-5,580 B` at `K = 5120..17408`) without regenerating noise, and `verify_tile_registered` checks Merkle paths against `h.root` and `we.w_reg.root` plus SIMD-vectorized `block_admissible` over `GF(p_t)` (section 7.2).
- **Public ciphertext-domain settlement (`settle_ciphertext_gemm`):** Before custodian decryption, the GPU lifts the exact integer CRT wraparound quotient `Z_wrap` (`B_c W = Y_c + Q Z_wrap` over `Z`) via `dpw_lift` directly against the VRAM-resident `PTQ1_0` weight buffer `we.gw`, and the verifier checks `B_c W = Y_c + Q Z_wrap` in `O(K N)` using GPU probe products `W^T v mod {p61, M61}` (`dpw_settle_probe`) with `v2` Fiat-Shamir binding `(root, a_digest, w_digest)`. Under `standard_128` this runs 3 probes mod `p61` and 3 probes mod `M61` (`<= 2^-180`); under `everyday_80` (when `2 * total_bound < p61`) it runs 2 independent probes mod `p61` alone (`<= 2^-121.9 << 2^-80`), issuing a `settled_ct` token required by `cmlwe_decrypt_3pc_settled`.

The C++ implementation matches the reference Rust crate bit for bit on Merkle roots, `GL_r` noise blocks, denoised `C`, best tickets and coordinates, winner counts, `RunningSum` transcripts, and `dpw_cpp_vectors` at `M = 128, 48, 16` (`llama-dark-pouw-test`), and all four GPU paths (`batch miner`, `batch denoise`, `dpw_lift`, `dpw_settle_probe`) pass live bit-exact self-checks against the CPU reference on both Vulkan RADV and Apple Silicon Metal.

## 2. Why stock `ggml_mul_mat` cannot mine

A stock GEMM accumulates all of `K` and runs one epilogue. The transcript needs `M_{i,l,j} mod p` and 64 sub-tile hashes for every 128-wide K-slab (`K / 128 = 40..136` epilogues per output tile) inside the K loop. Materializing `(M/128)(K/128)(N/128)` slab tiles to global memory (`87,040` tiles = `1.4 GB` per plane at `T = 2048, 5120 x 17408`) and reading them back to hash is memory-bound, and the dense noised `B' = W + F_L F_R` changes every header so it cannot be precomputed.

## 3. Batched Metal and Vulkan kernels (`dpw_mine`, `dpw_lift`, `dpw_settle_probe`)

Both `tools/dark-pouw/dark-pouw.metal` (Apple Silicon Metal) and `tools/dark-pouw/{dpw_mine,dpw_lift,dpw_settle_probe}.comp` (Vulkan `int8` `dot4` on RADV) fuse slab GEMM, `PTQ1_0` trit + scale decoding, `mod p_t` reduction, `C'` accumulation, and 12-round TurboSHAKE256 ticket hashing in registers/shared memory:

- **Branchless aligned Keccak absorb (`ticket_full` / `dpw_ticket`):** Replaces per-byte branch loops with direct aligned `uint64_t` loads across the 256-byte sub-tile, cutting single-plane `T = 1..16` mining latency `1.70x-2.05x` on RX 6750 XT (`6.05-8.00 ms -> 3.56-3.97 ms`) and reaching `11.80 TOPS` (`61.87 ms`) at `T = 2048` - faster than stock `ggml` Vulkan (`66.26 ms`).
- **2-half CPU/GPU overlap + single-submission batching (`gpu_mine_batch_begin` / `gpu_mine_batch_end`):** CPU prepares noise operands for planes `[mid..np)` while the GPU mines + denoises planes `[0..mid)` in a single command buffer, then the GPU mines + denoises `[mid..np)` together with `dpw_lift` (`Z_wrap`) in the second command buffer.
- **GPU quotient lift (`dpw_lift.comp` / Metal `dpw_lift`):** Computes exact `int8 x PTQ1_0 -> int32` rounded high-limb products for `lift_ciphertext_quotient` directly on the VRAM-resident `PTQ1_0` weight buffer `we.gw` (eliminating full-model CPU `27B` scans on `DPW_SETTLE=1`).
- **Scalarized zero-spill GPU settle probes (`dpw_settle_probe.comp` / Metal `dpw_settle_probe`):** Evaluates `W^T v mod {p61, M61}` across `<= 8` workgroup chunks per output row using scalar register accumulators (`ap0..ap2, am0..am2`, splitting `has_m61` and `nprobe` outside the inner loop to keep RDNA2 scratch spills at 0 B). Combined with `__divti3`-free `mod_p61_i128_fast` / `mod_m61_i128`, this cuts `DPW_SETTLE=1` settlement from `84.63 ms/call` to `14.14 ms/call` (`6.0x`) under `standard_128` and `9.01 ms/call` under `everyday_80`.
- **Apple Silicon Metal barrier discipline:** After `simdgroup_store(acc[a][b], scr, 8)` into threadgroup scratch, `dark-pouw.metal` fences with `threadgroup_barrier(mem_flags::mem_threadgroup)`. Both `llama-dark-pouw-test-metal-emu` (`M = 16, 48, 128, 256`) and live Apple M2 Max execution match `mine_plane_cpu` bit for bit across all shapes and batch sizes.

## 4. `PTQ1_0` group scales and Bernstein 3PC parameter sizing

`Ternary-Bonsai-2.5-27B` `PTQ1_0` stores one FP16 scale `d` per 128-trit group. In `blk.0.ffn_gate` the within-row group-scale ratio drops to `0.59` (median `0.87`), with a ~7% rank-1 residual. The miner folds group scales into exact `int8` entries:

- For `L > 1` (default `L = 127`, or `L = 16` for 5-plane `everyday_80`): `W_int = trit * q` with `q = round(L * d / max_row(|d|))` (`|W_int| <= L`) and per-row factor `max_row(|d|) / L` applied after decryption.
- For `L = 1` (pure ternary, 4-plane `everyday_80`): `q in {-1, +1}` carries each group's sign while `row_scale[r] = mean_b(|d_{r,b}|)` uses the row-mean magnitude across all `K / 128` groups.

For the 3-party rotating-dealer combine (`joint_round`, exact whenever `|E W| < Delta / 4` and `|X W_int| <= m_bias`), `choose_params_3pc` and `choose_params_3pc_weight` apply Bernstein sub-Gaussian tails **strictly to the i.i.d. zero-mean LWE noise `E W`** (`<= 2^-80` per entry / `<= 2^-64` union over `entries` for `standard_128`; `<= 2^-52` per entry / `<= 2^-36` union for `everyday_80`), and size `m_bias` **deterministically** from exact weight norms (`||W_j||_2`, `||W_j||_1`) via Cauchy-Schwarz (`|X_t . W_j| <= ||X_t||_2 * ||W_j||_2`) and Holder (`|X_t . W_j| <= ||X_t||_inf * ||W_j||_1`):

| `K` | `standard_128` `L = 12` | `standard_128` `L = 127` | `everyday_80` `L = 1` | `everyday_80` `L = 16` | `everyday_80` `L = 127` |
|---:|---:|---:|---:|---:|---:|
| `5120` | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | **4 planes (`D = 1216`)** | **5 planes (`D = 1472`)** | 6 planes (`D = 1792`) |
| `6144` | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | **4 planes (`D = 1216`)** | **5 planes (`D = 1472`)** | 6 planes (`D = 1792`) |
| `17408` | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | **5 planes (`D = 1472`)** | **5 planes (`D = 1472`)** | 6 planes (`D = 1792`) |

**Deterministic activation-norm enforcement (`cmlwe_row_admissible`):** `cmlwe_encrypt` and `cmlwe_encrypt_prepared` enforce `min(||X_t||_inf * col_l1_max, ||X_t||_2 * col_l2_max) <= m_bias` deterministically on every row before encryption (refusing any aligned or adversarial activation that could silently wrap `joint_round`), and `libdark-pouw-hook` scales dense rows into the Cauchy-Schwarz ball `||X_t||_2 <= x_l2_max` during row quantization.

## 5. Dark inference hook: per-weight keys, GPU hints, sealed nonlin shares, and verify-before-decrypt

`libdark-pouw-hook` intercepts every routed `PTQ1_0` projection (all 64 layers' attention/SSM/FFN linears plus `output.weight`, `401` tensors total; `blk.64` MTP draft layer is `Q4_0` and runs stock) and executes:

1. **Row quantization with deterministic Cauchy-Schwarz guard:** Per-row symmetric `int8` quantization of `X` (`T x K`), scaling dense rows if needed so `cmlwe_row_admissible` holds deterministically for every row.
2. **Per-weight Compact-MLWE keys + single-pass mod-`Q` encryption:** Each `weight_entry` owns its own independent `cmlwe_key` stored as 2-bit packed ternary `st_packed` (`4` trits/byte, `8x` smaller than uncompressed `s + st`), giving every tensor its own full `65,536`-row sample budget (`~337x` longer lifetime before any single tensor rotates, and rotation affects only 1 tensor). Encryption computes `(A S_p) mod Q` once via centered 7-bit limbs of `A` and SIMD `gemm_i8_tn`, forms `B_q = sum_p (A S_p + E_p) + Delta * X mod Q`, and reduces `B_q % p_t` per plane.
3. **GPU-native offline mod-`Q` compact `int16` custodian hints `U_p = S_p W`:**
   - Computed directly on VRAM-resident `gpu_weight` via `gpu_int8_gemm` (`dpw_lift.comp` on Vulkan, `dpw_lift` on Metal) in `<= 64 MiB` `d_chunk` slabs, streaming directly into `int16_t` (`N x d`) plus sparse `(uint32_t idx, int32_t val)` outliers (`GGML_ASSERT(len <= UINT32_MAX)`), verified bit-exact against CPU `cmlwe_precompute_hints` on the first weight, and read via 8x-fused DRAM kernel `dot_i16_2limb_batch`.
   - Across all `401 / 401` routed `Ternary-Bonsai-2.5-27B` tensors (`4,147,712` output columns total), compact `int16` hints require:
     - `standard_128` (`D = 2560`, 6 planes): `19.78 GiB/custodian` (`59.3 GiB` across 3 in-process custodians; default `DPW_HINT_MB=16384` caches `118 / 401` priority weights = `100%` of `ffn_down`, `ssm_out`, and `output.weight`).
     - `everyday_80` `L = 127` (`D = 1792`, 6 planes): `13.84 GiB/custodian` (`41.5 GiB` all-3).
     - `everyday_80` `L = 16` (`D = 1472`, 5 planes): **`11.37 GiB/custodian`** (`34.1 GiB` all-3 -> **100% `401 / 401` weights cached** with `DPW_HINT_MB=36000`).
     - `everyday_80` `L = 1` (`D = 1216`, 4 planes): **`9.89 GiB/custodian`** (`29.7 GiB` all-3 -> **100% `401 / 401` weights cached** with `DPW_HINT_MB=32000`).
4. **Cached commitment, sibling matmul CPU/GPU pipeline (`DPW_OVERLAP=1`), overlapped batched mining, and GPU whole denoise:** `job::commit_cached(we.w_reg_tree)` takes `0.8-1.3 ms/call` on i9-12900 and `1.8-2.7 ms/call` on M2 Max; all planes are mined and denoised in two overlapped GPU batches. When consecutive hooked `PTQ1_0` projections share an input tensor (`llama_mul_mat_hook_group`, e.g. attention projections or `ffn_gate`/`ffn_up`), `libdark-pouw-hook` pipelines call `i + 1`'s quantization, parallel noise encryption, and commitment alongside call `i`'s GPU batch while preserving the exact sequential ticket chain; `--scheme lpn` groups the same way (call `i + 1`'s quantization overlaps call `i`'s GPU solve, and call `i`'s tile proof and settlement overlap call `i + 1`'s solve; the Vulkan driver leaves the chunked solve in flight via `gpu_lpn_solve_and_denoise_begin`/`_end`, while the synchronous Metal driver groups without in-flight overlap). `DPW_OVERLAP=0` disables grouping for both schemes, and `tools/dark-pouw/test-lpn-overlap-parity.sh` checks the pipelined LPN run against the serial one bit for bit (ticket chain, tickets and generated text).
5. **Pre-decrypt verification (hard-aborting before custodian decryption on any failure):**
   - **Registered tile proof (`DPW_VERIFY_TILES=1`, default `1`, every call):** `1.02-1.30 ms/call` (down from `5.09 ms/call`).
   - **Public ciphertext-domain settlement (`DPW_SETTLE=1`, default `1`):** GPU `dpw_lift` + branchless lazily-reduced GPU `dpw_settle_probe` + `__divti3`-free `settle_ciphertext_gemm`, taking `14.14 ms/call` (`standard_128`, 3 probes `p61 x M61`) and `9.01-9.53 ms/call` (`everyday_80`, 2 probes `p61` alone when `2 * total_bound < p61`, automatically activating dual-prime `M61` when `2 * total_bound >= p61`, e.g. at `Q_6, K = 17408, L = 127`).
6. **Custodian mod-`Q` partial decryption, `__divti3`-free 3PC rounding, and sealed `DPW_NONLIN=1` routing:** `hint_partial_mod_q_all` + `joint_round::round_entry`. Under `DPW_NONLIN=1`, linear projections feeding `SILU`/`SWIGLU`/`RMS_NORM`/`SOFT_MAX` keep the 3 custodians' `F_p61` shares sealed (`z_client = nullptr`), scale each custodian's share independently via `dnl_scale_int_shares`, and transmit custodian-isolated `DNL2` frames directly to `dark_custodiand` without reconstructing cleartext `Z`, `amax`, or softmax row-max at the client.

Environment knobs: `DPW_SCHEME` (`mlwe` default, or `lpn`), `DPW_UNMASK` (`mlwe` default, `rlwe` for the zero-custodian pipeline with `DPW_ZC_PARAMS=d,n` and `DPW_ZC_EXPAND_MB`, or `stream` for StreamReinsPIRe with `DPW_STREAM_PARAMS=n`, `DPW_STREAM_CHUNKS`, `DPW_STREAM_PRESTAGE`), `DPW_WORKER_ENDPOINT`, `DPW_SECURITY` (`128` default, or `80` opt-in), `DPW_LAYERS`, `DPW_HEAD`, `DPW_L`, `DPW_D_LWE`, `DPW_VERIFY_TILES` (default `1`), `DPW_SETTLE` (default `1`), `DPW_OVERLAP` (default `1`), `DPW_HINT_MB` (default `16384`), `DPW_CHECK`, `DPW_GPU`, `DPW_STATS`, `DPW_SEED`, `DPW_PAD`, `DPW_COMBINE`, `DPW_DENOISE`, `DPW_NONLIN`, `DPW_NONLIN_BIN`, `DPW_CUSTODIAN_ENDPOINTS`, `DPW_CUSTODIAN_PSK_FILE`, `DPW_VK_DEVICE`, `DPW_VK_SCALAR`, `DPW_THREADS` (hook thread pool, default all hardware threads).

**Host threads: run the model with `-t 1` when the hook is loaded.** Each routed matmul runs as one single-task `ggml` custom op, and the hook does its CPU work (encryption, commitment, plane prep, settlement, decryption) on its own pool of `DPW_THREADS` threads. While a hook call runs, the other `-t` `ggml` worker threads spin-wait in the graph barrier on the same cores, so the hook's parallel phases share the CPU with idle spinners, and every plain op between two hook calls pays barrier stalls. Give the cores to the hook instead: `-t 1` (or a low thread count) plus `DPW_THREADS=<cores>`. Measured on an RTX 3090 Ti with a 16-core Ryzen 9 9950X3D (`Ternary-Bonsai-2.5-27B` MTP, `n_draft = 3`, `-ngl 0 -c 512`, `everyday_80` `L = 16`, `DPW_SETTLE=1`, `DPW_THREADS=16`, `taskset -c 0-15`, 24 decoded tokens, other jobs on the box at load 13-27): `-t 16` **9.98 s/token**, `-t 1` **5.17 s/token** (`1.93x`), identical greedy output and all tile proofs and settlements passing in both. The time spent in plain `ggml` ops between hook calls fell from `2.46` to `0.08 s/token`; the background load makes the spinning costlier, so the gap on an idle machine may be smaller.

### Zero-custodian RLWE library and remote custodian transport (state of the port)

`tools/dark-pouw/zero-custodian.{h,cpp}` is a C++ port of `zero_custodian_pouw.rs` (hfhss): the public `A` and `a^` expansions, the negacyclic NTT over `Q_RLWE`, the signed base-`2^8` digit split, the miner's `Y = B W` and `b* = sum b^ . H^`, the client session (independent RLWE key, `encrypt`, mask settlement, product settlement, and decryption that reads the key only after both settle). `A`, `a^`, the NTT and the digits are checked byte-for-byte against vectors from the Rust crate in `llama-dark-pouw-test-zc`; digests and the product settlement are this port's own bindings (they never cross the wire).

`DPW_UNMASK=rlwe` routes every hooked matmul through the zero-custodian pipeline instead of the Compact-MLWE planes: no custodians, no planes, no tickets (the verified product is the work). The stages run inside the `DPW_OVERLAP` group structure: one `zc_session` per group-call draws `S` and the RLWE key, `precompute_pad()` builds the input-independent `-S A + E` part of every chunk query while nothing else needs the input, `apply_pad()` spends each pad with one integer add per entry (`B = b_mask + Delta X mod Q5`), and the upload `CT_S` (one per session: it encodes `S`, which every chunk layer shares) is sent once for the whole group. The miner answers per member with `Y = B W` and `b*`; the client settles the product through the `ClientSettledSketch` (`TAU = 17` secret probe columns, `V_W = W R` mod `p61` with a mod-`M61` copy whenever the honest-range integer bound passes `p61`, `V_H = h_c R` and `V_W_Q5 = W R mod Q5` for the `A_c V_W_Q5 == V_H mod Q5` hint binding) without reading `W` or `H` online, settles the mask publicly against the hint (a per-slot mask sketch would need the `D*5*n`-word hint-times-probe table per probe, so none exists), and only then reads `sk_RLWE`. A mismatch retires the sketch (its probe key is erased at build; the probes live only as the sketch's own data), and the hook aborts before any decryption. The measured thin settle is `~0.12 ms` at `K = 5120` (`llama-dark-pouw-test-zc` asserts `< 0.2 ms`).

K-chunking: a dense `K = 5120..17408` PTQ1_0 weight saturates the `Q5` message window (its worst column alone forces a `Delta` whose `msg_abs_max / col_l1_max` is far below `127`), so `DPW_UNMASK=rlwe` splits each member into independent zc layers over consecutive `K`-chunks (own `A_c` via `zc_chunk_layer(group, chunk)`, own hint and sketch, `1..64` chunks searched for the first count whose every layer admits `|x| = 127`; a power-of-two weight gain that the public rescale divides back out remains the last resort). The decrypted chunk outputs sum to the full row product; the query bytes stay `T x K` in total and the upload stays one per session. All four inner dims of the model graph work this way (`K in {5120, 6144, 10240, 17408}`, `N` up to `output.weight`'s 248,320 columns; `N = 248320` is exercised by the `K`-generic chunk machinery and the `llama-dark-pouw-test-zc` shapes, and the 27B e2e covers `K = 5120` and `K = 17408`).

The hint is stored compactly: the signed base-`2^8` digit split is `5 * D` bytes per column (`~12.8 KB/column` at `D = 2560`, so the whole 402-tensor model fits RAM), and each block's NTT table is expanded from the digits on first use under the `DPW_ZC_EXPAND_MB` LRU budget (default `8192`); a block larger than the budget is streamed (expanded, used, not cached).

Full-model routing (audited on `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp`): every `blk.*` PTQ1_0 matmul routes through the hook (attention `attn_qkv`+`attn_gate` sibling group, `ffn_gate`+`ffn_up` group, `ffn_down`, `ssm_out`; the SSM's `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_a`, `ssm_dt`, and all norms are F32 tensors the mul_mat hook never sees, so they run locally at the client in the clear). The MTP projector `blk.64.nextn.eh_proj.weight` (`K = 10240`) routes through its `blk.64` prefix like any layer tensor; `nextn.*`-prefixed norm tensors are F32 and unhooked, and the draft head is the shared `output.weight` (`DPW_HEAD`). Secret flow with `DPW_UNMASK=rlwe`: the miner side of the process sees only queries, uploads and responses; the activations of non-routed (F32) tensors stay in this process.

`tools/dark-pouw/test-rlwe-e2e.sh` runs the wired pipeline end to end on the 27B model (`DPW_UNMASK=rlwe DPW_SETTLE=1`, layer 0): 0 custodians, every settlement passing, `sk_reads == settlements / 2` (each read of `sk_RLWE` follows its product and mask settlements), sibling groups with one shared upload (`overlap_groups > 0`, `uploads < queries` across the chunk layers), and the exact greedy tokens of both the MLWE-hooked and the plain unhooked run (the same `|x| = 127` quantization and the same exact integer product). `DPW_ZC_PARAMS=d,n` overrides the zc parameters for testing (INSECURE; production defaults are `standard128`/`everyday80` by `DPW_SECURITY`).

Sibling groups: one session query `B = -S A_g + E + Delta X` under a group matrix `A_g` (the `layer` argument is a group id) serves every member `W_i` of a group of hooked matmuls over the same input, each with its own hint `H_i = A_g W_i` and a common `Delta` (`zc_derive(..., min_delta_bits)` takes the max over the members' own smallest). The session refuses to meet the same `A_g` twice.

`DPW_CUSTODIAN_ENDPOINTS=h0:p0,h1:p1,h2:p2` with `DPW_CUSTODIAN_PSK_FILE` connects to three running custodians over TCP instead of spawning `DPW_NONLIN_BIN`; each is sent only its own share stream, framed by `dark-custodian-channel.{h,cpp}` (pre-shared key, mutual key confirmation, encrypt-then-MAC frames built on TurboSHAKE256; assembled here, no external review). With `DPW_NONLIN=1` the nonlinear ops run there; the hfhss `dark_custodiand` does not yet speak this transport (its mesh is Unix sockets; the TCP daemons of hfhss 433de81 serve the Q5 threshold decryption with an X25519/Ed25519/AES-GCM-SIV handshake).

The same endpoints also move the Compact-MLWE decryption itself off this process (request magic `DPD2` in `dark-nonlin-client.cpp`): `GEN` has each custodian draw and keep only its own `S_p` (the hook's key struct stays empty; `cmlwe_keygen_party` is the per-party body of `cmlwe_keygen`), `PREP` returns each party's public `(A S_p) mod Q`, `WEIGHT` ships the public PTQ1_0 weight once per (generation, digest) so each custodian builds its own `U_p = S_p W` hints (`cmlwe_precompute_hints_party`), and `DEC` + a `ZRL` relay round run the partial decryptions and the 3PC joint rounding across the three processes: each custodian answers with its pad-masked `z_p` (uniform), the client relays the other two values, and `joint_round::share()` turns the masked triple into that party's `F_p61` output share (bit-identical per party to the in-process `round_entry`, checked in `llama-dark-pouw-test-custodian-tcp`). The unsealed client receives one share at a time and folds it into the plaintext, never holding the triple; sealed outputs stay at their custodian, keyed by `out_id`. The pad streams derive from a custodian-side mesh secret (`dark-pouw/dpd2-mesh/v1` over the PSK in this stand-in; a deployment uses a custodian-only secret, since a client that knew it could unmask the relayed `z_p` values). `DPW_SETTLE=1` is required: the custodians verify the settlement token (`a_digest` over the centered `b_q`, weight digest, shapes) before decrypting. `DPW_SCHEME=lpn` and `DPW_UNMASK=rlwe` refuse the endpoints (the DPD2 decrypt serves the Compact-MLWE path). `llama-dark-pouw-test-custodian-tcp` runs three stub custodians that implement the real per-party math (each holds only its own `S_p`, `U_p` and share) plus the channel tests, and `tools/dark-pouw/test-miner-blind-e2e.sh` runs the wired 27B inference through them: identical greedy tokens to the in-process three-custodian run (both decrypt the same message exactly), `remote_custodians.decrypts > 0` and no in-process share triple.

### Split client and untrusted worker (`llama-dark-pouw-worker`, `DPW_WORKER_ENDPOINT`)

`llama-dark-pouw-worker --model m.gguf [--mode any|stream|zc|lpn] [--port p]` is the miner as its own process: it maps the public GGUF, uploads registered `PTQ1_0` weights to Metal or Vulkan, and serves one persistent TCP connection (`TCP_NODELAY`, length-prefixed binary frames, bit-packed residues; `dpw-split.{h,cpp}`). With `DPW_WORKER_ENDPOINT=host:port` the hooked `llama-completion` keeps embeddings, norms, RoPE, attention and its KV cache, SwiGLU, `output.weight` (`DPW_HEAD` defaults to `0` here) and every key, and sends only registrations of public weights (tensor name, shape and digests), ciphertexts and, for the stream mode, session keys. The worker never receives a secret key or a plaintext activation. The channel is not authenticated or encrypted: bind the worker to a loopback or private address (or forward it over SSH). The client trusts nothing it receives before the scheme's settlement.

Three schemes run over the link: `DPW_UNMASK=stream` (below), `DPW_UNMASK=rlwe` (sibling-grouped zero-custodian; the worker builds its own hints) and `DPW_SCHEME=lpn` (masked operand and header out, `Y` and ticket statistics back; the client computes its LPN mask on its own GPU, and opens and verifies the winning tile from its own copy of the operand). `DPW_SCHEME=mlwe` with its three custodians is refused. In the `stream` and `rlwe` modes the client settles every member of a sibling group before it reads a secret for any of them; LPN settles each call before it unmasks that call.

#### `DPW_UNMASK=stream`: StreamReinsPIRe-PTQ1 (`stream-reinspire.{h,cpp}`)

C++ form of `stream_reinspire.rs` (hfhss): block-negacyclic public matrix over `q ~ 2^54`, exact products in the `Q_RLWE` auxiliary NTT field, one Galois key per row and session (`ell = 4`, `z = 2^14`; `Everyday80` `n = 2048`, 54 KiB, is the default here, `DPW_SECURITY=128` selects `Standard128` `n = 4096`, 108 KiB), two-mask packing, and no hint kept by the worker. The parameter sets and their lattice estimates are those of the Rust module; they were not re-estimated here, and the C++ expansions are its own (no byte parity with Rust).

As in the current Rust module, the query is native mod `q` (54 bits per entry up), so `b* = B W + H'(W) vec(ksk)` is linear in what the client sent and the answer is `b*` alone. The client's sketch (4 secret probes `rho` over `Z_q`, with `W rho` and `H'^T rho` computed once from `W`, plus the public masks `A1, A2`) checks it without reading `W` again and before reading `s`; a wrong answer passes one probe with probability `1/q`, and one rejection retires the sketch. There is no modulus switch and so no rounding term in the noise budget. This is the relation of the Rust `DirectStreamSketch`, whose completeness and soundness are stated in hfhss (`direct_complete`, `direct_sound` in `lean/Hfhss/StreamReinsPire.lean`); the C++ code is not itself verified against it, and unlike the Rust response it carries no Merkle root over `Y`.

The worker's work splits into `Y = B W` (GPU) and `H' vec(ksk)`: per output block the mask polynomials and chain inputs, then two public Horner chains and a per-row accumulation in the NTT domain. The second part needs only the key, so the worker computes it for the registered groups as soon as a session key arrives, and the client sends the next one-row session key when a pass has used every group (`DPW_STREAM_PRESTAGE=0`, `--no-prestage` disable this). Sibling weights share one query per `K`-chunk. The client picks the fewest `K`-chunks whose window admits `|x| = 127` on a row with RMS `max/8` (`DPW_STREAM_CHUNKS` forces a count) and lowers a row's sup when its window requires it.

**GPU packing (`stream-gpu.{h,cpp}`, `stream_*.comp`, `dark-pouw-stream.metal`).** The mask polynomials, their limb spectra, the column DFT and the inverse transforms run on the device (the Metal and Vulkan form of the hfhss `shaders/stream` kernels, built for ring degrees 256, 2048 and 4096, int8 and int16 weights), while the CPU runs the chains of the previous blocks. A scan kernel (`Y = B W mod q` for any int8 weight) serves chunks that the `PTQ1_0` int8 GEMM cannot hold. When several sessions wait for one sibling group, the worker packs all of them in one pass (`--pack-batch-rows`, default 256): the block work depends on the public weight alone. A single client sends one session at a time, so its runs do not batch.

`llama-dark-pouw-test-stream --profiles` compares the GPU pack with the CPU element for element (mod `q`), with the public masks and the scan, at `n = 256`, `2048` and `4096`; all are equal on Apple M2 Max (Metal), MoltenVK and Radeon 890M (RADV), and RADV reports no VGPR or SGPR spill and no scratch for any pipeline of that run. `K = 5120`, outputs 10240 (int8) and one block (int16), kernels warm:

| Device | Profile | Rows | Blocks | CPU pack | GPU pack (of which device) |
|---|---|---:|---:|---:|---:|
| M2 Max, Metal | `Everyday80` | 1 | 6 | 1203 ms | 438 ms (118 ms) |
| M2 Max, Metal | `Everyday80` | 8 | 6 | 1355 ms | 681 ms (116 ms) |
| M2 Max, Metal | `Standard128` | 1 | 4 | 3291 ms | 1855 ms (1106 ms) |
| Radeon 890M, RADV | `Everyday80` | 1 | 6 | 2178 ms | 1377 ms (516 ms) |
| Radeon 890M, RADV | `Everyday80` | 8 | 6 | 2551 ms | 1656 ms (460 ms) |
| Radeon 890M, RADV | `Standard128` | 1 | 4 | 6598 ms | 4808 ms (1519 ms) |

With the chain inputs on the device, the CPU chains are most of what remains. A separate fix matters as much on Apple: the Montgomery constant of the C++ packing was recomputed for every coefficient under clang, and as a compile-time constant the CPU pack of two blocks fell from 2719 ms to 395 ms (`Everyday80`) and from 10.7 s to 1.6 s (`Standard128`), the client sketch from 2.8 s to 0.49 s and from 11.2 s to 2.2 s. GCC had folded the constant, and CPU times on Linux are unchanged.

**Wrong blocks on RADV, and what the engine does about them.** On the Radeon 890M (RADV 26.0.8, kernel 7.0) the device returns a wrong block from the column kernel. With one run per block: 3 of 16500 blocks with the engine alone on the GPU, 3 of 41000 beside the scans of the query path, and 2 of 15000 after all kernels had been put on one queue with a barrier at the head of every command buffer (that change is not in the tree: the queue layout makes no difference). The kernels are not at fault in any way the tests can see: they are the same arithmetic as the CPU, 40000 blocks and the production runs on Metal showed none, and a wrong block does not come back when it is recomputed. Reading the device buffers back after every kernel and applying the inverse of the kernel's transform to the difference shows where it lands: in all four captured blocks only the column kernel's first run of the block was wrong, in one workgroup of the 2048. Once, 16 limb values of one wave, all negative, were each off by exactly `-2^32`: `P + v` computed with a stale carry between its two 32-bit halves. Three times, one workgroup returned unrelated limb values from every thread but the first of each group of 64. The kernels move data between threads only through the shared memory of their transforms and the work-group barriers around it; whether the device fails the barrier's guarantee for shared stores, or mis-executes in another way, is not established. (The column kernel's ISA has no wait for outstanding shared stores before its barriers: ACO relies on the barrier itself on GFX10+ in CU mode. A `memoryBarrierShared()` before each barrier and `ACO_DEBUG=force-waitcnt` were not tried.) An earlier note blamed another compute process on that GPU; it held no GPU handle. The mod-`q` scan kernel and the int8 GEMM showed none in about 1.5 million runs each.

`stream_dev_block_runs` says how many equal runs a device needs before a block counts: 2 on Vulkan, 1 on Metal. The engine computes a block again until two runs agree and counts them in `stream_gpu::recomputed`; a run that differs from the one before is never returned. Beside the scans of the query path, the soaks returned no wrong block in 78000: runs of 10000, 50000, 15000 and 3000 blocks on one engine (the first was stopped by hand after its 10000th, the second lost its last line to a fault in the test's own teardown, since fixed; the last two are complete), 35 of them computed again because their runs differed (about 1 in 2200), and 1.05 million scans beside them, none wrong. `DPW_STREAM_FAULT_RUNS=k` makes the first `k` runs of every block come back wrong, and `llama-dark-pouw-test-stream` checks that none is returned. GPU packing is the default on both backends; `llama-dark-pouw-worker --no-gpu-pack` packs on the CPU. A wrong block that another cause lets through is still refused by the client sketch before a secret read.

Layer 0 of `Ternary-Bonsai-2.5-27B` (70 routed calls, prompt plus 6 greedy tokens), client and worker as two processes on one machine, exact greedy tokens of the unhooked run in every completed row. Time per pass is the sum of query round trips over 7 passes.

| Machine, packing | Profile | `K`-chunks (max) | Session key / row | Client sketch (build, state) | `b*` down, whole run (with `Y`,`Z`) | Rel. `L2` error mean / max | Time per pass |
|---|---|---:|---:|---:|---:|---:|---:|
| M2 Max, Metal GPU | `Everyday80` | 8 | 54 KiB | 32 s, 14.6 MB | **13.9 MiB** (28.9 MiB) | 0.026 / 0.052 | **5.2 s** |
| M2 Max, Metal GPU | `Standard128` | 8 | 108 KiB | 131 s, 34.6 MB | **29.1 MiB** (55.4 MiB) | 0.037 / 0.092 | **38 s** |
| Radeon 890M + 24 threads, CPU (before this change) | `Everyday80` | 8 | 54 KiB | 51-59 s | 13.9 MiB | 0.026 / 0.052 | 26-28 s |
| same, CPU (before) | `Everyday80`, `DPW_STREAM_CHUNKS=1` | 1 | 54 KiB | 24 s, 5.8 MB | 5.1 MiB (10.7 MiB) | 0.076 / 0.168 | 11.5 s |
| same, GPU packing (two runs per block) | `Everyday80` | 8 | 54 KiB | 49 s | 13.9 MiB | 0.026 / 0.052 | **15.9 s** (one run: 11.4-12.2 s) |
| same, CPU (before) | `Standard128` | 8 | 108 KiB | 253 s, 34.6 MB | 29.1 MiB (55.4 MiB) | 0.037 / 0.092 | 137 s |
| same, GPU packing (two runs per block) | `Standard128` | 8 | 108 KiB | 219 s | 29.1 MiB (55.4 MiB) | 0.037 / 0.092 | **94.5 s** (one run: 69 s) |

Per query, `Everyday80` on the M2 Max (mean over one 5-row prefill and six 1-row decode passes):

| Sibling group | Up | `b*` down | With `Y`,`Z` | Unpacked LWE (`n+1` residues per output) | Round trip | of which GPU scan | Client verify + decrypt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_qkv`+`attn_gate` | 57.9 KiB | 370 KiB | 809 KiB | 741 MiB | 0.61 s | 20 ms | 8 ms |
| `ssm_out` | 69.4 KiB | 278 KiB | 552 KiB | 463 MiB | 0.76 s | 13 ms | 6 ms |
| `ffn_gate`+`ffn_up` | 57.9 KiB | 833 KiB | 1766 KiB | 1575 MiB | 2.2 s | 26 ms | 13 ms |
| `ffn_down` | 197 KiB | 556 KiB | 1104 KiB | 926 MiB | 1.7 s | 22 ms | 12 ms |

The round trip is still mostly the wait for the packing. More chunks buy precision at proportionally more packing and downlink.

`tools/dark-pouw/test-split-worker-e2e.sh <build> <model>` runs `stream` (insecure `n = 64`), `rlwe` (insecure `24,64`) and `lpn` in one process and split, and requires equal greedy tokens (also equal to the unhooked run), equal measured error, all settlements passing, and for `llama-dark-pouw-worker --inject-fault-call 5` an abort before decryption (`zc_sk_reads on this query = 0`; for LPN, rejection before unmasking). It passes on Apple M2 Max (Metal) and on Strix Halo (RADV). `DPW_E2E_PROFILES="ev80 std128"` adds the production stream runs. `llama-dark-pouw-test-stream [--profiles]` covers exact recovery, tampered `b*` and query rejection with no secret read, one use per (row, layer), the GPU limb scan against the CPU, the GPU packing engine against the CPU, three sessions packed in one pass, and the wire packing.
`llama-dark-pouw-test-stream --soak <blocks> [alone]` runs the GPU block engine over many blocks beside the scans of the query path (or alone on the GPU); every block must equal its first result.

Whole-model question answering: `tools/dark-pouw/test-split-qa.sh <build> <model> <prompt-file> [max tokens]` asks one question of a chat model with every layer routed over the split and compares the greedy tokens with the unhooked run; `tools/dark-pouw/qa/` holds two prompts in the template of the Bonsai models (example turns with an empty think block, so the answer comes in a few tokens). On the Radeon 890M with every one of the 24 layers routed (client 8 threads, worker 16 threads, `Everyday80`, one `K`-chunk for `K = 2048`, four for `ffn_down`): the question about the capital of France, 93 prompt tokens, gives `The capital of France is Paris.` and end of text in 7 greedy runs, those of the unhooked run, with 2214 routed matmuls and 1998 settlements: 116 s per decode token against 23 ms unhooked, 6.2 s of query round trips per layer per pass (nearly all of it the wait for the miner's pack), 235 s of client sketch build before the first pass. The question about the r's in strawberry, 80 prompt tokens, gives the same 13 greedy tokens as the unhooked run (`There are **six** r's in strawberry.`, the model's own count, cut at the token limit) with 3690 routed matmuls and 3330 settlements: 116 s per decode token, 5.5 s of round trips per layer per pass. On an M2 Max with Metal and 8 worker threads the same question takes 36 s per decode token and 115 s of sketch build.

Across a network: an Apple M2 Max Metal client against the RDNA3.5 RADV worker, over a Wi-Fi LAN through an SSH port forward (ping 4 ms minimum, about 60-80 ms mean), generates the exact tokens of the client's own unhooked run in `stream` (`Everyday80`, and insecure `n = 64`), `rlwe` and `lpn`. The `Everyday80` run moved 3.3 MiB up and 13.9 MiB down for layer 0; each query's round trip exceeded the worker's wait plus scan by about 0.2-0.3 s.

### Dead-drop board and PIR pickup (`llama-dark-pouw-worker --dead-drop`, `dead-drop.{h,cpp}`)

A finished job leaves its sealed output in one of `B <= 16384` slots of an epoch (record 4 KiB or 16 KiB: nonce, TurboSHAKE256 keystream and tag under a 32 byte key the job owner chose; assembled here, no external review). Writers `OPEN` an epoch, `PUT` records and `SEAL` it; a sealed epoch is a public `B x R/2` int16 matrix. A client fetches slot `r*` later with one StreamReinsPIRe query: a fresh one-row session key and the encryption of the unit vector `e_{r*}`. The mirror sees an RLWE ciphertext of fixed size; which slot it holds is hidden under the profile's RLWE assumption (the Rust estimates; not re-estimated for these shapes). Delta and the noise bound come from the worst possible column, so they do not depend on the board.

The inference sketch is built from the whole weight, which here is the whole board, so the client accepts an answer before reading `s` in one of two ways:

- **agree**: the identical query goes to two or more mirrors of the epoch, and `b*` and the public masks `A1, A2` must be byte for byte equal. Sound when one of the queried mirrors is honest; the client holds no board data.
- **sketch**: a client that has the board (an auditor) checks `b*` with secret probes. Sound against every mirror, at the cost of one pass over the board.

A client that has neither a second mirror nor the board is refused. A check of one mirror against a short epoch commitment (the hfhss `request_ceremony` RAA verifier) is not ported. The worker has no access control: anyone who can connect can open epochs and take slots, and it keeps the 4 newest epoch ids.

The worker builds the chain state of the epoch at `SEAL` and keeps it (`B`-independent: 512 MiB for 16 KiB records at `Everyday80`, 1 GiB at `Standard128`, a quarter of that for 4 KiB at `Everyday80`). A pickup is then one `b D` scan and one per-key accumulation over that state, on the CPU, and its time is that memory traffic. 1024 slots:

| Machine | Profile, record | Query up | `b*` down (+ masks) | Seal | Server scan + pack | Client encrypt / check / decrypt |
|---|---|---:|---:|---:|---:|---:|
| M2 Max | `Everyday80`, 4 KiB | 60.8 KiB | 13.5 KiB (27 KiB) | 0.30 s | 0.5 + 9 ms | 1.4 / 0.01 / 0.3 ms |
| M2 Max | `Everyday80`, 16 KiB | 60.8 KiB | 54 KiB (108 KiB) | 0.34-0.57 s | 1-2 + 26-39 ms | 1.3 / 0.02 / 0.5 ms |
| M2 Max | `Standard128`, 16 KiB | 114.8 KiB | 54 KiB (108 KiB) | 1.5 s | 1.2 + 56 ms | 2.7 / 0.02 / 0.5 ms |
| Radeon 890M + 24 threads | `Everyday80`, 16 KiB | 60.8 KiB | 54 KiB (108 KiB) | 1.2 s (GPU) | 0.6 + 48 ms | 4 / 0.03 / 1.7 ms |
| Radeon 890M + 24 threads | `Standard128`, 16 KiB | 114.8 KiB | 54 KiB (108 KiB) | 3.8 s (GPU) | 0.6 + 110 ms | 8 / 0.03 / 3 ms |

The sketch check takes under 0.5 ms once built. `llama-dark-pouw-test-dead-drop-pir [--profiles]` covers sealing, both checks, wrong key, wrong board, a lone mirror, and a mirror that flips one bit (refused, `sk_reads = 0`); `tools/dark-pouw/test-dead-drop-pir.sh <build>` runs it against two worker processes, writing on one connection and picking up on a later one. `--once` with `--dead-drop` exits when the last client leaves.

### Multi-GPU discovery & zero-download `--synthetic` benchmark

`llama-dark-pouw-bench` supports multi-vendor GPU enumeration and zero-download synthetic benchmarking:

- `llama-dark-pouw-bench --list-gpus`: lists every physical GPU index, type (`DISCRETE`/`INTEGRATED`/`CPU`), vendor, VRAM MB, `shaderInt64`, and `shaderIntegerDotProduct`. Vulkan auto-selection refuses `CPU`/`llvmpipe` devices unless explicitly forced via `DPW_VK_DEVICE=<idx>`, and matches stock `ggml` Vulkan to the same device index.
- `llama-dark-pouw-bench --synthetic [5120x17408,17408x5120,5120x34816] --security 80 -T 16,64,512,2048 --no-cpu -o out.json`: generates deterministic, structurally admissible (`block_admissible == true`) `PTQ1_0` blocks directly in RAM in `< 20 ms` total with zero GGUF download (`DPW_BENCH_SETTLE=1` also checks GPU `dpw_settle_probe` products against `weight_probe_products_cpu` for both `2`-probe `p61` and `3`-probe `p61 x M61`).

## 6. What each party learns

- **Miner:** `B` planes (uniform mod `Q` under Compact-MLWE), public `A` seed, public `PTQ1_0` weights, header. No cleartext activation.
- **Verifier (pre-decrypt):** Public `(B, W, Y_planes, Z_wrap, tile_proof, weight_opening)`. Verifies both PoUW admissibility and exact `B_c W = Y_c + Q Z_wrap` before custodians act, eliminating selective-failure / reaction attacks on custodian decryption.
- **Custodian `p` (3-party combine):** Its ternary secret share `S_p`, hint `U_p = S_p W`, settled `Y_c`, its own phase share `u_p`, and its `F_p61` output share of `Z`; as rotating dealer of entry `idx`, masked values only. No single custodian reconstructs the phase or `Z`.
- **Client:** Its own activations and `Z = sum_p z_p` (since non-routed ops in `llama.cpp` run at the client unless `DPW_NONLIN=1`).

## 7. Security and structural block admissibility

### 7.1 Dual classical + quantum Core-SVP tables (`standard_128` vs `everyday_80`)

Both tables are verified with `spikes/compact_mlwe_lwe_estimate.py` against one corrupt custodian (`sigma_s = sqrt(2/3)`, `sigma_e = sqrt(1/2)`, `m <= 2^16` rows per key, minimum over primal uSVP, dual, and ePrint 2026/2117 probability-ordered dual hybrid). Every `everyday_80` entry is tight to the 64-dim grid (`d - 64` drops `< 80` quantum bits):

| Planes | `log2 Q` | `standard_128` `D` | `128b` cl / qu | `everyday_80` `D` | `80b` cl / qu (`beta`) | `80b` Arora-Ge |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `7.97` | `2560` | `>= 243.9 / 218.0` | `512` | `145.1 / 128.0` (`524`) | `2^38.1` |
| `2` | `15.88` | `2560` | `>= 243.9 / 218.0` | `640` | `92.7 / 83.2` (`326`) | `2^39.7` |
| `3` | `23.79` | `2560` | `>= 243.9 / 218.0` | `960` | `96.4 / 86.7` (`336`) | `2^42.7` |
| `4` | `31.65` | `2560` | `>= 243.9 / 218.0` | **`1216`** | **`91.7 / 82.8`** (`318`) | `2^44.4` |
| `5` | `39.49` | `2560` | `187.6 / 168.6` | **`1472`** | **`88.8 / 80.2`** (`307`) | `2^45.7` |
| `6` | `47.32` | `2560` | `149.5 / 134.8` | **`1792`** | **`91.7 / 82.8`** (`316`) | `2^47.1` |
| `7` | `55.12` | `3072` | `157.0 / 141.6` | `2048` | `89.4 / 81.1` (`309`) | `2^48.1` |
| `8` | `62.84` | `3584` | `162.9 / 147.0` | `2368` | `91.7 / 83.1` (`316`) | `2^49.1` |
| `9` | `70.47` | `4096` | `167.9 / 151.6` | `2624` | `90.5 / 81.9` (`311`) | `2^49.9` |

`cmlwe_keygen` and `libdark-pouw-hook` refuse any `(D_LWE, n_planes)` pair below the active security profile's table. `DPW_SECURITY=128` remains the default; `DPW_SECURITY=80` is explicit opt-in and logged in both stderr banners and `DPW_STATS` JSON.

### 7.2 Multi-scale structural admissibility (`block_admissible`)

Full-block rank `>= 127` alone rejects zero and low-rank blocks, while `block_admissible` (`verify_tile_registered` and `verify_tile_ptq1`, zero extra VRAM or proof bytes) checks three invariants over `GF(p_t)` on the opened `128 x 128` winning block using AVX2/NEON upper-triangular SIMD row elimination (`rank_rect_mod_p`):

1. **Full-block rank:** `rank_mod_p(W_{l,j}) >= 127`.
2. **All 12 off-diagonal `32 x 32` sub-blocks:** Every `(bi != bj)` quadrant has `rank_mod_p >= 24`.
3. **Multi-scale Van Loan-Pitsianis Kronecker rank:** Across every nontrivial power-of-two splitting `d_1 in {2, 4, 8, 16, 32, 64}` (`d_2 = 128 / d_1`), a deterministic `16 x 16` projection of `R(W_{l,j})` has `rank_rect_mod_p >= 12`.

Across real Hadamard-rotated `Ternary-Bonsai-2.5-27B` layers, `100%` of blocks pass (`min_128 = 128`, `min_offdiag32 = 31..32`, `min_kron16 = 16`), while `llama-dark-pouw-test` `#tooth` cases verify rejection of `zero`, `diag`, `banded`, `I + u v^T`, `permutation`, `H_128`, `B_64 x H_2`, and `B_32 x H_4`.

## 8. Apple M2 Max Metal GPU & AArch64 NEON Results

Machine: Apple M2 Max (12 CPU cores, 38-core GPU, 96 GiB unified RAM, Metal), `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `--pad 16`. Every row passed `gpu_denoise_matches_cpu`, `gpu_wonly_matches_cpu`, and `proof_verifies` (`100% MATCH`).

### 8.1 Kernel benchmark, one plane (`llama-dark-pouw-bench --pad 16`, Metal)

| Tensor (`K x N`) | `T` | `M_pad` | `commit_cached` | `prep`/plane | Metal GPU mine | Metal no-hash | Metal GPU denoise | Metal TOPS | Stock `ggml` Metal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5120 x 17408` (`L=127`, 6pl) | `1` | `16` | `2.15 ms` | `2.41 ms` | `32.41 ms` | `24.02 ms` | `23.88 ms` | `0.18` | `0.79 ms` |
| | `4` | `16` | `2.04 ms` | `1.60 ms` | `30.40 ms` | `24.05 ms` | `23.84 ms` | `0.19` | `0.51 ms` |
| | `16` | `16` | `2.38 ms` | `1.60 ms` | `30.88 ms` | `24.19 ms` | `23.95 ms` | `0.18` | `1.59 ms` |
| | `64` | `64` | `2.44 ms` | `1.42 ms` | **`50.74 ms`** | `44.21 ms` | `44.40 ms` | `0.45` | `2.25 ms` |
| | `512` | `512` | `3.76 ms` | `3.01 ms` | **`217.99 ms`** | `194.88 ms` | `197.69 ms` | **`0.84`** | `11.19 ms` |
| `17408 x 5120` (`L=127`, 6pl) | `1` | `16` | `2.10 ms` | `4.09 ms` | **`51.11 ms`** | `40.04 ms` | `40.07 ms` | `0.11` | `0.27 ms` |
| | `4` | `16` | `2.53 ms` | `3.72 ms` | **`51.08 ms`** | `40.22 ms` | `39.81 ms` | `0.11` | `0.55 ms` |
| | `16` | `16` | `2.66 ms` | `4.14 ms` | **`51.07 ms`** | `39.93 ms` | `40.27 ms` | `0.11` | `1.96 ms` |
| | `64` | `64` | `3.05 ms` | `4.11 ms` | **`83.96 ms`** | `72.89 ms` | `73.44 ms` | `0.27` | `2.53 ms` |
| | `512` | `512` | `7.69 ms` | `9.82 ms` | **`246.79 ms`** | `216.52 ms` | `217.24 ms` | **`0.74`** | `11.95 ms` |

- Compared to the prior baseline (`0a2adde6e`), Metal `T = 64` drops `60.62 -> 50.74 ms` (`ffn_gate`) and `95.18 -> 83.96 ms` (`ffn_down`), `T = 512` drops `271.72 -> 217.99 ms` (`0.67 -> 0.84 TOPS`), and `commit_cached` drops `4.9-7.2 ms -> 1.84-2.66 ms` (`2.5x-3x` faster via zero-copy `build_split` + NEON `keccak_p12_x2`).
- Switching to `everyday_80` drops plane count from `6` to `5` (`L = 16`, `-17%` total Metal GPU time) or `4` (`L = 1`, `-33%` total Metal GPU time), with identical per-plane kernel latency.

### 8.2 Live Metal Layer-0 & 64-Layer `Standard128` vs `Everyday80` Verification (`DPW_VERIFY_TILES=1 DPW_SETTLE=1`)

All four Metal GPU paths (`batch miner`, `batch denoise`, `dpw_lift`, `dpw_settle_probe`) matched the CPU reference bit for bit on real `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`. Layer-0 (`DPW_LAYERS=0`, `T = 4` MTP, `DPW_CHECK=1`, `36` calls):

| Profile | Planes / `D_LWE` | `T = 4` total/call | GPU mine+den | Settle (`tile`) | Custodian decrypt | Mean / max `rel_err` |
|---|---:|---:|---:|---:|---:|---:|
| `standard_128` (`L = 127`) | `6` / `2560` | `478.82 ms` | `331.73 ms` | `21.66 ms` (`1.21`) | `21.33 ms` | `0.814%` / `2.801%` |
| `everyday_80` (`L = 16`) | `5` / `1472` | **`323.96 ms`** (`-32.3%`) | `260.21 ms` | `13.48 ms` (`1.09`) | `11.92 ms` | `2.029%` / `5.983%` |
| `everyday_80` (`L = 1`) | `4` / `1216` | **`269.37 ms`** (`-43.7%`) | `210.78 ms` | `13.70 ms` (`1.27`) | `10.97 ms` | `6.860%` / `23.383%` |

Full 64-layer `Ternary-Bonsai-2.5-27B` MTP verification on Apple M2 Max Metal (`everyday_80`, `L = 16`, 5 planes, `D_LWE = 1472`, `DPW_HINT_MB=36000` caching **all `401 / 401` weights (`100%`)** in `34.94 GiB` across 3 in-process custodians = `11.65 GiB/custodian`, `DPW_VERIFY_TILES=1 DPW_SETTLE=1`):

- **Exactness & quality:** `2,416 / 2,416` routed matmuls verified (`0` tile failures, `0` pre-decrypt 2-probe `P61` settlement failures), **`1.848%` mean / `2.511%` max `rel_err`** against `f32` `PTQ1_0`, and exact greedy Python generation (`def fibonacci(n):`, `10` tokens decoded in `627.64 s` at `54.55%` MTP accept).
- **`T = 4` Metal per-call breakdown (`1,203` calls, 100% cached hints):** `quant 0.08 ms`, `encrypt 12.95 ms`, `commit 5.25 ms`, `prep 18.99 ms`, `mine 266.35 ms`, `denoise 0.27 ms`, `custodian_decrypt 24.94 ms`, `crt_round 4.85 ms`, `settle 16.96 ms`, **total `351.51 ms/call`**.
- **Deep-layer `L = 1` regression test (`blk.59`, `DPW_LAYERS=59 DPW_SECURITY=80 DPW_L=1`):** After adding the correlated-activation `L_1` floor so `K = 17408` `ffn_down` steps from `Q_4` to `Q_5`, `blk.59` passes `42 / 42` calls (`0` failures, exact `def fibonacci(n):`).

## 9. Mesa RADV (RX 6750 XT + i9-12900) Kernel & Full-Model Results

Machine: Intel Core i9-12900 (16 threads pinned to P-cores `taskset -c 0-15`, AVX-VNNI `vpdpbusd`), AMD Radeon RX 6750 XT (`RADV NAVI22`, Mesa RADV `Vulkan 1.3.289`, `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json`), `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.

### 9.1 Kernel benchmark, real `blk.0` weights, one plane (`llama-dark-pouw-bench --pad 16`, Mesa RADV)

`100%` of shapes and batch sizes matched `mine_plane_cpu`, GPU `(A'-A) W`, GPU whole correction, and `verify_tile_registered` (`MATCH`):

| Tensor (`K x N`) | `T` | `M_pad` | `commit_cached` | RADV GPU mine (old -> new) | RADV no-hash | RADV GPU whole denoise | RADV TOPS | Stock `ggml` RADV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ffn_gate` (`5120 x 17408`) | `1` | `16` | `1.2 ms` | `6.05 ->` **`3.56 ms`** (`1.70x`) | `1.23 ms` | `1.47 ms` | `1.60` | `0.35 ms` |
| | `4` | `16` | `1.3 ms` | `6.31 ->` **`3.56 ms`** (`1.77x`) | `1.26 ms` | `1.55 ms` | `1.60` | `0.74 ms` |
| | `16` | `16` | `0.8 ms` | `6.64 ->` **`3.59 ms`** (`1.85x`) | `1.25 ms` | `1.41 ms` | `1.59` | `3.12 ms` |
| | `64` | `64` | `0.9 ms` | `5.50 ->` **`4.14 ms`** (`1.33x`) | `1.99 ms` | `2.23 ms` | `5.51` | `2.82 ms` |
| | `512` | `512` | `2.2 ms` | `20.61 ->` **`15.65 ms`** (`1.32x`) | `8.28 ms` | `8.34 ms` | `11.66` | `13.52 ms` |
| | `2048` | `2048` | `5.6 ms` | `78.58 ->` **`61.87 ms`** (`1.27x`) | `33.71 ms` | `33.24 ms` | **`11.80`** | `66.26 ms` |
| `ffn_down` (`17408 x 5120`) | `1` | `16` | `0.9 ms` | `8.00 ->` **`3.91 ms`** (`2.05x`) | `1.48 ms` | `1.86 ms` | `1.46` | `0.37 ms` |
| | `4` | `16` | `3.4 ms` | `7.94 ->` **`3.97 ms`** (`2.00x`) | `1.46 ms` | `1.95 ms` | `1.44` | `0.64 ms` |
| | `16` | `16` | `0.8 ms` | `7.91 ->` **`3.91 ms`** (`2.02x`) | `1.47 ms` | `1.71 ms` | `1.46` | `2.85 ms` |
| | `64` | `64` | `1.2 ms` | `7.40 ->` **`4.78 ms`** (`1.55x`) | `2.36 ms` | `2.93 ms` | `4.77` | `3.21 ms` |
| | `512` | `512` | `4.9 ms` | `24.32 ->` **`16.76 ms`** (`1.45x`) | `8.94 ms` | `8.95 ms` | `10.89` | `13.63 ms` |
| | `2048` | `2048` | `17.3 ms` | `82.34 ->` **`62.80 ms`** (`1.31x`) | `38.91 ms` | `36.43 ms` | **`11.63`** | `78.26 ms` |

- At `T = 2048`, one mined plane on Mesa RADV (fused `PTQ1_0` decode + depth-256 `int8` `dot4` + `mod p` + 5.57M TurboSHAKE256 ticket hashes) runs **faster than stock `ggml` Vulkan `PTQ1_0` GEMM** (`61.87 ms` vs `66.26 ms` on `ffn_gate`; `62.80 ms` vs `78.26 ms` on `ffn_down`), sustaining **`11.63-11.80 TOPS`**.

### 9.2 Controlled Layer-0 `Standard128` vs `Everyday80` Comparison (RX 6750 XT, load `0.76`)

Isolated Layer-0 (`DPW_LAYERS=0`, `DPW_VERIFY_TILES=1 DPW_SETTLE=1`, `T = 4` MTP, P-core pinned `taskset -c 0-15`, all 4 GPU paths live-checked bit-exact vs CPU):

| Profile | Planes / `D_LWE` | Encrypt | Commit | Prep | GPU mine | Denoise | Settle (`tile`) | Custodian dec | Round | **`T = 4` total/call** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_128` (`L = 127`) | `6` / `2560` | `14.30` | `1.08` | `13.20` | `18.18` | `2.57` | `13.83` (`1.02`) | `8.45` | `4.93` | **`77.13 ms`** |
| `everyday_80` (`L = 16`) | `5` / `1472` | `12.17` | `1.01` | `11.20` | `17.21` | `1.88` | **`9.01`** (`1.03`) | **`5.28`** | `5.46` | **`63.82 ms`** (`-17.3%`) |
| `everyday_80` (`L = 1`) | `4` / `1216` | `10.94` | `0.81` | `9.16` | `15.45` | `1.60` | **`9.53`** (`1.03`) | **`5.32`** | `5.78` | **`59.12 ms`** (`-23.4%`) |

Under `DPW_SETTLE=64` (load `6.07`), `standard_128` settlement drops from `18.43 ms/call` (`DPW_SETTLE=1`) to `1.64 ms/call`, cutting total Layer-0 `T = 4` latency from `89.79 ms/call` to `81.49 ms/call`.

### 9.3 End-to-end `Ternary-Bonsai-2.5-27B` (all 64 layers + `output.weight` dark, Mesa RADV)

Coding prompt (`Write a Python function that returns the n-th Fibonacci number using iteration.`, greedy `temp = 0`, `n_draft = 3` for MTP). Dark runs use `-ngl 0 -t 16 -c 512`, `DPW_COMBINE=3pc`, `DPW_PAD=16`, `DPW_HINT_MB=16384` (`118 / 401` priority weights cached in compact `u16` hints).

| Configuration | Per token | `tok/s` | MTP accept | Tile proofs verified | Pre-decrypt `v2` settlements |
|---|---:|---:|---:|---:|---:|
| **Stock Mesa RADV (`-ngl 99`), plain decode** | `26.28 ms` | `38.05` | - | - | - |
| **Stock Mesa RADV (`-ngl 99`), MTP (`n_draft = 3`)** | `21.54 ms` | `46.44` | `81.8%` | - | - |
| **Dark + MTP (`standard_128`, `DPW_SETTLE=64`, prior baseline)** | `15.29 s` | `0.065` | `68.0%` | `4,435 / 4,435` (`0` fail) | `70 / 70` (`0` fail) |
| **Dark + MTP (`standard_128`, `DPW_SETTLE=1`, prior baseline)** | `27.44 s` | `0.036` | `68.0%` | `4,435 / 4,435` (`0` fail) | `4,435 / 4,435` (`0` fail) |
| **Dark + MTP (`standard_128`, `DPW_SETTLE=1`, tightened, load `2.98`)** | **`13.19 s`** | **`0.076`** | **`68.4%`** | **`3,627 / 3,627` (`0` fail)** | **`3,627 / 3,627` (`0` fail)** |
| **Dark plain decode (`standard_128`, `DPW_SETTLE=1`, prior baseline)** | `59.98 s` | `0.017` | - | `5,213 / 5,213` (`0` fail) | `5,213 / 5,213` (`0` fail) |

- **2.08x end-to-end speedup at full 128-bit `DPW_SETTLE=1`:** Tightened full-model `standard_128` MTP (`DPW_SETTLE=1`, settling every single one of `3,627 / 3,627` matmuls before custodian decryption) dropped from `27.44 s/tok` (`0.036 tok/s`) to **`13.19 s/tok` (`0.076 tok/s`, 20 tokens in `263.704 s`)**, beating even the previous `DPW_SETTLE=64` run (`15.29 s/tok`), with `0.800%` mean / `1.209%` max relative `L_2` error and exact greedy output (`def fibonacci(n):`).

Mean per-call breakdown across all 401 routed weights at `T = 4` (`DPW_SETTLE=1`, ms):

| Phase | Prior `standard_128` (`0a2adde6e`) | Tightened `standard_128` (`2,406` calls) | Speedup |
|---|---:|---:|---:|
| Quantize (`int8`) | `0.12` | `0.11` | `1.1x` |
| Compact-MLWE encrypt (`d = 2560`, `populate_g = false`) | `19.16` | **`14.43`** | `1.33x` |
| Cached commitment (`build_split` + AVX2 `keccak_p12_x4`) | `3.47` | **`1.18`** | **`2.94x`** |
| Plane noise prep (CPU, 2-half overlapped with RADV) | `25.59` | **`13.71`** | **`1.87x`** |
| RADV GPU mine (6 planes batched, branchless `ticket_full`) | `19.55` | **`18.32`** | `1.07x` |
| RADV GPU denoise (6 planes full GPU correction) | `11.49` | **`2.15`** | **`5.34x`** |
| Pre-decrypt `verify_tile_registered` + `settle_ciphertext_gemm` | `84.63` (`5.09` tile) | **`14.14`** (`1.30` tile) | **`5.99x`** (`3.92x` tile) |
| Custodian mod-`Q` decrypt (`8x`-fused `u16` hints + 1-pass `PTQ1_0`) | `15.61` | `15.96` | `0.98x` |
| 3PC rotating-dealer `joint_round` (`__divti3`-free) | `4.34` | `4.50` | `0.96x` |
| **Total per routed linear call (`T = 4`)** | **`184.53`** | **`85.02`** | **`2.17x`** |
