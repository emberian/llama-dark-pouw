// GPU host driver for the dpw_mine kernel: Metal (dark-pouw-metal.mm, dark-pouw.metal) or Vulkan
// (dark-pouw-vulkan.cpp, dpw_mine.comp). One backend is compiled in; DPW_HAVE_GPU is set when one is.
#pragma once

#include "dark-pouw.h"

#include <string>
#include <vector>

namespace dpw {

struct gpu_ctx;
struct gpu_weight;

struct gpu_device_info {
    int index = 0;
    std::string name;
    std::string vendor;
    std::string type; // DISCRETE, INTEGRATED, VIRTUAL, CPU, OTHER
    uint64_t vram_mb = 0;
    bool shader_int64 = false;
    bool shader_dot4 = false;
    bool supported = false;
    std::string note;
};

std::vector<gpu_device_info> gpu_list_devices(std::string & err);

// nullptr when the GPU or the kernel is not available; err says why
gpu_ctx * gpu_init(std::string & err);
void gpu_free(gpu_ctx * ctx);
std::string gpu_desc(const gpu_ctx * ctx);
int gpu_device_index(const gpu_ctx * ctx);
// Job row counts the kernel accepts are multiples of this: R for the Metal kernel (full row tiles only), SUB for the
// Vulkan kernel (short last row tile, TM = 16 / 32 / 64 variants).
int gpu_row_multiple(const gpu_ctx * ctx);

gpu_weight * gpu_weight_upload(gpu_ctx * ctx, const tern_weight & w);
void gpu_weight_free(gpu_weight * gw);

// GPU_WONLY: the plain product a1 W mod p (W half of every slab only, no hashing; pl and fr are not read) for the
// miner's denoise term (A' - A) W.
enum gpu_flags { GPU_HASH = 1, GPU_RUNSUM = 2, GPU_NOWEIGHT = 8, GPU_WONLY = 16 };

struct gpu_run {
    double gpu_ms  = 0; // kernel time from the command buffer
    double wall_ms = 0; // upload + kernel + readback
};

// One plane: a1, pl are M x K, fr is R x N. With GPU_NOWEIGHT only pl * F_R is mined (stacked-H cheater, pl = H stack).
bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err);

bool gpu_lpn_mine(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                  const uint32_t * a1, const uint32_t * pl, const uint32_t * fr, uint64_t target, int flags, int64_t n_out,
                  std::vector<uint32_t> & c, mine_stats & st, gpu_run & run, std::string & err);

// Asynchronous form (gpu_async true): begin uploads and submits plane t on slot 0 or 1 and returns; end waits for that
// slot and returns what gpu_mine_plane would. Lets the host prepare the next plane while one mines. Metal: synchronous
// only (gpu_async false; begin/end refuse).
bool gpu_async(const gpu_ctx * ctx);
bool gpu_mine_plane_begin(gpu_ctx * ctx, int slot, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                          const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out, std::string & err);
bool gpu_mine_plane_end(gpu_ctx * ctx, int slot, std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run,
                        std::string & err);

// Multi-plane batched execution: uploads all planes once and dispatches mine (+ optional GPU_WONLY denoise
// D * W and optional 7-bit limb lift_limbs * W^T) in a single command buffer submission.
struct gpu_batch_plane {
    int t = 0;
    const uint8_t * a1 = nullptr;
    const uint8_t * pl = nullptr;
    const uint8_t * fr = nullptr;
    const uint8_t * d_rows = nullptr; // optional M x K (A' - A) mod p for GPU_WONLY denoise
};

struct gpu_batch_out {
    std::vector<std::vector<uint8_t>> c_primes;
    std::vector<std::vector<uint8_t>> dw;       // per plane, n_out x N when d_rows != nullptr
    std::vector<mine_stats> stats;
    std::vector<std::vector<mine_stats>> per_tile;
    std::vector<int32_t> lift_acc;              // lift_rows x N when lift_rows > 0
    double gpu_ms = 0;
    double wall_ms = 0;
};

bool gpu_mine_batch(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                    const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                    const int8_t * lift_limbs, int64_t lift_rows, gpu_batch_out & out, std::string & err);
// Asynchronous form of gpu_mine_batch (when gpu_async(ctx) is true): overlaps host prep of remaining planes with GPU execution.
bool gpu_mine_batch_begin(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                          const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                          const int8_t * lift_limbs, int64_t lift_rows, std::string & err);
bool gpu_mine_batch_end(gpu_ctx * ctx, gpu_batch_out & out, std::string & err);

// GPU evaluation of W^T * vp mod P61 (and W^T * vm mod M61 when vm != nullptr) for O(K N) settlement.
bool gpu_weight_probe_products(gpu_ctx * ctx, gpu_weight * gw, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m,
                               double * gpu_ms, std::string & err);

// Exact int8 x PTQ1_0 -> int32 GEMM on VRAM-resident weight: out[rows x N] = a[rows x K] * W^T.
bool gpu_int8_gemm(gpu_ctx * ctx, gpu_weight * gw, const int8_t * a, int64_t rows,
                   std::vector<int32_t> & out, double * gpu_ms, std::string & err);

// GPU-resident M31 matrix buffer (uint32_t residues in [0, M31)) for L^T, L^T W, and Wprobe.
struct gpu_m31_buf;
gpu_m31_buf * gpu_m31_upload(gpu_ctx * ctx, const uint32_t * data, size_t count, std::string & err);
void gpu_m31_free(gpu_m31_buf * buf);

struct gpu_lpn_mask_in {
    int64_t rows = 0;
    int64_t k = 0;
    int64_t n = 0;
    int64_t t_errors = 0;
    const int32_t  * x = nullptr;       // rows x K in [-128, 127]
    const uint32_t * h_all = nullptr;   // (3 * rows) x LPN_DIM in [0, M31)
    const uint32_t * err_pos = nullptr; // (3 * rows) x t_errors in [0, K)
    const uint32_t * err_val = nullptr; // (3 * rows) x t_errors in [1, M31)
};

struct gpu_lpn_mask_out {
    std::vector<uint32_t> masked;                    // rows x K
    std::array<std::vector<uint32_t>, 3> correction; // 3 x (rows x N)
    std::array<std::vector<uint32_t>, 3> dots;       // 3 x (rows x 4)
    double gpu_ms = 0;
    double wall_ms = 0;
};

// GPU-resident M31 LPN mask expansion, sparse-parity correction, and probe dot products.
bool gpu_lpn_mask_and_correct(gpu_ctx * ctx, gpu_weight * gw,
                              const gpu_m31_buf * lt_buf, const gpu_m31_buf * ltw_buf, const gpu_m31_buf * wprobe_buf,
                              const gpu_lpn_mask_in & in, gpu_lpn_mask_out & out, std::string & err);

// GPU M31 block-slab preparation: A' = A + E_L * E_R (mod M31), P_l = A'_l * F_{L,l} (mod M31).
bool gpu_lpn_prepare_slabs(gpu_ctx * ctx, int64_t m, int64_t k,
                           const uint32_t * a, const uint32_t * el, const uint32_t * er_blocks, const uint32_t * fl_blocks,
                           std::vector<uint32_t> & a1, std::vector<uint32_t> & pl,
                           double * gpu_ms, std::string & err);

// GPU-resident LPN mining and exact denoise to Y = A * W (mod M31).
bool gpu_lpn_solve_and_denoise(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int64_t rows,
                               const header & h, const uint32_t * a, const uint32_t * a1, const uint32_t * pl,
                               const uint32_t * fr, const uint32_t * el, const uint32_t * er,
                               uint64_t target, std::vector<uint32_t> & y, mine_stats & st,
                               double & mine_gpu_ms, double & denoise_gpu_ms, std::string & err);

// Asynchronous form (gpu_async true): begin uploads and submits the chunked mine, the denoise GEMM and the readback,
// and returns with the batch in flight; end waits, reads Y and the best-ticket statistics back, and reports the GPU
// spans of the mine and the denoise. The job, operands and header buffers must stay alive until end. Synchronous
// drivers (gpu_async false) refuse both and the caller runs gpu_lpn_solve_and_denoise instead.
bool gpu_lpn_solve_and_denoise_begin(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int64_t rows,
                                     const header & h, const uint32_t * a, const uint32_t * a1, const uint32_t * pl,
                                     const uint32_t * fr, const uint32_t * el, const uint32_t * er,
                                     uint64_t target, std::string & err);
bool gpu_lpn_solve_and_denoise_end(gpu_ctx * ctx, std::vector<uint32_t> & y, mine_stats & st,
                                   double & mine_gpu_ms, double & denoise_gpu_ms, std::string & err);

// General GPU exact M31 matrix product: C[M x N] = A[M x K] * B[K x N] (mod M31).
bool gpu_m31_gemm(gpu_ctx * ctx, int64_t m, int64_t k, int64_t n,
                  const uint32_t * a, const uint32_t * b, std::vector<uint32_t> & c,
                  double * gpu_ms, std::string & err);

// ---------------------------------------------------------------- StreamReinsPIRe compute (stream-gpu.cpp drives it)

// A device context of its own, on the GPU of `ctx`: the miner's packer thread uses it beside the scans on `ctx`.
// One thread at a time.
struct stream_dev;
struct stream_buf;
enum stream_kernel { SK_COL = 0, SK_DFT, SK_OUT, SK_SCAN, SK_COUNT };

stream_dev * stream_dev_open(gpu_ctx * ctx, std::string & err);
void stream_dev_close(stream_dev * d);
// Runs that a block needs before it counts: 2 on a device that has shown rare wrong results (the block is computed again
// until two runs agree), else 1.
int stream_dev_block_runs(const stream_dev * d);
// Device storage. stream_buf_write and stream_buf_read copy through host memory.
stream_buf * stream_buf_new(stream_dev * d, size_t bytes, std::string & err);
void stream_buf_free(stream_buf * b);
bool stream_buf_write(stream_buf * b, const void * data, size_t len, std::string & err);
bool stream_buf_read(stream_buf * b, void * data, size_t len, std::string & err);
// One kernel run to completion with a 16 byte push block. ring_n selects the build of SK_COL, SK_DFT and SK_OUT (256,
// 2048 or 4096) and is 0 for SK_SCAN. Adds the device time to *ms.
bool stream_dispatch(stream_dev * d, stream_kernel k, int ring_n, const std::vector<stream_buf *> & bufs, const uint32_t push[4],
                     uint32_t gx, uint32_t gy, double * ms, std::string & err);

} // namespace dpw
