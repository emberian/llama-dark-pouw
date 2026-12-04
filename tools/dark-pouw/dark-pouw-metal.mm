#include "dark-pouw-gpu.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <map>

#include "dark-pouw-metal-src.h"

namespace dpw {

struct gpu_best {
    uint64_t best;
    uint32_t winners;
    uint32_t subtiles;
    uint32_t l;
    uint32_t s;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(gpu_best) == 32, "gpu_best layout");

struct gpu_args {
    int32_t  M, K, N, n_out;
    uint32_t p;
    int32_t  t;
    int32_t  flags;
    int32_t  pad;
    uint64_t target;
};

struct gpu_lift_args {
    uint32_t rows, K, N, kt, has_q, pad0, pad1, pad2;
};

struct gpu_settle_args {
    uint32_t K, N, kt, nprobe, has_q, has_m61, chunk_rows, n_chunks;
};

struct gpu_lpn_gemm_args {
    uint32_t M, K, N, mode;
};

struct gpu_lpn_sparse_corr_args {
    uint32_t total_rows, K, N, kt, t_errors, has_q, r_blk, pad;
};

struct gpu_lpn_slab_args {
    uint32_t M, K, kt, add_src;
};

struct gpu_m31_buf {
    id<MTLBuffer> buf;
    size_t count = 0;
};

struct gpu_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    id<MTLComputePipelineState> pso_lpn_t16;
    id<MTLComputePipelineState> pso_lpn_t64;
    id<MTLComputePipelineState> pso_lpn_gemm;
    id<MTLComputePipelineState> pso_lpn_sparse_add;
    id<MTLComputePipelineState> pso_lpn_probe_dots;
    id<MTLComputePipelineState> pso_lpn_sparse_corr;
    id<MTLComputePipelineState> pso_lpn_slab_gemm;
    id<MTLComputePipelineState> pso_lpn_sum_slabs;
    id<MTLComputePipelineState> pso_lpn_sub_rows;
    id<MTLComputePipelineState> pso_lift;
    id<MTLComputePipelineState> pso_settle;
    // Reusable scratch buffers for LPN masking and solving
    id<MTLBuffer> lpn_hsum, lpn_hall, lpn_x, lpn_epos, lpn_eval;
    id<MTLBuffer> lpn_masked, lpn_dots, lpn_corr;
    id<MTLBuffer> lpn_a1, lpn_pl, lpn_fr, lpn_c, lpn_best, lpn_sp, lpn_u, lpn_d;
    int nt = 0;
    int dev_index = 0;
    std::string desc;
};

static id<MTLBuffer> ensure_buf(id<MTLDevice> dev, __strong id<MTLBuffer> & b, size_t bytes) {
    bytes = std::max<size_t>((bytes + 15) / 16 * 16, 16);
    if (!b || b.length < bytes) {
        b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    return b;
}

struct gpu_weight {
    id<MTLBuffer> blocks;
    id<MTLBuffer> q;
    bool has_q = false;
    int64_t n = 0, k = 0;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * fn_name, std::string & err) {
    NSError * e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        err = std::string("no ") + [fn_name UTF8String] + " function";
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) {
        err = std::string("pipeline ") + [fn_name UTF8String] + ": " + [[e description] UTF8String];
        return nil;
    }
    return pso;
}

static id<MTLLibrary> compile_lib(id<MTLDevice> dev, int nt, std::string & err) {
    NSError * e = nil;
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"DPW_NT" : @(nt)};
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:DPW_METAL_SRC] options:opt error:&e];
    if (!lib) {
        err = std::string("library: ") + [[e description] UTF8String];
        return nil;
    }
    return lib;
}

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, int nt, std::string & err, NSString * fn_name = @"dpw_mine") {
    id<MTLLibrary> lib = compile_lib(dev, nt, err);
    if (!lib) return nil;
    id<MTLComputePipelineState> pso = make_pso(dev, lib, fn_name, err);
    if (!pso) return nil;
    if ([fn_name isEqualToString:@"dpw_mine"] && (int) pso.maxTotalThreadsPerThreadgroup < nt) {
        err = "pipeline allows only " + std::to_string((int) pso.maxTotalThreadsPerThreadgroup) + " threads per threadgroup";
        return nil;
    }
    return pso;
}

std::vector<gpu_device_info> gpu_list_devices(std::string & err) {
    @autoreleasepool {
        std::vector<gpu_device_info> out;
        NSArray<id<MTLDevice>> * devs = MTLCopyAllDevices();
        if (!devs || devs.count == 0) {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def) {
                devs = @[def];
            }
        }
        if (!devs || devs.count == 0) {
            err = "no Metal device";
            return out;
        }
        for (NSUInteger i = 0; i < devs.count; ++i) {
            id<MTLDevice> d = devs[i];
            gpu_device_info info;
            info.index = (int) i;
            info.name = [[d name] UTF8String];
            info.vendor = "Apple";
            info.type = d.hasUnifiedMemory ? "INTEGRATED" : "DISCRETE";
            info.vram_mb = (uint64_t) (d.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL));
            info.shader_int64 = true;
            info.shader_dot4 = true;
            info.supported = true;
            info.note = "Metal";
            out.push_back(std::move(info));
        }
        return out;
    }
}

gpu_ctx * gpu_init(std::string & err) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "no Metal device";
            return nullptr;
        }
        gpu_ctx * ctx = new gpu_ctx();
        ctx->dev = dev;
        ctx->queue = [dev newCommandQueue];
        std::string e512, e256, el;
        id<MTLLibrary> lib = compile_lib(dev, 512, e512);
        if (lib) {
            ctx->pso = make_pso(dev, lib, @"dpw_mine", e512);
            if (ctx->pso && (int) ctx->pso.maxTotalThreadsPerThreadgroup < 512) {
                ctx->pso = nil;
            }
        }
        ctx->nt = 512;
        if (!ctx->pso) {
            lib = compile_lib(dev, 256, e256);
            if (lib) {
                ctx->pso = make_pso(dev, lib, @"dpw_mine", e256);
                if (ctx->pso && (int) ctx->pso.maxTotalThreadsPerThreadgroup < 256) {
                    ctx->pso = nil;
                }
            }
            ctx->nt = 256;
        }
        if (!ctx->pso || !lib) {
            err = "512: " + e512 + " | 256: " + e256;
            delete ctx;
            return nullptr;
        }
        ctx->pso_lift            = make_pso(dev, lib, @"dpw_lift", el);
        ctx->pso_settle          = make_pso(dev, lib, @"dpw_settle_probe", el);
        ctx->pso_lpn_t16         = make_pso(dev, lib, @"lpn_pouw_t16", el);
        ctx->pso_lpn_t64         = make_pso(dev, lib, @"lpn_pouw_t64", el);
        ctx->pso_lpn_gemm        = make_pso(dev, lib, @"lpn_m31_gemm", el);
        ctx->pso_lpn_sparse_add  = make_pso(dev, lib, @"lpn_sparse_add", el);
        ctx->pso_lpn_probe_dots  = make_pso(dev, lib, @"lpn_probe_dots", el);
        ctx->pso_lpn_sparse_corr = make_pso(dev, lib, @"lpn_sparse_corr", el);
        ctx->pso_lpn_slab_gemm   = make_pso(dev, lib, @"lpn_slab_gemm", el);
        ctx->pso_lpn_sum_slabs   = make_pso(dev, lib, @"lpn_sum_slabs", el);
        ctx->pso_lpn_sub_rows    = make_pso(dev, lib, @"lpn_sub_rows", el);
        ctx->desc = std::string([[dev name] UTF8String]) + ", dpw_mine " + std::to_string(ctx->nt) + " threads/threadgroup";
        return ctx;
    }
}

void gpu_free(gpu_ctx * ctx) { delete ctx; }

std::string gpu_desc(const gpu_ctx * ctx) { return ctx ? ctx->desc : "none"; }

int gpu_device_index(const gpu_ctx * ctx) { return ctx ? ctx->dev_index : -1; }

int gpu_row_multiple(const gpu_ctx *) { return SUB; }

bool gpu_async(const gpu_ctx *) { return false; }

bool gpu_mine_plane_begin(gpu_ctx *, int, gpu_weight *, int64_t, int64_t, int64_t, int, const header &, const uint8_t *, const uint8_t *, const uint8_t *,
                          uint64_t, int, int64_t, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_plane_end(gpu_ctx *, int, std::vector<uint8_t> &, mine_stats &, std::vector<mine_stats> *, gpu_run &, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

gpu_weight * gpu_weight_upload(gpu_ctx * ctx, const tern_weight & w) {
    gpu_weight * gw = new gpu_weight();
    gw->n = w.n;
    gw->k = w.k;
    const size_t nb = (size_t) w.n * (w.k / R);
    gw->blocks = [ctx->dev newBufferWithBytes:w.blocks length:nb * PTQ1_BLOCK_BYTES options:MTLResourceStorageModeShared];
    gw->has_q = !w.q.empty();
    if (gw->has_q) {
        gw->q = [ctx->dev newBufferWithBytes:w.q.data() length:nb options:MTLResourceStorageModeShared];
    } else {
        gw->q = [ctx->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }
    return gw;
}

void gpu_weight_free(gpu_weight * gw) { delete gw; }

template<class F>
static bool mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const F * a1, const F * pl, const F * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<F> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        if (!ctx || m <= 0 || k <= 0 || n <= 0 || m % SUB || k % R || n % R || (gw && (gw->n != n || gw->k != k))) {
            err = "bad shape";
            return false;
        }
        constexpr bool lpn = sizeof(F) == 4;
        const bool lpn_small = lpn && m < 64;
        id<MTLComputePipelineState> pipe = lpn ? (lpn_small ? ctx->pso_lpn_t16 : ctx->pso_lpn_t64) : ctx->pso;
        if (!pipe) {
            err = "Metal pipeline unavailable";
            return false;
        }
        const int row_edge = lpn ? (lpn_small ? 16 : 64) : R;
        const int col_edge = lpn ? 64 : R;
        const int tg_threads = lpn ? (lpn_small ? 128 : 256) : ctx->nt;
        const int64_t mt = (m + row_edge - 1) / row_edge, nt = n / col_edge;
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> b_a1 = [dev newBufferWithBytes:(a1 ? a1 : pl) length:(size_t) (m * k) * sizeof(F) options:sh];
        id<MTLBuffer> b_pl = pl ? [dev newBufferWithBytes:pl length:(size_t) (m * k) * sizeof(F) options:sh] : b_a1;
        id<MTLBuffer> b_fr = fr ? [dev newBufferWithBytes:fr length:(size_t) (R * n) * sizeof(F) options:sh] : [dev newBufferWithLength:16 options:sh];
        uint64_t mid[25];
        if (lpn) lpn_midstate(h, mid); else h.ticket_midstate(mid);
        id<MTLBuffer> b_mid = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
        id<MTLBuffer> b_c = [dev newBufferWithLength:(size_t) (n_out_buf * n) * sizeof(F) options:sh];
        id<MTLBuffer> b_best = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
        id<MTLBuffer> b_wdummy = nil;
        if (!gw) {
            b_wdummy = [dev newBufferWithLength:16 options:sh];
        }

        if (!b_a1 || !b_pl || !b_fr || !b_mid || !b_c || !b_best || (gw && (!gw->blocks || !gw->q))) {
            err = "Metal buffer allocation failed";
            return false;
        }
        gpu_args args = {};
        args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) n_out;
        args.p = PRIMES[t];
        args.t = t;
        args.flags = flags | (gw && gw->has_q ? 4 : 0);
        args.target = target;

        // Bound each submission on display GPUs while retaining global ticket coordinates.
        const int64_t minimum = std::max<int64_t>(1, (1 << 12) / (k / R));
        int64_t limit = lpn ? std::max<int64_t>(1, (1 << 17) / (k / R)) : mt * nt;
        run.gpu_ms = 0;
        for (int64_t base = 0; base < mt * nt;) {
            const int64_t count = std::min(mt * nt - base, limit);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_a1 offset:0 atIndex:1];
            [enc setBuffer:b_pl offset:0 atIndex:2];
            [enc setBuffer:(gw ? gw->blocks : b_wdummy) offset:0 atIndex:3];
            [enc setBuffer:(gw ? gw->q : b_wdummy) offset:0 atIndex:4];
            [enc setBuffer:b_fr offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_c offset:0 atIndex:7];
            [enc setBuffer:b_best offset:0 atIndex:8];
            if (lpn) {
                const uint32_t origin = (uint32_t) base;
                [enc setBytes:&origin length:sizeof(origin) atIndex:9];
            }
            const MTLSize grid = lpn ? MTLSizeMake((NSUInteger) count, 1, 1) : MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake((NSUInteger) tg_threads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                if (lpn && limit > minimum && (cb.error.code == MTLCommandBufferErrorInternal || cb.error.code == MTLCommandBufferErrorTimeout)) {
                    limit = std::max(minimum, limit / 4);
                    continue;
                }
                err = std::string(flags & GPU_WONLY ? "denoise command buffer failed: " : "mining command buffer failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
                return false;
            }
            run.gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            base += count;
        }

        c_prime.assign((const F *) b_c.contents, (const F *) b_c.contents + n_out_buf * n);
        const gpu_best * gb = (const gpu_best *) b_best.contents;
        st = mine_stats();
        if (per_tile) {
            per_tile->assign((size_t) (mt * nt), mine_stats());
        }
        for (int64_t q = 0; q < mt * nt; ++q) {
            mine_stats s;
            s.subtiles = gb[q].subtiles;
            s.winners = gb[q].winners;
            s.best = gb[q].best;
            if (lpn) {
                s.bi = (uint16_t) gb[q].pad0;
                s.bj = (uint16_t) gb[q].pad1;
            } else {
                s.bi = (uint16_t) (q / nt);
                s.bj = (uint16_t) (q % nt);
            }
            s.bl = (uint16_t) gb[q].l;
            s.su = (uint8_t) (gb[q].s / 8);
            s.sv = (uint8_t) (gb[q].s % 8);
            st.merge(s);
            if (per_tile) {
                (*per_tile)[(size_t) q] = s;
            }
        }
        run.wall_ms = now_ms() - t0;
        return true;
    }
}

bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    return mine_plane(ctx, gw, m, k, n, t, h, a1, pl, fr, target, flags, n_out, c_prime, st, per_tile, run, err);
}

bool gpu_lpn_mine(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                  const uint32_t * a1, const uint32_t * pl, const uint32_t * fr, uint64_t target, int flags, int64_t n_out,
                  std::vector<uint32_t> & c, mine_stats & st, gpu_run & run, std::string & err) {
    if (!ctx || !gw || !lpn_shape(m, k, n) || !a1 || n_out <= 0 || n_out > m || (flags & ~(GPU_HASH | GPU_WONLY)) || (!(flags & GPU_WONLY) && (!pl || !fr))) {
        err = "invalid LPN operands";
        return false;
    }
    return mine_plane(ctx, gw, m, k, n, 0, h, a1, pl, fr, target, flags, n_out, c, st, nullptr, run, err);
}

bool gpu_mine_batch_begin(gpu_ctx *, gpu_weight *, int64_t, int64_t, int64_t, const header &,
                          const std::vector<gpu_batch_plane> &, uint64_t, int, int64_t,
                          const int8_t *, int64_t, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_batch_end(gpu_ctx *, gpu_batch_out &, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_lpn_solve_and_denoise_begin(gpu_ctx *, gpu_weight *, int64_t, int64_t, int64_t, int64_t, const header &,
                                     const uint32_t *, const uint32_t *, const uint32_t *, const uint32_t *,
                                     const uint32_t *, const uint32_t *, uint64_t, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_lpn_solve_and_denoise_end(gpu_ctx *, std::vector<uint32_t> &, mine_stats &, double &, double &, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_batch(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                    const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                    const int8_t * lift_limbs, int64_t lift_rows, gpu_batch_out & out, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        const int np = (int) planes.size();
        if (!ctx || !gw || np <= 0 || m <= 0 || m % SUB || k % R || n % R || gw->n != n || gw->k != k) {
            err = "bad Metal batch shape";
            return false;
        }
        const int64_t mt = row_tiles(m), nt = n / R, kt = k / R;
        const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;

        uint64_t mid[25];
        h.ticket_midstate(mid);
        id<MTLBuffer> b_mid = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        std::vector<id<MTLBuffer>> b_c((size_t) np), b_best((size_t) np), b_dw((size_t) np), b_dbest((size_t) np);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso];
        for (int pi = 0; pi < np; ++pi) {
            const auto & bp = planes[(size_t) pi];
            id<MTLBuffer> b_a1 = [dev newBufferWithBytes:bp.a1 length:(size_t) (m * k) options:sh];
            id<MTLBuffer> b_pl = [dev newBufferWithBytes:bp.pl length:(size_t) (m * k) options:sh];
            id<MTLBuffer> b_fr = [dev newBufferWithBytes:bp.fr length:(size_t) (R * n) options:sh];
            b_c[(size_t) pi] = [dev newBufferWithLength:(size_t) (n_out_buf * n) options:sh];
            b_best[(size_t) pi] = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
            gpu_args args = {};
            args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) n_out;
            args.p = PRIMES[bp.t]; args.t = bp.t;
            args.flags = flags | (gw->has_q ? 4 : 0);
            args.target = target;
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_a1 offset:0 atIndex:1];
            [enc setBuffer:b_pl offset:0 atIndex:2];
            [enc setBuffer:gw->blocks offset:0 atIndex:3];
            [enc setBuffer:gw->q offset:0 atIndex:4];
            [enc setBuffer:b_fr offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_c[(size_t) pi] offset:0 atIndex:7];
            [enc setBuffer:b_best[(size_t) pi] offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) ctx->nt, 1, 1)];
            if (bp.d_rows) {
                id<MTLBuffer> b_d = [dev newBufferWithBytes:bp.d_rows length:(size_t) (m * k) options:sh];
                b_dw[(size_t) pi] = [dev newBufferWithLength:(size_t) (n_out_buf * n) options:sh];
                b_dbest[(size_t) pi] = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
                args.flags = gw->has_q ? 4 : 0;
                args.target = 0;
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:b_d offset:0 atIndex:1];
                [enc setBuffer:b_pl offset:0 atIndex:2];
                [enc setBuffer:b_dw[(size_t) pi] offset:0 atIndex:7];
                [enc setBuffer:b_dbest[(size_t) pi] offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) ctx->nt, 1, 1)];
            }
        }
        id<MTLBuffer> b_lout = nil;
        const bool do_lift = lift_limbs != nullptr && lift_rows > 0 && ctx->pso_lift != nil;
        if (do_lift) {
            id<MTLBuffer> b_lin = [dev newBufferWithBytes:lift_limbs length:(size_t) (lift_rows * k) options:sh];
            b_lout = [dev newBufferWithLength:(size_t) (lift_rows * n) * sizeof(int32_t) options:sh];
            gpu_lift_args la = {(uint32_t) lift_rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};
            [enc setComputePipelineState:ctx->pso_lift];
            [enc setBytes:&la length:sizeof(la) atIndex:0];
            [enc setBuffer:b_lin offset:0 atIndex:1];
            [enc setBuffer:gw->blocks offset:0 atIndex:2];
            [enc setBuffer:gw->q offset:0 atIndex:3];
            [enc setBuffer:b_lout offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + R - 1) / R), (NSUInteger) ((lift_rows + 15) / 16), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal batch failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        out.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        out.c_primes.resize((size_t) np);
        out.dw.resize((size_t) np);
        out.stats.assign((size_t) np, mine_stats());
        out.per_tile.assign((size_t) np, std::vector<mine_stats>((size_t) (mt * nt)));
        for (int pi = 0; pi < np; ++pi) {
            out.c_primes[(size_t) pi].assign((const uint8_t *) b_c[(size_t) pi].contents, (const uint8_t *) b_c[(size_t) pi].contents + n_out_buf * n);
            if (planes[(size_t) pi].d_rows) {
                out.dw[(size_t) pi].assign((const uint8_t *) b_dw[(size_t) pi].contents, (const uint8_t *) b_dw[(size_t) pi].contents + n_out_buf * n);
            } else {
                out.dw[(size_t) pi].clear();
            }
            const gpu_best * gb = (const gpu_best *) b_best[(size_t) pi].contents;
            for (int64_t q = 0; q < mt * nt; ++q) {
                mine_stats s;
                s.subtiles = gb[q].subtiles; s.winners = gb[q].winners; s.best = gb[q].best;
                s.bi = (uint16_t) (q / nt); s.bj = (uint16_t) (q % nt);
                s.bl = (uint16_t) gb[q].l; s.su = (uint8_t) (gb[q].s / 8); s.sv = (uint8_t) (gb[q].s % 8);
                out.stats[(size_t) pi].merge(s);
                out.per_tile[(size_t) pi][(size_t) q] = s;
            }
        }
        if (do_lift) {
            out.lift_acc.resize((size_t) (lift_rows * n));
            memcpy(out.lift_acc.data(), b_lout.contents, out.lift_acc.size() * sizeof(int32_t));
        } else {
            out.lift_acc.clear();
        }
        out.wall_ms = now_ms() - t0;
        return true;
    }
}

bool gpu_weight_probe_products(gpu_ctx * ctx, gpu_weight * gw, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m,
                               double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !gw || !ctx->pso_settle || nprobe < 1 || nprobe > 3 || !vp) {
            err = "bad Metal settle probe args";
            return false;
        }
        const int64_t k = gw->k, n = gw->n, kt = k / R;
        const bool do_m61 = vm != nullptr;
        const int64_t n_chunks = std::min<int64_t>(32, std::max<int64_t>(1, (n + 255) / 256));
        const int64_t chunk_rows = (n + n_chunks - 1) / n_chunks;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;

        id<MTLBuffer> b_vp = [dev newBufferWithLength:(size_t) n * 4 * sizeof(uint64_t) options:sh];
        id<MTLBuffer> b_vm = [dev newBufferWithLength:(do_m61 ? (size_t) n * 4 * sizeof(uint64_t) : 32) options:sh];
        uint64_t * pp = (uint64_t *) b_vp.contents;
        for (int64_t r = 0; r < n; ++r) {
            for (int s = 0; s < nprobe; ++s) pp[r * 4 + s] = vp[(size_t) r * (size_t) nprobe + (size_t) s];
        }
        if (do_m61) {
            uint64_t * pm = (uint64_t *) b_vm.contents;
            for (int64_t r = 0; r < n; ++r) {
                for (int s = 0; s < nprobe; ++s) pm[r * 4 + s] = vm[(size_t) r * (size_t) nprobe + (size_t) s];
            }
        }
        id<MTLBuffer> b_op = [dev newBufferWithLength:(size_t) n_chunks * (size_t) k * 4 * sizeof(uint64_t) options:sh];
        id<MTLBuffer> b_om = [dev newBufferWithLength:(do_m61 ? (size_t) n_chunks * (size_t) k * 4 * sizeof(uint64_t) : 32) options:sh];

        gpu_settle_args sa = {(uint32_t) k, (uint32_t) n, (uint32_t) kt, (uint32_t) nprobe,
                              gw->has_q ? 1u : 0u, do_m61 ? 1u : 0u, (uint32_t) chunk_rows, (uint32_t) n_chunks};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_settle];
        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
        [enc setBuffer:gw->blocks offset:0 atIndex:1];
        [enc setBuffer:gw->q offset:0 atIndex:2];
        [enc setBuffer:b_vp offset:0 atIndex:3];
        [enc setBuffer:b_vm offset:0 atIndex:4];
        [enc setBuffer:b_op offset:0 atIndex:5];
        [enc setBuffer:b_om offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) kt, (NSUInteger) n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(R, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal settle probe failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;

        constexpr uint64_t MP61 = (1ULL << 61) - (1ULL << 54) + 1ULL;
        constexpr uint64_t MM61 = (1ULL << 61) - 1ULL;
        const uint64_t * op = (const uint64_t *) b_op.contents;
        const uint64_t * om = do_m61 ? (const uint64_t *) b_om.contents : nullptr;
        wv_p.assign((size_t) k * (size_t) nprobe, 0);
        wv_m.assign(do_m61 ? (size_t) k * (size_t) nprobe : 0, 0);
        for (int64_t ch = 0; ch < n_chunks; ++ch) {
            const uint64_t * cp = op + ch * k * 4;
            for (int64_t e = 0; e < k; ++e) {
                for (int s = 0; s < nprobe; ++s) {
                    uint64_t sum = wv_p[(size_t) e * (size_t) nprobe + (size_t) s] + cp[e * 4 + s];
                    wv_p[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= MP61 ? sum - MP61 : sum;
                }
            }
            if (do_m61) {
                const uint64_t * cm = om + ch * k * 4;
                for (int64_t e = 0; e < k; ++e) {
                    for (int s = 0; s < nprobe; ++s) {
                        uint64_t sum = wv_m[(size_t) e * (size_t) nprobe + (size_t) s] + cm[e * 4 + s];
                        wv_m[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= MM61 ? sum - MM61 : sum;
                    }
                }
            }
        }
        return true;
    }
}

bool gpu_int8_gemm(gpu_ctx * ctx, gpu_weight * gw, const int8_t * a, int64_t rows,
                   std::vector<int32_t> & out, double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !gw || !ctx->pso_lift || !a || rows <= 0) {
            err = "bad Metal int8 gemm args";
            return false;
        }
        const int64_t k = gw->k, n = gw->n, kt = k / R;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;
        id<MTLBuffer> b_in = [dev newBufferWithBytes:a length:(size_t) rows * (size_t) k options:sh];
        id<MTLBuffer> b_out = [dev newBufferWithLength:(size_t) rows * (size_t) n * sizeof(int32_t) options:sh];
        gpu_lift_args la = {(uint32_t) rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lift];
        [enc setBytes:&la length:sizeof(la) atIndex:0];
        [enc setBuffer:b_in offset:0 atIndex:1];
        [enc setBuffer:gw->blocks offset:0 atIndex:2];
        [enc setBuffer:gw->q offset:0 atIndex:3];
        [enc setBuffer:b_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + R - 1) / R), (NSUInteger) ((rows + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal int8 gemm failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        out.resize((size_t) rows * (size_t) n);
        memcpy(out.data(), b_out.contents, out.size() * sizeof(int32_t));
        return true;
    }
}

gpu_m31_buf * gpu_m31_upload(gpu_ctx * ctx, const uint32_t * data, size_t count, std::string & err) {
    @autoreleasepool {
        if (!ctx || !data || count == 0) {
            err = "bad Metal M31 upload args";
            return nullptr;
        }
        id<MTLBuffer> buf = [ctx->dev newBufferWithBytes:data length:count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!buf) {
            err = "Metal M31 buffer allocation failed";
            return nullptr;
        }
        gpu_m31_buf * mb = new gpu_m31_buf();
        mb->buf = buf;
        mb->count = count;
        return mb;
    }
}

void gpu_m31_free(gpu_m31_buf * buf) { delete buf; }

bool gpu_m31_gemm(gpu_ctx * ctx, int64_t m, int64_t k, int64_t n,
                  const uint32_t * a, const uint32_t * b, std::vector<uint32_t> & c,
                  double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !ctx->pso_lpn_gemm || m <= 0 || k <= 0 || n <= 0 || !a || !b) {
            err = "bad Metal M31 GEMM args";
            return false;
        }
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> ba = [dev newBufferWithBytes:a length:(size_t) m * (size_t) k * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bb = [dev newBufferWithBytes:b length:(size_t) k * (size_t) n * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bc = [dev newBufferWithLength:(size_t) m * (size_t) n * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bd = [dev newBufferWithLength:16 options:sh];
        if (!ba || !bb || !bc || !bd) {
            err = "Metal M31 GEMM buffer allocation failed";
            return false;
        }
        gpu_lpn_gemm_args ga = {(uint32_t) m, (uint32_t) k, (uint32_t) n, 0u};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lpn_gemm];
        [enc setBytes:&ga length:sizeof(ga) atIndex:0];
        [enc setBuffer:ba offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:bd offset:0 atIndex:3];
        [enc setBuffer:bc offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + 63) / 64), (NSUInteger) ((m + 63) / 64), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal M31 GEMM failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        c.assign((const uint32_t *) bc.contents, (const uint32_t *) bc.contents + (size_t) m * (size_t) n);
        return true;
    }
}

bool gpu_lpn_mask_and_correct(gpu_ctx * ctx, gpu_weight * gw,
                              const gpu_m31_buf * lt_buf, const gpu_m31_buf * ltw_buf, const gpu_m31_buf * wprobe_buf,
                              const gpu_lpn_mask_in & in, gpu_lpn_mask_out & out, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        if (!ctx || !gw || !lt_buf || !ltw_buf || !wprobe_buf || !ctx->pso_lpn_gemm || !ctx->pso_lpn_sparse_add ||
            !ctx->pso_lpn_probe_dots || !ctx->pso_lpn_sparse_corr || in.rows <= 0 || in.k <= 0 || in.n <= 0 ||
            in.t_errors <= 0 || !in.x || !in.h_all || !in.err_pos || !in.err_val || gw->k != in.k || gw->n != in.n) {
            err = "bad Metal LPN mask args";
            return false;
        }
        const int64_t rows = in.rows, k = in.k, n = in.n, te = in.t_errors;
        const int64_t total_rows = 3 * rows;
        const size_t hsum_elems = (size_t) rows * LPN_DIM;
        const size_t hall_elems = (size_t) total_rows * LPN_DIM;
        const size_t x_elems    = (size_t) rows * (size_t) k;
        const size_t err_elems  = (size_t) total_rows * (size_t) te;
        const size_t corr_elems = (size_t) total_rows * (size_t) n;
        const size_t dots_elems = (size_t) total_rows * 4;

        id<MTLDevice> dev = ctx->dev;
        id<MTLBuffer> b_hsum   = ensure_buf(dev, ctx->lpn_hsum,   hsum_elems * sizeof(uint32_t));
        id<MTLBuffer> b_hall   = ensure_buf(dev, ctx->lpn_hall,   hall_elems * sizeof(uint32_t));
        id<MTLBuffer> b_x      = ensure_buf(dev, ctx->lpn_x,      x_elems * sizeof(int32_t));
        id<MTLBuffer> b_epos   = ensure_buf(dev, ctx->lpn_epos,   err_elems * sizeof(uint32_t));
        id<MTLBuffer> b_eval   = ensure_buf(dev, ctx->lpn_eval,   err_elems * sizeof(uint32_t));
        id<MTLBuffer> b_masked = ensure_buf(dev, ctx->lpn_masked, x_elems * sizeof(uint32_t));
        id<MTLBuffer> b_dots   = ensure_buf(dev, ctx->lpn_dots,   dots_elems * sizeof(uint32_t));
        id<MTLBuffer> b_corr   = ensure_buf(dev, ctx->lpn_corr,   corr_elems * sizeof(uint32_t));
        if (!b_hsum || !b_hall || !b_x || !b_epos || !b_eval || !b_masked || !b_dots || !b_corr) {
            err = "Metal LPN mask buffer allocation failed";
            return false;
        }

        // Copy inputs + form H_sum = H_0 + H_1 + H_2 (mod M31) for single-pass dense mask expansion.
        memcpy(b_hall.contents, in.h_all, hall_elems * sizeof(uint32_t));
        memcpy(b_x.contents, in.x, x_elems * sizeof(int32_t));
        memcpy(b_epos.contents, in.err_pos, err_elems * sizeof(uint32_t));
        memcpy(b_eval.contents, in.err_val, err_elems * sizeof(uint32_t));
        {
            uint32_t * hs = (uint32_t *) b_hsum.contents;
            const uint32_t * h0 = in.h_all;
            const uint32_t * h1 = in.h_all + hsum_elems;
            const uint32_t * h2 = in.h_all + 2 * hsum_elems;
            for (size_t i = 0; i < hsum_elems; ++i) {
                uint64_t s = (uint64_t) h0[i] + h1[i] + h2[i];
                s = (s & M31) + (s >> 31);
                uint32_t r = (uint32_t) s;
                hs[i] = r >= M31 ? r - M31 : r;
            }
        }

        // Command buffer 1: masked = H_sum * L^T + X + S_0 + S_1 + S_2, dots = masked * Wprobe^T, corr = H_all * LTW.
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

        // 1. masked = H_sum * L^T + signed31(X)
        {
            gpu_lpn_gemm_args ga = {(uint32_t) rows, (uint32_t) LPN_DIM, (uint32_t) k, 1u};
            [enc1 setComputePipelineState:ctx->pso_lpn_gemm];
            [enc1 setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc1 setBuffer:b_hsum offset:0 atIndex:1];
            [enc1 setBuffer:lt_buf->buf offset:0 atIndex:2];
            [enc1 setBuffer:b_x offset:0 atIndex:3];
            [enc1 setBuffer:b_masked offset:0 atIndex:4];
            [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger) ((k + 63) / 64), (NSUInteger) ((rows + 63) / 64), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 2. masked += S_c for c = 0, 1, 2 (distinct positions per custodian -> zero atomics)
        {
            const uint32_t n_thr = (uint32_t) (rows * te);
            const NSUInteger n_tg = (NSUInteger) ((n_thr + 255) / 256);
            [enc1 setComputePipelineState:ctx->pso_lpn_sparse_add];
            [enc1 setBuffer:b_epos offset:0 atIndex:1];
            [enc1 setBuffer:b_eval offset:0 atIndex:2];
            [enc1 setBuffer:b_masked offset:0 atIndex:3];
            for (uint32_t c = 0; c < 3; ++c) {
                [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t sa[4] = {(uint32_t) rows, (uint32_t) k, (uint32_t) te, c};
                [enc1 setBytes:sa length:sizeof(sa) atIndex:0];
                [enc1 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        // 3. dots = masked * Wprobe^T
        {
            [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t pa[4] = {(uint32_t) rows, (uint32_t) k, 12u, 0u};
            [enc1 setComputePipelineState:ctx->pso_lpn_probe_dots];
            [enc1 setBytes:pa length:sizeof(pa) atIndex:0];
            [enc1 setBuffer:b_masked offset:0 atIndex:1];
            [enc1 setBuffer:wprobe_buf->buf offset:0 atIndex:2];
            [enc1 setBuffer:b_dots offset:0 atIndex:3];
            [enc1 dispatchThreadgroups:MTLSizeMake(12, (NSUInteger) rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 4. corr = H_all * LTW (all 3 custodians stacked)
        {
            gpu_lpn_gemm_args ga = {(uint32_t) total_rows, (uint32_t) LPN_DIM, (uint32_t) n, 0u};
            [enc1 setComputePipelineState:ctx->pso_lpn_gemm];
            [enc1 setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc1 setBuffer:b_hall offset:0 atIndex:1];
            [enc1 setBuffer:ltw_buf->buf offset:0 atIndex:2];
            [enc1 setBuffer:b_x offset:0 atIndex:3];
            [enc1 setBuffer:b_corr offset:0 atIndex:4];
            [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + 63) / 64), (NSUInteger) ((total_rows + 63) / 64), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 5. corr += S_all * W (weight-stationary decoded-shared-memory PTQ1_0 sparse-parity correction)
        {
            [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const uint32_t r_blk = total_rows <= 128 ? 64u : 256u;
            gpu_lpn_sparse_corr_args ca = {
                (uint32_t) total_rows, (uint32_t) k, (uint32_t) n, (uint32_t) (k / R),
                (uint32_t) te, gw->has_q ? 1u : 0u, r_blk, 0u
            };
            [enc1 setComputePipelineState:ctx->pso_lpn_sparse_corr];
            [enc1 setBytes:&ca length:sizeof(ca) atIndex:0];
            [enc1 setBuffer:gw->blocks offset:0 atIndex:1];
            [enc1 setBuffer:gw->q offset:0 atIndex:2];
            [enc1 setBuffer:b_epos offset:0 atIndex:3];
            [enc1 setBuffer:b_eval offset:0 atIndex:4];
            [enc1 setBuffer:b_corr offset:0 atIndex:5];
            [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger) (n / 4), (NSUInteger) ((total_rows + r_blk - 1) / r_blk), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc1 endEncoding];
        [cb1 commit];
        [cb1 waitUntilCompleted];
        if (cb1.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal LPN mask+correction failed: ") + (cb1.error ? [[cb1.error description] UTF8String] : "?");
            return false;
        }
        out.gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1e3;
        out.masked.assign((const uint32_t *) b_masked.contents, (const uint32_t *) b_masked.contents + x_elems);
        const uint32_t * corr_ptr = (const uint32_t *) b_corr.contents;
        const uint32_t * dots_ptr = (const uint32_t *) b_dots.contents;
        const size_t one_corr = (size_t) rows * (size_t) n;
        const size_t one_dots = (size_t) rows * 4;
        for (int c = 0; c < 3; ++c) {
            out.correction[c].assign(corr_ptr + (size_t) c * one_corr, corr_ptr + (size_t) (c + 1) * one_corr);
            out.dots[c].assign(dots_ptr + (size_t) c * one_dots, dots_ptr + (size_t) (c + 1) * one_dots);
        }
        out.wall_ms = now_ms() - t0;
        return true;
    }
}

bool gpu_lpn_prepare_slabs(gpu_ctx * ctx, int64_t m, int64_t k,
                           const uint32_t * a, const uint32_t * el, const uint32_t * er_blocks, const uint32_t * fl_blocks,
                           std::vector<uint32_t> & a1, std::vector<uint32_t> & pl,
                           double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !ctx->pso_lpn_slab_gemm || m <= 0 || k <= 0 || k % R || !a || !el || !er_blocks || !fl_blocks) {
            err = "bad Metal LPN prepare args";
            return false;
        }
        const int64_t kt = k / R;
        const size_t mk = (size_t) m * (size_t) k;
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> ba  = [dev newBufferWithBytes:a         length:mk * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bel = [dev newBufferWithBytes:el        length:(size_t) m * R * sizeof(uint32_t) options:sh];
        id<MTLBuffer> ber = [dev newBufferWithBytes:er_blocks length:(size_t) kt * R * R * sizeof(uint32_t) options:sh];
        id<MTLBuffer> bfl = [dev newBufferWithBytes:fl_blocks length:(size_t) kt * R * R * sizeof(uint32_t) options:sh];
        id<MTLBuffer> ba1 = ensure_buf(dev, ctx->lpn_a1, mk * sizeof(uint32_t));
        id<MTLBuffer> bpl = ensure_buf(dev, ctx->lpn_pl, mk * sizeof(uint32_t));
        if (!ba || !bel || !ber || !bfl || !ba1 || !bpl) {
            err = "Metal LPN prepare buffer allocation failed";
            return false;
        }
        const MTLSize grid = MTLSizeMake((NSUInteger) (kt * 2), (NSUInteger) ((m + 63) / 64), 1);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lpn_slab_gemm];
        gpu_lpn_slab_args sa1 = {(uint32_t) m, (uint32_t) k, (uint32_t) kt, 1u};
        [enc setBytes:&sa1 length:sizeof(sa1) atIndex:0];
        [enc setBuffer:bel offset:0 atIndex:1];
        [enc setBuffer:ber offset:0 atIndex:2];
        [enc setBuffer:ba  offset:0 atIndex:3];
        [enc setBuffer:ba1 offset:0 atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        gpu_lpn_slab_args sa2 = {(uint32_t) m, (uint32_t) k, (uint32_t) kt, 0u};
        [enc setBytes:&sa2 length:sizeof(sa2) atIndex:0];
        [enc setBuffer:ba1 offset:0 atIndex:1];
        [enc setBuffer:bfl offset:0 atIndex:2];
        [enc setBuffer:ba  offset:0 atIndex:3];
        [enc setBuffer:bpl offset:0 atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal LPN prepare failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        a1.assign((const uint32_t *) ba1.contents, (const uint32_t *) ba1.contents + mk);
        pl.assign((const uint32_t *) bpl.contents, (const uint32_t *) bpl.contents + mk);
        return true;
    }
}

bool gpu_lpn_solve_and_denoise(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int64_t rows,
                               const header & h, const uint32_t * a, const uint32_t * a1, const uint32_t * pl,
                               const uint32_t * fr, const uint32_t * el, const uint32_t * er,
                               uint64_t target, std::vector<uint32_t> & y, mine_stats & st,
                               double & mine_gpu_ms, double & denoise_gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !gw || !lpn_shape(m, k, n) || rows <= 0 || rows > m || !a || !a1 || !pl || !fr ||
            !ctx->pso_lpn_t16 || !ctx->pso_lpn_t64 || !ctx->pso_lpn_gemm || !ctx->pso_lpn_sum_slabs || !ctx->pso_lpn_sub_rows) {
            err = "bad Metal LPN solve_and_denoise args";
            return false;
        }
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        const size_t mk = (size_t) m * (size_t) k;
        const size_t rn = (size_t) R * (size_t) n;
        const size_t out_elems = (size_t) rows * (size_t) n;
        const bool lpn_small = m < 64;
        const int row_edge = lpn_small ? 16 : 64;
        const int tg_threads = lpn_small ? 128 : 256;
        const int64_t mt = (m + row_edge - 1) / row_edge, nt = n / 64;

        id<MTLBuffer> b_a1   = ensure_buf(dev, ctx->lpn_a1,   mk * sizeof(uint32_t));
        id<MTLBuffer> b_pl   = ensure_buf(dev, ctx->lpn_pl,   mk * sizeof(uint32_t));
        id<MTLBuffer> b_fr   = ensure_buf(dev, ctx->lpn_fr,   rn * sizeof(uint32_t));
        id<MTLBuffer> b_c    = ensure_buf(dev, ctx->lpn_c,    out_elems * sizeof(uint32_t));
        id<MTLBuffer> b_best = ensure_buf(dev, ctx->lpn_best, (size_t) (mt * nt) * sizeof(gpu_best));
        id<MTLBuffer> b_sp   = ensure_buf(dev, ctx->lpn_sp,   (size_t) rows * R * sizeof(uint32_t));
        uint64_t mid[25];
        lpn_midstate(h, mid);
        id<MTLBuffer> b_mid  = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        id<MTLBuffer> b_dum  = [dev newBufferWithLength:16 options:sh];
        if (!b_a1 || !b_pl || !b_fr || !b_c || !b_best || !b_sp || !b_mid || !b_dum) {
            err = "Metal LPN solve buffer allocation failed";
            return false;
        }
        memcpy(b_a1.contents, a1, mk * sizeof(uint32_t));
        memcpy(b_pl.contents, pl, mk * sizeof(uint32_t));
        memcpy(b_fr.contents, fr, rn * sizeof(uint32_t));

        // Phase 1: Mine (a1, pl, fr) -> C' resident in b_c + ticket stats in b_best.
        gpu_args args = {};
        args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) rows;
        args.p = M31; args.t = 0;
        args.flags = GPU_HASH | (gw->has_q ? 4 : 0);
        args.target = target;
        id<MTLComputePipelineState> mine_pipe = lpn_small ? ctx->pso_lpn_t16 : ctx->pso_lpn_t64;
        const int64_t minimum = std::max<int64_t>(1, (1 << 12) / (k / R));
        int64_t limit = std::max<int64_t>(1, (1 << 17) / (k / R));
        mine_gpu_ms = 0;
        for (int64_t base = 0; base < mt * nt;) {
            const int64_t count = std::min(mt * nt - base, limit);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mine_pipe];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_a1 offset:0 atIndex:1];
            [enc setBuffer:b_pl offset:0 atIndex:2];
            [enc setBuffer:gw->blocks offset:0 atIndex:3];
            [enc setBuffer:gw->q offset:0 atIndex:4];
            [enc setBuffer:b_fr offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_c offset:0 atIndex:7];
            [enc setBuffer:b_best offset:0 atIndex:8];
            const uint32_t origin = (uint32_t) base;
            [enc setBytes:&origin length:sizeof(origin) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) count, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) tg_threads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                if (limit > minimum && (cb.error.code == MTLCommandBufferErrorInternal || cb.error.code == MTLCommandBufferErrorTimeout)) {
                    limit = std::max(minimum, limit / 4);
                    continue;
                }
                err = std::string("Metal LPN mine failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
                return false;
            }
            mine_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            base += count;
        }

        // Phase 2: GPU-resident exact denoise directly on b_c.
        // If rows > R and (el, er) are provided: rank-128 path U = E_R * W (128 x N), C = C' - E_L * U - (sum_l P_l) * F_R.
        // Otherwise: row path D = A' - A (md x K), DW = D * W (rows x N), C = C' - DW - (sum_l P_l) * F_R.
        const bool use_rank = (rows > R) && (el != nullptr) && (er != nullptr);
        id<MTLCommandBuffer> cb_den = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb_den computeCommandEncoder];

        // 2a. S_p[rows x 128] = sum_l P_l (mod M31)
        {
            uint32_t sa[4] = {(uint32_t) rows, (uint32_t) k, (uint32_t) (k / R), 0u};
            [enc setComputePipelineState:ctx->pso_lpn_sum_slabs];
            [enc setBytes:sa length:sizeof(sa) atIndex:0];
            [enc setBuffer:b_pl offset:0 atIndex:1];
            [enc setBuffer:b_sp offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((rows * R + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 2b. b_c -= S_p * F_R (mode 2)
        {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            gpu_lpn_gemm_args ga = {(uint32_t) rows, (uint32_t) R, (uint32_t) n, 2u};
            [enc setComputePipelineState:ctx->pso_lpn_gemm];
            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc setBuffer:b_sp offset:0 atIndex:1];
            [enc setBuffer:b_fr offset:0 atIndex:2];
            [enc setBuffer:b_dum offset:0 atIndex:3];
            [enc setBuffer:b_c offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + 63) / 64), (NSUInteger) ((rows + 63) / 64), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (use_rank) {
            // 2c. U[128 x N] = E_R[128 x K] * W (GPU_WONLY with lpn_pouw_t64)
            id<MTLBuffer> b_er = [dev newBufferWithBytes:er length:(size_t) R * (size_t) k * sizeof(uint32_t) options:sh];
            id<MTLBuffer> b_el = [dev newBufferWithBytes:el length:(size_t) rows * R * sizeof(uint32_t) options:sh];
            id<MTLBuffer> b_u  = ensure_buf(dev, ctx->lpn_u, (size_t) R * (size_t) n * sizeof(uint32_t));
            id<MTLBuffer> b_ub = [dev newBufferWithLength:(size_t) (2 * nt) * sizeof(gpu_best) options:sh];
            gpu_args uargs = {};
            uargs.M = R; uargs.K = (int32_t) k; uargs.N = (int32_t) n; uargs.n_out = R;
            uargs.p = M31; uargs.flags = GPU_WONLY | (gw->has_q ? 4 : 0);
            const uint32_t origin0 = 0u;
            [enc setComputePipelineState:ctx->pso_lpn_t64];
            [enc setBytes:&uargs length:sizeof(uargs) atIndex:0];
            [enc setBuffer:b_er offset:0 atIndex:1];
            [enc setBuffer:b_er offset:0 atIndex:2];
            [enc setBuffer:gw->blocks offset:0 atIndex:3];
            [enc setBuffer:gw->q offset:0 atIndex:4];
            [enc setBuffer:b_dum offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_u offset:0 atIndex:7];
            [enc setBuffer:b_ub offset:0 atIndex:8];
            [enc setBytes:&origin0 length:sizeof(origin0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (2 * nt), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2d. b_c -= E_L * U (mode 2)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            gpu_lpn_gemm_args ga = {(uint32_t) rows, (uint32_t) R, (uint32_t) n, 2u};
            [enc setComputePipelineState:ctx->pso_lpn_gemm];
            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc setBuffer:b_el offset:0 atIndex:1];
            [enc setBuffer:b_u offset:0 atIndex:2];
            [enc setBuffer:b_dum offset:0 atIndex:3];
            [enc setBuffer:b_c offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + 63) / 64), (NSUInteger) ((rows + 63) / 64), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // 2c. D[md x K] = sub31(A', A) on first rows, 0-padded to md
            const int64_t md = (rows + SUB - 1) / SUB * SUB;
            id<MTLBuffer> b_d  = ensure_buf(dev, ctx->lpn_d, (size_t) md * (size_t) k * sizeof(uint32_t));
            id<MTLBuffer> b_dw = ensure_buf(dev, ctx->lpn_u, out_elems * sizeof(uint32_t));
            uint32_t * dp = (uint32_t *) b_d.contents;
            const size_t rk = (size_t) rows * (size_t) k;
            for (size_t i = 0; i < rk; ++i) {
                dp[i] = a1[i] >= a[i] ? a1[i] - a[i] : M31 - a[i] + a1[i];
            }
            if ((size_t) md * (size_t) k > rk) {
                memset(dp + rk, 0, ((size_t) md * (size_t) k - rk) * sizeof(uint32_t));
            }
            const bool d_small = md < 64;
            const int d_edge = d_small ? 16 : 64;
            const int d_thr  = d_small ? 128 : 256;
            const int64_t d_mt = (md + d_edge - 1) / d_edge;
            id<MTLBuffer> b_db = [dev newBufferWithLength:(size_t) (d_mt * nt) * sizeof(gpu_best) options:sh];
            gpu_args dargs = {};
            dargs.M = (int32_t) md; dargs.K = (int32_t) k; dargs.N = (int32_t) n; dargs.n_out = (int32_t) rows;
            dargs.p = M31; dargs.flags = GPU_WONLY | (gw->has_q ? 4 : 0);
            const uint32_t origin0 = 0u;
            [enc setComputePipelineState:(d_small ? ctx->pso_lpn_t16 : ctx->pso_lpn_t64)];
            [enc setBytes:&dargs length:sizeof(dargs) atIndex:0];
            [enc setBuffer:b_d offset:0 atIndex:1];
            [enc setBuffer:b_d offset:0 atIndex:2];
            [enc setBuffer:gw->blocks offset:0 atIndex:3];
            [enc setBuffer:gw->q offset:0 atIndex:4];
            [enc setBuffer:b_dum offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_dw offset:0 atIndex:7];
            [enc setBuffer:b_db offset:0 atIndex:8];
            [enc setBytes:&origin0 length:sizeof(origin0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) (d_mt * nt), 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) d_thr, 1, 1)];

            // 2d. b_c -= DW
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t sub_args[4] = {(uint32_t) out_elems, 0u, 0u, 0u};
            [enc setComputePipelineState:ctx->pso_lpn_sub_rows];
            [enc setBytes:sub_args length:sizeof(sub_args) atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_dw offset:0 atIndex:2];
            [enc setBuffer:b_c offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((out_elems + 255) / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb_den commit];
        [cb_den waitUntilCompleted];
        if (cb_den.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal LPN denoise failed: ") + (cb_den.error ? [[cb_den.error description] UTF8String] : "?");
            return false;
        }
        denoise_gpu_ms = (cb_den.GPUEndTime - cb_den.GPUStartTime) * 1e3;

        y.assign((const uint32_t *) b_c.contents, (const uint32_t *) b_c.contents + out_elems);
        const gpu_best * gb = (const gpu_best *) b_best.contents;
        st = mine_stats();
        for (int64_t q = 0; q < mt * nt; ++q) {
            mine_stats s;
            s.subtiles = gb[q].subtiles;
            s.winners = gb[q].winners;
            s.best = gb[q].best;
            s.bi = (uint16_t) gb[q].pad0;
            s.bj = (uint16_t) gb[q].pad1;
            s.bl = (uint16_t) gb[q].l;
            s.su = (uint8_t) (gb[q].s / 8);
            s.sv = (uint8_t) (gb[q].s % 8);
            st.merge(s);
        }
        return true;
    }
}

} // namespace dpw

namespace dpw {

// ---------------------------------------------------------------- StreamReinsPIRe compute

struct stream_dev {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    std::map<std::pair<int, int>, id<MTLComputePipelineState>> pso; // (kernel, ring degree)
};

struct stream_buf {
    id<MTLBuffer> buf;
};

stream_dev * stream_dev_open(gpu_ctx * ctx, std::string & err) {
    @autoreleasepool {
        if (!ctx) {
            err = "no Metal context";
            return nullptr;
        }
        stream_dev * d = new stream_dev();
        d->dev = ctx->dev;
        d->queue = [ctx->dev newCommandQueue];
        return d;
    }
}

void stream_dev_close(stream_dev * d) { delete d; }

int stream_dev_block_runs(const stream_dev *) { return 1; }

stream_buf * stream_buf_new(stream_dev * d, size_t bytes, std::string & err) {
    @autoreleasepool {
        id<MTLBuffer> b = [d->dev newBufferWithLength:std::max<size_t>((bytes + 15) / 16 * 16, 16) options:MTLResourceStorageModeShared];
        if (!b) {
            err = "Metal stream buffer allocation failed";
            return nullptr;
        }
        stream_buf * s = new stream_buf();
        s->buf = b;
        return s;
    }
}

void stream_buf_free(stream_buf * b) { delete b; }

bool stream_buf_write(stream_buf * b, const void * data, size_t len, std::string & err) {
    if (len > b->buf.length) {
        err = "Metal stream buffer overflow";
        return false;
    }
    memcpy(b->buf.contents, data, len);
    return true;
}

bool stream_buf_read(stream_buf * b, void * data, size_t len, std::string & err) {
    if (len > b->buf.length) {
        err = "Metal stream buffer overflow";
        return false;
    }
    memcpy(data, b->buf.contents, len);
    return true;
}

static id<MTLComputePipelineState> stream_pso(stream_dev * d, stream_kernel k, int ring_n, std::string & err) {
    const auto key = std::make_pair((int) k, ring_n);
    const auto it = d->pso.find(key);
    if (it != d->pso.end()) return it->second;
    static NSString * const names[SK_COUNT] = {@"stream_aux_col", @"stream_aux_dft", @"stream_aux_out", @"stream_scan"};
    const int n = ring_n ? ring_n : 256;
    int logn = 0;
    while ((1 << logn) < n) ++logn;
    NSError * e = nil;
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"DPW_N" : @(n), @"DPW_LOGN" : @(logn)};
    id<MTLLibrary> lib = [d->dev newLibraryWithSource:[NSString stringWithUTF8String:DPW_STREAM_METAL_SRC] options:opt error:&e];
    if (!lib) {
        err = std::string("stream library: ") + [[e description] UTF8String];
        return nil;
    }
    id<MTLComputePipelineState> pso = make_pso(d->dev, lib, names[k], err);
    if (!pso) return nil;
    const NSUInteger width = k == SK_SCAN ? 64 : 256;
    if (pso.maxTotalThreadsPerThreadgroup < width) {
        err = "stream pipeline allows too few threads per threadgroup";
        return nil;
    }
    d->pso[key] = pso;
    return pso;
}

bool stream_dispatch(stream_dev * d, stream_kernel k, int ring_n, const std::vector<stream_buf *> & bufs, const uint32_t push[4],
                     uint32_t gx, uint32_t gy, double * ms, std::string & err) {
    @autoreleasepool {
        id<MTLComputePipelineState> pso = stream_pso(d, k, ring_n, err);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [d->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:push length:16 atIndex:0];
        for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i]->buf offset:0 atIndex:i + 1];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(k == SK_SCAN ? 64 : 256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal stream kernel failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (ms) *ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        return true;
    }
}

} // namespace dpw
