// Cross-check against vectors from the dark-pouw reference crate:
//   llama-dark-pouw-test M K N <prefix>   reads <prefix>.json and <prefix>.c<t>.bin
#include "dark-pouw.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#endif
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

using namespace dpw;

struct xs {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

static std::string slurp(const std::string & fn) {
    std::ifstream f(fn, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static uint64_t json_u64(const std::string & js, size_t from, const char * key) {
    const size_t at = js.find(std::string("\"") + key + "\":", from);
    return strtoull(js.c_str() + at + strlen(key) + 3, nullptr, 10);
}

// Plain Gaussian elimination with % p: the reference for is_invertible (SIMD row updates).
static bool invertible_ref(std::vector<uint32_t> a, int r, uint32_t p) {
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int row = col; row < r && piv < 0; ++row) if (a[(size_t) row * r + col] % p) piv = row;
        if (piv < 0) return false;
        for (int k = 0; k < r; ++k) std::swap(a[(size_t) piv * r + k], a[(size_t) col * r + k]);
        uint32_t inv = 1;
        for (uint32_t e = p - 2, b = a[(size_t) col * r + col] % p; e; e >>= 1, b = b * b % p) if (e & 1) inv = inv * b % p;
        for (int row = col + 1; row < r; ++row) {
            const uint32_t f = (p - a[(size_t) row * r + col] % p) * inv % p;
            for (int k = 0; k < r; ++k) a[(size_t) row * r + k] = (a[(size_t) row * r + k] + f * a[(size_t) col * r + k]) % p;
        }
    }
    return true;
}

static int rank_ref(const uint8_t * m, int rows, int cols, uint32_t p) {
    std::vector<uint32_t> a((size_t) rows * cols);
    for (size_t q = 0; q < a.size(); ++q) a[q] = m[q] % p;
    int rank = 0;
    for (int col = 0; col < cols && rank < rows; ++col) {
        int piv = -1;
        for (int row = rank; row < rows && piv < 0; ++row) if (a[(size_t) row * cols + col]) piv = row;
        if (piv < 0) continue;
        for (int k = 0; k < cols; ++k) std::swap(a[(size_t) piv * cols + k], a[(size_t) rank * cols + k]);
        uint32_t inv = 1;
        for (uint32_t e = p - 2, b = a[(size_t) rank * cols + col]; e; e >>= 1, b = b * b % p) if (e & 1) inv = inv * b % p;
        for (int row = 0; row < rows; ++row) {
            if (row == rank || a[(size_t) row * cols + col] == 0) continue;
            const uint32_t c = a[(size_t) row * cols + col] * inv % p;
            for (int k = col; k < cols; ++k) a[(size_t) row * cols + k] = (a[(size_t) row * cols + k] + (p - c) * a[(size_t) rank * cols + k]) % p;
        }
        ++rank;
    }
    return rank;
}

static int invertibility_vs_reference() {
    xs g{0x1234567ULL};
    int bad = 0, bad_rk = 0, singular_seen = 0;
    for (int pi = 0; pi < 9; ++pi) {
        const uint32_t p = PRIMES[pi];
        for (int trial = 0; trial < 40; ++trial) {
            const int r = trial % 2 ? 128 : 3 + (int) (g.next() % 40);
            std::vector<uint8_t> m((size_t) r * r);
            for (auto & v : m) v = (uint8_t) (g.next() % p);
            if (trial % 4 >= 2) {
                // singular: one row a combination of two others
                const int i = (int) (g.next() % r), j = (i + 1) % r, k = (i + 2) % r;
                const uint32_t c = (uint32_t) (g.next() % p);
                for (int q = 0; q < r; ++q) m[(size_t) i * r + q] = (uint8_t) ((m[(size_t) j * r + q] + c * m[(size_t) k * r + q]) % p);
            }
            const bool want = invertible_ref(std::vector<uint32_t>(m.begin(), m.end()), r, p);
            singular_seen += !want;
            bad += is_invertible(m.data(), r, p) != want;
            bad_rk += rank_rect_mod_p(m.data(), r, r, p) != rank_ref(m.data(), r, r, p);
        }
        // Rectangular matrices (including Kronecker shapes 16x32, 64x4, 4x64)
        const std::pair<int, int> rects[] = {{16, 32}, {64, 4}, {4, 64}, {32, 32}, {16, 16}};
        for (auto rc : rects) {
            std::vector<uint8_t> m((size_t) rc.first * rc.second);
            for (auto & v : m) v = (uint8_t) (g.next() % 256); // intentionally unreduced mod p
            bad_rk += rank_rect_mod_p(m.data(), rc.first, rc.second, p) != rank_ref(m.data(), rc.first, rc.second, p);
        }
    }
    printf("is_invertible vs reference: %d mismatches over 360 matrices (%d singular); rank_rect_mod_p mismatches: %d\n", bad, singular_seen, bad_rk);
    return bad == 0 && bad_rk == 0 && singular_seen >= 180 ? 0 : 1;
}

static int test_lpn(bool require_gpu) {
    int failures = 0;
    auto check = [&](bool ok, const char * name) {
        printf("[%s] %s\n", ok ? "ok" : "FAIL", name);
        failures += !ok;
    };
    gpu_ctx * g = nullptr;
    std::string err;
#ifdef DPW_HAVE_GPU
    if (require_gpu) g = gpu_init(err);
#endif
    if (require_gpu && !g) {
        fprintf(stderr, "LPN GPU unavailable: %s\n", err.c_str());
        return 1;
    }
    constexpr int k = 256, n = 128;
    tern_weight w;
    std::vector<uint8_t> blocks(n * (k / R) * 28);
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = uint8_t(i * 71 + i / 13);
    w.blocks = blocks.data();
    w.k = k;
    w.n = n;
    w.q.resize(n * (k / R));
    for (size_t i = 0; i < w.q.size(); ++i) w.q[i] = int(i % 255) - 127;
    merkle wt;
    auto reg = register_weight_ptq1(w, &wt);
    gpu_weight * gw = nullptr;
#ifdef DPW_HAVE_GPU
    if (g) gw = gpu_weight_upload(g, w);
#endif
    for (int m : {16, 32, 64, 128, 144}) {
        lpn_job job{m, k, n, {}, {}};
        job.a.resize(m * k);
        for (size_t i = 0; i < job.a.size(); ++i) job.a[i] = (i * 234567891ull + 1999999999) % M31;
        header h;
        h.sigma.fill(0x5a);
        h.eta = 9;
        job.commit(h, reg);
        auto op = lpn_prepare(job, h);
#ifdef DPW_HAVE_GPU
        if (g) {
            auto op_gpu = lpn_prepare(job, h, g);
            check(op_gpu.a1 == op.a1 && op_gpu.pl == op.pl && op_gpu.fr == op.fr, "lpn_gpu_prepare_matches_cpu_bit_exact");
        }
#endif
        std::vector<uint32_t> cpu;
        mine_stats st;
        lpn_mine_cpu(job, h, w, op, UINT64_MAX / 4, cpu, st);
        if (m == 16) {
            // Reference crate 7117f8d, mine_lpn_cpu, ProductTile and TurboShake256.
            auto sum = [](const std::vector<uint32_t> & v) {
                uint64_t h = 14695981039346656037ull;
                for (uint32_t x : v) h = (h ^ x) * 1099511628211ull;
                return h;
            };
            check(hex(h.root.data(), 32) == "175d6e420e5bfa3bf36c56d7de623d4911ff6111b1217d9936681d4f11fbf32e" &&
                      sum(op.a1) == 8045276563570041433ull && sum(op.pl) == 14000657443468539649ull && sum(op.fr) == 8256077018445516088ull &&
                      sum(cpu) == 1423213701532591728ull && st.best == 3476130566246817980ull && st.winners == 1 && st.subtiles == 16 &&
                      st.bl == 1 && st.sv == 5,
                  "matches_rust_lpn_mining_vector");
        }
#ifdef DPW_HAVE_GPU
        if (g) {
            std::vector<uint32_t> gpu;
            mine_stats got;
            gpu_run run;
            bool ok = gpu_lpn_mine(g, gw, m, k, n, h, op.a1.data(), op.pl.data(), op.fr.data(), UINT64_MAX / 4, GPU_HASH, m, gpu, got, run, err);
            check(ok && gpu == cpu && st.best == got.best && st.winners == got.winners && st.subtiles == got.subtiles && st.bi == got.bi &&
                      st.bl == got.bl && st.bj == got.bj && st.su == got.su && st.sv == got.sv,
                  "lpn_gpu_matches_cpu_bit_exact");
            if (!ok) fprintf(stderr, "%s\n", err.c_str());
        }
#endif
        lpn_denoise(job, w, op, m - 3, cpu);
#ifdef DPW_HAVE_GPU
        if (g) {
            const auto clipped = lpn_solve(job, h, w, op, m - 3, UINT64_MAX / 4, g, gw);
            check(clipped.y == cpu && clipped.stats.best == st.best, "denoises_clipped_gpu_output_bit_exactly");
            if (gpu_async(g)) {
                // leave the same solve in flight, run on the host while the queue drains, then collect it
                const uint32_t * el = op.el.size() >= (size_t) (m - 3) * R ? op.el.data() : nullptr;
                const uint32_t * er = op.er.size() == (size_t) R * (size_t) k ? op.er.data() : nullptr;
                bool begun = gpu_lpn_solve_and_denoise_begin(g, gw, m, k, n, m - 3, h, job.a.data(), op.a1.data(), op.pl.data(),
                                                             op.fr.data(), el, er, UINT64_MAX / 4, err);
                uint64_t host_hash = 14695981039346656037ull;
                for (size_t i = 0; i < job.a.size(); ++i) host_hash = (host_hash ^ job.a[i]) * 1099511628211ull;
                lpn_result async;
                bool ended = begun && gpu_lpn_solve_and_denoise_end(g, async.y, async.stats, async.kernel_ms, async.denoise_ms, err);
                check(begun && ended && async.y == clipped.y && async.stats.best == clipped.stats.best &&
                          async.stats.winners == clipped.stats.winners && async.stats.subtiles == clipped.stats.subtiles &&
                          async.kernel_ms > 0.0,
                      "async_solve_and_denoise_matches_sync_bit_exact");
                if (!begun || !ended) fprintf(stderr, "%s\n", err.c_str());
                (void) host_hash;
            }
        }
#endif
        bool exact = true;
        for (int j = 0; j < n; ++j) {
            int8_t col[k];
            for (int l = 0; l < k / R; ++l) w.decode_block(j, l, col + l * R);
            for (int row = 0; row < m - 3; ++row) {
                int64_t acc = 0;
                for (int z = 0; z < k; ++z) acc += int64_t(job.a[row * k + z]) * col[z];
                exact &= cpu[row * n + j] == (acc % M31 + M31) % M31;
            }
        }
        check(exact, "denoises_to_exact_masked_product");
    }
#ifdef DPW_HAVE_GPU
    if (gw) gpu_weight_free(gw);
#endif
    xs stream{1234567};
    for (auto & b : blocks) b = uint8_t(stream.next());
    w.q.assign(n * (k / R), 1);
    reg = register_weight_ptq1(w, &wt);
    lpn_job job{SUB, k, n, std::vector<uint32_t>(SUB * k, 0), {}};
    header h{};
    job.commit(h, reg);
    auto op = lpn_prepare(job, h);
    std::vector<uint32_t> c;
    mine_stats st;
    lpn_mine_cpu(job, h, w, op, UINT64_MAX, c, st);
    auto honest = lpn_open(job, h, w, wt, st);
    check(lpn_verify(h, SUB, reg, honest, UINT64_MAX), "accepts_registered_lpn_tile");
    auto tampered = honest;
    tampered.strip[0] ^= 1;
    check(!lpn_verify(h, SUB, reg, tampered, UINT64_MAX), "rejects_altered_lpn_activation_opening");
    tampered = honest;
    tampered.weight.blocks[0] ^= 1;
    check(!lpn_verify(h, SUB, reg, tampered, UINT64_MAX), "rejects_altered_lpn_weight_opening");
    tampered = honest;
    tampered.at.su = 1;
    check(!lpn_verify(h, SUB, reg, tampered, UINT64_MAX), "rejects_lpn_coordinate_in_padding");
    auto zero = w;
    zero.q.assign(w.q.size(), 0);
    merkle zero_tree;
    const auto zero_reg = register_weight_ptq1(zero, &zero_tree);
    lpn_mine_cpu(job, h, zero, op, UINT64_MAX, c, st);
    auto forged = lpn_open(job, h, w, wt, st);
    forged.tile = lpn_open(job, h, zero, zero_tree, st).tile;
    check(!lpn_verify(h, SUB, reg, forged, UINT64_MAX), "rejects_stacked_h_lpn_cheater");
    job.commit(h, zero_reg);
    op = lpn_prepare(job, h);
    lpn_mine_cpu(job, h, zero, op, UINT64_MAX, c, st);
    check(!lpn_verify(h, SUB, zero_reg, lpn_open(job, h, zero, zero_tree, st), UINT64_MAX), "rejects_rank_deficient_registered_lpn_weight");

    for (int width : {5120, 6144, 17408}) {
        auto p = lpn_parameters(width, security_level::standard_128);
        auto e = lpn_parameters(width, security_level::everyday_80);
        check(p.errors == (width == 5120   ? 437
                           : width == 6144 ? 539
                                           : 1681) &&
                  p.dual_bits >= 130 && e.dual_bits >= 85 && e.prange_bits >= 85 &&
                  e.errors == (width == 5120   ? 291
                               : width == 6144 ? 358
                                               : 1119),
              "sparse_weight_meets_profile");
    }
    w.k = 2176;
    blocks.resize(w.n * (w.k / R) * 28);
    for (auto & b : blocks) b = uint8_t(stream.next());
    w.blocks = blocks.data();
    w.q.resize(w.n * (w.k / R));
    for (auto & q : w.q) q = int(stream.next() % 255) - 127;
    digest seed{};
    lpn_basis basis(w.k, seed);
    lpn_weight key_cpu(w, security_level::everyday_80, basis, seed);
    hint_gemm_fn hint;
    std::unique_ptr<lpn_basis> basis_gpu;
    std::unique_ptr<lpn_weight> key_gpu;
#ifdef DPW_HAVE_GPU
    if (g) {
        gw = gpu_weight_upload(g, w);
        hint = [&](const int8_t * a, int64_t rows, std::vector<int32_t> & out) { return gpu_int8_gemm(g, gw, a, rows, out, nullptr, err); };
        basis_gpu = std::make_unique<lpn_basis>(w.k, seed, g);
        key_gpu = std::make_unique<lpn_weight>(w, security_level::everyday_80, *basis_gpu, seed, hint, g, gw);
        // Verify gpu_m31_gemm on edge residues (0, 1, 2^30-1, 2^30, M31-1)
        const int64_t gm = 67, gk = 1024, gn = 71;
        std::vector<uint32_t> ma((size_t) gm * gk), mb((size_t) gk * gn), mc_gpu;
        const uint32_t edges[6] = {0u, 1u, (M31 - 1) / 2, (M31 + 1) / 2, M31 - 1, 0x12345678u};
        for (size_t i = 0; i < ma.size(); ++i) ma[i] = i < 128 ? edges[i % 6] : (uint32_t) (stream.next() % M31);
        for (size_t i = 0; i < mb.size(); ++i) mb[i] = i < 128 ? edges[(i * 5 + 1) % 6] : (uint32_t) (stream.next() % M31);
        bool gok = gpu_m31_gemm(g, gm, gk, gn, ma.data(), mb.data(), mc_gpu, nullptr, err);
        bool gemm_exact = gok && mc_gpu.size() == (size_t) gm * gn;
        for (int64_t r = 0; gemm_exact && r < gm; ++r) {
            for (int64_t c = 0; gemm_exact && c < gn; ++c) {
                uint64_t acc = 0;
                for (int64_t z = 0; z < gk; ++z) {
                    uint64_t p = (uint64_t) ma[r * gk + z] * mb[z * gn + c];
                    p = (p & M31) + (p >> 31);
                    p = (p & M31) + (p >> 31);
                    if (p >= M31) p -= M31;
                    acc += p;
                }
                acc = (acc & M31) + (acc >> 31);
                acc = (acc & M31) + (acc >> 31);
                if (acc >= M31) acc -= M31;
                gemm_exact &= mc_gpu[r * gn + c] == (uint32_t) acc;
            }
        }
        check(gemm_exact, "gpu_m31_gemm_matches_cpu_exact_with_edge_residues");
    }
#endif
    lpn_weight & key = key_gpu ? *key_gpu : key_cpu;
    for (int rows : {3, 16, 64, 144}) {
        std::vector<int32_t> x((size_t) rows * (size_t) w.k);
        for (auto & v : x) v = int(stream.next() % 256) - 128;
        auto batch = key.mask(x.data(), rows);
        auto expected = [&](const lpn_batch & b, std::vector<uint32_t> & y, std::vector<int64_t> & exact) {
            y.resize((size_t) rows * (size_t) n);
            exact.resize((size_t) rows * (size_t) n);
            std::vector<int8_t> wi;
            tern_weight_decode_all(w, wi);
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < n; ++j) {
                    int64_t ym = 0, z = 0;
                    for (int c = 0; c < w.k; ++c) {
                        ym += int64_t(b.masked[(size_t) i * w.k + c]) * wi[(size_t) j * w.k + c];
                        z += x[(size_t) i * w.k + c] * wi[(size_t) j * w.k + c];
                    }
                    y[(size_t) i * n + j] = (uint32_t) ((ym % M31 + M31) % M31);
                    exact[(size_t) i * n + j] = z;
                }
        };
        std::vector<uint32_t> y;
        std::vector<int64_t> exact;
        expected(batch, y, exact);
        cmlwe_shares sh;
        std::vector<int64_t> clear_got;
        bool ok = key.settle(std::move(batch), y, &sh, &clear_got);
        for (size_t i = 0; ok && i < y.size(); ++i) {
            uint64_t v = (sh.z[0][i] + sh.z[1][i] + sh.z[2][i]) % P61_PRIME;
            ok = (v > P61_PRIME / 2 ? int64_t(v) - int64_t(P61_PRIME) : int64_t(v)) == exact[i] && clear_got[i] == exact[i];
        }
        if (key_gpu) {
            auto batch_cpu = key_cpu.mask(x.data(), rows);
            cmlwe_shares sh_cpu;
            std::vector<int64_t> clear_cpu;
            bool ok_cpu = key_cpu.settle(std::move(batch_cpu), y, &sh_cpu, &clear_cpu);
            ok = ok && ok_cpu && sh.z == sh_cpu.z && clear_got == clear_cpu;
        }
        check(ok, rows == 3 ? "sealed_lpn_shares_reconstruct_exact_signed_product" : "gpu_lpn_mask_and_correction_matches_cpu_bit_exact");
    }
    constexpr int rows = 3;
    std::vector<int32_t> x(rows * w.k);
    for (auto & v : x) v = int(stream.next() % 256) - 128;
    auto first_b = key.mask(x.data(), rows);
    const auto first_masked = first_b.masked;
    auto expected_small = [&](const lpn_batch & b, std::vector<uint32_t> & y, std::vector<int64_t> & exact) {
        y.resize(rows * n);
        exact.resize(rows * n);
        std::vector<int8_t> wi;
        tern_weight_decode_all(w, wi);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < n; ++j) {
                int64_t ym = 0, z = 0;
                for (int c = 0; c < w.k; ++c) {
                    ym += int64_t(b.masked[i * w.k + c]) * wi[j * w.k + c];
                    z += x[i * w.k + c] * wi[j * w.k + c];
                }
                y[i * n + j] = (ym % M31 + M31) % M31;
                exact[i * n + j] = z;
            }
    };
    std::vector<uint32_t> y;
    std::vector<int64_t> exact;
    expected_small(first_b, y, exact);
    cmlwe_shares sh;
    check(key.settle(std::move(first_b), y, &sh, nullptr), "lpn_settle_before_freshness_check");
    auto next = key.mask(x.data(), rows);
    check(first_masked != next.masked, "fresh_sparse_mask_for_repeated_input");
    expected_small(next, y, exact);
    auto bad = y;
    bad[0] = (bad[0] + 1) % M31;
    std::vector<int64_t> clear{42};
    const auto original_shares = sh.z;
    check(!key.settle(std::move(next), bad, &sh, &clear) && clear == std::vector<int64_t>{42} && sh.z == original_shares &&
              !key.settle(std::move(next), y, nullptr, &clear),
          "rejects_forged_lpn_output_before_unmask");
    key_gpu.reset();
    basis_gpu.reset();
#ifdef DPW_HAVE_GPU
    if (g) {
        gpu_weight_free(gw);
        gpu_free(g);
    }
#endif
    return failures ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--lpn") return test_lpn(false);
    if (argc == 2 && std::string(argv[1]) == "--lpn-gpu") return test_lpn(true);
    if (argc == 2 && std::string(argv[1]) == "--invertibility") return invertibility_vs_reference();
    if (argc < 5) {
        fprintf(stderr, "usage: %s M K N prefix\n", argv[0]);
        return 2;
    }
    const int64_t m = atoll(argv[1]), k = atoll(argv[2]), n = atoll(argv[3]);
    const std::string pre = argv[4];
    const std::string js = slurp(pre + ".json");
    const int n_planes = 2;

    xs g{0x9E3779B97F4A7C15ULL};
    std::vector<int64_t> a_int((size_t) m * k);
    for (auto & v : a_int) v = (int64_t) (g.next() % (1ULL << 41)) - (1LL << 40);
    std::vector<int8_t> b_int((size_t) k * n);
    for (auto & v : b_int) v = (int8_t) ((int) (g.next() % 3) - 1);

    // W rows = output columns of B
    std::vector<float> wf((size_t) n * k);
    for (int64_t c = 0; c < n; ++c) for (int64_t r = 0; r < k; ++r) wf[(size_t) c * k + r] = b_int[(size_t) r * n + c];
    std::vector<uint8_t> blocks((size_t) n * (k / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, n, k, nullptr);
    tern_weight w;
    w.n = n; w.k = k; w.blocks = blocks.data();

    int fails = 0;
    auto check = [&](bool ok, const char * what) { printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); fails += !ok; };

    // decode round trip
    {
        int8_t t[R];
        bool ok = true;
        for (int64_t c = 0; c < n && ok; ++c) for (int64_t l = 0; l < k / R && ok; ++l) {
            w.decode_block(c, l, t);
            for (int e = 0; e < R; ++e) ok &= t[e] == b_int[(size_t) (l * R + e) * n + c];
        }
        check(ok, "PTQ1_0 decode == ternary source");
    }

    job jb;
    jb.m = m; jb.k = k; jb.n = n; jb.n_planes = n_planes; jb.w = &w;
    jb.a.resize(n_planes);
    for (int t = 0; t < n_planes; ++t) {
        jb.a[t].resize((size_t) m * k);
        for (size_t q = 0; q < a_int.size(); ++q) jb.a[t][q] = mod_p(a_int[q], PRIMES[t]);
    }
    jb.commit();
    header h;
    h.sigma.fill(7);
    h.eta = 42;
    h.root = jb.tree.root();
    const std::string root_hex = hex(h.root.data(), 32);
    printf("root %s\n", root_hex.c_str());
    check(js.find(root_hex) != std::string::npos, "Merkle root == crate");
    {
        // the cached-suffix build (weight leaves' lower levels reused) gives the same root and the same paths
        job jc = jb;
        merkle_suffix wt;
        wt.build(weight_leaves(w, n_planes), 3);
        jc.commit_cached(wt);
        bool same_paths = jc.tree.root() == jb.tree.root();
        const size_t n_leaves = jb.tree.levels[0].size();
        for (size_t q = 0; same_paths && q < n_leaves; q += 7) same_paths = jc.tree.path(q) == jb.tree.path(q);
        check(same_paths, "cached-suffix Merkle build: same root and paths as the full build");
    }

    const uint64_t target = UINT64_MAX / 64;
    {
        // denoise of every plane in one pass over W (stacked rows) == crate C of each plane
        std::vector<int8_t> wi8;
        tern_weight_decode_all(w, wi8);
        job jf = jb;
        jf.w_i8 = wi8.data();
        std::vector<plane_prep> pps;
        std::vector<std::vector<uint8_t>> cps;
        for (int t = 0; t < n_planes; ++t) {
            pps.push_back(prepare_plane(jf, h, t));
            std::vector<uint8_t> cp_;
            mine_stats st_;
            mine_plane_cpu(jf, h, t, pps.back(), target, transcript::product_tile, false, m, cp_, st_);
            cps.push_back(cp_);
        }
        std::vector<std::vector<uint8_t>> cf;
        denoise_planes_rows(jf, pps, cps, m, cf);
        bool same = true;
        for (int t = 0; t < n_planes; ++t) {
            const std::string cref = slurp(pre + ".c" + std::to_string(t) + ".bin");
            same &= cref.size() == cf[t].size() && memcmp(cref.data(), cf[t].data(), cref.size()) == 0;
        }
        check(same, "all-plane fused denoise == crate C of every plane");
    }
    merkle w_tree;
    const registered_weight w_reg = register_weight(w, n_planes, &w_tree);
    check(js.find("\"w_registered_root\":\"" + hex(w_reg.root.data(), 32) + "\"") != std::string::npos, "registered weight root == crate");
    size_t at = 0;
    for (int t = 0; t < n_planes; ++t) {
        at = js.find("{\"p\":", at + 1);
        printf("plane %d p=%u\n", t, PRIMES[t]);
        auto er0 = noise_block(h, t, ER, 0, PRIMES[t]);
        const size_t eh = js.find("\"er0_head\":\"", at) + 12;
        check(js.compare(eh, 32, hex(er0.data(), 16)) == 0, "ER block 0 == crate");

        plane_out po = solve_plane_cpu(jb, h, t, target, transcript::product_tile, true, m);
        const std::string cref = slurp(pre + ".c" + std::to_string(t) + ".bin");
        check(cref.size() == po.c.size() && memcmp(cref.data(), po.c.data(), cref.size()) == 0, "denoised C == crate C");
        bool exact = true;
        for (int64_t r = 0; r < m && exact; ++r) for (int64_t c = 0; c < n && exact; ++c) {
            int64_t s = 0;
            for (int64_t q = 0; q < k; ++q) s += (int64_t) jb.a[t][(size_t) r * k + q] * b_int[(size_t) q * n + c];
            exact &= po.c[(size_t) r * n + c] == mod_p(s, PRIMES[t]);
        }
        check(exact, "denoised C == A*B mod p");
        check(po.st.best == json_u64(js, at, "best"), "best ticket == crate");
        {
            const size_t ba = js.find("\"best_at\":[", at) + 11;
            unsigned bi = 0, bl = 0, bj = 0, su = 0, sv = 0;
            sscanf(js.c_str() + ba, "%u,%u,%u,%u,%u", &bi, &bl, &bj, &su, &sv);
            check(po.st.bi == bi && po.st.bl == bl && po.st.bj == bj && po.st.su == su && po.st.sv == sv, "best ticket coordinates == crate");
            check(po.st.subtiles == json_u64(js, at, "subtiles"), "sub-tile count == crate");
        }
        check(po.st.winners == json_u64(js, at, "winners"), "winner count == crate");
        printf("  best=%llu at (%u,%u,%u,%u,%u) winners=%llu subtiles=%llu  [prep %.1f mine %.1f denoise %.1f ms]\n",
               (unsigned long long) po.st.best, po.st.bi, po.st.bl, po.st.bj, po.st.su, po.st.sv,
               (unsigned long long) po.st.winners, (unsigned long long) po.st.subtiles, po.tm.prep_ms, po.tm.mine_ms, po.tm.denoise_ms);

        plane_out rs = solve_plane_cpu(jb, h, t, target, transcript::running_sum, true, m);
        check(rs.st.best == json_u64(js, at, "rs_best") && rs.st.winners == json_u64(js, at, "rs_winners"), "RunningSum best/winners == crate");

        mine_stats cz = solve_plane_cheater_cpu(m, k, n, h, t, target, nullptr);
        check(cz.best == json_u64(js, at, "cheat_best") && cz.winners == json_u64(js, at, "cheat_winners"), "stacked cheater == crate");

        // The target is the one fixed before mining; a plane without a winner has no valid proof at it.
        tile_proof pf = prove_tile(jb, h, t, po.st);
        const weight_opening w_open = open_weight_block(w_tree, w, pf);
        check(verify_tile(h, m, k, n, n_planes, pf, target) == (po.st.winners > 0), "best tile verifies at the committed target iff it wins");
        check(verify_tile_registered(h, m, k, n, n_planes, pf, UINT64_MAX, w_reg, w_open), "best tile's block opens against the registered weight");
        {
            merkle ptree;
            const registered_ptq1_weight preg = register_weight_ptq1(w, &ptree);
            const ptq1_weight_opening popen = open_weight_block_ptq1(ptree, w, pf);
            check(verify_tile_ptq1(h, m, k, n, n_planes, pf, UINT64_MAX, preg, popen), "PTQ1_0-native weight binding accepts honest block");
            ptq1_weight_opening pbad = popen;
            pbad.blocks[0] ^= 1;
            check(!verify_tile_ptq1(h, m, k, n, n_planes, pf, UINT64_MAX, preg, pbad), "#tooth: PTQ1_0-native binding rejects tampered block");
        }
        tile_proof bad = pf;
        bad.a_strip[3] = (uint8_t) ((bad.a_strip[3] + 1) % PRIMES[t]);
        check(!verify_tile(h, m, k, n, n_planes, bad, UINT64_MAX), "tampered proof rejected");
        printf("  proof %zu bytes\n", pf.bytes());
    }
    // #tooth: the stacked-H cheater's own job (A = 0, every weight scale 0, so B = 0), its own registered record and its
    // own opening. The verifier this tool had before trusted a min_block_rank integer stored in the record; the cheater
    // writes 128 there and wins. The current verifier recomputes the rank from the opened block and rejects.
    {
        tern_weight wz = w;
        wz.q.assign((size_t) n * (k / R), 0);
        job jz;
        jz.m = m; jz.k = k; jz.n = n; jz.n_planes = n_planes; jz.w = &wz;
        jz.a.assign(n_planes, std::vector<uint8_t>((size_t) m * k, 0));
        jz.commit();
        header hz = h;
        hz.root = jz.tree.root();
        const uint64_t easy = UINT64_MAX / 4;
        mine_stats cz = solve_plane_cheater_cpu(m, k, n, hz, 0, easy, nullptr);
        tile_proof pz = prove_tile(jz, hz, 0, cz);
        merkle wz_tree;
        const registered_weight zreg = register_weight(wz, n_planes, &wz_tree);
        const weight_opening zopen = open_weight_block(wz_tree, wz, pz);
        check(cz.winners > 0 && verify_tile(hz, m, k, n, n_planes, pz, easy), "cheater's zero-job proof passes the root-only verifier");
        // the old check, replicated: claimed rank >= R - 8, verify_tile, and the winning strip's path under the root
        const int claimed_rank = R;
        const size_t idx = (size_t) pz.t * (k / R) * (n / SUB) + ((size_t) pz.l * (n / R) + pz.j) * (R / SUB) + pz.sv;
        const bool old_ok = claimed_rank >= R - 8 /* the old RANK_SLACK */ && verify_tile(hz, m, k, n, n_planes, pz, easy) &&
                            merkle_verify(zreg.root, strip_leaf_hash('B', pz.t, pz.l, pz.j, pz.sv, pz.b_strip.data(), pz.b_strip.size()), idx, zopen.paths[pz.sv]);
        check(old_ok, "old verifier (trusted rank field edited to 128) accepts the cheater's own record and opening");
        check(!verify_tile_registered(hz, m, k, n, n_planes, pz, easy, zreg, zopen), "current verifier rejects the same proof, record and opening");
        check(!verify_tile_registered(hz, m, k, n, n_planes, pz, easy, w_reg, zopen) &&
                  !verify_tile_registered(hz, m, k, n, n_planes, pz, easy, w_reg, open_weight_block(w_tree, w, pz)),
              "against the honest record the cheater's proof is rejected for either opening");
        check(min_block_rank(wz, n_planes) == 0 && min_block_rank(w, n_planes) >= R - RANK_SLACK, "registrar report: zero weight rank 0, test weight passes");
        {
            uint8_t d3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 251};
            check(rank_mod_p(d3, 3, 251) == 2, "rank_mod_p reduces entries: diag(1, 1, 251) has rank 2 mod 251");
            // #tooth: block_admissible rejects diag, banded, I + u v^T, permutation, Walsh-Hadamard H_128,
            // and fine-grained Kronecker products B_64 (x) H_2 and B_32 (x) H_4
            std::vector<uint8_t> diag(R * R, 0), banded(R * R, 0), shift(R * R, 0), perm(R * R, 0), had(R * R, 0);
            std::vector<uint8_t> kron64x2(R * R, 0), kron32x4(R * R, 0);
            xs kg{0xCAFEBABE12345678ULL};
            uint8_t b64[64 * 64], b32[32 * 32];
            for (auto & v : b64) v = (uint8_t) (1 + kg.next() % 250);
            for (auto & v : b32) v = (uint8_t) (1 + kg.next() % 250);
            for (int rr = 0; rr < R; ++rr) {
                diag[(size_t) rr * R + rr] = 1;
                perm[(size_t) rr * R + ((rr * 5 + 3) % R)] = 1;
                for (int cc = 0; cc < R; ++cc) {
                    if (std::abs(rr - cc) <= 16) banded[(size_t) rr * R + cc] = (uint8_t) (1 + ((rr * 7 + cc * 3) % 250));
                    shift[(size_t) rr * R + cc] = (uint8_t) (((rr + 1) * (cc + 2) + (rr == cc)) % 251);
                    had[(size_t) rr * R + cc] = (__builtin_popcount(rr & cc) & 1) ? 250 : 1;
                    const uint32_t h2 = ((rr & 1) & (cc & 1)) ? 250u : 1u;
                    kron64x2[(size_t) rr * R + cc] = (uint8_t) ((b64[(rr / 2) * 64 + (cc / 2)] * h2) % 251);
                    const uint32_t h4 = (__builtin_popcount((rr & 3) & (cc & 3)) & 1) ? 250u : 1u;
                    kron32x4[(size_t) rr * R + cc] = (uint8_t) ((b32[(rr / 4) * 32 + (cc / 4)] * h4) % 251);
                }
            }
            check(!block_admissible(diag.data(), R, 251) && !block_admissible(banded.data(), R, 251) &&
                  !block_admissible(shift.data(), R, 251) && !block_admissible(perm.data(), R, 251) &&
                  !block_admissible(had.data(), R, 251) && !block_admissible(kron64x2.data(), R, 251) &&
                  !block_admissible(kron32x4.data(), R, 251),
                  "#tooth: block_admissible rejects diag, banded, I + u v^T, permutation, H_128, B_64(x)H_2, and B_32(x)H_4");
        }
        registered_weight other = w_reg;
        other.n_planes = n_planes - 1;
        tile_proof ph = prove_tile(jb, h, 0, solve_plane_cpu(jb, h, 0, easy, transcript::product_tile, true, m).st);
        check(!verify_tile_registered(h, m, k, n, n_planes, ph, easy, other, open_weight_block(w_tree, w, ph)), "record with another plane count rejected");
        weight_opening swapped = open_weight_block(w_tree, w, ph);
        std::swap(swapped.strips[0], swapped.strips[1]);
        check(!verify_tile_registered(h, m, k, n, n_planes, ph, easy, w_reg, swapped), "opening with two strips swapped rejected");
    }
    // The slack on the winning block: block (0, 0) of the weight gets columns R - def .. R copied from column 0, so its
    // rank is R - def. A proof on block (0, 0) passes at def = 1 and fails at def = 2 (literal: pins RANK_SLACK = 1 in
    // both directions); a proof on block (0, 1), full rank, passes either way.
    if (k >= R && n >= 2 * R) {
        for (int def : {2, 1}) {
            std::vector<int8_t> bd = b_int;
            for (int64_t rr = 0; rr < R; ++rr) for (int c = R - def; c < R; ++c) bd[(size_t) rr * n + c] = bd[(size_t) rr * n + 0];
            std::vector<float> wfd((size_t) n * k);
            for (int64_t c = 0; c < n; ++c) for (int64_t rr = 0; rr < k; ++rr) wfd[(size_t) c * k + rr] = bd[(size_t) rr * n + c];
            std::vector<uint8_t> bblocks((size_t) n * (k / R) * PTQ1_BLOCK_BYTES);
            ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wfd.data(), bblocks.data(), 0, n, k, nullptr);
            tern_weight wd;
            wd.n = n; wd.k = k; wd.blocks = bblocks.data();
            job jd = jb;
            jd.w = &wd;
            jd.commit();
            header hd = h;
            hd.root = jd.tree.root();
            merkle wd_tree;
            const registered_weight dreg = register_weight(wd, n_planes, &wd_tree);
            for (int bj : {0, 1}) {
                mine_stats at_st;
                at_st.bi = 0; at_st.bl = 0; at_st.bj = (uint16_t) bj; at_st.su = 0; at_st.sv = 1;
                tile_proof pd = prove_tile(jd, hd, 0, at_st);
                const bool want = bj == 1 || def == 1;
                const bool got = verify_tile(hd, m, k, n, n_planes, pd, UINT64_MAX) &&
                                 verify_tile_registered(hd, m, k, n, n_planes, pd, UINT64_MAX, dreg, open_weight_block(wd_tree, wd, pd));
                char what[120];
                snprintf(what, sizeof what, "deficit %d, proof on block (0, %d): registered verifier %s", def, bj, want ? "accepts" : "rejects");
                check(got == want, what);
            }
        }
    }
    // joint rounding vectors: (u0, u1, u2) -> the three F_p61 shares, same dealer streams as the crate
    {
        const size_t jat = js.find("\"jr\":");
        const uint64_t q = json_u64(js, jat, "q"), mb = json_u64(js, jat, "m_bias");
        const uint32_t db = (uint32_t) json_u64(js, jat, "delta_bits");
        const size_t sat = js.find("\"mask_seed\":\"", jat) + 13;
        digest seed{};
        for (int i = 0; i < 32; ++i) seed[i] = (uint8_t) strtoul(js.substr(sat + 2 * i, 2).c_str(), nullptr, 16);
        const joint_round jr(q, db, mb);
        size_t e = js.find("\"entries\":[", jat) + 11;
        int n = 0, bad = 0;
        field_stream stq, stp;
        for (;; ++n) {
            e = js.find('[', e);
            if (e == std::string::npos) break;
            unsigned long long v[6];
            if (sscanf(js.c_str() + e, "[%llu,%llu,%llu,%llu,%llu,%llu]", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) break;
            if (n % 64 == 0) joint_round_streams(seed, (uint64_t) (n / 64), stq, stp);
            const uint64_t u[3] = {v[0], v[1], v[2]};
            const auto o = jr.round_entry((size_t) n, u, stq, stp);
            bad += o[0] != v[3] || o[1] != v[4] || o[2] != v[5];
            e += 1;
        }
        printf("joint rounding: %d entries, %d mismatches\n", n, bad);
        check(n > 0 && bad == 0, "joint rounding shares == crate JointRoundParams::round_entry");
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL OK", fails);
    return fails ? 1 : 0;
}
