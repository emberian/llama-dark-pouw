// Zero-custodian Dark-PoUW: C++ port of crates/dark-pouw/src/zero_custodian_pouw.rs (see zero-custodian.h).
// The public expansions (A, a^), the NTT, the digit split and the encryption are byte-identical to the Rust crate;
// digests and the product settlement are this implementation's own bindings (they never cross the wire).
#include "zero-custodian.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace dpw {

namespace {

constexpr uint64_t Q = ZC_Q_RLWE;
using u128 = unsigned __int128;

constexpr uint64_t neg_inv_mod_2_64(uint64_t q) {
    uint64_t inv = q;
    for (int i = 0; i < 6; ++i) inv = inv * (2 - q * inv);
    return 0 - inv;
}
constexpr uint64_t QINV_NEG = neg_inv_mod_2_64(Q);
constexpr uint64_t pow2_mod(int e, uint64_t q) {
    u128 r = 1;
    for (int i = 0; i < e; ++i) r = (r << 1) % q;
    return (uint64_t) r;
}
constexpr uint64_t R2 = pow2_mod(128, Q);

inline uint64_t redc(u128 t) {
    const uint64_t m = (uint64_t) t * QINV_NEG;
    const uint64_t u = (uint64_t) ((t + (u128) m * Q) >> 64);
    return u >= Q ? u - Q : u;
}
inline uint64_t add_q(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= Q ? s - Q : s; }
inline uint64_t sub_q(uint64_t a, uint64_t b) { return a >= b ? a - b : a + Q - b; }
inline uint64_t mul_q(uint64_t a, uint64_t b) { return (uint64_t) ((u128) a * b % Q); }
uint64_t pow_q(uint64_t b, uint64_t e) {
    uint64_t r = 1;
    for (; e; e >>= 1, b = mul_q(b, b)) if (e & 1) r = mul_q(r, b);
    return r;
}
inline uint64_t res_q(int64_t v) { return v >= 0 ? (uint64_t) v : Q - (uint64_t) (-v); }
inline int64_t center_q5(uint64_t v) { return (int64_t) v - (int64_t) ZC_Q5 * (int64_t) (v > ZC_H5); }
inline uint64_t reduce_q5(__int128 v) {
    __int128 r = v % (__int128) ZC_Q5;
    return (uint64_t) (r < 0 ? r + (__int128) ZC_Q5 : r);
}

// acc[i] += sum_r b[r*n+i] * h[r*n+i]; products summed four rows at a time in u128 (4 q^2 < q 2^64), one reduction.
void dot_slots(uint64_t * acc, const uint64_t * b, const uint64_t * h, size_t rows, int n) {
    std::vector<u128> wide((size_t) n);
    for (size_t r0 = 0; r0 < rows; r0 += 4) {
        std::fill(wide.begin(), wide.end(), (u128) 0);
        const size_t r1 = std::min(rows, r0 + 4);
        for (size_t r = r0; r < r1; ++r) {
            const uint64_t * br = b + r * n;
            const uint64_t * hr = h + r * n;
            for (int i = 0; i < n; ++i) wide[i] += (u128) br[i] * hr[i];
        }
        for (int i = 0; i < n; ++i) acc[i] = add_q(acc[i], redc(wide[i]));
    }
}

void absorb_bytes(ts & h, const void * p, size_t n) { h.absorb(p, n); }
void absorb_lit(ts & h, const char * s) { h.absorb(s, strlen(s)); }
void absorb_digest(ts & h, const digest & d) { h.absorb(d.data(), d.size()); }

void absorb_u64s(ts & h, const uint64_t * v, size_t n) {
    for (size_t i = 0; i < n; i += 512) h.absorb(v + i, 8 * std::min<size_t>(512, n - i));
}

digest ct_leaf_digest(size_t m, int r, const uint64_t * poly, int n) {
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/ct-leaf/v1");
    h.absorb_u64(m).absorb_u64((uint64_t) r);
    absorb_u64s(h, poly, (size_t) n);
    return h.digest_out();
}

digest ct_row_digest(size_t m, const std::vector<digest> & leaves) {
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/ct-row/v1");
    h.absorb_u64(m).absorb_u64(leaves.size());
    for (const auto & l : leaves) absorb_digest(h, l);
    return h.digest_out();
}

} // namespace

uint64_t zc_mont_mul(uint64_t a, uint64_t b) { return redc((u128) a * b); }
uint64_t zc_to_mont(uint64_t a) { return redc((u128) a * R2); }

void zc_params::absorb(ts & h) const {
    h.absorb_u64((uint64_t) d).absorb_u64((uint64_t) ring_n).absorb_u64(ZC_GADGET_T);
    h.absorb_u64(ZC_Q_RLWE).absorb_u64(ZC_Q5).absorb_u32(ZC_RLWE_ERR_BITS);
    const uint8_t p = production ? 1 : 0;
    h.absorb(&p, 1);
}

uint64_t zc_params::mask_error_bound(size_t entries) const {
    const double l2 = (double) ((size_t) ct_per_row() * (size_t) ring_n) * (double) (128 * 128);
    const double bits = 1.0 + 64.0 + std::log2((double) std::max<size_t>(entries, 1));
    const double tau = (double) (1ull << ZC_RLWE_ERR_BITS) * std::sqrt(2.0 * l2 * 0.6931471805599453 * bits);
    const uint64_t rho = (uint64_t) std::ceil(tau) + (uint64_t) d + 2;
    return (rho + ZC_DELTA_RLWE - 1) / ZC_DELTA_RLWE + 1;
}

// ------------------------------------------------------------------------------------------------ NTT

zc_ntt::zc_ntt(int n_) : n(n_) {
    GGML_ASSERT(n >= 2 && n <= ZC_RING_N_MAX && (n & (n - 1)) == 0);
    const uint64_t exp = (Q - 1) / (2 * (uint64_t) n);
    for (uint64_t g = 2;; ++g) {
        const uint64_t p = pow_q(g, exp);
        if (pow_q(p, (uint64_t) n) == Q - 1) { psi = p; break; }
    }
    const uint64_t psi_inv = pow_q(psi, Q - 2);
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    auto table = [&](uint64_t root) {
        std::vector<uint64_t> pows((size_t) n, 1), t((size_t) n);
        for (int i = 1; i < n; ++i) pows[i] = mul_q(pows[i - 1], root);
        for (int i = 0; i < n; ++i) {
            unsigned rev = 0;
            for (int b = 0; b < bits; ++b) rev |= ((i >> b) & 1u) << (bits - 1 - b);
            t[i] = zc_to_mont(pows[rev]);
        }
        return t;
    };
    psi_rev = table(psi);
    psi_inv_rev = table(psi_inv);
    n_inv_mont = zc_to_mont(pow_q((uint64_t) n, Q - 2));
}

std::shared_ptr<const zc_ntt> zc_ntt::for_degree(int n) {
    static std::mutex mu;
    static std::vector<std::shared_ptr<const zc_ntt>> tables;
    std::lock_guard<std::mutex> lk(mu);
    for (auto & t : tables) if (t->degree() == n) return t;
    tables.push_back(std::make_shared<const zc_ntt>(n));
    return tables.back();
}

void zc_ntt::forward(uint64_t * a) const {
    int t = n;
    for (int m = 1; m < n; m <<= 1) {
        t >>= 1;
        for (int i = 0; i < m; ++i) {
            const uint64_t w = psi_rev[m + i];
            uint64_t * lo = a + 2 * i * t;
            uint64_t * hi = lo + t;
            for (int j = 0; j < t; ++j) {
                const uint64_t v = zc_mont_mul(hi[j], w);
                const uint64_t x = lo[j];
                lo[j] = add_q(x, v);
                hi[j] = sub_q(x, v);
            }
        }
    }
}

void zc_ntt::inverse(uint64_t * a) const {
    int t = 1;
    for (int m = n; m > 1;) {
        const int h = m >> 1;
        for (int i = 0; i < h; ++i) {
            const uint64_t w = psi_inv_rev[h + i];
            uint64_t * lo = a + 2 * i * t;
            uint64_t * hi = lo + t;
            for (int j = 0; j < t; ++j) {
                const uint64_t u = lo[j], v = hi[j];
                lo[j] = add_q(u, v);
                hi[j] = zc_mont_mul(sub_q(u, v), w);
            }
        }
        t <<= 1;
        m = h;
    }
    for (int i = 0; i < n; ++i) a[i] = zc_mont_mul(a[i], n_inv_mont);
}

// ------------------------------------------------------------------------------------------------ public expansions

std::vector<uint64_t> zc_expand_lwe_a(const digest & seed, uint64_t layer, int d, int k) {
    std::vector<uint64_t> a((size_t) d * (size_t) k);
    parallel_for(d, [&](int64_t row) {
        ts h(ds::KEYGEN);
        absorb_digest(h, seed);
        absorb_lit(h, "dark-pouw/zc/lwe-a/v1");
        h.absorb_u64(layer).absorb_u64((uint64_t) d).absorb_u64((uint64_t) k).absorb_u64((uint64_t) row);
        field_stream st = h.reader();
        for (int c = 0; c < k; ++c) a[(size_t) row * k + c] = st.next_below(ZC_Q5);
    });
    return a;
}

void zc_expand_rlwe_a(const digest & seed, const zc_params & p, int m, int r, uint64_t * out) {
    ts h(ds::KEYGEN);
    absorb_digest(h, seed);
    absorb_lit(h, "dark-pouw/zc/rlwe-a/v1");
    p.absorb(h);
    h.absorb_u64((uint64_t) m).absorb_u64((uint64_t) r);
    field_stream st = h.reader();
    for (int i = 0; i < p.ring_n; ++i) out[i] = st.next_below(Q);
}

void zc_signed_digits(int64_t v, int8_t out[ZC_GADGET_T]) {
    int64_t rem = v;
    for (int i = 0; i < ZC_GADGET_T; ++i) {
        out[i] = (int8_t) rem;
        rem = (rem - (int64_t) out[i]) >> 8;
    }
    GGML_ASSERT(rem == 0);
}

digest zc_weight::w_digest() const {
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/w-digest/cpp/v1");
    h.absorb_u64((uint64_t) k).absorb_u64((uint64_t) n);
    h.absorb(w.data(), w.size());
    return h.digest_out();
}

// ------------------------------------------------------------------------------------------------ hint

std::vector<uint64_t> zc_hint::eval_row(const uint64_t * ct_row) const {
    const int n = params.ring_n;
    const int nb = params.blocks((int) n_cols);
    // expand every block first (caller thread, so each expansion itself runs on the pool), then compute in parallel
    std::vector<std::shared_ptr<const std::vector<uint64_t>>> hbs((size_t) nb);
    for (int j = 0; j < nb; ++j) hbs[(size_t) j] = block_ptr(j);
    std::vector<uint64_t> out((size_t) nb * n, 0);
    parallel_for(nb, [&](int64_t j) {
        dot_slots(out.data() + (size_t) j * n, ct_row, hbs[(size_t) j]->data(), (size_t) params.ct_per_row(), n);
    });
    return out;
}

int64_t zc_hint::at(int64_t row, int64_t col) const {
    GGML_ASSERT(row >= 0 && row < params.d && col >= 0 && col < n_cols);
    const int8_t * dg = dig.data() + ((size_t) col * (size_t) params.d + (size_t) row) * ZC_GADGET_T;
    int64_t v = 0;
    for (int t = ZC_GADGET_T - 1; t >= 0; --t) v = (v << 8) + dg[t];
    return v;
}

size_t zc_hint::bytes() const {
    std::lock_guard<std::mutex> lk(mu);
    return dig.size() + cached_bytes;
}

void zc_hint::reset() {
    std::lock_guard<std::mutex> lk(mu);
    blocks.clear();
    lru.clear();
    cached_bytes = 0;
    dig.clear();
    dig.shrink_to_fit();
    hint_digest = digest{};
    w_digest = digest{};
    k = 0;
    n_cols = 0;
    layer = 0;
    params = zc_params{};
    seed = digest{};
}

void zc_hint::set_expand_budget(size_t bytes) {
    std::lock_guard<std::mutex> lk(mu);
    budget_bytes = bytes;
    while (cached_bytes > budget_bytes && !lru.empty()) {
        const int j = lru.front();
        lru.pop_front();
        const auto it = blocks.find(j);
        cached_bytes -= 8 * it->second->size();
        blocks.erase(it);
    }
}

std::shared_ptr<std::vector<uint64_t>> zc_hint::expand(int j) const {
    const int n = params.ring_n, d = params.d;
    const int64_t cols = std::min<int64_t>(n_cols - (int64_t) j * n, n);
    auto out = std::make_shared<std::vector<uint64_t>>((size_t) params.ct_per_row() * n, 0);
    const auto ntt = zc_ntt::for_degree(n);
    parallel_for(d, [&](int64_t dd) {
        uint64_t * o = out->data() + (size_t) dd * ZC_GADGET_T * n;
        for (int u = 0; u < (int) cols; ++u) {
            const int8_t * dg = dig.data() + (((size_t) j * n + (size_t) u) * (size_t) d + (size_t) dd) * ZC_GADGET_T;
            for (int kk = 0; kk < ZC_GADGET_T; ++kk) o[(size_t) kk * n + u] = res_q(dg[kk]);
        }
        for (int kk = 0; kk < ZC_GADGET_T; ++kk) {
            ntt->forward(o + (size_t) kk * n);
            for (int i = 0; i < n; ++i) o[(size_t) kk * n + i] = zc_to_mont(o[(size_t) kk * n + i]);
        }
    });
    return out;
}

std::shared_ptr<const std::vector<uint64_t>> zc_hint::block_ptr(int j) const {
    std::lock_guard<std::mutex> lk(mu);
    const auto it = blocks.find(j);
    if (it != blocks.end()) {
        for (auto q = lru.begin(); q != lru.end(); ++q) {
            if (*q == j) {
                lru.erase(q);
                break;
            }
        }
        lru.push_back(j);
        return it->second;
    }
    auto blk = expand(j);
    while (cached_bytes + 8 * blk->size() > budget_bytes && !lru.empty() && lru.front() != j) {
        const int evict = lru.front();
        lru.pop_front();
        const auto e = blocks.find(evict);
        cached_bytes -= 8 * e->second->size();
        blocks.erase(e);
    }
    if (cached_bytes + 8 * blk->size() > budget_bytes) {
        return blk; // a block larger than the whole budget is streamed: expanded, used, not cached
    }
    cached_bytes += 8 * blk->size();
    lru.push_back(j);
    const std::shared_ptr<const std::vector<uint64_t>> pin = blk;
    blocks.emplace(j, std::move(blk));
    return pin;
}

bool zc_hint_setup(const zc_params & p, const digest & seed, uint64_t layer, const zc_weight & w, zc_hint & out) {
    const int d = p.d;
    if (w.k <= 0 || w.n <= 0 || (int64_t) w.w.size() != w.k * w.n) return false;
    int wmax = 0;
    for (int8_t v : w.w) wmax = std::max(wmax, std::abs((int) v));
    // |A_c W| <= H5 K wmax must stay inside int64 (the centered residue and the int32 lift quotient)
    if ((double) ZC_H5 * (double) w.k * wmax * 2.0 >= 9.0e18) return false;
    out.reset();
    out.params = p; out.seed = seed; out.layer = layer; out.k = w.k; out.n_cols = w.n;
    out.w_digest = w.w_digest();
    const std::vector<uint64_t> a = zc_expand_lwe_a(seed, layer, d, (int) w.k);
    std::vector<int64_t> h_c((size_t) d * w.n, 0);
    // exact H = A_c W over Z, reduced to the centered residue mod Q5
    parallel_for(d, [&](int64_t dd) {
        std::vector<int64_t> acc((size_t) w.n, 0);
        for (int64_t kk = 0; kk < w.k; ++kk) {
            const int64_t av = center_q5(a[(size_t) dd * w.k + kk]);
            const int8_t * wr = w.w.data() + (size_t) kk * w.n;
            for (int64_t c = 0; c < w.n; ++c) acc[c] += av * (int64_t) wr[c];
        }
        for (int64_t c = 0; c < w.n; ++c) h_c[(size_t) dd * w.n + c] = center_q5(reduce_q5(acc[c]));
    });
    // compact signed base-2^8 digits, layout [(col * d + row) * T + t]: each block's columns are contiguous
    out.dig.assign((size_t) w.n * (size_t) d * ZC_GADGET_T, 0);
    parallel_for(w.n, [&](int64_t c) {
        for (int dd = 0; dd < d; ++dd) {
            int8_t dg[ZC_GADGET_T];
            zc_signed_digits(h_c[(size_t) dd * w.n + c], dg);
            memcpy(out.dig.data() + ((size_t) c * (size_t) d + (size_t) dd) * ZC_GADGET_T, dg, ZC_GADGET_T);
        }
    });
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/hint/cpp/v1");
    absorb_digest(h, seed);
    h.absorb_u64(layer);
    p.absorb(h);
    h.absorb_u64((uint64_t) w.k).absorb_u64((uint64_t) w.n);
    absorb_digest(h, out.w_digest);
    h.absorb(h_c.data(), 8 * h_c.size());
    out.hint_digest = h.digest_out();
    volatile int64_t * hc = h_c.data();
    for (size_t i = 0; i < h_c.size(); ++i) hc[i] = 0;
    return true;
}

int64_t zc_layer_params::x_abs_max() const {
    return col_l1_max == 0 ? 127 : std::min<int64_t>(msg_abs_max / (int64_t) col_l1_max, 127);
}

digest zc_layer_params::dig() const {
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/layer/cpp/v1");
    absorb_digest(h, seed);
    h.absorb_u64(layer);
    params.absorb(h);
    h.absorb_u64((uint64_t) k).absorb_u64((uint64_t) n_cols).absorb_u32(delta_bits).absorb_u64((uint64_t) msg_abs_max);
    h.absorb_u64(col_l1_max).absorb_u64(col_l2sq_max).absorb_u64(max_rows);
    absorb_digest(h, w_digest);
    absorb_digest(h, hint_digest);
    return h.digest_out();
}

static double lwe_noise_tail_log2(uint64_t l2sq, uint32_t wmax, double tau) {
    const double v = 0.5 * (double) l2sq;
    return 1.0 - tau * tau / (2.0 * (v + (double) wmax * tau / 3.0)) / 0.6931471805599453;
}

bool zc_derive(const zc_hint & hint, const zc_weight & w, size_t max_rows, uint32_t min_delta_bits, zc_layer_params & out) {
    if (w.w_digest() != hint.w_digest || w.k != hint.k || w.n != hint.n_cols || max_rows == 0) return false;
    std::vector<uint64_t> l1((size_t) w.n, 0), l2((size_t) w.n, 0);
    uint32_t wmax = 0;
    for (int64_t r = 0; r < w.k; ++r) {
        for (int64_t c = 0; c < w.n; ++c) {
            const uint64_t a = (uint64_t) std::abs((int) w.w[(size_t) r * w.n + c]);
            l1[c] += a;
            l2[c] += a * a;
            wmax = std::max<uint32_t>(wmax, (uint32_t) a);
        }
    }
    const uint64_t l1m = *std::max_element(l1.begin(), l1.end()), l2m = *std::max_element(l2.begin(), l2.end());
    const size_t entries = max_rows * (size_t) w.n;
    const uint64_t eps = hint.params.mask_error_bound(entries);
    for (uint32_t bits = std::max<uint32_t>(4, min_delta_bits); bits <= 36; ++bits) {
        const uint64_t delta = 1ull << bits;
        const double tail = lwe_noise_tail_log2(l2m, wmax, (double) (delta / 4 - 1)) + std::log2((double) entries);
        if (tail <= -64.0 && eps <= delta / 4) {
            const int64_t msg = (int64_t) ((ZC_H5 - delta / 2) / delta) - 1;
            if (msg < 1) return false;
            out = zc_layer_params{};
            out.params = hint.params; out.seed = hint.seed; out.layer = hint.layer; out.k = w.k; out.n_cols = w.n;
            out.delta_bits = bits; out.msg_abs_max = msg; out.col_l1_max = l1m; out.col_l2sq_max = l2m;
            out.max_rows = max_rows; out.w_digest = hint.w_digest; out.hint_digest = hint.hint_digest;
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------------------------------------ miner

void exact_scan_cpu(const int64_t * left, size_t rows, const zc_weight & w, std::vector<__int128> & out) {
    out.assign(rows * w.n, 0);
    parallel_for((int64_t) rows, [&](int64_t m) {
        __int128 * acc = out.data() + (size_t) m * w.n;
        for (int64_t kk = 0; kk < w.k; ++kk) {
            const int64_t a = left[(size_t) m * w.k + kk];
            if (!a) continue;
            const int8_t * wr = w.w.data() + (size_t) kk * w.n;
            for (int64_t c = 0; c < w.n; ++c) acc[c] += (__int128) a * wr[c];
        }
    });
}

bool zc_respond(const zc_hint & hint, const zc_weight & w, const zc_query & q, const uint64_t * upload, size_t upload_len, zc_response & out,
                const exact_scan_fn * scan) {
    const size_t row_len = (size_t) hint.params.ct_per_row() * hint.params.ring_n;
    if (q.layer != hint.layer || q.k != w.k || q.b.size() != q.rows * (size_t) q.k || upload_len != q.rows * row_len) return false;
    for (uint64_t v : q.b) if (v >= ZC_Q5) return false;
    for (size_t i = 0; i < upload_len; ++i) if (upload[i] >= Q) return false;
    std::vector<int64_t> bc(q.b.size());
    for (size_t i = 0; i < bc.size(); ++i) bc[i] = center_q5(q.b[i]);
    std::vector<__int128> prod;
    if (scan) {
        if (!(*scan)(bc.data(), q.rows, prod) || prod.size() != q.rows * (size_t) w.n) return false;
    } else {
        exact_scan_cpu(bc.data(), q.rows, w, prod);
    }
    out.y5.resize(prod.size());
    out.z.resize(prod.size());
    parallel_for((int64_t) q.rows, [&](int64_t m) {
        for (int64_t c = 0; c < w.n; ++c) {
            const size_t i = (size_t) m * w.n + c;
            const int64_t y = center_q5(reduce_q5(prod[i]));
            out.y5[i] = y;
            out.z[i] = (int32_t) ((prod[i] - y) / (__int128) ZC_Q5);
        }
    });
    out.b_star.clear();
    for (size_t m = 0; m < q.rows; ++m) {
        const auto row = hint.eval_row(upload + m * row_len);
        out.b_star.insert(out.b_star.end(), row.begin(), row.end());
    }
    return true;
}

std::vector<uint64_t> zc_public_mask(const zc_hint & hint, size_t rows) {
    const auto & p = hint.params;
    const size_t row_len = (size_t) p.ct_per_row() * p.ring_n;
    std::vector<uint64_t> a_prime, a_row(row_len);
    for (size_t m = 0; m < rows; ++m) {
        parallel_for(p.ct_per_row(), [&](int64_t r) { zc_expand_rlwe_a(hint.seed, p, (int) m, (int) r, a_row.data() + (size_t) r * p.ring_n); });
        const auto row = hint.eval_row(a_row.data());
        a_prime.insert(a_prime.end(), row.begin(), row.end());
    }
    return a_prime;
}

// ------------------------------------------------------------------------------------------------ mask settlement

digest zc_upload_row_digest(const zc_params & p, size_t m, const uint64_t * row) {
    std::vector<digest> leaves((size_t) p.ct_per_row());
    parallel_for(p.ct_per_row(), [&](int64_t r) { leaves[r] = ct_leaf_digest(m, (int) r, row + (size_t) r * p.ring_n, p.ring_n); });
    return ct_row_digest(m, leaves);
}

bool zc_settle_mask(const zc_hint & hint, size_t rows, const std::vector<digest> & b_hat_digests,
                    const std::function<void(size_t, int, uint64_t *)> & b_hat, const std::vector<uint64_t> & a_prime,
                    const std::vector<uint64_t> & b_star, const digest & context) {
    constexpr int PROBES = 3, R_CHUNK = 64;
    const auto & p = hint.params;
    const int n = p.ring_n, blocks = p.blocks((int) hint.n_cols), cpr = p.ct_per_row();
    if (rows == 0 || b_hat_digests.size() != rows || a_prime.size() != rows * blocks * n || b_star.size() != rows * blocks * n) return false;
    for (uint64_t v : a_prime) if (v >= Q) return false;
    for (uint64_t v : b_star) if (v >= Q) return false;

    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/mask-settlement/cpp/v1");
    absorb_digest(h, context);
    absorb_digest(h, hint.seed);
    absorb_digest(h, hint.hint_digest);
    p.absorb(h);
    h.absorb_u64(rows).absorb_u64((uint64_t) blocks);
    for (const auto & d : b_hat_digests) absorb_digest(h, d);
    absorb_u64s(h, a_prime.data(), a_prime.size());
    absorb_u64s(h, b_star.data(), b_star.size());
    field_stream rd = h.reader();
    std::vector<uint64_t> v((size_t) PROBES * blocks);
    for (auto & x : v) x = zc_to_mont(rd.next_below(Q));

    auto rhs = [&](const std::vector<uint64_t> & outv, size_t m, int l) {
        std::vector<uint64_t> acc((size_t) n, 0);
        for (int j = 0; j < blocks; ++j) {
            const uint64_t vj = v[(size_t) l * blocks + j];
            const uint64_t * src = outv.data() + (m * blocks + j) * n;
            for (int i = 0; i < n; ++i) acc[i] = add_q(acc[i], zc_mont_mul(src[i], vj));
        }
        return acc;
    };

    const int chunks = (cpr + R_CHUNK - 1) / R_CHUNK;
    // expand every block first so the chunk tasks read cached tables (see zc_hint::eval_row)
    std::vector<std::shared_ptr<const std::vector<uint64_t>>> hbs((size_t) blocks);
    for (int j = 0; j < blocks; ++j) hbs[(size_t) j] = hint.block_ptr(j);
    struct chunk_res { std::vector<uint64_t> lhs; std::vector<digest> leaves; bool ok = true; };
    std::vector<chunk_res> per((size_t) chunks);
    parallel_for(chunks, [&](int64_t c) {
        const int r0 = (int) c * R_CHUNK, r1 = std::min(cpr, r0 + R_CHUNK), len = r1 - r0;
        std::vector<uint64_t> hv((size_t) PROBES * len * n, 0);
        for (int j = 0; j < blocks; ++j) {
            const uint64_t * hb = hbs[(size_t) j]->data() + (size_t) r0 * n;
            for (int l = 0; l < PROBES; ++l) {
                const uint64_t vj = v[(size_t) l * blocks + j];
                uint64_t * dst = hv.data() + (size_t) l * len * n;
                for (size_t i = 0; i < (size_t) len * n; ++i) dst[i] = add_q(dst[i], zc_mont_mul(hb[i], vj));
            }
        }
        chunk_res & cr = per[c];
        cr.lhs.assign(rows * 2 * PROBES * n, 0);
        std::vector<uint64_t> ct((size_t) len * n);
        for (size_t m = 0; m < rows; ++m) {
            for (int comp = 0; comp < 2; ++comp) {
                for (int i = 0; i < len; ++i) {
                    uint64_t * poly = ct.data() + (size_t) i * n;
                    if (comp == 0) {
                        zc_expand_rlwe_a(hint.seed, p, (int) m, r0 + i, poly);
                    } else {
                        b_hat(m, r0 + i, poly);
                        for (int t = 0; t < n; ++t) cr.ok &= poly[t] < Q;
                        cr.leaves.push_back(ct_leaf_digest(m, r0 + i, poly, n));
                    }
                }
                for (int l = 0; l < PROBES; ++l) {
                    dot_slots(cr.lhs.data() + (((m * 2 + comp) * PROBES) + l) * n, ct.data(), hv.data() + (size_t) l * len * n, (size_t) len, n);
                }
            }
        }
    });
    for (const auto & cr : per) if (!cr.ok) return false;
    for (size_t m = 0; m < rows; ++m) {
        std::vector<digest> leaves;
        for (int c = 0; c < chunks; ++c) {
            const int len = std::min(cpr, (c + 1) * R_CHUNK) - c * R_CHUNK;
            leaves.insert(leaves.end(), per[c].leaves.begin() + (size_t) m * len, per[c].leaves.begin() + (size_t) (m + 1) * len);
        }
        if (ct_row_digest(m, leaves) != b_hat_digests[m]) return false;
    }
    for (size_t m = 0; m < rows; ++m) {
        for (int comp = 0; comp < 2; ++comp) {
            for (int l = 0; l < PROBES; ++l) {
                std::vector<uint64_t> lhs((size_t) n, 0);
                const size_t idx = ((m * 2 + comp) * PROBES) + l;
                for (const auto & cr : per) for (int i = 0; i < n; ++i) lhs[i] = add_q(lhs[i], cr.lhs[idx * n + i]);
                if (lhs != rhs(comp == 0 ? a_prime : b_star, m, l)) return false;
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ client session

zc_session::zc_session(const zc_params & p_, const digest & seed_, size_t rows, const digest & key_)
    : p(p_), seed(seed_), rows_(rows), key(key_), ntt(zc_ntt::for_degree(p_.ring_n)) {
    GGML_ASSERT(rows >= 1);
    auto stream = [&](const char * label) {
        ts h(ds::KEYGEN);
        absorb_digest(h, key);
        absorb_lit(h, label);
        return h.reader();
    };
    field_stream st = stream("dark-pouw/zc/s/v1");
    s.resize(rows * (size_t) p.d);
    for (auto & v : s) v = (int8_t) ((int) st.next_mod(3) - 1);
    field_stream sk = stream("dark-pouw/zc/rlwe-sk/v1");
    sk_hat.resize((size_t) p.ring_n);
    for (auto & v : sk_hat) v = res_q((int) sk.next_mod(3) - 1);
    ntt->forward(sk_hat.data());
    for (auto & v : sk_hat) v = zc_to_mont(v);
    up_digests.resize(rows);
    for (size_t m = 0; m < rows; ++m) up_digests[m] = zc_upload_row_digest(p, m, upload_row(m).data());
}

zc_session::~zc_session() {
    // volatile writes so the erasure survives optimisation
    volatile uint8_t * k = key.data();
    for (size_t i = 0; i < key.size(); ++i) k[i] = 0;
    volatile int8_t * sv = s.data();
    for (size_t i = 0; i < s.size(); ++i) sv[i] = 0;
    volatile uint64_t * sh = sk_hat.data();
    for (size_t i = 0; i < sk_hat.size(); ++i) sh[i] = 0;
}

void zc_session::upload_poly(size_t m, int r, uint64_t * out) const {
    const int n = p.ring_n, dd = r / ZC_GADGET_T, kk = r % ZC_GADGET_T;
    GGML_ASSERT(m < rows_ && dd < p.d);
    ts h(ds::NOISE);
    absorb_digest(h, key);
    absorb_lit(h, "dark-pouw/zc/rlwe-e/v1");
    h.absorb_u64(m).absorb_u64((uint64_t) r);
    field_stream st = h.reader();
    const int64_t half = 1ll << ZC_RLWE_ERR_BITS;
    std::vector<uint64_t> e((size_t) n);
    for (auto & x : e) {
        const uint8_t lo = st.next_byte(), hi = st.next_byte();
        const unsigned bits = (unsigned) lo | ((unsigned) hi << 8);
        x = res_q((int64_t) (bits & 0x3FFF) - half + (int64_t) (bits >> 15));
    }
    ntt->forward(e.data());
    zc_expand_rlwe_a(seed, p, (int) m, r, out);
    const uint64_t msg = mul_q(mul_q(ZC_DELTA_RLWE, 1ull << (8 * kk)), res_q(s[m * p.d + dd]));
    for (int i = 0; i < n; ++i) out[i] = add_q(add_q(zc_mont_mul(out[i], sk_hat[i]), e[i]), msg);
}

std::vector<uint64_t> zc_session::upload_row(size_t m) const {
    std::vector<uint64_t> row((size_t) p.ct_per_row() * p.ring_n);
    parallel_for(p.ct_per_row(), [&](int64_t r) { upload_poly(m, (int) r, row.data() + (size_t) r * p.ring_n); });
    return row;
}

// ------------------------------------------------------------- pad (the input-independent query part)

zc_pad::~zc_pad() { erase(); }
zc_pad::zc_pad(zc_pad && o) noexcept { *this = std::move(o); }
zc_pad & zc_pad::operator=(zc_pad && o) noexcept {
    if (this != &o) {
        erase();
        layer_digest = o.layer_digest;
        layer = o.layer;
        rows = o.rows;
        k = o.k;
        b_mask = std::move(o.b_mask);
        o.layer_digest = digest{};
        o.layer = 0;
        o.rows = 0;
        o.k = 0;
    }
    return *this;
}
void zc_pad::erase() {
    volatile uint64_t * v = b_mask.data();
    for (size_t i = 0; i < b_mask.size(); ++i) v[i] = 0;
    b_mask.clear();
    layer_digest = digest{};
    layer = 0;
    rows = 0;
    k = 0;
}

static bool zc_window_ok(const zc_layer_params & lp, const int8_t * x, size_t rows) {
    const int64_t k = lp.k;
    const __int128 window = lp.msg_abs_max;
    for (size_t m = 0; m < rows; ++m) {
        __int128 sup = 0, l2sq = 0;
        for (int64_t c = 0; c < k; ++c) {
            const int v = std::abs((int) x[m * k + c]);
            sup = std::max<__int128>(sup, v);
            l2sq += v * v;
        }
        if (sup * (__int128) lp.col_l1_max > window && l2sq * (__int128) lp.col_l2sq_max > window * window) return false;
    }
    return true;
}

bool zc_session::precompute_pad(const zc_layer_params & lp, zc_pad & out) {
    if (!(lp.params == p) || lp.seed != seed || rows_ > lp.max_rows) return false;
    const int d = p.d;
    const int64_t k = lp.k;
    if (std::find(used_layers.begin(), used_layers.end(), lp.layer) != used_layers.end()) return false; // LayerReused
    if (columns_used + (uint64_t) k > ZC_SESSION_COLUMN_CAP) return false;                              // SampleCap
    used_layers.push_back(lp.layer);
    columns_used += (uint64_t) k;

    const std::vector<uint64_t> a = zc_expand_lwe_a(seed, lp.layer, d, (int) k);
    zc_pad pad;
    pad.layer_digest = lp.dig();
    pad.layer = lp.layer;
    pad.rows = rows_;
    pad.k = k;
    pad.b_mask.assign(rows_ * (size_t) k, 0);
    parallel_for((int64_t) rows_, [&](int64_t m) {
        // |S A| <= D * Q5 < 2^52
        std::vector<int64_t> acc((size_t) k, 0);
        for (int dd = 0; dd < d; ++dd) {
            const int sv = s[(size_t) m * d + dd];
            if (!sv) continue;
            const uint64_t * ar = a.data() + (size_t) dd * k;
            if (sv == 1) for (int64_t c = 0; c < k; ++c) acc[c] -= (int64_t) ar[c];
            else for (int64_t c = 0; c < k; ++c) acc[c] += (int64_t) ar[c];
        }
        ts h(ds::NOISE);
        absorb_digest(h, key);
        absorb_lit(h, "dark-pouw/zc/lwe-e/v1");
        h.absorb_u64(lp.layer).absorb_u64((uint64_t) m);
        field_stream st = h.reader();
        for (int64_t c = 0; c < k; ++c) {
            const uint32_t t = st.next_mod(4);
            const int e = t == 0 ? 1 : t == 1 ? -1 : 0; // +-1 with probability 1/4 each
            pad.b_mask[(size_t) m * k + c] = reduce_q5((__int128) acc[c] + e);
        }
    });
    out = std::move(pad);
    return true;
}

bool zc_session::apply_pad(const zc_layer_params & lp, zc_pad & pad, const int8_t * x, zc_query & q) const {
    if (pad.layer_digest != lp.dig() || pad.layer != lp.layer || !(lp.params == p) || lp.seed != seed) {
        pad.erase();
        return false;
    }
    if (pad.rows != rows_ || pad.k != lp.k) {
        pad.erase();
        return false;
    }
    const bool ok = zc_window_ok(lp, x, rows_);
    if (!ok) {
        pad.erase();
        return false;
    }
    // Delta * |x| < 2^36 * 2^7, far inside the reduction range
    const __int128 delta = (__int128) lp.delta();
    q = zc_query{};
    q.layer = lp.layer;
    q.rows = rows_;
    q.k = lp.k;
    q.b.resize(rows_ * (size_t) lp.k);
    parallel_for((int64_t) rows_, [&](int64_t m) {
        for (int64_t c = 0; c < lp.k; ++c) {
            const size_t i = (size_t) m * lp.k + c;
            q.b[i] = reduce_q5((__int128) pad.b_mask[i] + delta * (__int128) x[i]);
        }
    });
    pad.erase();
    return true;
}

bool zc_session::encrypt(const zc_layer_params & lp, const int8_t * x, zc_query & q) {
    if (!(lp.params == p) || lp.seed != seed || rows_ > lp.max_rows) return false;
    if (!zc_window_ok(lp, x, rows_)) return false;
    zc_pad pad;
    if (!precompute_pad(lp, pad)) return false;
    return apply_pad(lp, pad, x, q);
}

// Freivalds over F_p61: B_c (W v) == (Y + Q5 Z) v for two independent probes bound to (context, B, Y, Z, W).
static bool settle_product(const std::vector<int64_t> & b_c, size_t rows, const zc_weight & w, const zc_response & resp, const digest & ctx) {
    if (resp.y5.size() != rows * w.n || resp.z.size() != rows * w.n) return false;
    int wmax = 0;
    for (int8_t v : w.w) wmax = std::max(wmax, std::abs((int) v));
    if ((double) ZC_H5 * (double) w.k * wmax * 2.0 >= (double) P61_PRIME) return false; // equality mod P61 would not imply equality over Z
    for (int64_t y : resp.y5) if ((uint64_t) std::llabs(y) > ZC_H5) return false;
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/product-settlement/cpp/v1");
    absorb_digest(h, ctx);
    h.absorb(b_c.data(), 8 * b_c.size());
    h.absorb(resp.y5.data(), 8 * resp.y5.size());
    h.absorb(resp.z.data(), 4 * resp.z.size());
    constexpr int PROBES = 2;
    field_stream rd = h.reader();
    auto fp = [](int64_t v) { const uint64_t m = (uint64_t) std::llabs(v) % P61_PRIME; return v < 0 && m ? P61_PRIME - m : m; };
    auto fadd = [](uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; };
    auto fmul = [](uint64_t a, uint64_t b) { return (uint64_t) ((u128) a * b % P61_PRIME); };
    for (int l = 0; l < PROBES; ++l) {
        std::vector<uint64_t> v((size_t) w.n), wv((size_t) w.k, 0);
        for (auto & x : v) x = rd.next_below(P61_PRIME);
        for (int64_t kk = 0; kk < w.k; ++kk) {
            uint64_t acc = 0;
            for (int64_t c = 0; c < w.n; ++c) acc = fadd(acc, fmul(fp((int64_t) w.w[(size_t) kk * w.n + c]), v[c]));
            wv[kk] = acc;
        }
        for (size_t m = 0; m < rows; ++m) {
            uint64_t lhs = 0, rhs = 0;
            for (int64_t kk = 0; kk < w.k; ++kk) lhs = fadd(lhs, fmul(fp(b_c[m * w.k + kk]), wv[kk]));
            for (int64_t c = 0; c < w.n; ++c) {
                const int64_t full_hi = resp.y5[m * w.n + c];
                const uint64_t t = fadd(fp(full_hi), fmul(fp((int64_t) ZC_Q5), fp((int64_t) resp.z[m * w.n + c])));
                rhs = fadd(rhs, fmul(t, v[c]));
            }
            if (lhs != rhs) return false;
        }
    }
    return true;
}

bool zc_session::verify_and_decrypt(const zc_layer_params & lp, const zc_weight & w, const zc_hint & hint, const zc_query & q,
                                    const zc_response & resp, std::vector<int64_t> & out) const {
    if (hint.hint_digest != lp.hint_digest || hint.w_digest != lp.w_digest || w.w_digest() != lp.w_digest ||
        !(lp.params == p) || lp.seed != seed || lp.layer != q.layer || q.rows != rows_ || q.k != lp.k) return false;
    ts cx(ds::FREIVALDS);
    absorb_lit(cx, "dark-pouw/zc/query/cpp/v1");
    absorb_digest(cx, lp.dig());
    cx.absorb_u64(rows_);
    const digest ctx = cx.digest_out();
    std::vector<int64_t> b_c(q.b.size());
    for (size_t i = 0; i < b_c.size(); ++i) b_c[i] = center_q5(q.b[i]);
    if (!settle_product(b_c, rows_, w, resp, ctx)) return false; // product relation, before the key is read
    const std::vector<uint64_t> a_prime = zc_public_mask(hint, rows_);
    if (!zc_settle_mask(hint, rows_, up_digests, [&](size_t m, int r, uint64_t * o) { upload_poly(m, r, o); }, a_prime, resp.b_star, ctx)) return false;
    return decrypt_settled(lp, resp, a_prime, out);
}

bool zc_session::verify_thin(const zc_layer_params & lp, zc_client_sketch & sketch, const zc_hint & hint, const zc_query & q,
                             const zc_response & resp, const std::vector<uint64_t> & a_prime, zc_verdict & out) const {
    if (hint.hint_digest != lp.hint_digest || hint.w_digest != lp.w_digest || sketch.layer_digest != lp.dig() ||
        sketch.w_digest != lp.w_digest || sketch.hint_digest != lp.hint_digest || !(lp.params == p) || lp.seed != seed ||
        lp.layer != q.layer || q.rows != rows_ || q.k != lp.k) return false;
    ts cx(ds::FREIVALDS);
    absorb_lit(cx, "dark-pouw/zc/query/cpp/v1");
    absorb_digest(cx, lp.dig());
    cx.absorb_u64(rows_);
    const digest ctx = cx.digest_out();
    std::vector<int64_t> b_c(q.b.size());
    for (size_t i = 0; i < b_c.size(); ++i) b_c[i] = center_q5(q.b[i]);
    if (!sketch.settle(lp, b_c, rows_, resp.y5, resp.z)) return false; // product relation via the sketch, no read of W or H
    if (a_prime.size() != rows_ * (size_t) p.blocks((int) lp.n_cols) * p.ring_n) return false;
    if (!zc_settle_mask(hint, rows_, up_digests, [&](size_t m, int r, uint64_t * o) { upload_poly(m, r, o); }, a_prime, resp.b_star, ctx)) return false;
    out.owner = this;
    out.lp = &lp;
    out.resp = &resp;
    out.a_prime = &a_prime;
    return true;
}

bool zc_session::decrypt(const zc_verdict & v, std::vector<int64_t> & out) const {
    if (v.owner != this) return false;
    return decrypt_settled(*v.lp, *v.resp, *v.a_prime, out);
}

bool zc_session::verify_and_decrypt_thin(const zc_layer_params & lp, zc_client_sketch & sketch, const zc_hint & hint,
                                         const zc_query & q, const zc_response & resp, const std::vector<uint64_t> & a_prime,
                                         std::vector<int64_t> & out) const {
    zc_verdict v;
    return verify_thin(lp, sketch, hint, q, resp, a_prime, v) && decrypt(v, out);
}

bool zc_session::decrypt_settled(const zc_layer_params & lp, const zc_response & resp, const std::vector<uint64_t> & a_prime,
                                 std::vector<int64_t> & out) const {
    // both relations settled: the RLWE key is read only from here
    ++sk_decs;
    const int n = p.ring_n, blocks = p.blocks((int) lp.n_cols);
    const int64_t delta = (int64_t) lp.delta(), half_q = (int64_t) (Q / 2);
    out.assign(rows_ * (size_t) lp.n_cols, 0);
    parallel_for((int64_t) rows_ * blocks, [&](int64_t idx) {
        const size_t m = (size_t) idx / blocks;
        const int j = (int) (idx % blocks);
        std::vector<uint64_t> phase((size_t) n);
        for (int i = 0; i < n; ++i) phase[i] = sub_q(resp.b_star[(size_t) idx * n + i], zc_mont_mul(a_prime[(size_t) idx * n + i], sk_hat[i]));
        ntt->inverse(phase.data());
        const int cols = (int) std::min<int64_t>(lp.n_cols - (int64_t) j * n, n);
        for (int u = 0; u < cols; ++u) {
            const uint64_t ph = phase[u];
            const bool neg = (int64_t) ph > half_q;
            const uint64_t mag = neg ? Q - ph : ph;
            const uint64_t vv = ((mag + ZC_DELTA_RLWE / 2) / ZC_DELTA_RLWE) % ZC_Q5;
            const uint64_t sh = neg && vv ? ZC_Q5 - vv : vv;
            const size_t col = (size_t) j * n + u;
            const int64_t noisy = center_q5(reduce_q5((__int128) resp.y5[m * lp.n_cols + col] + (__int128) sh));
            int64_t qd = noisy + delta / 2;
            int64_t fl = qd / delta;
            if (qd % delta != 0 && qd < 0) --fl;
            out[m * lp.n_cols + col] = fl;
        }
    });
    return true;
}

// ---------------------------------------------------------------- client sketch of the product settlement

namespace {

constexpr uint64_t ZC_M61 = (1ull << 61) - 1;
inline uint64_t m61_of_i128(__int128 v) {
    if (v >= 0) {
        return reduce_m61_u128((unsigned __int128) v);
    }
    const uint64_t r = reduce_m61_u128((unsigned __int128) (-v));
    return r == 0 ? 0 : ZC_M61 - r;
}
inline uint64_t m61_add(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= ZC_M61 ? s - ZC_M61 : s; }
inline uint64_t p61_of_i128(__int128 v) {
    if (v >= 0) {
        return reduce_p61_u128((unsigned __int128) v);
    }
    const uint64_t r = reduce_p61_u128((unsigned __int128) (-v));
    return r == 0 ? 0 : P61_PRIME - r;
}
inline uint64_t p61_add(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; }

inline uint64_t fp_of_i64_p61(int64_t v) {
    const uint64_t m = (uint64_t) (v < 0 ? -(__int128) v : (__int128) v) % P61_PRIME;
    return v < 0 && m ? P61_PRIME - m : m;
}

} // namespace

void zc_client_sketch::bounds(const zc_layer_params & lp, uint64_t & z_max, unsigned __int128 & total) {
    const unsigned __int128 l1 = lp.col_l1_max;
    const unsigned __int128 zmax = ((unsigned __int128) ZC_H5 * (l1 + 1)) / (unsigned __int128) ZC_Q5 + 1;
    z_max = (uint64_t) zmax;
    total = (unsigned __int128) ZC_H5 * l1 + (unsigned __int128) ZC_H5 + (unsigned __int128) ZC_Q5 * zmax;
}

zc_client_sketch::~zc_client_sketch() { erase(); }
zc_client_sketch::zc_client_sketch(zc_client_sketch && o) noexcept { *this = std::move(o); }
zc_client_sketch & zc_client_sketch::operator=(zc_client_sketch && o) noexcept {
    if (this != &o) {
        erase();
        layer_digest = o.layer_digest;
        w_digest = o.w_digest;
        hint_digest = o.hint_digest;
        k = o.k;
        n_cols = o.n_cols;
        d = o.d;
        key = o.key;
        v_w = std::move(o.v_w);
        v_w_m = std::move(o.v_w_m);
        v_w_q5 = std::move(o.v_w_q5);
        v_r = std::move(o.v_r);
        v_h = std::move(o.v_h);
        dual = o.dual;
        retired = o.retired;
        o.erase();
    }
    return *this;
}
void zc_client_sketch::erase() {
    volatile uint8_t * kb = key.data();
    for (size_t i = 0; i < key.size(); ++i) kb[i] = 0;
    volatile uint64_t * a = v_w.data();
    for (size_t i = 0; i < v_w.size(); ++i) a[i] = 0;
    volatile uint64_t * b = v_w_m.data();
    for (size_t i = 0; i < v_w_m.size(); ++i) b[i] = 0;
    volatile uint64_t * c = v_h.data();
    for (size_t i = 0; i < v_h.size(); ++i) c[i] = 0;
    volatile uint64_t * d2 = v_w_q5.data();
    for (size_t i = 0; i < v_w_q5.size(); ++i) d2[i] = 0;
    volatile uint64_t * e2 = v_r.data();
    for (size_t i = 0; i < v_r.size(); ++i) e2[i] = 0;
    v_w.clear();
    v_w_m.clear();
    v_w_q5.clear();
    v_r.clear();
    v_h.clear();
    retired = true;
}

size_t zc_client_sketch::state_bytes() const { return (v_w.size() + v_w_m.size() + v_w_q5.size() + v_r.size() + v_h.size()) * 8; }

// R row-major [col][probe], integers below P61 (so the same R serves the p61 and the M61 check and CRT applies).
static void zc_sketch_probes(const digest & key, const digest & layer_digest, int64_t n_cols, std::vector<uint64_t> & r) {
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/client-sketch/cpp/v1");
    absorb_digest(h, key);
    absorb_digest(h, layer_digest);
    field_stream st = h.reader();
    r.resize((size_t) n_cols * ZC_SKETCH_TAU);
    for (auto & v : r) v = st.next_below(P61_PRIME);
}

bool zc_client_sketch::build(const zc_layer_params & lp, const zc_weight & w, const zc_hint & hint, const digest & probe_key,
                             zc_client_sketch & out) {
    if (w.k != lp.k || w.n != lp.n_cols || w.w_digest() != lp.w_digest || hint.hint_digest != lp.hint_digest ||
        hint.w_digest != lp.w_digest || hint.k != lp.k || hint.n_cols != lp.n_cols || hint.layer != lp.layer) {
        return false;
    }
    uint64_t z_max = 0;
    unsigned __int128 total = 0;
    bounds(lp, z_max, total);
    if (z_max > 0x7fffffff) return false;
    // passing probes conclude B_c W - (Y + Q5 Z) == 0 only while |B_c W - (Y + Q5 Z)| < p61, or < p61 * M61 when dual
    if (total >= ((unsigned __int128) P61_PRIME * ZC_M61) / 2) return false;
    zc_client_sketch sk;
    sk.layer_digest = lp.dig();
    sk.w_digest = lp.w_digest;
    sk.hint_digest = lp.hint_digest;
    sk.k = lp.k;
    sk.n_cols = lp.n_cols;
    sk.d = lp.params.d;
    sk.key = probe_key;
    sk.dual = total >= (unsigned __int128) P61_PRIME;
    zc_sketch_probes(sk.key, sk.layer_digest, lp.n_cols, sk.v_r);
    const std::vector<uint64_t> & r = sk.v_r;
    const int64_t k = lp.k, n = lp.n_cols;
    sk.v_w.assign((size_t) k * ZC_SKETCH_TAU, 0);
    sk.v_w_q5.assign((size_t) k * ZC_SKETCH_TAU, 0);
    if (sk.dual) sk.v_w_m.assign((size_t) k * ZC_SKETCH_TAU, 0);
    // V_W = W R per prime: |w| <= 127 and each probe < 2^61, so chunks of 32 columns stay below 2^126
    parallel_for(k, [&](int64_t kk) {
        const int8_t * wr = w.w.data() + (size_t) kk * n;
        for (int l = 0; l < ZC_SKETCH_TAU; ++l) {
            __int128 acc_p = 0, acc_m = 0, acc_q5 = 0;
            for (int64_t c0 = 0; c0 < n; c0 += 32) {
                const int64_t c1 = std::min(n, c0 + 32);
                __int128 part = 0;
                for (int64_t c = c0; c < c1; ++c) part += (__int128) wr[c] * (__int128) r[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                acc_p += (int64_t) p61_of_i128(part);
                if (sk.dual) acc_m += (int64_t) m61_of_i128(part);
                acc_q5 += (int64_t) reduce_q5(part);
            }
            sk.v_w[(size_t) kk * ZC_SKETCH_TAU + (size_t) l] = p61_of_i128(acc_p);
            if (sk.dual) sk.v_w_m[(size_t) kk * ZC_SKETCH_TAU + (size_t) l] = m61_of_i128(acc_m);
            sk.v_w_q5[(size_t) kk * ZC_SKETCH_TAU + (size_t) l] = reduce_q5(acc_q5);
        }
    });
    // V_H = h_c R mod Q5 from the hint's centered matrix (|h_c| < 2^41, chunks of 64 columns stay below 2^108)
    sk.v_h.assign((size_t) sk.d * ZC_SKETCH_TAU, 0);
    parallel_for(sk.d, [&](int64_t dd) {
        for (int l = 0; l < ZC_SKETCH_TAU; ++l) {
            __int128 acc = 0;
            for (int64_t c0 = 0; c0 < n; c0 += 64) {
                const int64_t c1 = std::min(n, c0 + 64);
                __int128 part = 0;
                for (int64_t c = c0; c < c1; ++c) part += (__int128) hint.at(dd, c) * (__int128) r[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                acc += (int64_t) reduce_q5(part);
            }
            sk.v_h[(size_t) dd * ZC_SKETCH_TAU + (size_t) l] = reduce_q5(acc);
        }
    });
    if (!sk.check_hint_binding(lp)) return false;
    volatile uint8_t * kb = sk.key.data();
    for (size_t i = 0; i < sk.key.size(); ++i) kb[i] = 0; // R exists only as v_r now; nothing regenerates it
    out = std::move(sk);
    return true;
}

bool zc_client_sketch::check_hint_binding(const zc_layer_params & lp) const {
    if (retired || layer_digest != lp.dig() || k != lp.k || d != lp.params.d) return false;
    const std::vector<uint64_t> a = zc_expand_lwe_a(lp.seed, lp.layer, d, (int) k);
    // A_c V_W_Q5 == V_H mod Q5: centered A_c below 2^41, V_W_Q5 below 2^41, chunks of 64 below 2^88
    std::vector<uint64_t> want((size_t) d * ZC_SKETCH_TAU, 0);
    parallel_for(d, [&](int64_t dd) {
        for (int l = 0; l < ZC_SKETCH_TAU; ++l) {
            __int128 acc = 0;
            for (int64_t c0 = 0; c0 < k; c0 += 64) {
                const int64_t c1 = std::min(k, c0 + 64);
                __int128 part = 0;
                for (int64_t c = c0; c < c1; ++c) {
                    part += (__int128) center_q5(a[(size_t) dd * k + c]) * (__int128) v_w_q5[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                }
                acc += (int64_t) reduce_q5(part);
            }
            want[(size_t) dd * ZC_SKETCH_TAU + (size_t) l] = reduce_q5(acc);
        }
    });
    return want == v_h;
}

bool zc_client_sketch::settle(const zc_layer_params & lp, const std::vector<int64_t> & b_c, size_t rows,
                              const std::vector<int64_t> & y5, const std::vector<int32_t> & z) {
    if (retired) return false;
    if (layer_digest != lp.dig()) {
        erase();
        return false;
    }
    uint64_t z_max = 0;
    unsigned __int128 total = 0;
    bounds(lp, z_max, total);
    const int64_t k = lp.k, n = lp.n_cols;
    const bool shape_ok = (int64_t) b_c.size() == (int64_t) rows * k && (int64_t) y5.size() == (int64_t) rows * n &&
                          (int64_t) z.size() == (int64_t) rows * n && rows <= lp.max_rows;
    if (!shape_ok) {
        erase();
        return false;
    }
    for (int64_t v : y5) {
        if ((uint64_t) std::llabs(v) > ZC_H5) {
            erase();
            return false;
        }
    }
    for (int32_t v : z) {
        if ((uint64_t) std::llabs((int64_t) v) > z_max) {
            erase();
            return false;
        }
    }
    const std::vector<uint64_t> & r = v_r;
    bool ok = true;
    parallel_for((int64_t) rows * ZC_SKETCH_TAU, [&](int64_t task) {
        const size_t m = (size_t) (task / ZC_SKETCH_TAU);
        const int l = (int) (task % ZC_SKETCH_TAU);
        // B_c V_W mod p61 (and M61 when dual): operands reduced first, chunks of 4 stay below 2^124
        uint64_t lhs_p = 0, lhs_m = 0;
        for (int64_t c0 = 0; c0 < k; c0 += 4) {
            const int64_t c1 = std::min(k, c0 + 4);
            __int128 part = 0, part_m = 0;
            for (int64_t c = c0; c < c1; ++c) {
                const int64_t b = b_c[(size_t) m * k + c];
                part += (__int128) fp_of_i64_p61(b) * (__int128) v_w[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                if (dual) {
                    const uint64_t bm = (uint64_t) (b < 0 ? -(__int128) b : (__int128) b) % ZC_M61;
                    part_m += (__int128) (b < 0 && bm ? ZC_M61 - bm : bm) * (__int128) v_w_m[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                }
            }
            lhs_p = p61_add(lhs_p, p61_of_i128(part));
            if (dual) lhs_m = m61_add(lhs_m, m61_of_i128(part_m));
        }
        // (Y + Q5 Z) R: each entry reduced mod the prime before the product
        uint64_t rhs_p = 0, rhs_m = 0;
        for (int64_t c0 = 0; c0 < n; c0 += 4) {
            const int64_t c1 = std::min(n, c0 + 4);
            __int128 part_p = 0, part_m = 0;
            for (int64_t c = c0; c < c1; ++c) {
                const __int128 t = (__int128) y5[(size_t) m * n + c] + (__int128) ZC_Q5 * (__int128) z[(size_t) m * n + c];
                part_p += (__int128) p61_of_i128(t) * (__int128) r[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
                if (dual) part_m += (__int128) m61_of_i128(t) * (__int128) r[(size_t) c * ZC_SKETCH_TAU + (size_t) l];
            }
            rhs_p = p61_add(rhs_p, p61_of_i128(part_p));
            if (dual) rhs_m = m61_add(rhs_m, m61_of_i128(part_m));
        }
        if (lhs_p != rhs_p || (dual && lhs_m != rhs_m)) ok = false;
    });
    if (!ok) {
        erase();
        return false;
    }
    return true;
}

} // namespace dpw
