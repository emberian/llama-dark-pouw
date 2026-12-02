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
    uint64_t psi = 0;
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
    std::vector<uint64_t> out((size_t) nb * n, 0);
    parallel_for(nb, [&](int64_t j) { dot_slots(out.data() + (size_t) j * n, ct_row, block((int) j), (size_t) params.ct_per_row(), n); });
    return out;
}

bool zc_hint_setup(const zc_params & p, const digest & seed, uint64_t layer, const zc_weight & w, zc_hint & out) {
    const int d = p.d, n = p.ring_n;
    if (w.k <= 0 || w.n <= 0 || (int64_t) w.w.size() != w.k * w.n) return false;
    int wmax = 0;
    for (int8_t v : w.w) wmax = std::max(wmax, std::abs((int) v));
    // |A_c W| <= H5 K wmax must stay inside int64 and inside P61/2 (product settlement)
    if ((double) ZC_H5 * (double) w.k * wmax * 2.0 >= (double) P61_PRIME) return false;
    out = zc_hint{};
    out.params = p; out.seed = seed; out.layer = layer; out.k = w.k; out.n_cols = w.n;
    out.w_digest = w.w_digest();
    const std::vector<uint64_t> a = zc_expand_lwe_a(seed, layer, d, (int) w.k);
    std::vector<int64_t> z_unused;
    out.h_c.assign((size_t) d * w.n, 0);
    // exact H = A_c W over Z, reduced to the centered residue mod Q5
    parallel_for(d, [&](int64_t dd) {
        std::vector<int64_t> acc((size_t) w.n, 0);
        for (int64_t kk = 0; kk < w.k; ++kk) {
            const int64_t av = center_q5(a[(size_t) dd * w.k + kk]);
            const int8_t * wr = w.w.data() + (size_t) kk * w.n;
            for (int64_t c = 0; c < w.n; ++c) acc[c] += av * (int64_t) wr[c];
        }
        for (int64_t c = 0; c < w.n; ++c) out.h_c[(size_t) dd * w.n + c] = center_q5(reduce_q5(acc[c]));
    });
    const auto ntt = zc_ntt::for_degree(n);
    const int blocks = p.blocks((int) w.n);
    const size_t row_len = (size_t) p.ct_per_row() * n;
    out.data.assign((size_t) blocks * row_len, 0);
    parallel_for((int64_t) blocks * d, [&](int64_t idx) {
        const int j = (int) (idx / d), dd = (int) (idx % d);
        uint64_t * o = out.data.data() + (size_t) j * row_len + (size_t) dd * ZC_GADGET_T * n;
        const int cols = (int) std::min<int64_t>(w.n - (int64_t) j * n, n);
        for (int u = 0; u < cols; ++u) {
            int8_t dig[ZC_GADGET_T];
            zc_signed_digits(out.h_c[(size_t) dd * w.n + (size_t) j * n + u], dig);
            for (int kk = 0; kk < ZC_GADGET_T; ++kk) o[(size_t) kk * n + u] = res_q(dig[kk]);
        }
        for (int kk = 0; kk < ZC_GADGET_T; ++kk) {
            ntt->forward(o + (size_t) kk * n);
            for (int i = 0; i < n; ++i) o[(size_t) kk * n + i] = zc_to_mont(o[(size_t) kk * n + i]);
        }
    });
    ts h(ds::FREIVALDS);
    absorb_lit(h, "dark-pouw/zc/hint/cpp/v1");
    absorb_digest(h, seed);
    h.absorb_u64(layer);
    p.absorb(h);
    h.absorb_u64((uint64_t) w.k).absorb_u64((uint64_t) w.n);
    absorb_digest(h, out.w_digest);
    h.absorb(out.h_c.data(), 8 * out.h_c.size());
    out.hint_digest = h.digest_out();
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

static bool q5_product(const std::vector<int64_t> & left_c, size_t rows, const zc_weight & w, std::vector<int64_t> & y, std::vector<int32_t> & z) {
    y.assign(rows * w.n, 0);
    z.assign(rows * w.n, 0);
    parallel_for((int64_t) rows, [&](int64_t m) {
        std::vector<int64_t> acc((size_t) w.n, 0);
        for (int64_t kk = 0; kk < w.k; ++kk) {
            const int64_t a = left_c[(size_t) m * w.k + kk];
            if (!a) continue;
            const int8_t * wr = w.w.data() + (size_t) kk * w.n;
            for (int64_t c = 0; c < w.n; ++c) acc[c] += a * (int64_t) wr[c];
        }
        for (int64_t c = 0; c < w.n; ++c) {
            const int64_t yc = center_q5(reduce_q5(acc[c]));
            y[(size_t) m * w.n + c] = yc;
            z[(size_t) m * w.n + c] = (int32_t) ((acc[c] - yc) / (int64_t) ZC_Q5);
        }
    });
    return true;
}

bool zc_respond(const zc_hint & hint, const zc_weight & w, const zc_query & q, const uint64_t * upload, size_t upload_len, zc_response & out) {
    const size_t row_len = (size_t) hint.params.ct_per_row() * hint.params.ring_n;
    if (q.layer != hint.layer || q.k != w.k || q.b.size() != q.rows * (size_t) q.k || upload_len != q.rows * row_len) return false;
    for (uint64_t v : q.b) if (v >= ZC_Q5) return false;
    for (size_t i = 0; i < upload_len; ++i) if (upload[i] >= Q) return false;
    std::vector<int64_t> bc(q.b.size());
    for (size_t i = 0; i < bc.size(); ++i) bc[i] = center_q5(q.b[i]);
    q5_product(bc, q.rows, w, out.y5, out.z);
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
    struct chunk_res { std::vector<uint64_t> lhs; std::vector<digest> leaves; bool ok = true; };
    std::vector<chunk_res> per((size_t) chunks);
    parallel_for(chunks, [&](int64_t c) {
        const int r0 = (int) c * R_CHUNK, r1 = std::min(cpr, r0 + R_CHUNK), len = r1 - r0;
        std::vector<uint64_t> hv((size_t) PROBES * len * n, 0);
        for (int j = 0; j < blocks; ++j) {
            const uint64_t * hb = hint.block(j) + (size_t) r0 * n;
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

bool zc_session::encrypt(const zc_layer_params & lp, const int8_t * x, zc_query & q) {
    if (!(lp.params == p) || lp.seed != seed) return false;
    const int d = p.d;
    const int64_t k = lp.k;
    const __int128 window = lp.msg_abs_max;
    if (rows_ > lp.max_rows) return false;
    for (size_t m = 0; m < rows_; ++m) {
        __int128 sup = 0, l2sq = 0;
        for (int64_t c = 0; c < k; ++c) {
            const int v = std::abs((int) x[m * k + c]);
            sup = std::max<__int128>(sup, v);
            l2sq += v * v;
        }
        if (sup * (__int128) lp.col_l1_max > window && l2sq * (__int128) lp.col_l2sq_max > window * window) return false;
    }
    if (std::find(used_layers.begin(), used_layers.end(), lp.layer) != used_layers.end()) return false; // LayerReused
    if (columns_used + (uint64_t) k > ZC_SESSION_COLUMN_CAP) return false;                                // SampleCap
    used_layers.push_back(lp.layer);
    columns_used += (uint64_t) k;

    const std::vector<uint64_t> a = zc_expand_lwe_a(seed, lp.layer, d, (int) k);
    q = zc_query{};
    q.layer = lp.layer; q.rows = rows_; q.k = k;
    q.b.assign(rows_ * (size_t) k, 0);
    parallel_for((int64_t) rows_, [&](int64_t m) {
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
            const int e = t == 0 ? 1 : t == 1 ? -1 : 0;
            q.b[(size_t) m * k + c] = reduce_q5((__int128) acc[c] + e + (__int128) lp.delta() * x[(size_t) m * k + c]);
        }
    });
    return true;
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

} // namespace dpw
