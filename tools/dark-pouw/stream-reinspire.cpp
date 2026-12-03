// StreamReinsPIRe-PTQ1 (see stream-reinspire.h).
#include "stream-reinspire.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>

namespace dpw {

namespace {

using u128 = unsigned __int128;
using i128 = __int128;

constexpr uint64_t Q = STREAM_Q;
constexpr uint64_t P = ZC_Q_RLWE;
constexpr uint64_t Q_FOLD = (1ull << STREAM_Q_BITS) - Q; // 2^54 = Q_FOLD mod q
constexpr int LIMB = 27;

inline uint64_t mod_q(u128 x) {
    while (x >> STREAM_Q_BITS) x = (u128) ((uint64_t) x & ((1ull << STREAM_Q_BITS) - 1)) + (x >> STREAM_Q_BITS) * Q_FOLD;
    const uint64_t r = (uint64_t) x;
    return r >= Q ? r - Q : r;
}
inline uint64_t res_q(i128 v) {
    if (v >= 0) return mod_q((u128) v);
    const uint64_t r = mod_q((u128) -v);
    return r ? Q - r : 0;
}
inline uint64_t add_q(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= Q ? s - Q : s; }
inline uint64_t neg_q(uint64_t a) { return a ? Q - a : 0; }
inline uint64_t mul_q(uint64_t a, uint64_t b) { return mod_q((u128) a * b); }
inline int64_t center_q(uint64_t v) { return v > Q / 2 ? (int64_t) v - (int64_t) Q : (int64_t) v; }
uint64_t pow_q(uint64_t b, uint64_t e) {
    uint64_t r = 1;
    for (; e; e >>= 1, b = mul_q(b, b)) if (e & 1) r = mul_q(r, b);
    return r;
}

inline uint64_t add_p(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P ? s - P : s; }
inline uint64_t sub_p(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P - b; }
inline uint64_t to_p(int64_t v) { return v >= 0 ? (uint64_t) v : P - (uint64_t) -v; }
inline int64_t from_p(uint64_t v) { return v > P / 2 ? -(int64_t) (P - v) : (int64_t) v; }
constexpr uint64_t neg_inv_2_64(uint64_t q) {
    uint64_t inv = q;
    for (int i = 0; i < 6; ++i) inv = inv * (2 - q * inv);
    return 0 - inv;
}
constexpr uint64_t PINV = neg_inv_2_64(P);
// Montgomery reduction of a sum of at most four products of residues mod P
inline uint64_t redc_p(u128 t) {
    const uint64_t m = (uint64_t) t * PINV;
    uint64_t u = (uint64_t) ((t + (u128) m * P) >> 64);
    while (u >= P) u -= P;
    return u;
}

// zc_mont_mul and zc_to_mont, inlinable here
inline uint64_t mont(uint64_t a, uint64_t b) { return redc_p((u128) a * b); }
constexpr uint64_t mont_r2() {
    u128 r = 1;
    for (int i = 0; i < 128; ++i) r = (r << 1) % P;
    return (uint64_t) r;
}
constexpr uint64_t MONT_R2 = mont_r2();
inline uint64_t to_mont(uint64_t a) { return mont(a, MONT_R2); }

int bitrev(int x, int bits) {
    int r = 0;
    for (int b = 0; b < bits; ++b) r |= ((x >> b) & 1) << (bits - 1 - b);
    return r;
}

// Tables of one ring degree. A "spec" is the aux-field NTT of the two centered 27-bit limbs of a polynomial mod q,
// stored [lo n][hi n]; slot i holds the value at psi^(2 bitrev(i) + 1).
struct ring {
    int n, m, bits;
    std::shared_ptr<const zc_ntt> ntt;
    std::vector<uint64_t> psi_pow_m; // psi^i, i < 2n, Montgomery form
    std::vector<int> rev;            // bitrev over n
    std::vector<int> perm5;          // slot permutation of tau_5
    std::vector<int> hk;             // 5^-k mod 2n, k < m

    explicit ring(int n_) : n(n_), m(n_ / 2), bits(0), ntt(zc_ntt::for_degree(n_)) {
        while ((1 << bits) < n) ++bits;
        psi_pow_m.resize(2 * n);
        uint64_t x = 1;
        for (int i = 0; i < 2 * n; ++i) {
            psi_pow_m[i] = to_mont(x);
            x = mont(x, to_mont(ntt->root()));
        }
        rev.resize(n);
        for (int i = 0; i < n; ++i) rev[i] = bitrev(i, bits);
        perm5 = slot_perm(5);
        int inv5 = 1;
        while (inv5 * 5 % (2 * n) != 1) inv5 += 2;
        hk.resize(m);
        int h = 1;
        for (int k = 0; k < m; ++k) {
            hk[k] = h;
            h = (int) ((int64_t) h * inv5 % (2 * n));
        }
    }
    // tau_g in the slot domain: out[i] = in[perm[i]]
    std::vector<int> slot_perm(int g) const {
        std::vector<int> p(n);
        for (int i = 0; i < n; ++i) {
            const int e = (int) ((int64_t) g * (2 * rev[i] + 1) % (2 * n));
            p[i] = rev[(e - 1) / 2];
        }
        return p;
    }
    void spec(const uint64_t * poly, uint64_t * out) const {
        const int64_t half = 1ll << (LIMB - 1);
        for (int i = 0; i < n; ++i) {
            const int64_t c = center_q(poly[i]);
            const int64_t lo = ((c + half) & ((1ll << LIMB) - 1)) - half;
            out[i] = to_p(lo);
            out[n + i] = to_p((c - lo) >> LIMB);
        }
        ntt->forward(out);
        ntt->forward(out + n);
    }
    void spec_mont(const uint64_t * poly, uint64_t * out) const {
        spec(poly, out);
        for (int i = 0; i < 2 * n; ++i) out[i] = to_mont(out[i]);
    }
    // NTT of a small integer polynomial, Montgomery form
    template <typename T> void small_mont(const T * d, uint64_t * out) const {
        for (int i = 0; i < n; ++i) out[i] = to_p((int64_t) d[i]);
        ntt->forward(out);
        for (int i = 0; i < n; ++i) out[i] = to_mont(out[i]);
    }
    // acc (spec) += s (spec) * d (small, Montgomery)
    void mul_add(uint64_t * acc, const uint64_t * s, const uint64_t * d) const {
        for (int i = 0; i < n; ++i) {
            acc[i] = add_p(acc[i], mont(s[i], d[i]));
            acc[n + i] = add_p(acc[n + i], mont(s[n + i], d[i]));
        }
    }
    // acc (spec) -> polynomial mod q; destroys acc
    void finish(uint64_t * acc, uint64_t * out) const {
        ntt->inverse(acc);
        ntt->inverse(acc + n);
        for (int i = 0; i < n; ++i) out[i] = res_q((i128) from_p(acc[i]) + ((i128) from_p(acc[n + i]) << LIMB));
    }
    // out = p * d mod (X^n + 1, q)
    template <typename T> void mul_small(const uint64_t * p, const T * d, uint64_t * out) const {
        std::vector<uint64_t> s(2 * n), dm(n), acc(2 * n, 0);
        spec(p, s.data());
        small_mont(d, dm.data());
        mul_add(acc.data(), s.data(), dm.data());
        finish(acc.data(), out);
    }
    // out[e] = sum_i v[i] psi^(e i), length 2n, in place
    void dft2n(uint64_t * v) const {
        const int l = 2 * n;
        for (int i = 0; i < l; ++i) {
            const int j = bitrev(i, bits + 1);
            if (i < j) std::swap(v[i], v[j]);
        }
        for (int len = 2; len <= l; len <<= 1) {
            const int stride = l / len, half = len / 2;
            for (int start = 0; start < l; start += len) {
                for (int j = 0; j < half; ++j) {
                    const uint64_t u = v[start + j], t = mont(v[start + j + half], psi_pow_m[j * stride]);
                    v[start + j] = add_p(u, t);
                    v[start + j + half] = sub_p(u, t);
                }
            }
        }
    }
};

// Steps after which an exact aux accumulation of `terms_per_step` limb x digit products must be reduced mod q.
int flush_period(const stream_params & p, int terms_per_step) {
    const double per_step = (double) terms_per_step * p.n * std::ldexp(1.0, LIMB - 1) * std::ldexp(1.0, p.z_bits - 1);
    const double s = (double) (P / 2) / per_step;
    GGML_ASSERT(s >= 8.0);
    return (int) std::min(s - 2.0, 1024.0);
}

std::vector<uint64_t> expand_poly(const digest & seed, const stream_params & p, const char * label, uint64_t x, uint64_t y) {
    ts h(ds::KEYGEN);
    h.absorb(seed.data(), seed.size()).absorb(label, strlen(label));
    p.absorb(h);
    h.absorb_u64(x).absorb_u64(y);
    field_stream st = h.reader();
    std::vector<uint64_t> a((size_t) p.n);
    for (auto & v : a) v = st.next_below(Q);
    return a;
}
std::vector<uint64_t> expand_ksk_a(const digest & seed, const stream_params & p, int l) {
    return expand_poly(seed, p, "dark-pouw/stream/ksk-a/cpp/v1", (uint64_t) l, 0);
}

// ell spectra of the public key parts for the + chain and of their tau_{-1} for the - chain
std::array<std::vector<uint64_t>, 2> key_specs(const ring & r, const stream_params & p, const uint64_t * polys, bool mont) {
    std::array<std::vector<uint64_t>, 2> out;
    std::vector<uint64_t> conj((size_t) p.n);
    for (int ch = 0; ch < 2; ++ch) {
        out[ch].resize((size_t) p.ell * 2 * p.n);
        for (int l = 0; l < p.ell; ++l) {
            const uint64_t * src = polys + (size_t) l * p.n;
            if (ch == 1) {
                // tau_{-1}: a_0 stays, a_i -> -a_{i} X^{n - i}
                conj[0] = src[0];
                for (int i = 1; i < p.n; ++i) conj[p.n - i] = neg_q(src[i]);
                src = conj.data();
            }
            uint64_t * dst = out[ch].data() + (size_t) l * 2 * p.n;
            if (mont) r.spec_mont(src, dst); else r.spec(src, dst);
        }
    }
    return out;
}

// W+_k = sum_i X^{i 5^-k} f_i and W-_k = sum_i X^{i 5^-k} tau_{-1}(f_i), k < m, for the mask polynomials
// f_i = n^{-1} sum_b a_b w~_{b, jb n + i} of one output block. One length-2n DFT over the column index per NTT slot.
struct chain_inputs {
    std::vector<uint64_t> w[2]; // m x n
};
chain_inputs block_inputs(const ring & r, const stream_params & p, const std::vector<uint64_t> & a_specs, const stream_weight & w, int jb) {
    const int n = r.n, m = r.m;
    const int kb = (int) ((w.k + n - 1) / n);
    const uint64_t n_inv = pow_q((uint64_t) n, Q - 2);
    std::vector<uint64_t> f((size_t) n * n, 0);
    parallel_for(n, [&](int64_t i) {
        const int64_t col = (int64_t) jb * n + i;
        if (col >= w.n) return;
        std::vector<uint64_t> acc((size_t) 2 * n, 0), wp((size_t) n);
        std::vector<int64_t> d((size_t) n);
        for (int b = 0; b < kb; ++b) {
            // w~_{b,col}(X) = sum_c W[b n + c][col] X^{-c}
            std::fill(d.begin(), d.end(), 0);
            for (int c = 0; c < n && (int64_t) b * n + c < w.k; ++c) {
                const int v = w.at((int64_t) b * n + c, col);
                if (c == 0) d[0] = v; else d[n - c] = -v;
            }
            for (int x = 0; x < n; ++x) wp[x] = to_p(d[x]);
            r.ntt->forward(wp.data());
            r.mul_add(acc.data(), a_specs.data() + (size_t) b * 2 * n, wp.data());
        }
        uint64_t * o = f.data() + (size_t) i * n;
        r.finish(acc.data(), o);
        for (int x = 0; x < n; ++x) o[x] = mul_q(o[x], n_inv);
    });

    chain_inputs out;
    out.w[0].assign((size_t) m * n, 0);
    out.w[1].assign((size_t) m * n, 0);
    std::vector<uint64_t> s((size_t) n * n), hat[2];
    hat[0].resize((size_t) m * n);
    hat[1].resize((size_t) m * n);
    for (int limb = 0; limb < 2; ++limb) {
        // transposed spectral limbs: s[row * n + i] = f_i^limb(psi^(2 row + 1))
        parallel_for(n, [&](int64_t i) {
            const int64_t half = 1ll << (LIMB - 1);
            std::vector<uint64_t> v((size_t) n);
            for (int x = 0; x < n; ++x) {
                const int64_t c = center_q(f[(size_t) i * n + x]);
                const int64_t lo = ((c + half) & ((1ll << LIMB) - 1)) - half;
                v[x] = to_p(limb == 0 ? lo : (c - lo) >> LIMB);
            }
            r.ntt->forward(v.data());
            for (int slot = 0; slot < n; ++slot) s[(size_t) r.rev[slot] * n + i] = v[slot];
        });
        parallel_for(n, [&](int64_t row) {
            std::vector<uint64_t> v((size_t) 2 * n, 0);
            memcpy(v.data(), s.data() + (size_t) row * n, 8 * (size_t) n);
            r.dft2n(v.data());
            const int u = 2 * (int) row + 1;
            for (int k = 0; k < m; ++k) {
                const int e = (int) ((int64_t) u * r.hk[k] % (2 * n));
                hat[0][(size_t) k * n + r.rev[row]] = v[e];
                hat[1][(size_t) k * n + r.rev[n - 1 - row]] = v[(2 * n - e) % (2 * n)];
            }
        });
        const uint64_t mul = limb == 0 ? 1 : 1ull << LIMB;
        parallel_for(2 * m, [&](int64_t idx) {
            const int ch = (int) (idx & 1);
            const size_t k = (size_t) (idx >> 1);
            uint64_t * h = hat[ch].data() + k * n;
            r.ntt->inverse(h);
            uint64_t * o = out.w[ch].data() + k * n;
            for (int x = 0; x < n; ++x) o[x] = add_q(o[x], mul_q(res_q(from_p(h[x])), mul));
        });
    }
    return out;
}

// One Horner chain Z_k = W_k u + tau_5(Z_{k+1}), carried as (c0, c1) with a key switch per step. `visit(k, digits)`
// sees the NTTs (Montgomery) of the ell digit polynomials of every step, k = m - 1 .. 0; the return value is the
// final public c1.
std::vector<uint64_t> run_chain(const ring & r, const stream_params & p, const std::vector<uint64_t> & w_k,
                                const std::vector<uint64_t> & a_specs, const std::function<void(int, const uint64_t *)> & visit) {
    const int n = r.n;
    std::vector<uint64_t> c1((size_t) n, 0), c1p((size_t) n), acc((size_t) 2 * n), dm((size_t) p.ell * n);
    std::vector<int64_t> dig((size_t) p.ell * n);
    for (int k = r.m - 1; k >= 0; --k) {
        for (int i = 0; i < n; ++i) {
            const int idx = (int) ((int64_t) i * 5 % (2 * n));
            if (idx < n) c1p[idx] = c1[i]; else c1p[idx - n] = neg_q(c1[i]);
        }
        const int64_t half = 1ll << (p.z_bits - 1), mask = (1ll << p.z_bits) - 1;
        for (int i = 0; i < n; ++i) {
            int64_t v = center_q(c1p[i]);
            for (int l = 0; l + 1 < p.ell; ++l) {
                const int64_t d = ((v + half) & mask) - half;
                dig[(size_t) l * n + i] = d;
                v = (v - d) >> p.z_bits;
            }
            dig[(size_t) (p.ell - 1) * n + i] = v;
        }
        std::fill(acc.begin(), acc.end(), 0);
        for (int l = 0; l < p.ell; ++l) {
            r.small_mont(dig.data() + (size_t) l * n, dm.data() + (size_t) l * n);
            r.mul_add(acc.data(), a_specs.data() + (size_t) l * 2 * n, dm.data() + (size_t) l * n);
        }
        r.finish(acc.data(), c1.data());
        for (int i = 0; i < n; ++i) c1[i] = add_q(c1[i], w_k[(size_t) k * n + i]);
        visit(k, dm.data());
    }
    return c1;
}

std::vector<uint64_t> layer_a_specs(const ring & r, const stream_params & p, const digest & seed, uint64_t layer, int64_t k) {
    const int kb = (int) ((k + p.n - 1) / p.n);
    std::vector<uint64_t> out((size_t) kb * 2 * p.n);
    for (int b = 0; b < kb; ++b) r.spec_mont(stream_expand_a(seed, p, layer, b).data(), out.data() + (size_t) b * 2 * p.n);
    return out;
}

struct block_unit {
    size_t job;
    int jb;
};

// Runs fn(unit index, chain inputs) over all output blocks, a bounded batch of inputs held at a time.
std::array<std::vector<uint64_t>, 2> public_key_specs(const ring & r, const stream_params & p, const digest & seed) {
    std::vector<uint64_t> polys;
    for (int l = 0; l < p.ell; ++l) {
        const auto a = expand_ksk_a(seed, p, l);
        polys.insert(polys.end(), a.begin(), a.end());
    }
    return key_specs(r, p, polys.data(), false);
}

void for_blocks(const ring & r, const stream_params & p, const std::vector<stream_weight> & ws, const std::vector<std::vector<uint64_t>> & a_specs,
                const std::vector<block_unit> & units, stream_block_engine * engine, stream_pack_stats * stats,
                const std::function<void(size_t, size_t, const std::vector<chain_inputs> &)> & fn) {
    if (stats) stats->blocks += units.size();
    // each held block costs a few n x n tables
    const size_t batch = std::max<size_t>(1, (size_t) n_threads() * 2048 * 2048 / ((size_t) p.n * p.n < 2048 * 2048 ? 2048 * 2048 : (size_t) p.n * p.n));
    if (engine && engine->supports(p.n)) {
        // device copies live in the caller's slot, else for this pass alone
        std::vector<std::shared_ptr<void>> local(ws.size());
        std::vector<stream_weight> dw = ws;
        for (size_t j = 0; j < dw.size(); ++j) {
            if (!dw[j].dev) dw[j].dev = &local[j];
        }
        const size_t step = std::max<size_t>(1, std::min<size_t>(batch, (size_t) n_threads() / 2));
        auto produce = [&](size_t u0) {
            const size_t cnt = std::min(step, units.size() - u0);
            std::vector<chain_inputs> in(cnt);
            const double t0 = now_ms();
            for (size_t i = 0; i < cnt; ++i) {
                const block_unit & u = units[u0 + i];
                std::string err;
                if (!engine->chain_inputs(p.n, a_specs[u.job], dw[u.job], u.jb, in[i].w, err)) GGML_ABORT("dark-pouw: stream block engine: %s", err.c_str());
            }
            if (stats) {
                stats->engine_ms += now_ms() - t0;
                stats->engine_blocks += cnt;
            }
            return in;
        };
        std::future<std::vector<chain_inputs>> next;
        if (!units.empty()) next = std::async(std::launch::async, produce, (size_t) 0);
        for (size_t u0 = 0; u0 < units.size(); u0 += step) {
            const std::vector<chain_inputs> in = next.get();
            if (u0 + step < units.size()) next = std::async(std::launch::async, produce, u0 + step);
            fn(u0, in.size(), in);
        }
        return;
    }
    for (size_t u0 = 0; u0 < units.size(); u0 += batch) {
        const size_t cnt = std::min(batch, units.size() - u0);
        std::vector<chain_inputs> in(cnt);
        const std::function<void(int64_t)> one = [&](int64_t i) {
            const block_unit & u = units[u0 + (size_t) i];
            in[(size_t) i] = block_inputs(r, p, a_specs[u.job], ws[u.job], u.jb);
        };
        // few blocks: one after the other so that each uses every thread inside
        if (cnt * 2 < (size_t) n_threads()) {
            for (size_t i = 0; i < cnt; ++i) one((int64_t) i);
        } else {
            parallel_for((int64_t) cnt, one);
        }
        fn(u0, cnt, in);
    }
}

double bernstein_log2(double var, double l2sq, double bound, double tau) {
    const double v = var * l2sq;
    return 1.0 - tau * tau / (2.0 * (v + bound * tau / 3.0)) / 0.6931471805599453;
}
double tau_for(double var, double l2sq, double bound, double budget_log2) {
    double lo = 0.0, hi = 1.0;
    while (bernstein_log2(var, l2sq, bound, hi) > budget_log2) hi *= 2.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (bernstein_log2(var, l2sq, bound, mid) > budget_log2) lo = mid; else hi = mid;
    }
    return hi;
}

int cbd(field_stream & st) {
    const uint64_t x = st.next_u64(), m = (1ull << STREAM_ETA) - 1;
    return __builtin_popcountll(x & m) - __builtin_popcountll((x >> STREAM_ETA) & m);
}

field_stream client_stream(const digest & entropy, const char * label, uint64_t x, uint64_t y) {
    ts h(ds::NOISE);
    h.absorb(entropy.data(), entropy.size()).absorb(label, strlen(label));
    h.absorb_u64(x).absorb_u64(y);
    return h.reader();
}

} // namespace

bool stream_params::valid() const {
    return n >= 16 && n <= ZC_RING_N_MAX && (n & (n - 1)) == 0 && z_bits >= 8 && z_bits <= 16 && z_bits * ell >= STREAM_Q_BITS + 1;
}

void stream_params::absorb(ts & h) const {
    h.absorb_u64((uint64_t) n).absorb_u64((uint64_t) z_bits).absorb_u64((uint64_t) ell).absorb_u64(STREAM_Q);
    const uint8_t pr = production ? 1 : 0;
    h.absorb(&pr, 1);
}

std::vector<uint64_t> stream_expand_a(const digest & seed, const stream_params & p, uint64_t layer, int b) {
    return expand_poly(seed, p, "dark-pouw/stream/a-block/cpp/v1", layer, (uint64_t) b);
}

digest stream_weight::w_digest() const {
    ts h(ds::LEAF);
    const uint8_t width = w16 ? 2 : 1;
    h.absorb("dark-pouw/stream/weight/v1", 26).absorb(&width, 1).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n);
    h.absorb(w16 ? (const void *) w16 : (const void *) w8, (size_t) (k * n) * width);
    return h.digest_out();
}

namespace {

// Delta and the message window from the column bounds of W: sum |w| and sum w^2 of the worst column, and max |w|.
bool derive_bounds(const stream_params & p, const digest & seed, uint64_t layer, int64_t k, int64_t n_cols, uint64_t l1m, uint64_t l2m,
                   int wmax, size_t max_rows, uint32_t min_delta_bits, stream_layer & out) {
    // mask polynomial: ceil(K / n) * n accumulated limb x weight products must stay exact
    const double kb = (double) ((k + p.n - 1) / p.n);
    if (kb * p.n * std::ldexp(1.0, LIMB - 1) * std::max(wmax, 1) >= (double) (P / 2)) return false;
    const double log_e = std::log2((double) max_rows * (double) n_cols);
    const double eta = STREAM_ETA, z = std::ldexp(1.0, p.z_bits);
    const double tau_pack = tau_for(eta / 2.0 * z * z / 12.0, (double) p.n * p.ell * p.n, eta * z / 2.0, STREAM_FAIL_LOG2_MAX - 2.0 - log_e);
    const double tau_scan = tau_for(eta / 2.0, (double) l2m, eta * wmax, -66.0 - log_e);
    const double total = tau_pack + tau_scan + 2.0;
    for (uint32_t bits = std::max<uint32_t>(4, min_delta_bits); bits <= 50; ++bits) {
        const double delta = std::ldexp(1.0, (int) bits);
        if (total >= delta / 2.0) continue;
        const double msg = std::floor(((double) (Q / 2) - delta / 2.0 - total) / delta) - 1.0;
        if (msg < 1.0) return false;
        out = stream_layer{};
        out.params = p;
        out.seed = seed;
        out.layer = layer;
        out.k = k;
        out.n_cols = n_cols;
        out.delta_bits = bits;
        out.msg_abs_max = (int64_t) msg;
        out.col_l1_max = l1m;
        out.col_l2sq_max = l2m;
        out.max_rows = max_rows;
        return true;
    }
    return false;
}

} // namespace

bool stream_derive(const stream_params & p, const digest & seed, uint64_t layer, const stream_weight & w, size_t max_rows,
                   uint32_t min_delta_bits, stream_layer & out) {
    if (!p.valid() || max_rows == 0 || w.k <= 0 || w.n <= 0 || (!w.w8 && !w.w16)) return false;
    std::vector<uint64_t> l1((size_t) w.n, 0), l2((size_t) w.n, 0);
    int wmax = 0;
    for (int64_t r = 0; r < w.k; ++r) {
        for (int64_t c = 0; c < w.n; ++c) {
            const int a = std::abs(w.at(r, c));
            l1[c] += (uint64_t) a;
            l2[c] += (uint64_t) a * (uint64_t) a;
            wmax = std::max(wmax, a);
        }
    }
    if (wmax > (w.w16 ? 32768 : 127)) return false;
    if (!derive_bounds(p, seed, layer, w.k, w.n, *std::max_element(l1.begin(), l1.end()), *std::max_element(l2.begin(), l2.end()), wmax,
                       max_rows, min_delta_bits, out)) {
        return false;
    }
    out.w_digest = w.w_digest();
    return true;
}

bool stream_derive_one_hot(const stream_params & p, const digest & seed, uint64_t layer, int64_t k, int64_t n, int wmax, stream_layer & out) {
    if (!p.valid() || k <= 0 || n <= 0 || wmax < 1 || wmax > 32768) return false;
    if (!derive_bounds(p, seed, layer, k, n, (uint64_t) k * wmax, (uint64_t) k * wmax * wmax, wmax, 1, 4, out)) return false;
    if (out.msg_abs_max < wmax) return false;
    out.one_hot_max = wmax;
    return true;
}

bool stream_window_ok(const stream_layer & lp, const int8_t * x, size_t rows) {
    const i128 window = lp.msg_abs_max;
    if (lp.one_hot_max > 0) {
        for (size_t t = 0; t < rows; ++t) {
            int64_t ones = 0;
            for (int64_t c = 0; c < lp.k; ++c) {
                const int v = x[t * lp.k + c];
                if (v != 0 && v != 1) return false;
                ones += v;
            }
            if (ones != 1) return false;
        }
        return true;
    }
    for (size_t t = 0; t < rows; ++t) {
        i128 sup = 0, l2sq = 0;
        for (int64_t c = 0; c < lp.k; ++c) {
            const int v = std::abs((int) x[t * lp.k + c]);
            sup = std::max<i128>(sup, v);
            l2sq += v * v;
        }
        if (sup * (i128) lp.col_l1_max > window && l2sq * (i128) lp.col_l2sq_max > window * window) return false;
    }
    return true;
}

void stream_pack(const stream_params & p, const digest & seed, const std::vector<const uint64_t *> & keys, std::vector<stream_pack_job> & jobs,
                 stream_block_engine * engine, stream_pack_stats * stats) {
    const double wall0 = now_ms();
    const ring r(p.n);
    const int n = p.n;
    const size_t rows = keys.size();
    const auto ksk_a = public_key_specs(r, p, seed);
    std::vector<std::array<std::vector<uint64_t>, 2>> row_specs(rows);
    parallel_for((int64_t) rows, [&](int64_t t) { row_specs[(size_t) t] = key_specs(r, p, keys[(size_t) t], false); });

    std::vector<stream_weight> ws;
    std::vector<std::vector<uint64_t>> a_specs;
    std::vector<block_unit> units;
    for (size_t j = 0; j < jobs.size(); ++j) {
        ws.push_back(jobs[j].w);
        a_specs.push_back(layer_a_specs(r, p, seed, jobs[j].layer, jobs[j].w.k));
        const int blocks = p.blocks(jobs[j].w.n);
        jobs[j].out.assign(rows * (size_t) blocks * n, 0);
        for (int jb = 0; jb < blocks; ++jb) units.push_back({j, jb});
    }
    if (rows == 0) return;
    const int period = flush_period(p, p.ell);
    for_blocks(r, p, ws, a_specs, units, engine, stats, [&](size_t u0, size_t cnt, const std::vector<chain_inputs> & in) {
        // the public chain is recomputed per row group, so rows split only when there are idle threads and many rows
        const size_t groups = std::max<size_t>(1, std::min((size_t) n_threads() / (2 * cnt), rows / 8));
        std::vector<std::vector<uint64_t>> part(cnt * 2 * groups); // rows of the group x n
        parallel_for((int64_t) part.size(), [&](int64_t task) {
            const size_t i = (size_t) task / (2 * groups), ch = ((size_t) task / groups) % 2, g = (size_t) task % groups;
            const size_t t0 = rows * g / groups, t1 = rows * (g + 1) / groups, nr = t1 - t0;
            // c0 of every row as an exact accumulation in the slot domain
            std::vector<uint64_t> c0(nr * 2 * n, 0), tmp((size_t) 2 * n), poly((size_t) n);
            int since = 0;
            run_chain(r, p, in[i].w[ch], ksk_a[ch], [&](int, const uint64_t * dm) {
                for (size_t t = 0; t < nr; ++t) {
                    uint64_t * c = c0.data() + t * 2 * n;
                    const uint64_t * b = row_specs[t0 + t][ch].data();
                    for (int limb = 0; limb < 2; ++limb) {
                        uint64_t * o = tmp.data() + (size_t) limb * n;
                        const uint64_t * src = c + (size_t) limb * n;
                        const uint64_t * bl = b + (size_t) limb * n;
                        for (int x = 0; x < n; ++x) {
                            u128 acc = 0;
                            uint64_t sum = src[r.perm5[x]];
                            for (int l = 0; l < p.ell; ++l) {
                                acc += (u128) bl[(size_t) l * 2 * n + x] * dm[(size_t) l * n + x];
                                if ((l & 3) == 3 || l + 1 == p.ell) {
                                    sum = add_p(sum, redc_p(acc));
                                    acc = 0;
                                }
                            }
                            o[x] = sum;
                        }
                    }
                    memcpy(c, tmp.data(), 16 * (size_t) n);
                }
                if (++since == period) {
                    since = 0;
                    for (size_t t = 0; t < nr; ++t) {
                        uint64_t * c = c0.data() + t * 2 * n;
                        r.finish(c, poly.data());
                        r.spec(poly.data(), c);
                    }
                }
            });
            auto & out = part[(size_t) task];
            out.resize(nr * n);
            for (size_t t = 0; t < nr; ++t) r.finish(c0.data() + t * 2 * n, out.data() + t * n);
        });
        for (size_t task = 0; task < part.size(); ++task) {
            const size_t i = task / (2 * groups), g = task % groups;
            const block_unit & u = units[u0 + i];
            const size_t blocks = (size_t) p.blocks(jobs[u.job].w.n);
            const size_t t0 = rows * g / groups, nr = part[task].size() / n;
            for (size_t t = 0; t < nr; ++t) {
                uint64_t * o = jobs[u.job].out.data() + ((t0 + t) * blocks + u.jb) * n;
                for (int x = 0; x < n; ++x) o[x] = add_q(o[x], part[task][t * n + x]);
            }
        }
    });
    if (stats) stats->wall_ms += now_ms() - wall0;
}

size_t stream_prepared::state_bytes() const {
    size_t b = 8 * (a1.size() + a2.size());
    for (const auto & s : steps) b += 8 * s.size();
    return b;
}

void stream_prepare(const stream_params & p, const digest & seed, uint64_t layer, const stream_weight & w, stream_prepared & out,
                    stream_block_engine * engine, stream_pack_stats * stats) {
    const double wall0 = now_ms();
    const ring r(p.n);
    const auto ksk_a = public_key_specs(r, p, seed);
    const std::vector<stream_weight> ws = {w};
    const std::vector<std::vector<uint64_t>> a_specs = {layer_a_specs(r, p, seed, layer, w.k)};
    const int blocks = p.blocks(w.n);
    std::vector<block_unit> units;
    for (int jb = 0; jb < blocks; ++jb) units.push_back({0, jb});
    out = stream_prepared{};
    out.params = p;
    out.seed = seed;
    out.n_cols = w.n;
    out.steps.resize((size_t) blocks * 2);
    out.a1.assign((size_t) blocks * p.n, 0);
    out.a2 = out.a1;
    const size_t step = (size_t) p.ell * p.n;
    for_blocks(r, p, ws, a_specs, units, engine, stats, [&](size_t u0, size_t cnt, const std::vector<chain_inputs> & in) {
        parallel_for((int64_t) (cnt * 2), [&](int64_t task) {
            const size_t i = (size_t) task / 2;
            const int ch = (int) (task % 2), jb = units[u0 + i].jb;
            auto & keep = out.steps[(size_t) jb * 2 + ch];
            keep.resize((size_t) r.m * step);
            const auto c1 = run_chain(r, p, in[i].w[ch], ksk_a[ch], [&](int k, const uint64_t * dm) { memcpy(keep.data() + (size_t) k * step, dm, 8 * step); });
            memcpy((ch == 0 ? out.a1 : out.a2).data() + (size_t) jb * p.n, c1.data(), 8 * (size_t) p.n);
        });
    });
    if (stats) stats->wall_ms += now_ms() - wall0;
}

// c0 = sum_k tau_5^k(sum_l D_{k,l} b_l), unrolled so that slot ranges are independent. A run of at most `period` steps
// is exact over the aux prime; each run is brought back mod q on its own.
void stream_pack_prepared(const stream_prepared & prep, const std::vector<const uint64_t *> & keys, std::vector<uint64_t> & out) {
    const stream_params & p = prep.params;
    const ring r(p.n);
    const int n = p.n, m = r.m;
    const size_t rows = keys.size(), blocks = prep.steps.size() / 2;
    out.assign(rows * blocks * n, 0);
    if (rows == 0) return;
    std::vector<std::array<std::vector<uint64_t>, 2>> row_specs(rows);
    parallel_for((int64_t) rows, [&](int64_t t) { row_specs[(size_t) t] = key_specs(r, p, keys[(size_t) t], false); });
    const int period = flush_period(p, p.ell), runs = (m + period - 1) / period;
    const size_t chains = rows * blocks * 2;
    const int parts = (int) std::max<size_t>(1, std::min<size_t>(16, 2 * (size_t) n_threads() / chains));
    std::vector<uint64_t> acc(chains * runs * 2 * n, 0);
    parallel_for((int64_t) (chains * parts), [&](int64_t task) {
        const size_t chain = (size_t) task / parts;
        const int part = (int) (task % parts), x0 = n * part / parts, x1 = n * (part + 1) / parts;
        const size_t t = chain / (blocks * 2), unit = chain % (blocks * 2);
        const uint64_t * steps = prep.steps[unit].data();
        const uint64_t * b = row_specs[t][unit % 2].data();
        std::vector<int> y((size_t) (x1 - x0));
        for (int x = x0; x < x1; ++x) y[x - x0] = x;
        for (int k = 0; k < m; ++k) {
            const uint64_t * dm = steps + (size_t) k * p.ell * n;
            uint64_t * o = acc.data() + (chain * runs + k / period) * 2 * n;
            for (int x = x0; x < x1; ++x) {
                const int at = y[x - x0];
                for (int limb = 0; limb < 2; ++limb) {
                    const uint64_t * bl = b + (size_t) limb * n + at;
                    u128 wide = 0;
                    uint64_t sum = o[limb * n + x];
                    for (int l = 0; l < p.ell; ++l) {
                        wide += (u128) bl[(size_t) l * 2 * n] * dm[(size_t) l * n + at];
                        if ((l & 3) == 3 || l + 1 == p.ell) {
                            sum = add_p(sum, redc_p(wide));
                            wide = 0;
                        }
                    }
                    o[limb * n + x] = sum;
                }
                y[x - x0] = r.perm5[at];
            }
        }
    });
    std::vector<uint64_t> poly(chains * runs * n);
    parallel_for((int64_t) (chains * runs), [&](int64_t i) { r.finish(acc.data() + (size_t) i * 2 * n, poly.data() + (size_t) i * n); });
    for (size_t chain = 0; chain < chains; ++chain) {
        const size_t t = chain / (blocks * 2), jb = (chain % (blocks * 2)) / 2;
        uint64_t * o = out.data() + (t * blocks + jb) * n;
        for (int run = 0; run < runs; ++run) {
            for (int x = 0; x < n; ++x) o[x] = add_q(o[x], poly[(chain * runs + run) * n + x]);
        }
    }
}

void stream_sketch_build(const digest & key, std::vector<stream_sketch_job> & jobs, stream_block_engine * engine) {
    if (jobs.empty()) return;
    const stream_params p = jobs[0].out->lp.params;
    const digest seed = jobs[0].out->lp.seed;
    const ring r(p.n);
    const int n = p.n, tau = STREAM_SKETCH_TAU;
    const auto ksk_a = public_key_specs(r, p, seed);

    std::vector<stream_weight> ws;
    std::vector<std::vector<uint64_t>> a_specs;
    std::vector<block_unit> units;
    for (size_t j = 0; j < jobs.size(); ++j) {
        stream_sketch & sk = *jobs[j].out;
        const stream_weight & w = jobs[j].w;
        GGML_ASSERT(sk.lp.params == p && sk.lp.seed == seed && sk.lp.k == w.k && sk.lp.n_cols == w.n);
        const int blocks = sk.lp.blocks();
        sk.rho.resize((size_t) tau * blocks * n);
        sk.c.assign((size_t) tau * p.ell * n, 0);
        sk.a1.assign((size_t) blocks * n, 0);
        sk.a2.assign((size_t) blocks * n, 0);
        sk.v.assign((size_t) tau * w.k, 0);
        sk.retired = false;
        parallel_for((int64_t) tau * blocks, [&](int64_t i) {
            const auto a = expand_poly(key, p, "dark-pouw/stream/probe/cpp/v1", sk.lp.layer * 131072 + (uint64_t) (i / blocks), (uint64_t) (i % blocks));
            ts h(ds::FREIVALDS);
            h.absorb(a.data(), 8 * a.size()).absorb(sk.lp.w_digest.data(), 32);
            field_stream st = h.reader();
            for (int x = 0; x < n; ++x) sk.rho[(size_t) i * n + x] = st.next_below(Q);
        });
        // v = W rho
        parallel_for((int64_t) tau * w.k, [&](int64_t i) {
            const int t = (int) (i / w.k);
            const int64_t kk = i % w.k;
            const uint64_t * rho = sk.rho.data() + (size_t) t * blocks * n;
            i128 acc = 0;
            for (int64_t col = 0; col < w.n; ++col) acc += (i128) (int64_t) rho[col] * w.at(kk, col);
            sk.v[(size_t) t * w.k + kk] = res_q(acc);
        });
        ws.push_back(w);
        a_specs.push_back(layer_a_specs(r, p, seed, sk.lp.layer, w.k));
        for (int jb = 0; jb < blocks; ++jb) units.push_back({j, jb});
    }
    const int period = flush_period(p, 1);
    for_blocks(r, p, ws, a_specs, units, engine, nullptr, [&](size_t u0, size_t cnt, const std::vector<chain_inputs> & in) {
        std::vector<std::vector<uint64_t>> part(cnt * 2), a_out(cnt * 2); // tau x ell x n, n
        parallel_for((int64_t) (cnt * 2), [&](int64_t task) {
            const size_t i = (size_t) task / 2;
            const int ch = (int) (task % 2);
            const block_unit & u = units[u0 + i];
            const stream_sketch & sk = *jobs[u.job].out;
            const int blocks = sk.lp.blocks();
            std::vector<uint64_t> rho_spec((size_t) tau * 2 * n);
            for (int t = 0; t < tau; ++t) r.spec(sk.rho.data() + ((size_t) t * blocks + u.jb) * n, rho_spec.data() + (size_t) t * 2 * n);
            const std::vector<int> conj = r.slot_perm(2 * n - 1);
            std::vector<uint64_t> acc((size_t) tau * p.ell * 2 * n, 0), moved((size_t) 2 * n), x((size_t) n), tmp((size_t) 2 * n), poly((size_t) n);
            auto & out = part[(size_t) task];
            out.assign((size_t) tau * p.ell * n, 0);
            int since = 0;
            auto flush = [&]() {
                for (int t = 0; t < tau * p.ell; ++t) {
                    uint64_t * a = acc.data() + (size_t) t * 2 * n;
                    r.finish(a, poly.data());
                    for (int y = 0; y < n; ++y) out[(size_t) t * n + y] = add_q(out[(size_t) t * n + y], poly[y]);
                    std::fill(a, a + 2 * n, 0);
                }
                since = 0;
            };
            a_out[(size_t) task] = run_chain(r, p, in[i].w[ch], ksk_a[ch], [&](int k, const uint64_t * dm) {
                // step k adds tau_{5^k}(sum_l D_l b'_l); its adjoint on probe rho is tau_{5^-k}(rho). The + chain then
                // multiplies by tau_{-1}(D); the - chain (b' = tau_{-1}(b)) by D with rho moved once more.
                const std::vector<int> perm = r.slot_perm(ch == 0 ? r.hk[k] : (2 * n - r.hk[k]) % (2 * n));
                for (int l = 0; l < p.ell; ++l) {
                    const uint64_t * d = dm + (size_t) l * n;
                    if (ch == 0) {
                        for (int y = 0; y < n; ++y) x[y] = d[conj[y]];
                        d = x.data();
                    }
                    for (int t = 0; t < tau; ++t) {
                        const uint64_t * s = rho_spec.data() + (size_t) t * 2 * n;
                        for (int y = 0; y < n; ++y) {
                            moved[y] = s[perm[y]];
                            moved[n + y] = s[n + perm[y]];
                        }
                        r.mul_add(acc.data() + ((size_t) t * p.ell + l) * 2 * n, moved.data(), d);
                    }
                }
                if (++since == period) flush();
            });
            flush();
        });
        for (size_t task = 0; task < cnt * 2; ++task) {
            const block_unit & u = units[u0 + task / 2];
            stream_sketch & sk = *jobs[u.job].out;
            for (size_t y = 0; y < part[task].size(); ++y) sk.c[y] = add_q(sk.c[y], part[task][y]);
            memcpy((task % 2 == 0 ? sk.a1 : sk.a2).data() + (size_t) u.jb * n, a_out[task].data(), 8 * (size_t) n);
        }
    });
}

bool stream_session::agree(const stream_layer & lp, const std::vector<std::vector<uint64_t>> & answers, size_t rows, stream_sketch & masks,
                           stream_settled & out) const {
    // each answer is b* (rows x blocks x n), then A1 and A2 (blocks x n each)
    const size_t width = (size_t) lp.blocks() * p.n;
    if (!(lp.params == p) || lp.seed != seed || rows == 0 || rows > rows_ || answers.size() < 2) return false;
    for (const auto & a : answers) {
        if (a.size() != (rows + 2) * width || a != answers[0]) return false;
        for (uint64_t v : a) {
            if (v >= Q) return false;
        }
    }
    masks = stream_sketch{};
    masks.lp = lp;
    masks.a1.assign(answers[0].begin() + rows * width, answers[0].begin() + (rows + 1) * width);
    masks.a2.assign(answers[0].begin() + (rows + 1) * width, answers[0].end());
    out.sk = &masks;
    out.rows = rows;
    out.b_star.assign(answers[0].begin(), answers[0].begin() + rows * width);
    return true;
}

stream_session::stream_session(const stream_params & p_, const digest & seed_, size_t rows, const digest & entropy_)
    : p(p_), seed(seed_), entropy(entropy_), rows_(rows) {
    GGML_ASSERT(p.valid() && rows >= 1);
    const ring r(p.n);
    const int n = p.n;
    s.resize(rows * (size_t) n);
    ksk.resize(rows);
    std::vector<std::vector<uint64_t>> ksk_a;
    for (int l = 0; l < p.ell; ++l) ksk_a.push_back(expand_ksk_a(seed, p, l));
    parallel_for((int64_t) rows, [&](int64_t t) {
        int8_t * st = s.data() + (size_t) t * n;
        field_stream sr = client_stream(entropy, "dark-pouw/stream/secret/v1", (uint64_t) t, 0);
        for (int i = 0; i < n; ++i) st[i] = (int8_t) ((int) sr.next_mod(3) - 1);
        std::vector<uint64_t> t5((size_t) n, 0), prod((size_t) n);
        for (int i = 0; i < n; ++i) {
            const int idx = (int) ((int64_t) i * 5 % (2 * n));
            if (idx < n) t5[idx] = res_q(st[i]); else t5[idx - n] = res_q(-st[i]);
        }
        field_stream er = client_stream(entropy, "dark-pouw/stream/ksk-noise/v1", (uint64_t) t, 0);
        auto & key = ksk[(size_t) t];
        key.resize((size_t) p.ell * n);
        for (int l = 0; l < p.ell; ++l) {
            r.mul_small(ksk_a[l].data(), st, prod.data());
            const uint64_t g = res_q((i128) 1 << (p.z_bits * l));
            for (int i = 0; i < n; ++i) key[(size_t) l * n + i] = add_q(add_q(neg_q(prod[i]), res_q(cbd(er))), mul_q(g, t5[i]));
        }
    });
}

stream_session::~stream_session() {
    volatile int8_t * v = s.data();
    for (size_t i = 0; i < s.size(); ++i) v[i] = 0;
    volatile uint8_t * e = entropy.data();
    for (size_t i = 0; i < entropy.size(); ++i) e[i] = 0;
}

bool stream_session::can_use(uint64_t layer, int64_t k) const {
    return !used.count(layer) && samples + (uint64_t) k <= STREAM_SAMPLE_CAP;
}

bool stream_session::encrypt(const stream_layer & lp, const int8_t * x, size_t rows, std::vector<uint64_t> & b) {
    if (!(lp.params == p) || lp.seed != seed || rows == 0 || rows > rows_ || rows > lp.max_rows) return false;
    if (!stream_window_ok(lp, x, rows) || !can_use(lp.layer, lp.k)) return false;
    used[lp.layer] = true;
    samples += (uint64_t) lp.k;
    const ring r(p.n);
    const int n = p.n;
    const auto a = layer_a_specs(r, p, seed, lp.layer, lp.k);
    const int kb = (int) ((lp.k + n - 1) / n);
    b.assign(rows * (size_t) lp.k, 0);
    parallel_for((int64_t) rows, [&](int64_t t) {
        std::vector<uint64_t> sm((size_t) n), acc((size_t) 2 * n), mask((size_t) n);
        std::vector<uint64_t> as((size_t) 2 * n);
        // a is in Montgomery form, so the secret stays in normal form
        for (int i = 0; i < n; ++i) sm[i] = to_p(s[(size_t) t * n + i]);
        r.ntt->forward(sm.data());
        field_stream er = client_stream(entropy, "dark-pouw/stream/query-noise/v1", (uint64_t) t, lp.layer);
        for (int blk = 0; blk < kb; ++blk) {
            std::fill(acc.begin(), acc.end(), 0);
            r.mul_add(acc.data(), a.data() + (size_t) blk * 2 * n, sm.data());
            r.finish(acc.data(), mask.data());
            for (int c = 0; c < n && (int64_t) blk * n + c < lp.k; ++c) {
                const int64_t kk = (int64_t) blk * n + c;
                const i128 v = (i128) cbd(er) + (i128) lp.delta() * x[(size_t) t * lp.k + kk] - (i128) mask[c];
                b[(size_t) t * lp.k + kk] = res_q(v);
            }
        }
    });
    return true;
}

bool stream_session::verify(stream_sketch & sk, const std::vector<uint64_t> & b, size_t rows, std::vector<uint64_t> b_star,
                            stream_settled & out) const {
    const stream_layer & lp = sk.lp;
    const int n = p.n, blocks = lp.blocks();
    if (sk.retired || !(lp.params == p) || lp.seed != seed || rows == 0 || rows > rows_ || b.size() != rows * (size_t) lp.k ||
        b_star.size() != rows * (size_t) blocks * n) {
        sk.retired = true;
        return false;
    }
    for (uint64_t v : b_star) {
        if (v >= Q) {
            sk.retired = true;
            return false;
        }
    }
    std::atomic<bool> ok{true};
    parallel_for((int64_t) rows * STREAM_SKETCH_TAU, [&](int64_t task) {
        const size_t t = (size_t) task / STREAM_SKETCH_TAU;
        const int pr = (int) (task % STREAM_SKETCH_TAU);
        uint64_t lhs = 0, rhs = 0;
        const uint64_t * rho = sk.rho.data() + (size_t) pr * blocks * n;
        for (size_t i = 0; i < (size_t) blocks * n; ++i) lhs = add_q(lhs, mul_q(rho[i], b_star[t * blocks * n + i]));
        const uint64_t * v = sk.v.data() + (size_t) pr * lp.k;
        for (int64_t kk = 0; kk < lp.k; ++kk) rhs = add_q(rhs, mul_q(v[kk], b[t * lp.k + kk]));
        const uint64_t * c = sk.c.data() + (size_t) pr * p.ell * n;
        for (size_t i = 0; i < (size_t) p.ell * n; ++i) rhs = add_q(rhs, mul_q(c[i], ksk[t][i]));
        if (lhs != rhs) ok = false;
    });
    if (!ok) {
        sk.retired = true;
        return false;
    }
    out.sk = &sk;
    out.rows = rows;
    out.b_star = std::move(b_star);
    return true;
}

void stream_session::decrypt(const stream_settled & st, std::vector<int64_t> & out) {
    GGML_ASSERT(st.sk && st.rows >= 1 && st.rows <= rows_);
    const stream_layer & lp = st.sk->lp;
    reads += st.rows;
    const ring r(p.n);
    const int n = p.n, blocks = lp.blocks();
    const int64_t delta = (int64_t) lp.delta();
    std::vector<uint64_t> a_spec((size_t) blocks * 2 * 2 * n);
    parallel_for((int64_t) blocks * 2, [&](int64_t i) {
        const auto & a = i % 2 == 0 ? st.sk->a1 : st.sk->a2;
        r.spec(a.data() + (size_t) (i / 2) * n, a_spec.data() + (size_t) i * 2 * n);
    });
    out.assign(st.rows * (size_t) lp.n_cols, 0);
    parallel_for((int64_t) st.rows * blocks, [&](int64_t idx) {
        const size_t t = (size_t) idx / blocks;
        const int jb = (int) (idx % blocks);
        std::vector<int> sv((size_t) n), conj((size_t) n);
        for (int i = 0; i < n; ++i) sv[i] = s[t * n + i];
        conj[0] = sv[0];
        for (int i = 1; i < n; ++i) conj[n - i] = -sv[i];
        std::vector<uint64_t> acc((size_t) 2 * n, 0), dm((size_t) n), phase((size_t) n);
        r.small_mont(sv.data(), dm.data());
        r.mul_add(acc.data(), a_spec.data() + (size_t) jb * 4 * n, dm.data());
        r.small_mont(conj.data(), dm.data());
        r.mul_add(acc.data(), a_spec.data() + ((size_t) jb * 4 + 2) * n, dm.data());
        r.finish(acc.data(), phase.data());
        for (int c = 0; c < n && (int64_t) jb * n + c < lp.n_cols; ++c) {
            const int64_t v = center_q(add_q(phase[c], st.b_star[(size_t) idx * n + c])) + delta / 2;
            out[t * lp.n_cols + (size_t) jb * n + c] = v >= 0 ? v / delta : -((-v + delta - 1) / delta);
        }
    });
}

} // namespace dpw
