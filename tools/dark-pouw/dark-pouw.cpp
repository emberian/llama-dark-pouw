#include "dark-pouw.h"

#include "ggml.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#endif
#include <stdexcept>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dpw {

// ---------------------------------------------------------------- Keccak / TurboSHAKE256

static const uint64_t RC12[12] = {
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};
static const int RHO[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
static const int PI[24]  = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};

static inline uint64_t rotl(uint64_t x, int s) { return (x << s) | (x >> ((64 - s) & 63)); }

void keccak_p12(uint64_t st[25]) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        uint64_t c[5];
        for (int x = 0; x < 5; ++x) {
            c[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        }
        for (int x = 0; x < 5; ++x) {
            const uint64_t d = c[(x + 4) % 5] ^ rotl(c[(x + 1) % 5], 1);
            for (int y = 0; y < 25; y += 5) {
                st[x + y] ^= d;
            }
        }
        uint64_t cur = st[1];
        for (int t = 0; t < 24; ++t) {
            const int dst = PI[t];
            const uint64_t tmp = st[dst];
            st[dst] = rotl(cur, RHO[t]);
            cur = tmp;
        }
        for (int y = 0; y < 25; y += 5) {
            const uint64_t r0 = st[y], r1 = st[y + 1], r2 = st[y + 2], r3 = st[y + 3], r4 = st[y + 4];
            st[y + 0] = r0 ^ (~r1 & r2);
            st[y + 1] = r1 ^ (~r2 & r3);
            st[y + 2] = r2 ^ (~r3 & r4);
            st[y + 3] = r3 ^ (~r4 & r0);
            st[y + 4] = r4 ^ (~r0 & r1);
        }
        st[0] ^= RC12[rnd];
    }
}

#if defined(__AVX2__)
static inline __m256i rotl4(__m256i x, int s) { return _mm256_or_si256(_mm256_slli_epi64(x, s), _mm256_srli_epi64(x, 64 - s)); }

// Keccak-p[1600,12] on four states at once (lane i of every word is state i).
static void keccak_p12_x4(__m256i st[25]) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        __m256i c[5];
        for (int x = 0; x < 5; ++x) {
            c[x] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(st[x], st[x + 5]), _mm256_xor_si256(st[x + 10], st[x + 15])), st[x + 20]);
        }
        for (int x = 0; x < 5; ++x) {
            const __m256i d = _mm256_xor_si256(c[(x + 4) % 5], rotl4(c[(x + 1) % 5], 1));
            for (int y = 0; y < 25; y += 5) {
                st[x + y] = _mm256_xor_si256(st[x + y], d);
            }
        }
        __m256i cur = st[1];
        for (int t = 0; t < 24; ++t) {
            const int dst = PI[t];
            const __m256i tmp = st[dst];
            st[dst] = rotl4(cur, RHO[t]);
            cur = tmp;
        }
        for (int y = 0; y < 25; y += 5) {
            const __m256i r0 = st[y], r1 = st[y + 1], r2 = st[y + 2], r3 = st[y + 3], r4 = st[y + 4];
            st[y + 0] = _mm256_xor_si256(r0, _mm256_andnot_si256(r1, r2));
            st[y + 1] = _mm256_xor_si256(r1, _mm256_andnot_si256(r2, r3));
            st[y + 2] = _mm256_xor_si256(r2, _mm256_andnot_si256(r3, r4));
            st[y + 3] = _mm256_xor_si256(r3, _mm256_andnot_si256(r4, r0));
            st[y + 4] = _mm256_xor_si256(r4, _mm256_andnot_si256(r0, r1));
        }
        st[0] = _mm256_xor_si256(st[0], _mm256_set1_epi64x((long long) RC12[rnd]));
    }
}
#elif defined(__ARM_NEON)
template <int S>
static inline uint64x2_t rotl2(uint64x2_t x) {
    return vsriq_n_u64(vshlq_n_u64(x, S), x, 64 - S);
}

// Keccak-p[1600,12] on two states at once (ARM NEON).
static void keccak_p12_x2(uint64x2_t st[25]) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        uint64x2_t c[5];
        for (int x = 0; x < 5; ++x) {
            c[x] = veorq_u64(veorq_u64(veorq_u64(st[x], st[x + 5]), veorq_u64(st[x + 10], st[x + 15])), st[x + 20]);
        }
        for (int x = 0; x < 5; ++x) {
            const uint64x2_t d = veorq_u64(c[(x + 4) % 5], rotl2<1>(c[(x + 1) % 5]));
            for (int y = 0; y < 25; y += 5) {
                st[x + y] = veorq_u64(st[x + y], d);
            }
        }
        uint64x2_t cur = st[1], tmp;
        tmp = st[10]; st[10] = rotl2<1>(cur);  cur = tmp;
        tmp = st[7];  st[7]  = rotl2<3>(cur);  cur = tmp;
        tmp = st[11]; st[11] = rotl2<6>(cur);  cur = tmp;
        tmp = st[17]; st[17] = rotl2<10>(cur); cur = tmp;
        tmp = st[18]; st[18] = rotl2<15>(cur); cur = tmp;
        tmp = st[3];  st[3]  = rotl2<21>(cur); cur = tmp;
        tmp = st[5];  st[5]  = rotl2<28>(cur); cur = tmp;
        tmp = st[16]; st[16] = rotl2<36>(cur); cur = tmp;
        tmp = st[8];  st[8]  = rotl2<45>(cur); cur = tmp;
        tmp = st[21]; st[21] = rotl2<55>(cur); cur = tmp;
        tmp = st[24]; st[24] = rotl2<2>(cur);  cur = tmp;
        tmp = st[4];  st[4]  = rotl2<14>(cur); cur = tmp;
        tmp = st[15]; st[15] = rotl2<27>(cur); cur = tmp;
        tmp = st[23]; st[23] = rotl2<41>(cur); cur = tmp;
        tmp = st[19]; st[19] = rotl2<56>(cur); cur = tmp;
        tmp = st[13]; st[13] = rotl2<8>(cur);  cur = tmp;
        tmp = st[12]; st[12] = rotl2<25>(cur); cur = tmp;
        tmp = st[2];  st[2]  = rotl2<43>(cur); cur = tmp;
        tmp = st[20]; st[20] = rotl2<62>(cur); cur = tmp;
        tmp = st[14]; st[14] = rotl2<18>(cur); cur = tmp;
        tmp = st[22]; st[22] = rotl2<39>(cur); cur = tmp;
        tmp = st[9];  st[9]  = rotl2<61>(cur); cur = tmp;
        tmp = st[6];  st[6]  = rotl2<20>(cur); cur = tmp;
        tmp = st[1];  st[1]  = rotl2<44>(cur); cur = tmp;
        for (int y = 0; y < 25; y += 5) {
            const uint64x2_t r0 = st[y], r1 = st[y + 1], r2 = st[y + 2], r3 = st[y + 3], r4 = st[y + 4];
            st[y + 0] = veorq_u64(r0, vbicq_u64(r2, r1));
            st[y + 1] = veorq_u64(r1, vbicq_u64(r3, r2));
            st[y + 2] = veorq_u64(r2, vbicq_u64(r4, r3));
            st[y + 3] = veorq_u64(r3, vbicq_u64(r0, r4));
            st[y + 4] = veorq_u64(r4, vbicq_u64(r1, r0));
        }
        st[0] = veorq_u64(st[0], vdupq_n_u64(RC12[rnd]));
    }
}
#endif

static inline uint32_t inv_mod_lut(uint32_t v, uint32_t p) {
    struct inv_tables {
        uint8_t tbl[256][256] = {};
        inv_tables() {
            for (int pi = 0; pi < 9; ++pi) {
                const uint32_t pr = PRIMES[pi];
                for (uint32_t x = 1; x < pr; ++x) {
                    uint32_t r = 1;
                    for (uint32_t e = pr - 2, b = x; e; e >>= 1, b = b * b % pr) {
                        if (e & 1) r = r * b % pr;
                    }
                    tbl[pr][x] = (uint8_t) r;
                }
            }
        }
    };
    static const inv_tables g_inv;
    if (p < 256 && g_inv.tbl[p][v]) {
        return g_inv.tbl[p][v];
    }
    uint32_t r = 1;
    for (uint32_t e = p - 2, b = v % p; e; e >>= 1, b = b * b % p) {
        if (e & 1) r = r * b % p;
    }
    return r;
}

static inline uint8_t mod_p_fast_i32(int32_t v, uint32_t p, uint32_t pbias, uint32_t pinv) {
    const uint32_t x = (uint32_t) (v + (int32_t) pbias);
    const uint32_t q = (uint32_t) (((uint64_t) x * pinv) >> 32);
    return (uint8_t) (x - q * p);
}

static inline void xor_rate(uint64_t st[25], const uint8_t * b) {
    for (int i = 0; i < RATE / 8; ++i) {
        uint64_t v;
        memcpy(&v, b + 8 * i, 8);
        st[i] ^= v;
    }
}

void ts::xor_block() { xor_rate(st, buf); }

ts & ts::absorb(const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    while (len > 0) {
        const size_t take = std::min<size_t>(RATE - pos, len);
        memcpy(buf + pos, p, take);
        pos += (int) take;
        p += take;
        len -= take;
        if (pos == RATE) {
            xor_block();
            keccak_p12(st);
            pos = 0;
        }
    }
    return *this;
}

void ts::finalize() {
    memset(buf + pos, 0, RATE - pos);
    buf[pos] ^= domain;
    buf[RATE - 1] ^= 0x80;
    xor_block();
    keccak_p12(st);
}

digest ts::digest_out() {
    finalize();
    digest out;
    memcpy(out.data(), st, 32);
    return out;
}

field_stream ts::reader() {
    finalize();
    field_stream fs;
    memcpy(fs.st, st, sizeof(st));
    memcpy(fs.buf, st, RATE);
    fs.pos = 0;
    return fs;
}

uint8_t field_stream::next_byte() {
    if (pos == RATE) {
        keccak_p12(st);
        memcpy(buf, st, RATE);
        pos = 0;
    }
    return buf[pos++];
}

uint32_t field_stream::next_mod(uint32_t p) {
    for (;;) {
        const uint32_t b = next_byte();
        if (b < p) {
            return b;
        }
    }
}

uint64_t field_stream::next_u64() {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t) next_byte() << (8 * i);
    }
    return v;
}

uint64_t field_stream::next_below(uint64_t q) {
    uint64_t np2 = 1;
    while (np2 < q) {
        np2 <<= 1;
    }
    const uint64_t mask = np2 - 1;
    for (;;) {
        const uint64_t x = next_u64() & mask;
        if (x < q) {
            return x;
        }
    }
}

// ---------------------------------------------------------------- Merkle

digest node_hash(const digest & l, const digest & r) {
    ts h(ds::NODE);
    h.absorb(l.data(), 32).absorb(r.data(), 32);
    return h.digest_out();
}

digest zero_node(int l) {
    static std::mutex mu;
    static std::vector<digest> z{digest{}};
    std::lock_guard<std::mutex> lk(mu);
    while ((int) z.size() <= l) {
        z.push_back(node_hash(z.back(), z.back()));
    }
    return z[(size_t) l];
}

digest merkle::node(int l, size_t i) const {
    if (l <= sfx_cl) {
        const size_t psz = levels[(size_t) l].size();
        if (i < psz) {
            return levels[(size_t) l][i];
        }
        const size_t si = i - psz;
        const auto & sv = sfx_tree ? sfx_tree->levels[(size_t) l] : sfx_part->lv[(size_t) l];
        return si < sv.size() ? sv[si] : zero_node(l);
    }
    return i < levels[(size_t) l].size() ? levels[(size_t) l][i] : zero_node(l);
}

// Hash up to 4 (AVX2) or 2 (NEON) Merkle internal node pairs in parallel.
static inline void node_hash_batch(const digest * const * ls, const digest * const * rs, int cnt, digest * out) {
#if defined(__AVX2__)
    if (cnt == 4) {
        alignas(32) uint64_t lane_w[8][4];
        for (int k = 0; k < 4; ++k) {
            uint64_t tmp[8];
            memcpy(tmp, ls[k]->data(), 32);
            memcpy(tmp + 4, rs[k]->data(), 32);
            for (int w = 0; w < 8; ++w) lane_w[w][k] = tmp[w];
        }
        __m256i st[25];
        for (int w = 0; w < 8; ++w) st[w] = _mm256_load_si256((const __m256i *) lane_w[w]);
        st[8] = _mm256_set1_epi64x((long long) ds::NODE);
        for (int w = 9; w < 16; ++w) st[w] = _mm256_setzero_si256();
        st[16] = _mm256_set1_epi64x((long long) (0x80ULL << 56));
        for (int w = 17; w < 25; ++w) st[w] = _mm256_setzero_si256();
        keccak_p12_x4(st);
        alignas(32) uint64_t ow[4][4];
        for (int w = 0; w < 4; ++w) _mm256_store_si256((__m256i *) ow[w], st[w]);
        for (int k = 0; k < 4; ++k) {
            uint64_t d64[4] = {ow[0][k], ow[1][k], ow[2][k], ow[3][k]};
            memcpy(out[k].data(), d64, 32);
        }
        return;
    }
#elif defined(__ARM_NEON)
    if (cnt == 2) {
        uint64_t t0[8], t1[8];
        memcpy(t0, ls[0]->data(), 32); memcpy(t0 + 4, rs[0]->data(), 32);
        memcpy(t1, ls[1]->data(), 32); memcpy(t1 + 4, rs[1]->data(), 32);
        uint64x2_t st[25];
        for (int w = 0; w < 8; ++w) {
            const uint64_t pair[2] = {t0[w], t1[w]};
            st[w] = vld1q_u64(pair);
        }
        st[8] = vdupq_n_u64(ds::NODE);
        for (int w = 9; w < 16; ++w) st[w] = vdupq_n_u64(0);
        st[16] = vdupq_n_u64(0x80ULL << 56);
        for (int w = 17; w < 25; ++w) st[w] = vdupq_n_u64(0);
        keccak_p12_x2(st);
        uint64_t d0[4], d1[4];
        for (int w = 0; w < 4; ++w) {
            d0[w] = vgetq_lane_u64(st[w], 0);
            d1[w] = vgetq_lane_u64(st[w], 1);
        }
        memcpy(out[0].data(), d0, 32);
        memcpy(out[1].data(), d1, 32);
        return;
    }
#endif
    for (int k = 0; k < cnt; ++k) {
        out[k] = node_hash(*ls[k], *rs[k]);
    }
}

// next level from the stored nodes of level l (a missing right child is the zero subtree of level l)
static std::vector<digest> merkle_up(const std::vector<digest> & prev, int l) {
    const size_t n_out = (prev.size() + 1) / 2;
    std::vector<digest> next(n_out);
    const digest z = zero_node(l);
#if defined(__AVX2__)
    constexpr int64_t B = 4;
#elif defined(__ARM_NEON)
    constexpr int64_t B = 2;
#else
    constexpr int64_t B = 1;
#endif
    const int64_t ngrp = ((int64_t) n_out + B - 1) / B;
    parallel_for(ngrp, [&](int64_t g) {
        const size_t base = (size_t) (g * B);
        const int cnt = (int) std::min<size_t>((size_t) B, n_out - base);
        const digest * ls[4];
        const digest * rs[4];
        for (int k = 0; k < cnt; ++k) {
            const size_t i = base + (size_t) k;
            ls[k] = &prev[2 * i];
            rs[k] = (2 * i + 1 < prev.size()) ? &prev[2 * i + 1] : &z;
        }
        node_hash_batch(ls, rs, cnt, &next[base]);
    });
    return next;
}

// Next level over virtual concatenation (pref ++ sfx) without copying sfx.
static std::vector<digest> merkle_up_split(const std::vector<digest> & pref, const std::vector<digest> & sfx, int l) {
    const size_t psz = pref.size(), total = psz + sfx.size();
    const size_t n_out = (total + 1) / 2;
    std::vector<digest> next(n_out);
    const digest z = zero_node(l);
    auto get = [&](size_t idx) -> const digest * {
        if (idx < psz) return &pref[idx];
        const size_t si = idx - psz;
        return si < sfx.size() ? &sfx[si] : &z;
    };
#if defined(__AVX2__)
    constexpr int64_t B = 4;
#elif defined(__ARM_NEON)
    constexpr int64_t B = 2;
#else
    constexpr int64_t B = 1;
#endif
    const int64_t ngrp = ((int64_t) n_out + B - 1) / B;
    parallel_for(ngrp, [&](int64_t g) {
        const size_t base = (size_t) (g * B);
        const int cnt = (int) std::min<size_t>((size_t) B, n_out - base);
        const digest * ls[4];
        const digest * rs[4];
        for (int k = 0; k < cnt; ++k) {
            const size_t i = base + (size_t) k;
            ls[k] = get(2 * i);
            rs[k] = get(2 * i + 1);
        }
        node_hash_batch(ls, rs, cnt, &next[base]);
    });
    return next;
}

void merkle::build(std::vector<digest> leaves) {
    sfx_tree = nullptr;
    sfx_part = nullptr;
    sfx_cl = -1;
    depth = 0;
    while ((size_t) 1 << depth < leaves.size()) {
        ++depth;
    }
    if (leaves.empty()) {
        leaves.push_back(digest{});
    }
    levels.clear();
    levels.push_back(std::move(leaves));
    for (int l = 0; l < depth; ++l) {
        levels.push_back(merkle_up(levels.back(), l));
    }
}

void merkle_suffix::build(const std::vector<digest> & leaves, int cl) {
    cached_levels = cl;
    n_leaves = leaves.size();
    lv.clear();
    lv.push_back(leaves);
    for (int l = 0; l < cl; ++l) {
        lv.push_back(merkle_up(lv.back(), l));
    }
}

void merkle::build_split(std::vector<digest> prefix, const merkle_suffix & sfx) {
    const size_t np = prefix.size(), total = np + sfx.n_leaves;
    depth = 0;
    while ((size_t) 1 << depth < total) {
        ++depth;
    }
    int cl = std::min(sfx.cached_levels, depth > 0 ? depth - 1 : 0);
    while (cl > 0 && np % ((size_t) 1 << cl) != 0) {
        --cl;
    }
    levels.clear();
    sfx_tree = nullptr;
    sfx_part = &sfx;
    sfx_cl = (depth > 0 && sfx.n_leaves > 0) ? cl : -1;
    if (sfx_cl < 0) {
        std::vector<digest> all = std::move(prefix);
        if (!sfx.lv.empty()) all.insert(all.end(), sfx.lv[0].begin(), sfx.lv[0].end());
        build(std::move(all));
        return;
    }
    std::vector<digest> cur = std::move(prefix);
    for (int l = 0; l <= cl; ++l) {
        if (l > 0) {
            cur = merkle_up(cur, l - 1);
        }
        levels.push_back(cur);
    }
    levels.push_back(merkle_up_split(levels[(size_t) cl], sfx.lv[(size_t) cl], cl));
    for (int l = cl + 1; l < depth; ++l) {
        levels.push_back(merkle_up(levels.back(), l));
    }
}

void merkle::build_split(std::vector<digest> prefix, const merkle & sfx) {
    const size_t n_sfx = sfx.levels.empty() ? 0 : sfx.levels[0].size();
    const size_t np = prefix.size(), total = np + n_sfx;
    depth = 0;
    while ((size_t) 1 << depth < total) {
        ++depth;
    }
    int cl = std::min(sfx.depth, depth > 0 ? depth - 1 : 0);
    while (cl > 0 && np % ((size_t) 1 << cl) != 0) {
        --cl;
    }
    levels.clear();
    sfx_tree = &sfx;
    sfx_part = nullptr;
    sfx_cl = (depth > 0 && n_sfx > 0) ? cl : -1;
    if (sfx_cl < 0) {
        std::vector<digest> all = std::move(prefix);
        if (n_sfx > 0) all.insert(all.end(), sfx.levels[0].begin(), sfx.levels[0].end());
        build(std::move(all));
        return;
    }
    std::vector<digest> cur = std::move(prefix);
    for (int l = 0; l <= cl; ++l) {
        if (l > 0) {
            cur = merkle_up(cur, l - 1);
        }
        levels.push_back(cur);
    }
    levels.push_back(merkle_up_split(levels[(size_t) cl], sfx.levels[(size_t) cl], cl));
    for (int l = cl + 1; l < depth; ++l) {
        levels.push_back(merkle_up(levels.back(), l));
    }
}

std::vector<digest> merkle::path(size_t idx) const {
    std::vector<digest> out;
    for (int l = 0; l < depth; ++l) {
        out.push_back(node(l, idx ^ 1));
        idx >>= 1;
    }
    return out;
}

bool merkle_verify(const digest & root, digest acc, size_t idx, const std::vector<digest> & path) {
    for (const auto & sib : path) {
        acc = (idx & 1) == 0 ? node_hash(acc, sib) : node_hash(sib, acc);
        idx >>= 1;
    }
    return idx == 0 && acc == root;
}

// ---------------------------------------------------------------- header, noise

void header::rate_prefix(uint8_t out[RATE]) const {
    memset(out, 0, RATE);
    memcpy(out, sigma.data(), 32);
    memcpy(out + 32, &eta, 8);
    memcpy(out + 40, root.data(), 32);
}

void header::ticket_midstate(uint64_t st[25]) const {
    uint8_t pre[RATE];
    rate_prefix(pre);
    memset(st, 0, 25 * sizeof(uint64_t));
    xor_rate(st, pre);
    keccak_p12(st);
}

// rr[k] = (rr[k] + f prow[k]) mod p for k < len; all values < p <= 251, so x = rr + f prow < 2^16 and with
// mu = floor(2^16 / p) (2^16 - p mu < p) the quotient estimate (x mu) >> 16 is floor(x / p) or one less.
static inline void row_axpy_mod(uint16_t * __restrict rr, const uint16_t * __restrict prow, uint32_t f, int len, uint32_t p, uint32_t mu) {
    int k = 0;
#if defined(__AVX2__)
    const __m256i vf = _mm256_set1_epi16((short) f), vp = _mm256_set1_epi16((short) p), vmu = _mm256_set1_epi16((short) mu);
    for (; k + 16 <= len; k += 16) {
        const __m256i a = _mm256_loadu_si256((const __m256i *) (rr + k));
        const __m256i b = _mm256_loadu_si256((const __m256i *) (prow + k));
        const __m256i x = _mm256_add_epi16(a, _mm256_mullo_epi16(b, vf));
        const __m256i q = _mm256_mulhi_epu16(x, vmu);
        const __m256i v = _mm256_sub_epi16(x, _mm256_mullo_epi16(q, vp));
        _mm256_storeu_si256((__m256i *) (rr + k), _mm256_min_epu16(v, _mm256_sub_epi16(v, vp)));
    }
#elif defined(__ARM_NEON)
    const uint16x8_t vf = vdupq_n_u16((uint16_t) f), vp = vdupq_n_u16((uint16_t) p);
    for (; k + 8 <= len; k += 8) {
        const uint16x8_t x = vmlaq_u16(vld1q_u16(rr + k), vld1q_u16(prow + k), vf);
        const uint32x4_t lo = vmull_n_u16(vget_low_u16(x), (uint16_t) mu), hi = vmull_n_u16(vget_high_u16(x), (uint16_t) mu);
        const uint16x8_t q = vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16));
        const uint16x8_t v = vmlsq_u16(x, q, vp);
        vst1q_u16(rr + k, vminq_u16(v, vsubq_u16(v, vp)));
    }
#endif
    for (; k < len; ++k) {
        const uint32_t x = (uint32_t) rr[k] + f * (uint32_t) prow[k];
        uint32_t v = x - ((x * mu) >> 16) * p;
        v -= v >= p ? p : 0;
        rr[k] = (uint16_t) v;
    }
}

bool is_invertible(const uint8_t * m, int r, uint32_t p) {
    const uint32_t mu = (uint32_t) ((1u << 16) / p);
    uint16_t stack_a[R * R];
    uint16_t stack_prow[R];
    std::vector<uint16_t> heap_a, heap_prow;
    uint16_t * a = stack_a;
    uint16_t * prow_buf = stack_prow;
    if (r > R) {
        heap_a.resize((size_t) r * r);
        heap_prow.resize((size_t) r);
        a = heap_a.data();
        prow_buf = heap_prow.data();
    }
    for (size_t i = 0; i < (size_t) r * r; ++i) {
        a[i] = m[i];
    }
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int row = col; row < r; ++row) {
            if (a[(size_t) row * r + col] != 0) {
                piv = row;
                break;
            }
        }
        if (piv < 0) {
            return false;
        }
        if (piv != col) {
            for (int k = col; k < r; ++k) {
                std::swap(a[(size_t) piv * r + k], a[(size_t) col * r + k]);
            }
        }
        const uint32_t pv = a[(size_t) col * r + col];
        const uint32_t inv = inv_mod_lut(pv, p);
        const int rem = r - col - 1;
        if (rem <= 0) {
            continue;
        }
        memcpy(prow_buf, &a[(size_t) col * r + col + 1], (size_t) rem * sizeof(uint16_t));
        const uint16_t * __restrict prow = prow_buf;
        for (int row = col + 1; row < r; ++row) {
            uint16_t * __restrict rr = &a[(size_t) row * r];
            const uint32_t e = rr[col];
            if (e == 0) {
                continue;
            }
            const uint32_t f = (p - e) * inv % p;
            row_axpy_mod(rr + col + 1, prow, f, rem, p, mu);
        }
    }
    return true;
}

std::vector<uint8_t> noise_block(const header & h, int t, kind k, int idx, uint32_t p, int r) {
    const bool need_unit = k == ER || k == FL;
    std::vector<uint8_t> blk((size_t) r * r);
    for (uint32_t attempt = 0;; ++attempt) {
        ts x(ds::NOISE);
        x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
        const uint8_t tk[2] = {(uint8_t) t, (uint8_t) k};
        x.absorb(tk, 2).absorb_u32((uint32_t) idx).absorb_u32(attempt);
        field_stream st = x.reader();
        for (auto & v : blk) {
            v = (uint8_t) st.next_mod(p);
        }
        if (!need_unit || is_invertible(blk.data(), r, p)) {
            return blk;
        }
    }
}

// The first attempt of noise_block for up to four indices (AVX2) or two (NEON) of one (header, plane, kind).
static void noise_blocks_first_attempt(const header & h, int t, kind k, const int * idx, int lanes, uint32_t p, uint8_t * const * out, bool * ok) {
    const int r = R;
    const size_t need = (size_t) r * r;
#if defined(__AVX2__)
    uint64_t w[4][25] = {};
    for (int l = 0; l < 4; ++l) {
        uint8_t blk[RATE] = {};
        size_t o = 0;
        memcpy(blk + o, h.sigma.data(), 32); o += 32;
        memcpy(blk + o, &h.eta, 8); o += 8;
        memcpy(blk + o, h.root.data(), 32); o += 32;
        blk[o++] = (uint8_t) t;
        blk[o++] = (uint8_t) k;
        const uint32_t ix = (uint32_t) idx[l < lanes ? l : 0], att = 0;
        memcpy(blk + o, &ix, 4); o += 4;
        memcpy(blk + o, &att, 4); o += 4;
        blk[o] ^= ds::NOISE;
        blk[RATE - 1] ^= 0x80;
        memcpy(w[l], blk, RATE);
    }
    __m256i st[25];
    for (int q = 0; q < 25; ++q) {
        st[q] = _mm256_set_epi64x((long long) w[3][q], (long long) w[2][q], (long long) w[1][q], (long long) w[0][q]);
    }
    size_t filled[4] = {0, 0, 0, 0};
    for (int l = lanes; l < 4; ++l) filled[l] = need;
    for (;;) {
        if ((filled[0] == need) & (filled[1] == need) & (filled[2] == need) & (filled[3] == need)) break;
        keccak_p12_x4(st);
        alignas(32) uint64_t lw[17][4];
        for (int q = 0; q < 17; ++q) _mm256_store_si256((__m256i *) lw[q], st[q]);
        for (int l = 0; l < lanes; ++l) {
            size_t pos = filled[l];
            if (pos >= need) continue;
            uint8_t * dst = out[l];
            if (pos + RATE <= need) {
                for (int q = 0; q < 17; ++q) {
                    uint64_t v = lw[q][l];
                    for (int b = 0; b < 8; ++b, v >>= 8) {
                        const uint32_t byte = (uint32_t) (v & 0xff);
                        dst[pos] = (uint8_t) byte;
                        pos += (byte < p);
                    }
                }
            } else {
                for (int q = 0; q < 17 && pos < need; ++q) {
                    uint64_t v = lw[q][l];
                    for (int b = 0; b < 8 && pos < need; ++b, v >>= 8) {
                        const uint32_t byte = (uint32_t) (v & 0xff);
                        if (byte < p) dst[pos++] = (uint8_t) byte;
                    }
                }
            }
            filled[l] = pos;
        }
    }
#elif defined(__ARM_NEON)
    for (int base = 0; base < lanes; base += 2) {
        const int nl = std::min(2, lanes - base);
        uint64_t w[2][25] = {};
        for (int l = 0; l < 2; ++l) {
            uint8_t blk[RATE] = {};
            size_t o = 0;
            memcpy(blk + o, h.sigma.data(), 32); o += 32;
            memcpy(blk + o, &h.eta, 8); o += 8;
            memcpy(blk + o, h.root.data(), 32); o += 32;
            blk[o++] = (uint8_t) t;
            blk[o++] = (uint8_t) k;
            const uint32_t ix = (uint32_t) idx[base + (l < nl ? l : 0)], att = 0;
            memcpy(blk + o, &ix, 4); o += 4;
            memcpy(blk + o, &att, 4); o += 4;
            blk[o] ^= ds::NOISE;
            blk[RATE - 1] ^= 0x80;
            memcpy(w[l], blk, RATE);
        }
        uint64x2_t st[25];
        for (int q = 0; q < 25; ++q) {
            const uint64_t pair[2] = {w[0][q], w[1][q]};
            st[q] = vld1q_u64(pair);
        }
        size_t filled[2] = {0, nl > 1 ? 0 : need};
        while (filled[0] < need || filled[1] < need) {
            keccak_p12_x2(st);
            uint64_t lw[17][2];
            for (int q = 0; q < 17; ++q) vst1q_u64(lw[q], st[q]);
            for (int l = 0; l < nl; ++l) {
                size_t pos = filled[l];
                if (pos >= need) continue;
                uint8_t * dst = out[base + l];
                if (pos + RATE <= need) {
                    for (int q = 0; q < 17; ++q) {
                        uint64_t v = lw[q][l];
                        for (int b = 0; b < 8; ++b, v >>= 8) {
                            const uint32_t byte = (uint32_t) (v & 0xff);
                            dst[pos] = (uint8_t) byte;
                            pos += (byte < p);
                        }
                    }
                } else {
                    for (int q = 0; q < 17 && pos < need; ++q) {
                        uint64_t v = lw[q][l];
                        for (int b = 0; b < 8 && pos < need; ++b, v >>= 8) {
                            const uint32_t byte = (uint32_t) (v & 0xff);
                            if (byte < p) dst[pos++] = (uint8_t) byte;
                        }
                    }
                }
                filled[l] = pos;
            }
        }
    }
#else
    for (int l = 0; l < lanes; ++l) {
        ts x(ds::NOISE);
        x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
        const uint8_t tk[2] = {(uint8_t) t, (uint8_t) k};
        x.absorb(tk, 2).absorb_u32((uint32_t) idx[l]).absorb_u32(0);
        field_stream fs = x.reader();
        for (size_t q = 0; q < need; ++q) out[l][q] = (uint8_t) fs.next_mod(p);
    }
#endif
    const bool need_unit = k == ER || k == FL;
    for (int l = 0; l < lanes; ++l) ok[l] = !need_unit || is_invertible(out[l], r, p);
}

noise sample_noise(const header & h, int t, int64_t m, int64_t k, int64_t n, uint32_t p) {
    noise nz;
    nz.el.resize((size_t) m * R);
    nz.er.resize((size_t) R * k);
    nz.fl.resize((size_t) k * R);
    nz.fr.resize((size_t) R * n);
    // E_L block q covers rows q R .. q R + rows_in_tile(m, q); a short last block is the row-major prefix of the full
    // R x R block, so a job of m rows sees exactly the first m rows of the noise of the padded job.
    const int64_t mb = row_tiles(m), kb = k / R, nb = n / R;
    auto place = [&](kind kd, int64_t q, const uint8_t * b) {
        if (kd == EL) {
            memcpy(&nz.el[(size_t) q * R * R], b, (size_t) rows_in_tile(m, q) * R);
        } else if (kd == ER) {
            for (int row = 0; row < R; ++row) memcpy(&nz.er[(size_t) row * k + q * R], &b[(size_t) row * R], R);
        } else if (kd == FL) {
            memcpy(&nz.fl[(size_t) q * R * R], b, (size_t) R * R);
        } else {
            for (int row = 0; row < R; ++row) memcpy(&nz.fr[(size_t) row * n + q * R], &b[(size_t) row * R], R);
        }
    };
    // tasks: groups of up to four consecutive block indices of one kind
    struct grp { kind kd; int64_t first; int lanes; };
    std::vector<grp> groups;
    const std::pair<kind, int64_t> kinds[4] = {{EL, mb}, {ER, kb}, {FL, kb}, {FR, nb}};
    for (const auto & kc : kinds) {
        for (int64_t q = 0; q < kc.second; q += 4) groups.push_back({kc.first, q, (int) std::min<int64_t>(4, kc.second - q)});
    }
    parallel_for((int64_t) groups.size(), [&](int64_t gi) {
        const grp & g = groups[(size_t) gi];
        std::vector<uint8_t> bufs((size_t) 4 * R * R);
        uint8_t * outs[4] = {&bufs[0], &bufs[(size_t) R * R], &bufs[(size_t) 2 * R * R], &bufs[(size_t) 3 * R * R]};
        int idx[4];
        bool ok[4];
        for (int l = 0; l < 4; ++l) idx[l] = (int) (g.first + l);
        noise_blocks_first_attempt(h, t, g.kd, idx, g.lanes, p, outs, ok);
        for (int l = 0; l < g.lanes; ++l) {
            if (ok[l]) {
                place(g.kd, g.first + l, outs[l]);
            } else {
                place(g.kd, g.first + l, noise_block(h, t, g.kd, idx[l], p).data());
            }
        }
    });
    return nz;
}

// ---------------------------------------------------------------- PTQ1_0 weights

namespace {
struct trit_lut {
    int8_t t[256][5];
    trit_lut() {
        static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        for (int b = 0; b < 256; ++b) {
            for (int n = 0; n < 5; ++n) {
                const uint8_t q = (uint8_t) (b * pow3[n]);
                t[b][n] = (int8_t) ((((uint16_t) q * 3) >> 8) - 1);
            }
        }
    }
};
const trit_lut g_trits;
}

// element order follows dequantize_row_ptq1_0: 16 bytes x 5 trits, 8 bytes x 5 trits, 2 bytes x 4 trits
void ptq1_0_decode_trits(const uint8_t * blk, int8_t out[R]) {
#if defined(__ARM_NEON)
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const uint8x16_t b0 = vld1q_u8(blk);
    const uint8x8_t  b1 = vld1_u8(blk + 16);
    const uint8x8_t  v3 = vdup_n_u8(3);
    const uint8x16_t v1_16 = vdupq_n_u8(1);
    const uint8x8_t  v1_8  = vdup_n_u8(1);
    for (int n = 0; n < 5; ++n) {
        const uint8x16_t q0 = vmulq_u8(b0, vdupq_n_u8(pow3[n]));
        const uint8x16_t d0 = vcombine_u8(vshrn_n_u16(vmull_u8(vget_low_u8(q0), v3), 8),
                                          vshrn_n_u16(vmull_u8(vget_high_u8(q0), v3), 8));
        vst1q_s8(out + n * 16, vreinterpretq_s8_u8(vsubq_u8(d0, v1_16)));
        const uint8x8_t q1 = vmul_u8(b1, vdup_n_u8(pow3[n]));
        const uint8x8_t d1 = vshrn_n_u16(vmull_u8(q1, v3), 8);
        vst1_s8(out + 80 + n * 8, vreinterpret_s8_u8(vsub_u8(d1, v1_8)));
    }
#elif defined(__AVX2__)
    static const int16_t pow3[5] = {1, 3, 9, 27, 81};
    const __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) blk));
    const __m128i b1 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *) (blk + 16)));
    const __m256i m255 = _mm256_set1_epi16(255), v3_256 = _mm256_set1_epi16(3), v1_256 = _mm256_set1_epi16(1);
    const __m128i m128 = _mm_set1_epi16(255), v3_128 = _mm_set1_epi16(3), v1_128 = _mm_set1_epi16(1);
    for (int n = 0; n < 5; ++n) {
        const __m256i q0 = _mm256_and_si256(_mm256_mullo_epi16(b0, _mm256_set1_epi16(pow3[n])), m255);
        const __m256i d0 = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(q0, v3_256), 8), v1_256);
        _mm_storeu_si128((__m128i *) (out + n * 16), _mm_packs_epi16(_mm256_castsi256_si128(d0), _mm256_extracti128_si256(d0, 1)));
        const __m128i q1 = _mm_and_si128(_mm_mullo_epi16(b1, _mm_set1_epi16(pow3[n])), m128);
        const __m128i d1 = _mm_sub_epi16(_mm_srli_epi16(_mm_mullo_epi16(q1, v3_128), 8), v1_128);
        _mm_storel_epi64((__m128i *) (out + 80 + n * 8), _mm_packs_epi16(d1, d1));
    }
#else
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
            out[n * 16 + m] = g_trits.t[blk[m]][n];
        }
    }
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 8; ++m) {
            out[80 + n * 8 + m] = g_trits.t[blk[16 + m]][n];
        }
    }
#endif
    for (int n = 0; n < 4; ++n) {
        out[120 + n * 2 + 0] = g_trits.t[blk[24]][n];
        out[120 + n * 2 + 1] = g_trits.t[blk[25]][n];
    }
}

float ptq1_0_scale(const uint8_t * blk) {
    ggml_fp16_t d;
    memcpy(&d, blk + 26, 2);
    return ggml_fp16_to_fp32(d);
}

void tern_weight::decode_block(int64_t row, int64_t blk, int8_t out[R]) const {
    ptq1_0_decode_trits(blocks + (size_t) (row * (k / R) + blk) * PTQ1_BLOCK_BYTES, out);
    const int8_t s = qs(row, blk);
    if (s != 1) {
        for (int e = 0; e < R; ++e) {
            out[e] = (int8_t) (out[e] * s);
        }
    }
}

void tern_weight_set_scales(tern_weight & w, int L) {
    const int64_t nb = w.k / R;
    w.q.assign((size_t) w.n * nb, 0);
    w.row_scale.assign((size_t) w.n, 0.0f);
    parallel_for(w.n, [&](int64_t row) {
        float dmax = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            dmax = std::max(dmax, std::fabs(ptq1_0_scale(w.blocks + (size_t) (row * nb + b) * PTQ1_BLOCK_BYTES)));
        }
        if (dmax == 0.0f) {
            dmax = 1.0f;
        }
        for (int64_t b = 0; b < nb; ++b) {
            const float d = ptq1_0_scale(w.blocks + (size_t) (row * nb + b) * PTQ1_BLOCK_BYTES);
            w.q[row * nb + b] = (int8_t) std::lround(std::clamp(d / dmax * L, -(float) L, (float) L));
        }
        w.row_scale[row] = dmax / L;
    });
}

cipher_params choose_params(int64_t k, int L, int x_max, int e_max) {
    const double noise = (double) e_max * k * L;
    uint64_t delta = 1;
    while ((double) delta <= 2.0 * noise) {
        delta <<= 1;
    }
    const double need = 2.0 * ((double) delta * k * x_max * L + noise);
    uint64_t q = 1;
    for (int n = 1; n <= 9; ++n) {
        q *= PRIMES[n - 1];
        if ((double) q > need) {
            return {n, q, delta};
        }
    }
    GGML_ABORT("dark-pouw: no plane count covers K=%lld L=%d", (long long) k, L);
}

// ---------------------------------------------------------------- tickets, commitment

void mine_stats::merge(const mine_stats & o) {
    subtiles += o.subtiles;
    winners += o.winners;
    if (o.best < best) {
        best = o.best;
        bi = o.bi; bl = o.bl; bj = o.bj; su = o.su; sv = o.sv;
    }
}

static inline void pack_tail(int t, int i, int l, int j, int su, int sv, const uint8_t sub[256], uint8_t out[TAIL_LEN]) {
    const uint16_t v[4] = {(uint16_t) t, (uint16_t) i, (uint16_t) l, (uint16_t) j};
    memcpy(out, v, 8);
    out[8] = (uint8_t) su;
    out[9] = (uint8_t) sv;
    memcpy(out + 10, sub, 256);
}

// TurboSHAKE256(TICKET; prefix || tail) from the prefix midstate: 2 permutations
static inline uint64_t ticket_from_mid(const uint64_t mid[25], const uint8_t tail[TAIL_LEN]) {
    uint64_t st[25];
    memcpy(st, mid, sizeof(st));
    xor_rate(st, tail);
    keccak_p12(st);
    uint8_t last[RATE] = {};
    memcpy(last, tail + RATE, TAIL_LEN - RATE);
    last[TAIL_LEN - RATE] ^= ds::TICKET;
    last[RATE - 1] ^= 0x80;
    xor_rate(st, last);
    keccak_p12(st);
    return st[0];
}

uint64_t single_ticket(const header & h, int t, int i, int l, int j, int su, int sv, const uint8_t sub[256]) {
    uint64_t mid[25];
    h.ticket_midstate(mid);
    uint8_t tail[TAIL_LEN];
    pack_tail(t, i, l, j, su, sv, sub, tail);
    return ticket_from_mid(mid, tail);
}

digest strip_leaf_hash(uint8_t which, int t, int b0, int b1, int sub, const uint8_t * data, size_t len) {
    ts h(ds::LEAF);
    const uint8_t pre[3] = {which, (uint8_t) t, (uint8_t) sub};
    h.absorb(pre, 3).absorb_u32((uint32_t) b0).absorb_u32((uint32_t) b1).absorb(data, len);
    return h.digest_out();
}

void extract_a_strip(const uint8_t * plane, int64_t cols, int bi, int bl, int su, uint8_t * out) {
    const int64_t r0 = (int64_t) bi * R + su * SUB;
    for (int row = 0; row < SUB; ++row) {
        memcpy(out + row * R, plane + (r0 + row) * cols + (int64_t) bl * R, R);
    }
}

void extract_w_strip(const tern_weight & w, uint32_t p, int bl, int bj, int sv, uint8_t * out) {
    int8_t vals[R];
    for (int v = 0; v < SUB; ++v) {
        w.decode_block((int64_t) bj * R + sv * SUB + v, bl, vals);
        for (int kk = 0; kk < R; ++kk) {
            out[kk * SUB + v] = mod_p(vals[kk], p);
        }
    }
}

// Hash up to 4 (AVX2) or 2 (NEON) fixed-size 2059-byte strip leaf messages in parallel.
static void strip_leaf_hash_batch(const uint8_t * const * msgs, int cnt, digest * out) {
    constexpr size_t MSG_LEN = 11 + SUB * R; // 2059 bytes = 15 * 136 + 19
#if defined(__AVX2__)
    if (cnt == 4) {
        __m256i st[25];
        for (int w = 0; w < 25; ++w) st[w] = _mm256_setzero_si256();
        alignas(32) uint64_t bw[17][4];
        for (size_t off = 0; off + RATE <= MSG_LEN; off += RATE) {
            for (int k = 0; k < 4; ++k) {
                uint64_t tmp[17];
                memcpy(tmp, msgs[k] + off, RATE);
                for (int w = 0; w < 17; ++w) bw[w][k] = tmp[w];
            }
            for (int w = 0; w < 17; ++w) st[w] = _mm256_xor_si256(st[w], _mm256_load_si256((const __m256i *) bw[w]));
            keccak_p12_x4(st);
        }
        constexpr size_t tail_off = (MSG_LEN / RATE) * RATE;
        constexpr size_t rem = MSG_LEN - tail_off; // 19 bytes
        for (int k = 0; k < 4; ++k) {
            uint8_t blk[RATE] = {};
            memcpy(blk, msgs[k] + tail_off, rem);
            blk[rem] ^= ds::LEAF;
            blk[RATE - 1] ^= 0x80;
            uint64_t tmp[17];
            memcpy(tmp, blk, RATE);
            for (int w = 0; w < 17; ++w) bw[w][k] = tmp[w];
        }
        for (int w = 0; w < 17; ++w) st[w] = _mm256_xor_si256(st[w], _mm256_load_si256((const __m256i *) bw[w]));
        keccak_p12_x4(st);
        alignas(32) uint64_t ow[4][4];
        for (int w = 0; w < 4; ++w) _mm256_store_si256((__m256i *) ow[w], st[w]);
        for (int k = 0; k < 4; ++k) {
            uint64_t d64[4] = {ow[0][k], ow[1][k], ow[2][k], ow[3][k]};
            memcpy(out[k].data(), d64, 32);
        }
        return;
    }
#elif defined(__ARM_NEON)
    if (cnt == 2) {
        uint64x2_t st[25];
        for (int w = 0; w < 25; ++w) st[w] = vdupq_n_u64(0);
        for (size_t off = 0; off + RATE <= MSG_LEN; off += RATE) {
            uint64_t t0[17], t1[17];
            memcpy(t0, msgs[0] + off, RATE);
            memcpy(t1, msgs[1] + off, RATE);
            for (int w = 0; w < 17; ++w) {
                const uint64_t pair[2] = {t0[w], t1[w]};
                st[w] = veorq_u64(st[w], vld1q_u64(pair));
            }
            keccak_p12_x2(st);
        }
        constexpr size_t tail_off = (MSG_LEN / RATE) * RATE;
        constexpr size_t rem = MSG_LEN - tail_off;
        uint64_t t0[17], t1[17];
        uint8_t b0[RATE] = {}, b1[RATE] = {};
        memcpy(b0, msgs[0] + tail_off, rem); b0[rem] ^= ds::LEAF; b0[RATE - 1] ^= 0x80;
        memcpy(b1, msgs[1] + tail_off, rem); b1[rem] ^= ds::LEAF; b1[RATE - 1] ^= 0x80;
        memcpy(t0, b0, RATE); memcpy(t1, b1, RATE);
        for (int w = 0; w < 17; ++w) {
            const uint64_t pair[2] = {t0[w], t1[w]};
            st[w] = veorq_u64(st[w], vld1q_u64(pair));
        }
        keccak_p12_x2(st);
        uint64_t d0[4], d1[4];
        for (int w = 0; w < 4; ++w) {
            d0[w] = vgetq_lane_u64(st[w], 0);
            d1[w] = vgetq_lane_u64(st[w], 1);
        }
        memcpy(out[0].data(), d0, 32);
        memcpy(out[1].data(), d1, 32);
        return;
    }
#endif
    for (int k = 0; k < cnt; ++k) {
        ts h(ds::LEAF);
        h.absorb(msgs[k], MSG_LEN);
        out[k] = h.digest_out();
    }
}

std::vector<digest> act_leaves(const std::vector<std::vector<uint8_t>> & a, int64_t m, int64_t k) {
    const int64_t kt = k / R;
    const int64_t per = (m / SUB) * kt;
    const size_t total = a.size() * (size_t) per;
    std::vector<digest> out(total);
#if defined(__AVX2__)
    constexpr int64_t B = 4;
#elif defined(__ARM_NEON)
    constexpr int64_t B = 2;
#else
    constexpr int64_t B = 1;
#endif
    const int64_t ngrp = ((int64_t) total + B - 1) / B;
    parallel_for(ngrp, [&](int64_t g) {
        const size_t base = (size_t) (g * B);
        const int cnt = (int) std::min<size_t>((size_t) B, total - base);
        uint8_t bufs[4][11 + SUB * R];
        const uint8_t * ptrs[4];
        for (int c = 0; c < cnt; ++c) {
            const int64_t q = (int64_t) (base + (size_t) c);
            const int64_t t = q / per, idx = q % per;
            const int64_t bi = idx / ((R / SUB) * kt), rest = idx % ((R / SUB) * kt);
            const int64_t subs = strips_in_tile(m, bi);
            const int64_t bl = rest / subs, su = rest % subs;
            uint8_t * dst = bufs[c];
            dst[0] = 'A';
            dst[1] = (uint8_t) t;
            dst[2] = (uint8_t) su;
            const uint32_t b0 = (uint32_t) bi, b1 = (uint32_t) bl;
            memcpy(dst + 3, &b0, 4);
            memcpy(dst + 7, &b1, 4);
            extract_a_strip(a[(size_t) t].data(), k, (int) bi, (int) bl, (int) su, dst + 11);
            ptrs[c] = dst;
        }
        strip_leaf_hash_batch(ptrs, cnt, &out[base]);
    });
    return out;
}

std::vector<digest> weight_leaves(const tern_weight & w, int n_planes, int) {
    const int64_t subs = R / SUB, nt = w.n / R;
    const int64_t per = (w.k / R) * (w.n / SUB);
    std::vector<digest> out(n_planes * per);
    // one task per (bl, weight sub-strip): decode once, hash every plane
    parallel_for(per, [&](int64_t idx) {
        const int64_t tile = idx / subs, sv = idx % subs;
        const int64_t bl = tile / nt, bj = tile % nt;
        int8_t vals[SUB][R];
        for (int v = 0; v < SUB; ++v) {
            w.decode_block(bj * R + sv * SUB + v, bl, vals[v]);
        }
        uint8_t strip[R * SUB];
        for (int t = 0; t < n_planes; ++t) {
            const uint32_t p = PRIMES[t];
            for (int kk = 0; kk < R; ++kk) {
                for (int v = 0; v < SUB; ++v) {
                    strip[kk * SUB + v] = mod_p(vals[v][kk], p);
                }
            }
            out[t * per + idx] = strip_leaf_hash('B', t, (int) bl, (int) bj, (int) sv, strip, sizeof(strip));
        }
    });
    return out;
}

size_t job::leaf_idx_a(int t, int bi, int bl, int su) const {
    return act_leaf_index(m, k, t, bi, bl, su);
}

size_t act_leaf_index(int64_t m, int64_t k, int t, int bi, int bl, int su) {
    const int64_t kt = k / R;
    return (size_t) (t * (m / SUB) * kt + (int64_t) bi * (R / SUB) * kt + (int64_t) bl * strips_in_tile(m, bi) + su);
}

size_t job::leaf_idx_b(int t, int bl, int bj, int sv) const {
    const int64_t subs = R / SUB;
    return (size_t) (n_planes * (m / SUB) * (k / R) + t * (k / R) * (n / SUB) + ((int64_t) bl * (n / R) + bj) * subs + sv);
}

void job::commit_cached(const merkle_suffix & w_tree) {
    GGML_ASSERT(m > 0 && m % SUB == 0 && k % R == 0 && n % R == 0);
    tree.build_split(act_leaves(a, m, k), w_tree);
}

void job::commit_cached(const merkle & w_tree) {
    GGML_ASSERT(m > 0 && m % SUB == 0 && k % R == 0 && n % R == 0);
    tree.build_split(act_leaves(a, m, k), w_tree);
}

void job::commit(const std::vector<digest> * w_leaves) {
    GGML_ASSERT(m > 0 && m % SUB == 0 && k % R == 0 && n % R == 0);
    std::vector<digest> leaves = act_leaves(a, m, k);
    if (w_leaves && !w_leaves->empty()) {
        leaves.insert(leaves.end(), w_leaves->begin(), w_leaves->end());
    } else {
        auto wl = weight_leaves(*w, n_planes);
        leaves.insert(leaves.end(), wl.begin(), wl.end());
    }
    tree.build(std::move(leaves));
}

// ---------------------------------------------------------------- int8 products

uint8_t mod_p(int64_t v, uint32_t p) {
    int64_t r = v % (int64_t) p;
    return (uint8_t) (r < 0 ? r + p : r);
}

void center_bytes(const uint8_t * in, int8_t * out, size_t n, uint32_t p) {
    const uint32_t half = p / 2;
    for (size_t i = 0; i < n; ++i) {
        out[i] = (int8_t) (in[i] > half ? (int) in[i] - (int) p : (int) in[i]);
    }
}

#if defined(__AVX2__)
static inline int32_t hsum256_epi32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
}
#endif

// 4x4 output block, depth multiple of 16
static inline void dot4x4(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t depth, int32_t out[4][4]) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc[4][4];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            acc[a][b] = vdupq_n_s32(0);
        }
    }
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const int8x16_t x0 = vld1q_s8(X + 0 * ldx + kk), x1 = vld1q_s8(X + 1 * ldx + kk);
        const int8x16_t x2 = vld1q_s8(X + 2 * ldx + kk), x3 = vld1q_s8(X + 3 * ldx + kk);
        const int8x16_t y0 = vld1q_s8(Yt + 0 * ldy + kk), y1 = vld1q_s8(Yt + 1 * ldy + kk);
        const int8x16_t y2 = vld1q_s8(Yt + 2 * ldy + kk), y3 = vld1q_s8(Yt + 3 * ldy + kk);
        acc[0][0] = vdotq_s32(acc[0][0], x0, y0); acc[0][1] = vdotq_s32(acc[0][1], x0, y1);
        acc[0][2] = vdotq_s32(acc[0][2], x0, y2); acc[0][3] = vdotq_s32(acc[0][3], x0, y3);
        acc[1][0] = vdotq_s32(acc[1][0], x1, y0); acc[1][1] = vdotq_s32(acc[1][1], x1, y1);
        acc[1][2] = vdotq_s32(acc[1][2], x1, y2); acc[1][3] = vdotq_s32(acc[1][3], x1, y3);
        acc[2][0] = vdotq_s32(acc[2][0], x2, y0); acc[2][1] = vdotq_s32(acc[2][1], x2, y1);
        acc[2][2] = vdotq_s32(acc[2][2], x2, y2); acc[2][3] = vdotq_s32(acc[2][3], x2, y3);
        acc[3][0] = vdotq_s32(acc[3][0], x3, y0); acc[3][1] = vdotq_s32(acc[3][1], x3, y1);
        acc[3][2] = vdotq_s32(acc[3][2], x3, y2); acc[3][3] = vdotq_s32(acc[3][3], x3, y3);
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            out[a][b] = vaddvq_s32(acc[a][b]);
        }
    }
#elif defined(__AVX2__)
#if defined(__AVXVNNI__)
    if ((depth & 31) == 0) {
        const __m256i flip = _mm256_set1_epi8((char) 0x80), ones = _mm256_set1_epi8(1);
        __m256i acc[4][4], ysum[4];
        for (int b = 0; b < 4; ++b) {
            ysum[b] = _mm256_setzero_si256();
            for (int a = 0; a < 4; ++a) acc[a][b] = _mm256_setzero_si256();
        }
        for (int64_t kk = 0; kk < depth; kk += 32) {
            __m256i xs[4], ys[4];
            for (int a = 0; a < 4; ++a) {
                xs[a] = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (X + a * ldx + kk)), flip);
                ys[a] = _mm256_loadu_si256((const __m256i *) (Yt + a * ldy + kk));
                ysum[a] = _mm256_dpbusd_avx_epi32(ysum[a], ones, ys[a]);
            }
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    acc[a][b] = _mm256_dpbusd_avx_epi32(acc[a][b], xs[a], ys[b]);
                }
            }
        }
        int32_t ycorr[4];
        for (int b = 0; b < 4; ++b) ycorr[b] = hsum256_epi32(ysum[b]) * 128;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) out[a][b] = hsum256_epi32(acc[a][b]) - ycorr[b];
        }
        return;
    }
#endif
    __m256i acc[4][4];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            acc[a][b] = _mm256_setzero_si256();
        }
    }
    for (int64_t kk = 0; kk < depth; kk += 16) {
        __m256i xs[4], ys[4];
        for (int a = 0; a < 4; ++a) {
            xs[a] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (X + a * ldx + kk)));
            ys[a] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (Yt + a * ldy + kk)));
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = _mm256_add_epi32(acc[a][b], _mm256_madd_epi16(xs[a], ys[b]));
            }
        }
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            out[a][b] = hsum256_epi32(acc[a][b]);
        }
    }
#else
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const int8_t * xa = X + a * ldx;
            const int8_t * yb = Yt + b * ldy;
            int32_t s = 0;
            for (int64_t kk = 0; kk < depth; ++kk) {
                s += (int32_t) xa[kk] * yb[kk];
            }
            out[a][b] = s;
        }
    }
#endif
}

// 1 x 4 output block, depth multiple of 16 (the rows % 4 remainder of gemm_i8_tn, e.g. a T = 1 decode row)
static inline void dot1x4(const int8_t * X, const int8_t * Yt, int64_t ldy, int64_t depth, int32_t out[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const int8x16_t x0 = vld1q_s8(X + kk);
        for (int b = 0; b < 4; ++b) {
            acc[b] = vdotq_s32(acc[b], x0, vld1q_s8(Yt + b * ldy + kk));
        }
    }
    for (int b = 0; b < 4; ++b) {
        out[b] = vaddvq_s32(acc[b]);
    }
#elif defined(__AVX2__)
#if defined(__AVXVNNI__)
    if ((depth & 31) == 0) {
        const __m256i flip = _mm256_set1_epi8((char) 0x80), ones = _mm256_set1_epi8(1);
        __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        __m256i ysum[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int64_t kk = 0; kk < depth; kk += 32) {
            const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (X + kk)), flip);
            for (int b = 0; b < 4; ++b) {
                const __m256i yb = _mm256_loadu_si256((const __m256i *) (Yt + b * ldy + kk));
                ysum[b] = _mm256_dpbusd_avx_epi32(ysum[b], ones, yb);
                acc[b] = _mm256_dpbusd_avx_epi32(acc[b], x0, yb);
            }
        }
        for (int b = 0; b < 4; ++b) out[b] = hsum256_epi32(acc[b]) - hsum256_epi32(ysum[b]) * 128;
        return;
    }
#endif
    __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (X + kk)));
        for (int b = 0; b < 4; ++b) {
            acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(x0, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (Yt + b * ldy + kk)))));
        }
    }
    for (int b = 0; b < 4; ++b) {
        out[b] = hsum256_epi32(acc[b]);
    }
#else
    for (int b = 0; b < 4; ++b) {
        const int8_t * yb = Yt + b * ldy;
        int32_t s = 0;
        for (int64_t kk = 0; kk < depth; ++kk) {
            s += (int32_t) X[kk] * yb[kk];
        }
        out[b] = s;
    }
#endif
}

void gemm_i8_tn(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth, int32_t * out, int64_t ldo) {
    GGML_ASSERT(cols % 4 == 0 && depth % 16 == 0);
    int32_t blk[4][4];
    const int64_t rows4 = rows / 4 * 4;
    for (int64_t u = 0; u < rows4; u += 4) {
        for (int64_t v = 0; v < cols; v += 4) {
            dot4x4(X + u * ldx, ldx, Yt + v * ldy, ldy, depth, blk);
            for (int a = 0; a < 4; ++a) {
                memcpy(out + (u + a) * ldo + v, blk[a], 16);
            }
        }
    }
    const int64_t rem = rows - rows4;
    if (rem == 1) {
        for (int64_t v = 0; v < cols; v += 4) {
            dot1x4(X + rows4 * ldx, Yt + v * ldy, ldy, depth, out + rows4 * ldo + v);
        }
    } else if (rem > 1) {
        // 2 or 3 remainder rows: one zero-padded 4-row pass, so Yt is read once for them, not once per row
        std::vector<int8_t> xp((size_t) 4 * depth, 0);
        for (int64_t a = 0; a < rem; ++a) memcpy(&xp[(size_t) a * depth], X + (rows4 + a) * ldx, (size_t) depth);
        for (int64_t v = 0; v < cols; v += 4) {
            dot4x4(xp.data(), depth, Yt + v * ldy, ldy, depth, blk);
            for (int64_t a = 0; a < rem; ++a) memcpy(out + (rows4 + a) * ldo + v, blk[a], 16);
        }
    }
}

// rows x cols mod-p product, parallel over 64-row bands
static void gemm_modp(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth,
                      uint32_t p, const std::function<void(int64_t row, int64_t col, int32_t v)> & sink) {
    const int64_t band = 64;
    const int64_t nbands = (rows + band - 1) / band;
    const int64_t cband = 128;
    const int64_t ncb = (cols + cband - 1) / cband;
    parallel_for(nbands * ncb, [&](int64_t q) {
        const int64_t b = q / ncb, cb = q % ncb;
        const int64_t r0 = b * band, r1 = std::min(rows, r0 + band);
        const int64_t c0 = cb * cband, c1 = std::min(cols, c0 + cband);
        std::vector<int32_t> tmp((size_t) (r1 - r0) * (c1 - c0));
        gemm_i8_tn(X + r0 * ldx, ldx, Yt + c0 * ldy, ldy, r1 - r0, c1 - c0, depth, tmp.data(), c1 - c0);
        for (int64_t r = r0; r < r1; ++r) {
            for (int64_t c = c0; c < c1; ++c) {
                sink(r, c, tmp[(size_t) (r - r0) * (c1 - c0) + (c - c0)]);
            }
        }
    });
    (void) p;
}

static std::vector<int8_t> transpose_centered(const uint8_t * in, int64_t rows, int64_t cols, uint32_t p) {
    std::vector<int8_t> out((size_t) rows * cols);
    const uint32_t half = p / 2;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t v = in[r * cols + c];
            out[(size_t) c * rows + r] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
        }
    }
    return out;
}

static std::vector<int8_t> centered(const std::vector<uint8_t> & in, uint32_t p) {
    std::vector<int8_t> out(in.size());
    center_bytes(in.data(), out.data(), in.size(), p);
    return out;
}

// ---------------------------------------------------------------- plane solve

static void prepare_plane_slab(const job & jb, int t, int64_t l, const int8_t * el, plane_prep & pp,
                               uint8_t * d_plane, int64_t n_out_d) {
    const uint32_t p = PRIMES[t];
    const uint32_t half = p / 2;
    const uint32_t pbias = p * ((1u << 22) / p + 1u);
    const uint32_t pinv = 0xFFFFFFFFu / p + 1u;
    const int64_t m = jb.m, k = jb.k;
    const auto & a = jb.a[(size_t) t];
    int8_t ert[R * R], flt[R * R];
    for (int row = 0; row < R; ++row) {
        const uint8_t * er_row = &pp.nz.er[(size_t) row * k + l * R];
        const uint8_t * fl_row = &pp.nz.fl[(size_t) l * R * R + (size_t) row * R];
        for (int c = 0; c < R; ++c) {
            const uint8_t er = er_row[c], fl = fl_row[c];
            ert[(size_t) c * R + row] = (int8_t) (er > half ? (int) er - (int) p : (int) er);
            flt[(size_t) c * R + row] = (int8_t) (fl > half ? (int) fl - (int) p : (int) fl);
        }
    }
    int8_t stack_a1c[R * R];
    int32_t stack_tmp[R * R];
    std::vector<int8_t> heap_a1c;
    std::vector<int32_t> heap_tmp;
    int8_t * a1c = stack_a1c;
    int32_t * tmp = stack_tmp;
    if (m > R) {
        heap_a1c.resize((size_t) m * R);
        heap_tmp.resize((size_t) m * R);
        a1c = heap_a1c.data();
        tmp = heap_tmp.data();
    }
    gemm_i8_tn(el, R, ert, R, m, R, R, tmp, R);
    for (int64_t r = 0; r < m; ++r) {
        const size_t base_o = (size_t) r * k + l * R;
        const int32_t * tr = tmp + (size_t) r * R;
        int8_t * a1r = a1c + (size_t) r * R;
        if (d_plane && r < n_out_d) {
            uint8_t * dr = d_plane + base_o;
            for (int c = 0; c < R; ++c) {
                const uint8_t dv = mod_p_fast_i32(tr[c], p, pbias, pinv);
                dr[c] = dv;
                const uint32_t sv = (uint32_t) a[base_o + c] + (uint32_t) dv;
                const uint8_t v = (uint8_t) (sv >= p ? sv - p : sv);
                pp.a1[base_o + c] = v;
                a1r[c] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
            }
        } else {
            for (int c = 0; c < R; ++c) {
                const uint8_t v = mod_p_fast_i32((int32_t) a[base_o + c] + tr[c], p, pbias, pinv);
                pp.a1[base_o + c] = v;
                a1r[c] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
            }
        }
    }
    gemm_i8_tn(a1c, R, flt, R, m, R, R, tmp, R);
    for (int64_t r = 0; r < m; ++r) {
        const size_t base_o = (size_t) r * k + l * R;
        const int32_t * tr = tmp + (size_t) r * R;
        for (int c = 0; c < R; ++c) {
            pp.pl[base_o + c] = mod_p_fast_i32(tr[c], p, pbias, pinv);
        }
    }
}

plane_prep prepare_plane(const job & jb, const header & h, int t) {
    const uint32_t p = PRIMES[t];
    const int64_t m = jb.m, k = jb.k, n = jb.n;
    plane_prep pp;
    const double t0 = now_ms();
    pp.nz = sample_noise(h, t, m, k, n, p);
    pp.noise_ms = now_ms() - t0;

    pp.a1.resize((size_t) m * k);
    pp.pl.resize((size_t) m * k);
    const int64_t kt = k / R;
    auto el = centered(pp.nz.el, p);
    parallel_for(kt, [&](int64_t l) {
        prepare_plane_slab(jb, t, l, el.data(), pp, nullptr, 0);
    });
    return pp;
}

void prepare_planes_range(const job & jb, const header & h, int t_beg, int t_end, std::vector<plane_prep> & pps,
                          std::vector<std::vector<uint8_t>> * d_rows, int64_t n_out_d) {
    const int cnt = t_end - t_beg;
    if (cnt <= 0) return;
    const int64_t m = jb.m, k = jb.k, n = jb.n;
    const int64_t mb = row_tiles(m), kb = k / R, nb = n / R;
    if ((int) pps.size() < t_end) pps.resize((size_t) t_end);
    if (d_rows && (int) d_rows->size() < t_end) d_rows->resize((size_t) t_end);
    for (int t = t_beg; t < t_end; ++t) {
        auto & nz = pps[(size_t) t].nz;
        nz.el.resize((size_t) m * R);
        nz.er.resize((size_t) R * k);
        nz.fl.resize((size_t) k * R);
        nz.fr.resize((size_t) R * n);
        pps[(size_t) t].a1.resize((size_t) m * k);
        pps[(size_t) t].pl.resize((size_t) m * k);
        if (d_rows) (*d_rows)[(size_t) t].assign((size_t) m * k, 0);
    }
    const double t0 = now_ms();
    struct grp { int t; kind kd; int64_t first; int lanes; };
    std::vector<grp> groups;
    const std::pair<kind, int64_t> kinds[4] = {{EL, mb}, {ER, kb}, {FL, kb}, {FR, nb}};
    for (int t = t_beg; t < t_end; ++t) {
        for (const auto & kc : kinds) {
            for (int64_t q = 0; q < kc.second; q += 4) {
                groups.push_back({t, kc.first, q, (int) std::min<int64_t>(4, kc.second - q)});
            }
        }
    }
    parallel_for((int64_t) groups.size(), [&](int64_t gi) {
        const grp & g = groups[(size_t) gi];
        const uint32_t p = PRIMES[g.t];
        noise & nz = pps[(size_t) g.t].nz;
        auto place = [&](int64_t q, const uint8_t * b) {
            if (g.kd == EL) {
                memcpy(&nz.el[(size_t) q * R * R], b, (size_t) rows_in_tile(m, q) * R);
            } else if (g.kd == ER) {
                for (int row = 0; row < R; ++row) memcpy(&nz.er[(size_t) row * k + q * R], &b[(size_t) row * R], R);
            } else if (g.kd == FL) {
                memcpy(&nz.fl[(size_t) q * R * R], b, (size_t) R * R);
            } else {
                for (int row = 0; row < R; ++row) memcpy(&nz.fr[(size_t) row * n + q * R], &b[(size_t) row * R], R);
            }
        };
        uint8_t bufs[4 * R * R];
        uint8_t * outs[4] = {bufs, bufs + R * R, bufs + 2 * R * R, bufs + 3 * R * R};
        int idx[4];
        bool ok[4];
        for (int l = 0; l < 4; ++l) idx[l] = (int) (g.first + l);
        noise_blocks_first_attempt(h, g.t, g.kd, idx, g.lanes, p, outs, ok);
        for (int l = 0; l < g.lanes; ++l) {
            if (ok[l]) {
                place(g.first + l, outs[l]);
            } else {
                place(g.first + l, noise_block(h, g.t, g.kd, idx[l], p).data());
            }
        }
    });
    const double nms = now_ms() - t0;
    std::vector<std::vector<int8_t>> els((size_t) cnt);
    for (int i = 0; i < cnt; ++i) {
        const int t = t_beg + i;
        pps[(size_t) t].noise_ms = nms / cnt;
        els[(size_t) i] = centered(pps[(size_t) t].nz.el, PRIMES[t]);
    }
    parallel_for((int64_t) cnt * kb, [&](int64_t task) {
        const int i = (int) (task / kb);
        const int t = t_beg + i;
        const int64_t l = task % kb;
        uint8_t * dp = d_rows ? (*d_rows)[(size_t) t].data() : nullptr;
        prepare_plane_slab(jb, t, l, els[(size_t) i].data(), pps[(size_t) t], dp, n_out_d);
    });
}

void prepare_all_planes(const job & jb, const header & h, std::vector<plane_prep> & pps,
                        std::vector<std::vector<uint8_t>> * d_rows, int64_t n_out_d) {
    pps.clear();
    if (d_rows) d_rows->clear();
    prepare_planes_range(jb, h, 0, jb.n_planes, pps, d_rows, n_out_d);
}

// Few active rows: C = C' - (A' F_L) F_R - (A' - A) W with A' F_L = sum_l P_l, i.e. n_out (R N + K N) MACs instead of the
// R K N of E_R B' in the general path. Both paths compute A W mod p exactly.
static void denoise_plane_rows(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c) {
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k, n = jb.n, kt = k / R;
    const int64_t n_out4 = (n_out + 3) / 4 * 4;
    // U = [sum_l P_l | A' - A] (n_out4 x (R + K)), V^T = [F_R^T | W] (N x (R + K))
    const int64_t du = R + k;
    std::vector<int8_t> u((size_t) n_out4 * du, 0);
    for (int64_t r = 0; r < n_out; ++r) {
        for (int cc = 0; cc < R; ++cc) {
            uint32_t s = 0;
            for (int64_t l = 0; l < kt; ++l) s += pp.pl[(size_t) r * k + l * R + cc];
            const uint8_t v = (uint8_t) (s % p);
            u[(size_t) r * du + cc] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
        }
        for (int64_t q = 0; q < k; ++q) {
            const uint8_t v = mod_p((int64_t) pp.a1[(size_t) r * k + q] - jb.a[t][(size_t) r * k + q], p);
            u[(size_t) r * du + R + q] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
        }
    }
    auto frt = transpose_centered(pp.nz.fr.data(), R, n, p); // N x R
    c.assign((size_t) n_out * n, 0);
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int8_t> vt((size_t) R * du);
        for (int v = 0; v < R; ++v) {
            int8_t * row = &vt[(size_t) v * du];
            memcpy(row, &frt[(size_t) (j * R + v) * R], R);
            if (jb.w_i8) {
                memcpy(row + R, jb.w_i8 + (size_t) (j * R + v) * k, (size_t) k);
            } else {
                for (int64_t l = 0; l < kt; ++l) jb.w->decode_block(j * R + v, l, row + R + l * R);
            }
        }
        std::vector<int32_t> acc((size_t) n_out * R);
        gemm_i8_tn(u.data(), du, vt.data(), du, n_out, R, du, acc.data(), R);
        for (int64_t r = 0; r < n_out; ++r) {
            for (int v = 0; v < R; ++v) {
                const size_t o = (size_t) r * n + j * R + v;
                c[o] = mod_p((int64_t) c_prime[o] - acc[(size_t) r * R + v], p);
            }
        }
    });
}

void denoise_d_rows(const job & jb, const plane_prep & pp, int t, int64_t n_out, uint8_t * d) {
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k;
    for (int64_t q = 0; q < n_out * k; ++q) d[q] = mod_p((int64_t) pp.a1[(size_t) q] - jb.a[t][(size_t) q], p);
}

void denoise_planes_rows(const job & jb, const std::vector<plane_prep> & pps, const std::vector<std::vector<uint8_t>> & c_primes, int64_t n_out,
                         std::vector<std::vector<uint8_t>> & c, const std::vector<std::vector<uint8_t>> * dw_modp) {
    GGML_ASSERT(dw_modp != nullptr || jb.w_i8 != nullptr || jb.w != nullptr);
    const int np = (int) pps.size();
    const int64_t k = jb.k, n = jb.n, kt = k / R, rows = (int64_t) np * n_out;
    // D = A' - A of every plane, stacked: row t n_out + r is plane t, row r (centered mod p_t)
    std::vector<int8_t> d(dw_modp ? 0 : (size_t) rows * k);
    // S_t = sum_l P_l of every plane (n_out x R, centered)
    std::vector<int8_t> sp((size_t) rows * R);
    for (int t = 0; t < np; ++t) {
        const uint32_t p = PRIMES[t];
        const plane_prep & pp = pps[(size_t) t];
        for (int64_t r = 0; r < n_out; ++r) {
            if (!dw_modp) {
                int8_t * dr = &d[(size_t) (t * n_out + r) * k];
                for (int64_t q = 0; q < k; ++q) {
                    const uint8_t v = mod_p((int64_t) pp.a1[(size_t) r * k + q] - jb.a[t][(size_t) r * k + q], p);
                    dr[q] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
                }
            }
            for (int cc = 0; cc < R; ++cc) {
                uint32_t acc = 0;
                for (int64_t l = 0; l < kt; ++l) acc += pp.pl[(size_t) r * k + l * R + cc];
                const uint8_t v = (uint8_t) (acc % p);
                sp[(size_t) (t * n_out + r) * R + cc] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
            }
        }
    }
    std::vector<std::vector<int8_t>> frt((size_t) np);
    for (int t = 0; t < np; ++t) frt[(size_t) t] = transpose_centered(pps[(size_t) t].nz.fr.data(), R, n, PRIMES[t]); // N x R
    c.assign((size_t) np, std::vector<uint8_t>((size_t) n_out * n, 0));
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int32_t> dw((size_t) rows * R), pf((size_t) n_out * R);
        if (!dw_modp) {
            std::vector<int8_t> wtile;
            const int8_t * wptr = jb.w_i8 ? (jb.w_i8 + (size_t) j * R * k) : nullptr;
            if (!wptr) {
                wtile.resize((size_t) R * k);
                for (int v = 0; v < R; ++v) {
                    for (int64_t l = 0; l < kt; ++l) jb.w->decode_block(j * R + v, l, &wtile[(size_t) v * k + l * R]);
                }
                wptr = wtile.data();
            }
            gemm_i8_tn(d.data(), k, wptr, k, rows, R, k, dw.data(), R); // one pass over W for all planes
        }
        for (int t = 0; t < np; ++t) {
            const uint32_t p = PRIMES[t];
            gemm_i8_tn(&sp[(size_t) t * n_out * R], R, &frt[(size_t) t][(size_t) j * R * R], R, n_out, R, R, pf.data(), R);
            for (int64_t r = 0; r < n_out; ++r) {
                for (int v = 0; v < R; ++v) {
                    const size_t o = (size_t) r * n + j * R + v;
                    const int64_t dwv = dw_modp ? (int64_t) (*dw_modp)[(size_t) t][o] : (int64_t) dw[(size_t) (t * n_out + r) * R + v];
                    const int64_t corr = dwv + pf[(size_t) r * R + v];
                    c[(size_t) t][o] = mod_p((int64_t) c_primes[(size_t) t][o] - corr, p);
                }
            }
        }
    });
}

void denoise_plane(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c, denoise_path path) {
    if (path == denoise_path::rows || (path == denoise_path::automatic && (n_out + 3) / 4 * 4 < R)) {
        denoise_plane_rows(jb, t, pp, c_prime, n_out, c);
        return;
    }
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k, n = jb.n, kt = k / R;
    const auto & nz = pp.nz;

    auto flt = transpose_centered(nz.fl.data(), k, R, p); // R x K
    auto erc = centered(nz.er, p);                         // R x K

    // U = [A F_L | E_L] for the active rows
    const int64_t n_out4 = (n_out + 3) / 4 * 4;
    std::vector<int8_t> u((size_t) n_out4 * 2 * R, 0);
    {
        std::vector<int8_t> ac((size_t) n_out4 * k, 0);
        center_bytes(jb.a[t].data(), ac.data(), (size_t) n_out * k, p);
        std::vector<uint8_t> afl((size_t) n_out4 * R);
        gemm_modp(ac.data(), k, flt.data(), k, n_out4, R, k, p, [&](int64_t r, int64_t cc, int32_t v) { afl[(size_t) r * R + cc] = mod_p(v, p); });
        for (int64_t r = 0; r < n_out; ++r) {
            center_bytes(&afl[(size_t) r * R], &u[(size_t) r * 2 * R], R, p);
            center_bytes(&nz.el[(size_t) r * R], &u[(size_t) r * 2 * R + R], R, p);
        }
    }
    // G = E_R F_L (R x R), E_R B' = E_R B + G F_R (R x N)
    std::vector<uint8_t> g((size_t) R * R);
    gemm_modp(erc.data(), k, flt.data(), k, R, R, k, p, [&](int64_t r, int64_t cc, int32_t v) { g[(size_t) r * R + cc] = mod_p(v, p); });
    auto gc = centered(g, p);
    auto frt = transpose_centered(nz.fr.data(), R, n, p); // N x R
    std::vector<uint8_t> erb((size_t) R * n);
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int8_t> wrows;
        const int8_t * wj = nullptr;
        if (jb.w_i8) {
            wj = jb.w_i8 + (size_t) j * R * k;
        } else {
            wrows.resize((size_t) R * k);
            for (int v = 0; v < R; ++v) {
                for (int64_t l = 0; l < kt; ++l) {
                    jb.w->decode_block(j * R + v, l, &wrows[(size_t) v * k + l * R]);
                }
            }
            wj = wrows.data();
        }
        std::vector<int32_t> t1((size_t) R * R), t2((size_t) R * R);
        gemm_i8_tn(erc.data(), k, wj, k, R, R, k, t1.data(), R);
        gemm_i8_tn(gc.data(), R, &frt[(size_t) j * R * R], R, R, R, R, t2.data(), R);
        for (int r = 0; r < R; ++r) {
            for (int cc = 0; cc < R; ++cc) {
                erb[(size_t) r * n + j * R + cc] = mod_p((int64_t) t1[r * R + cc] + t2[r * R + cc], p);
            }
        }
    });
    // V^T = [F_R ; E_R B']^T  (N x 2R)
    std::vector<int8_t> vt((size_t) n * 2 * R);
    {
        auto erbt = transpose_centered(erb.data(), R, n, p);
        for (int64_t col = 0; col < n; ++col) {
            memcpy(&vt[(size_t) col * 2 * R], &frt[(size_t) col * R], R);
            memcpy(&vt[(size_t) col * 2 * R + R], &erbt[(size_t) col * R], R);
        }
    }
    c.assign((size_t) n_out * n, 0);
    gemm_modp(u.data(), 2 * R, vt.data(), 2 * R, n_out4, n, 2 * R, p, [&](int64_t r, int64_t cc, int32_t v) {
        if (r < n_out) {
            c[(size_t) r * n + cc] = mod_p((int64_t) c_prime[(size_t) r * n + cc] - v, p);
        }
    });
}

// Hash the sub-tiles of rows su SUB .. (su + 1) SUB for su < n_su (n_su = R / SUB except in a short last row tile).
static inline void hash_tile(const uint64_t mid[25], int t, int i, int l, int j, const uint8_t * tile, int n_su, uint64_t target, mine_stats & st) {
    uint8_t tail[TAIL_LEN];
    uint8_t sub[256];
    for (int su = 0; su < n_su; ++su) {
        for (int sv = 0; sv < R / SUB; ++sv) {
            for (int row = 0; row < SUB; ++row) {
                memcpy(sub + row * SUB, tile + (su * SUB + row) * R + sv * SUB, SUB);
            }
            pack_tail(t, i, l, j, su, sv, sub, tail);
            const uint64_t z = ticket_from_mid(mid, tail);
            st.subtiles++;
            st.winners += z < target;
            if (z < st.best) {
                st.best = z;
                st.bi = (uint16_t) i; st.bl = (uint16_t) l; st.bj = (uint16_t) j;
                st.su = (uint8_t) su; st.sv = (uint8_t) sv;
            }
        }
    }
}

void mine_plane_cpu(const job & jb, const header & h, int t, const plane_prep & pp, uint64_t target, transcript tm, bool do_hash, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st_out, std::vector<mine_stats> * per_tile) {
    const uint32_t p = PRIMES[t];
    const int64_t m = jb.m, k = jb.k, n = jb.n;
    const int64_t mt = row_tiles(m), kt = k / R, nt = n / R;

    // Acat[u][l] = [A'_c(u, slab l) | P_c(u, slab l)]
    std::vector<int8_t> acat((size_t) m * kt * 2 * R);
    parallel_for(m, [&](int64_t u) {
        for (int64_t l = 0; l < kt; ++l) {
            int8_t * dst = &acat[((size_t) u * kt + l) * 2 * R];
            center_bytes(&pp.a1[(size_t) u * k + l * R], dst, R, p);
            center_bytes(&pp.pl[(size_t) u * k + l * R], dst + R, R, p);
        }
    });
    auto frt = transpose_centered(pp.nz.fr.data(), R, n, p); // N x R

    uint64_t mid[25];
    h.ticket_midstate(mid);

    c_prime.assign((size_t) std::max<int64_t>(n_out, 1) * n, 0);
    std::vector<mine_stats> stats((size_t) nt * mt);
    parallel_for(nt * mt, [&](int64_t q) {
        const int64_t j = q / mt, i = q % mt;
        const int rows = (int) rows_in_tile(m, i);
        std::vector<int8_t> bcols((size_t) R * 2 * R);
        std::vector<int32_t> acc((size_t) R * R);
        std::vector<uint32_t> csum((size_t) R * R, 0);
        std::vector<uint8_t> tile((size_t) R * R);
        mine_stats st;
        for (int v = 0; v < R; ++v) {
            memcpy(&bcols[(size_t) v * 2 * R + R], &frt[(size_t) (j * R + v) * R], R);
        }
        for (int64_t l = 0; l < kt; ++l) {
            for (int v = 0; v < R; ++v) {
                if (jb.w_i8) {
                    memcpy(&bcols[(size_t) v * 2 * R], jb.w_i8 + (size_t) (j * R + v) * k + l * R, R);
                } else {
                    jb.w->decode_block(j * R + v, l, &bcols[(size_t) v * 2 * R]);
                }
            }
            gemm_i8_tn(&acat[((size_t) i * R * kt + l) * 2 * R], kt * 2 * R, bcols.data(), 2 * R, rows, R, 2 * R, acc.data(), R);
            if (tm == transcript::product_tile) {
                for (int e = 0; e < rows * R; ++e) {
                    tile[e] = mod_p(acc[e], p);
                    csum[e] += tile[e];
                }
            } else {
                for (int e = 0; e < rows * R; ++e) {
                    csum[e] = (csum[e] + mod_p(acc[e], p)) % p;
                    tile[e] = (uint8_t) csum[e];
                }
            }
            if (do_hash) {
                hash_tile(mid, t, (int) i, (int) l, (int) j, tile.data(), rows / SUB, target, st);
            }
        }
        for (int u = 0; u < rows; ++u) {
            const int64_t row = i * R + u;
            if (row >= n_out) {
                break;
            }
            for (int v = 0; v < R; ++v) {
                c_prime[(size_t) row * n + j * R + v] = (uint8_t) (csum[u * R + v] % p);
            }
        }
        stats[(size_t) (i * nt + j)] = st;
    });
    st_out = mine_stats();
    for (const auto & s : stats) {
        st_out.merge(s);
    }
    if (per_tile) {
        *per_tile = std::move(stats);
    }
}

plane_out solve_plane_cpu(const job & jb, const header & h, int t, uint64_t target, transcript tm, bool do_hash, int64_t n_out) {
    plane_out out;
    double t0 = now_ms();
    plane_prep pp = prepare_plane(jb, h, t);
    out.tm.prep_ms = now_ms() - t0;

    t0 = now_ms();
    std::vector<uint8_t> c_prime;
    mine_plane_cpu(jb, h, t, pp, target, tm, do_hash, n_out, c_prime, out.st);
    out.tm.mine_ms = now_ms() - t0;

    t0 = now_ms();
    denoise_plane(jb, t, pp, c_prime, n_out, out.c);
    out.tm.denoise_ms = now_ms() - t0;
    return out;
}

void cheater_operands(int64_t m, int64_t k, int64_t n, const header & h, int t, std::vector<uint8_t> & hstack, noise & nz) {
    const uint32_t p = PRIMES[t];
    const int64_t mt = row_tiles(m), kt = k / R;
    nz = sample_noise(h, t, m, k, n, p);
    auto erc = centered(nz.er, p);
    hstack.assign((size_t) m * k, 0);
    parallel_for(kt, [&](int64_t l) {
        std::vector<int8_t> erl((size_t) R * R);
        for (int r = 0; r < R; ++r) {
            memcpy(&erl[(size_t) r * R], &erc[(size_t) r * k + l * R], R);
        }
        auto flt = transpose_centered(&nz.fl[(size_t) l * R * R], R, R, p);
        std::vector<int32_t> tmp((size_t) R * R);
        gemm_i8_tn(erl.data(), R, flt.data(), R, R, R, R, tmp.data(), R);
        std::vector<uint8_t> g((size_t) R * R);
        for (int e = 0; e < R * R; ++e) {
            g[e] = mod_p(tmp[e], p);
        }
        auto gt = transpose_centered(g.data(), R, R, p);
        std::vector<int8_t> eli((size_t) R * R);
        for (int64_t i = 0; i < mt; ++i) {
            const int rows = (int) rows_in_tile(m, i);
            center_bytes(&nz.el[(size_t) i * R * R], eli.data(), (size_t) rows * R, p);
            gemm_i8_tn(eli.data(), R, gt.data(), R, rows, R, R, tmp.data(), R);
            for (int u = 0; u < rows; ++u) {
                for (int z = 0; z < R; ++z) {
                    hstack[(size_t) (i * R + u) * k + l * R + z] = mod_p(tmp[u * R + z], p);
                }
            }
        }
    });
}

mine_stats mine_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, const std::vector<uint8_t> & hstack, const noise & nz, uint64_t target) {
    const uint32_t p = PRIMES[t];
    const int64_t mt = row_tiles(m), kt = k / R, nt = n / R;
    auto frt = transpose_centered(nz.fr.data(), R, n, p);
    uint64_t mid[25];
    h.ticket_midstate(mid);
    std::vector<mine_stats> stats((size_t) mt * kt);
    parallel_for(mt * kt, [&](int64_t il) {
        const int64_t i = il / kt, l = il % kt;
        const int rows = (int) rows_in_tile(m, i);
        std::vector<int8_t> hil((size_t) R * R);
        for (int u = 0; u < rows; ++u) {
            center_bytes(&hstack[(size_t) (i * R + u) * k + l * R], &hil[(size_t) u * R], R, p);
        }
        std::vector<int32_t> acc((size_t) R * R);
        std::vector<uint8_t> tile((size_t) R * R);
        mine_stats st;
        for (int64_t j = 0; j < nt; ++j) {
            gemm_i8_tn(hil.data(), R, &frt[(size_t) j * R * R], R, rows, R, R, acc.data(), R);
            for (int e = 0; e < rows * R; ++e) {
                tile[e] = mod_p(acc[e], p);
            }
            hash_tile(mid, t, (int) i, (int) l, (int) j, tile.data(), rows / SUB, target, st);
        }
        stats[il] = st;
    });
    mine_stats out;
    for (const auto & s : stats) {
        out.merge(s);
    }
    return out;
}

mine_stats solve_plane_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, uint64_t target, double * ms) {
    const double t0 = now_ms();
    std::vector<uint8_t> hs;
    noise nz;
    cheater_operands(m, k, n, h, t, hs, nz);
    mine_stats out = mine_cheater_cpu(m, k, n, h, t, hs, nz, target);
    if (ms) {
        *ms = now_ms() - t0;
    }
    return out;
}

// ---------------------------------------------------------------- tile proof

static std::vector<uint32_t> noise_el_subrows(const header & h, int t, int i, int su, uint32_t p) {
    ts x(ds::NOISE);
    x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
    const uint8_t tk[2] = {(uint8_t) t, (uint8_t) EL};
    x.absorb(tk, 2).absorb_u32((uint32_t) i).absorb_u32(0);
    field_stream st = x.reader();
    for (int q = 0; q < su * SUB * R; ++q) {
        st.next_mod(p);
    }
    std::vector<uint32_t> out(SUB * R);
    for (auto & v : out) {
        v = st.next_mod(p);
    }
    return out;
}

static std::vector<uint32_t> noise_fr_subcols(const header & h, int t, int j, int sv, uint32_t p) {
    ts x(ds::NOISE);
    x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
    const uint8_t tk[2] = {(uint8_t) t, (uint8_t) FR};
    x.absorb(tk, 2).absorb_u32((uint32_t) j).absorb_u32(0);
    field_stream st = x.reader();
    std::vector<uint32_t> out(R * SUB);
    const int c0 = sv * SUB;
    for (int row = 0; row < R; ++row) {
        for (int q = 0; q < c0; ++q) {
            st.next_mod(p);
        }
        for (int v = 0; v < SUB; ++v) {
            out[row * SUB + v] = st.next_mod(p);
        }
        for (int q = c0 + SUB; q < R; ++q) {
            st.next_mod(p);
        }
    }
    return out;
}

static void noised_subtile_from_noise(const uint8_t * el, const uint8_t * er, const uint8_t * fl, const uint8_t * fr,
                                      uint32_t p, const uint8_t * a_strip, const uint8_t * b_strip, uint8_t m_sub[256]) {
    const uint32_t half = p / 2;
    const uint32_t pbias = p * ((1u << 22) / p + 1u);
    const uint32_t pinv = 0xFFFFFFFFu / p + 1u;
    int8_t elc[SUB * R], ert[R * R], flc[R * R], frt[SUB * R];
    center_bytes(el, elc, SUB * R, p);
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < R; ++c) {
            const uint8_t v = er[r * R + c];
            ert[c * R + r] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
        }
    }
    center_bytes(fl, flc, R * R, p);
    for (int r = 0; r < R; ++r) {
        for (int v = 0; v < SUB; ++v) {
            const uint8_t x = fr[r * SUB + v];
            frt[v * R + r] = (int8_t) (x > half ? (int) x - (int) p : (int) x);
        }
    }
    int32_t ta32[SUB * R], tb32[R * SUB];
    gemm_i8_tn(elc, R, ert, R, SUB, R, R, ta32, R);
    gemm_i8_tn(flc, R, frt, R, R, SUB, R, tb32, SUB);
    int8_t tac[SUB * R], tbt[SUB * R];
    for (int i = 0; i < SUB * R; ++i) {
        const uint8_t v = mod_p_fast_i32((int32_t) a_strip[i] + ta32[i], p, pbias, pinv);
        tac[i] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
    }
    for (int kk = 0; kk < R; ++kk) {
        for (int v = 0; v < SUB; ++v) {
            const uint8_t x = mod_p_fast_i32((int32_t) b_strip[kk * SUB + v] + tb32[kk * SUB + v], p, pbias, pinv);
            tbt[v * R + kk] = (int8_t) (x > half ? (int) x - (int) p : (int) x);
        }
    }
    int32_t m32[SUB * SUB];
    gemm_i8_tn(tac, R, tbt, R, SUB, SUB, R, m32, SUB);
    for (int i = 0; i < SUB * SUB; ++i) {
        m_sub[i] = mod_p_fast_i32(m32[i], p, pbias, pinv);
    }
}

static void noised_subtile(const header & h, int t, int i, int l, int j, int su, int sv, uint32_t p, const uint8_t * a_strip, const uint8_t * b_strip, uint8_t m_sub[256]) {
    std::vector<uint8_t> el(SUB * R), er, fl, fr(R * SUB);
    parallel_for(4, [&](int64_t q) {
        if (q == 0) {
            const auto v = noise_el_subrows(h, t, i, su, p);
            for (size_t idx = 0; idx < SUB * R; ++idx) el[idx] = (uint8_t) v[idx];
        } else if (q == 1) {
            er = noise_block(h, t, ER, l, p);
        } else if (q == 2) {
            fl = noise_block(h, t, FL, l, p);
        } else {
            const auto v = noise_fr_subcols(h, t, j, sv, p);
            for (size_t idx = 0; idx < R * SUB; ++idx) fr[idx] = (uint8_t) v[idx];
        }
    });
    noised_subtile_from_noise(el.data(), er.data(), fl.data(), fr.data(), p, a_strip, b_strip, m_sub);
}

tile_proof prove_tile(const job & jb, const header & h, int t, const mine_stats & st) {
    tile_proof pf;
    pf.t = (uint16_t) t; pf.i = st.bi; pf.l = st.bl; pf.j = st.bj; pf.su = st.su; pf.sv = st.sv;
    pf.a_strip.resize(SUB * R);
    pf.b_strip.resize(R * SUB);
    extract_a_strip(jb.a[t].data(), jb.k, pf.i, pf.l, pf.su, pf.a_strip.data());
    extract_w_strip(*jb.w, PRIMES[t], pf.l, pf.j, pf.sv, pf.b_strip.data());
    noised_subtile(h, t, pf.i, pf.l, pf.j, pf.su, pf.sv, PRIMES[t], pf.a_strip.data(), pf.b_strip.data(), pf.m_sub);
    pf.a_path = jb.tree.path(jb.leaf_idx_a(t, pf.i, pf.l, pf.su));
    pf.b_path = jb.tree.path(jb.leaf_idx_b(t, pf.l, pf.j, pf.sv));
    return pf;
}

tile_proof prove_tile_prepared(const job & jb, const header & h, int t, const plane_prep & pp, const mine_stats & st) {
    (void) h;
    tile_proof pf;
    pf.t = (uint16_t) t; pf.i = st.bi; pf.l = st.bl; pf.j = st.bj; pf.su = st.su; pf.sv = st.sv;
    pf.a_strip.resize(SUB * R);
    pf.b_strip.resize(R * SUB);
    extract_a_strip(jb.a[t].data(), jb.k, pf.i, pf.l, pf.su, pf.a_strip.data());
    extract_w_strip(*jb.w, PRIMES[t], pf.l, pf.j, pf.sv, pf.b_strip.data());
    uint8_t el[SUB * R], er[R * R], fl[R * R], fr[R * SUB];
    memcpy(el, &pp.nz.el[(size_t) (pf.i * R + pf.su * SUB) * R], SUB * R);
    for (int r = 0; r < R; ++r) {
        memcpy(er + r * R, &pp.nz.er[(size_t) r * jb.k + pf.l * R], R);
        memcpy(fr + r * SUB, &pp.nz.fr[(size_t) r * jb.n + pf.j * R + pf.sv * SUB], SUB);
    }
    memcpy(fl, &pp.nz.fl[(size_t) pf.l * R * R], R * R);
    noised_subtile_from_noise(el, er, fl, fr, PRIMES[t], pf.a_strip.data(), pf.b_strip.data(), pf.m_sub);
    pf.a_path = jb.tree.path(jb.leaf_idx_a(t, pf.i, pf.l, pf.su));
    pf.b_path = jb.tree.path(jb.leaf_idx_b(t, pf.l, pf.j, pf.sv));
    return pf;
}

bool verify_tile(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target) {
    if (m <= 0 || m % SUB != 0 || pf.t >= n_planes || pf.i >= row_tiles(m) || pf.l >= k / R || pf.j >= n / R ||
        pf.su >= strips_in_tile(m, pf.i) || pf.sv >= R / SUB) {
        return false;
    }
    if (pf.a_strip.size() != SUB * R || pf.b_strip.size() != R * SUB) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    for (int q = 0; q < 256; ++q) {
        if (pf.m_sub[q] >= p) {
            return false;
        }
    }
    for (uint8_t b : pf.a_strip) {
        if (b >= p) {
            return false;
        }
    }
    for (uint8_t b : pf.b_strip) {
        if (b >= p) {
            return false;
        }
    }
    if (single_ticket(h, pf.t, pf.i, pf.l, pf.j, pf.su, pf.sv, pf.m_sub) >= target) {
        return false;
    }
    const size_t strips_a = (size_t) (m / SUB) * (k / R);
    const size_t strips_b = (size_t) (k / R) * (n / SUB);
    const size_t idx_a = act_leaf_index(m, k, pf.t, pf.i, pf.l, pf.su);
    const size_t idx_b = n_planes * strips_a + pf.t * strips_b + ((size_t) pf.l * (n / R) + pf.j) * (R / SUB) + pf.sv;
    if (!merkle_verify(h.root, strip_leaf_hash('A', pf.t, pf.i, pf.l, pf.su, pf.a_strip.data(), pf.a_strip.size()), idx_a, pf.a_path) ||
        !merkle_verify(h.root, strip_leaf_hash('B', pf.t, pf.l, pf.j, pf.sv, pf.b_strip.data(), pf.b_strip.size()), idx_b, pf.b_path)) {
        return false;
    }
    uint8_t m_sub[256];
    noised_subtile(h, pf.t, pf.i, pf.l, pf.j, pf.su, pf.sv, p, pf.a_strip.data(), pf.b_strip.data(), m_sub);
    return memcmp(m_sub, pf.m_sub, 256) == 0;
}

static size_t weight_leaf_index(int64_t k, int64_t n, int t, int bl, int bj, int sv) {
    return (size_t) t * (size_t) ((k / R) * (n / SUB)) + ((size_t) bl * (n / R) + bj) * (R / SUB) + sv;
}

int rank_rect_mod_p(const uint8_t * m, int rows, int cols, uint32_t p) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (p <= 251) {
        const uint32_t mu = (uint32_t) ((1u << 16) / p);
        uint16_t stack_a[R * R];
        uint16_t stack_prow[R];
        std::vector<uint16_t> heap_a, heap_prow;
        uint16_t * a = stack_a;
        uint16_t * prow_buf = stack_prow;
        if ((size_t) rows * (size_t) cols > R * R) {
            heap_a.resize((size_t) rows * (size_t) cols);
            a = heap_a.data();
        }
        if (cols > R) {
            heap_prow.resize((size_t) cols);
            prow_buf = heap_prow.data();
        }
        for (size_t q = 0; q < (size_t) rows * (size_t) cols; ++q) {
            const uint32_t v = m[q];
            a[q] = (uint16_t) (v < p ? v : v % p);
        }
        int rank = 0;
        for (int col = 0; col < cols && rank < rows; ++col) {
            int piv = -1;
            for (int row = rank; row < rows; ++row) {
                if (a[(size_t) row * cols + col] != 0) {
                    piv = row;
                    break;
                }
            }
            if (piv < 0) {
                continue;
            }
            if (piv != rank) {
                for (int k = col; k < cols; ++k) {
                    std::swap(a[(size_t) piv * cols + k], a[(size_t) rank * cols + k]);
                }
            }
            const uint32_t pv = a[(size_t) rank * cols + col];
            const uint32_t inv = inv_mod_lut(pv, p);
            const int rem = cols - col - 1;
            if (rem > 0 && rank + 1 < rows) {
                memcpy(prow_buf, &a[(size_t) rank * cols + col + 1], (size_t) rem * sizeof(uint16_t));
                const uint16_t * __restrict prow = prow_buf;
                for (int row = rank + 1; row < rows; ++row) {
                    uint16_t * __restrict rr = &a[(size_t) row * cols];
                    const uint32_t v = rr[col];
                    if (v == 0) {
                        continue;
                    }
                    const uint32_t f = (p - v) * inv % p;
                    row_axpy_mod(rr + col + 1, prow, f, rem, p, mu);
                }
            }
            ++rank;
        }
        return rank;
    }
    std::vector<uint32_t> a((size_t) rows * cols);
    for (size_t q = 0; q < a.size(); ++q) {
        a[q] = m[q] % p;
    }
    int rank = 0;
    for (int col = 0; col < cols && rank < rows; ++col) {
        int piv = -1;
        for (int row = rank; row < rows; ++row) {
            if (a[(size_t) row * cols + col] != 0) {
                piv = row;
                break;
            }
        }
        if (piv < 0) {
            continue;
        }
        if (piv != rank) {
            for (int k = col; k < cols; ++k) {
                std::swap(a[(size_t) piv * cols + k], a[(size_t) rank * cols + k]);
            }
        }
        uint32_t inv = inv_mod_lut(a[(size_t) rank * cols + col], p);
        for (int row = rank + 1; row < rows; ++row) {
            const uint32_t v = a[(size_t) row * cols + col];
            if (v == 0) {
                continue;
            }
            const uint32_t c = v * inv % p;
            for (int k = col + 1; k < cols; ++k) {
                a[(size_t) row * cols + k] = (a[(size_t) row * cols + k] + (p - c) * a[(size_t) rank * cols + k]) % p;
            }
        }
        ++rank;
    }
    return rank;
}

int rank_mod_p(const uint8_t * m, int r, uint32_t p) {
    return rank_rect_mod_p(m, r, r, p);
}

bool block_admissible(const uint8_t * block, int r, uint32_t p) {
    if (r < 16 || (r & (r - 1)) != 0) {
        return false;
    }
    if (rank_mod_p(block, r, p) < r - RANK_SLACK) {
        return false;
    }
    const int sub = r / 4;
    const int off_min = (3 * sub) / 4;
    std::vector<uint8_t> sbuf((size_t) sub * sub);
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            if (a == b) {
                continue;
            }
            for (int row = 0; row < sub; ++row) {
                memcpy(&sbuf[(size_t) row * sub], &block[(size_t) (a * sub + row) * r + b * sub], (size_t) sub);
            }
            if (rank_mod_p(sbuf.data(), sub, p) < off_min) {
                return false;
            }
        }
    }
    // Multi-scale Van Loan-Pitsianis Kronecker rearrangement across all nontrivial factorizations r = d1 * d2.
    // Any rank-1 Kronecker product A_{d1} (x) B_{d2} (including Sylvester/Walsh-Hadamard H_128, B_64 (x) H_2,
    // B_32 (x) H_4, A_2 (x) B_64) has rearrangement rank <= 1 at its splitting.
    uint8_t kmat[64 * 64];
    for (int d1 = 2; d1 < r; d1 <<= 1) {
        const int d2 = r / d1;
        const int nr = d2 == 2 ? std::min(d1 * d1, 64) : std::min(d1 * d1, 16);
        const int nc = d1 == 2 ? std::min(d2 * d2, 64) : std::min(d2 * d2, 32);
        const int stride_r = (d1 * d1) / nr;
        const int stride_c = (d2 * d2) / nc;
        for (int s = 0; s < nr; ++s) {
            const int ir = s * stride_r + (s * 7) % stride_r;
            const int ba = ir / d1, bb = ir % d1;
            for (int t = 0; t < nc; ++t) {
                const int ic = t * stride_c + (t * 7) % stride_c;
                const int ua = ic / d2, ub = ic % d2;
                kmat[s * nc + t] = block[(size_t) (ba * d2 + ua) * r + (bb * d2 + ub)];
            }
        }
        const int min_dim = std::min(nr, nc);
        const int need_rk = min_dim <= 4 ? 3 : (min_dim * 3) / 4;
        if (rank_rect_mod_p(kmat, nr, nc, p) < need_rk) {
            return false;
        }
    }
    return true;
}

digest ptq1_block_leaf_hash(int64_t bl, int64_t bj, const uint8_t * blocks, const int8_t * q) {
    ts h(ds::LEAF);
    const uint8_t tag = 'P';
    h.absorb(&tag, 1).absorb_u32((uint32_t) bl).absorb_u32((uint32_t) bj);
    h.absorb(blocks, (size_t) R * PTQ1_BLOCK_BYTES);
    h.absorb(q, (size_t) R);
    return h.digest_out();
}

static void extract_ptq1_block(const tern_weight & w, int64_t bl, int64_t bj, std::vector<uint8_t> & blocks, std::vector<int8_t> & q) {
    const int64_t kt = w.k / R;
    blocks.resize((size_t) R * PTQ1_BLOCK_BYTES);
    q.resize((size_t) R);
    for (int c = 0; c < R; ++c) {
        const int64_t col = bj * R + c;
        const size_t idx = (size_t) (col * kt + bl);
        memcpy(&blocks[(size_t) c * PTQ1_BLOCK_BYTES], w.blocks + idx * PTQ1_BLOCK_BYTES, PTQ1_BLOCK_BYTES);
        q[c] = w.qs(col, bl);
    }
}

registered_ptq1_weight register_weight_ptq1(const tern_weight & w, merkle * tree) {
    const int64_t kt = w.k / R, nt = w.n / R;
    std::vector<digest> leaves((size_t) (kt * nt));
    parallel_for(kt * nt, [&](int64_t idx) {
        std::vector<uint8_t> blk;
        std::vector<int8_t> q;
        extract_ptq1_block(w, idx / nt, idx % nt, blk, q);
        leaves[(size_t) idx] = ptq1_block_leaf_hash(idx / nt, idx % nt, blk.data(), q.data());
    });
    merkle local;
    merkle & mt = tree ? *tree : local;
    mt.build(std::move(leaves));
    return {w.k, w.n, mt.root()};
}

ptq1_weight_opening open_weight_block_ptq1(const merkle & ptree, const tern_weight & w, const tile_proof & pf) {
    ptq1_weight_opening o;
    extract_ptq1_block(w, pf.l, pf.j, o.blocks, o.q);
    o.path = ptree.path((size_t) pf.l * (size_t) (w.n / R) + (size_t) pf.j);
    return o;
}

bool verify_tile_ptq1(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                      const registered_ptq1_weight & w, const ptq1_weight_opening & opening) {
    if (k != w.k || n != w.n || !verify_tile(h, m, k, n, n_planes, pf, target)) {
        return false;
    }
    if (opening.blocks.size() != (size_t) R * PTQ1_BLOCK_BYTES || opening.q.size() != (size_t) R) {
        return false;
    }
    const digest leaf = ptq1_block_leaf_hash(pf.l, pf.j, opening.blocks.data(), opening.q.data());
    if (!merkle_verify(w.root, leaf, (size_t) pf.l * (size_t) (n / R) + (size_t) pf.j, opening.path)) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    std::vector<uint8_t> block((size_t) R * R);
    int8_t tr[R];
    for (int col = 0; col < R; ++col) {
        ptq1_0_decode_trits(&opening.blocks[(size_t) col * PTQ1_BLOCK_BYTES], tr);
        const int sc = opening.q[col];
        for (int row = 0; row < R; ++row) {
            block[(size_t) row * R + col] = mod_p((int64_t) tr[row] * sc, p);
        }
    }
    for (int row = 0; row < R; ++row) {
        if (memcmp(&block[(size_t) row * R + pf.sv * SUB], &pf.b_strip[(size_t) row * SUB], SUB) != 0) {
            return false;
        }
    }
    return block_admissible(block.data(), R, p);
}

registered_weight register_weight(const tern_weight & w, int n_planes, merkle * tree) {
    merkle local;
    merkle & mt = tree ? *tree : local;
    mt.build(weight_leaves(w, n_planes));
    registered_weight rw;
    rw.k = w.k;
    rw.n = w.n;
    rw.n_planes = n_planes;
    rw.root = mt.root();
    return rw;
}

// The R x R block W_{l,j} (K-rows bl R.., N-columns bj R..) as residues mod p, row-major.
static void weight_block_mod_p(const tern_weight & w, uint32_t p, int64_t bl, int64_t bj, uint8_t * out) {
    int8_t col[R];
    for (int c = 0; c < R; ++c) {
        w.decode_block(bj * R + c, bl, col);
        for (int kk = 0; kk < R; ++kk) {
            out[(size_t) kk * R + c] = mod_p(col[kk], p);
        }
    }
}

int min_block_rank(const tern_weight & w, int n_planes) {
    const int64_t kt = w.k / R, nt = w.n / R;
    if (kt <= 0 || nt <= 0 || n_planes <= 0) {
        return 0;
    }
    std::vector<int> ranks((size_t) kt * nt * n_planes, R);
    parallel_for(kt * nt, [&](int64_t blk) {
        std::vector<uint8_t> m((size_t) R * R);
        for (int t = 0; t < n_planes; ++t) {
            weight_block_mod_p(w, PRIMES[t], blk / nt, blk % nt, m.data());
            ranks[(size_t) blk * n_planes + t] = rank_mod_p(m.data(), R, PRIMES[t]);
        }
    });
    return *std::min_element(ranks.begin(), ranks.end());
}

weight_opening open_weight_block(const merkle & wtree, const tern_weight & w, const tile_proof & pf) {
    weight_opening o;
    for (int s = 0; s < R / SUB; ++s) {
        std::vector<uint8_t> strip((size_t) R * SUB);
        extract_w_strip(w, PRIMES[pf.t], pf.l, pf.j, s, strip.data());
        o.strips.push_back(strip);
        o.paths.push_back(wtree.path(weight_leaf_index(w.k, w.n, pf.t, pf.l, pf.j, s)));
    }
    return o;
}

bool verify_tile_registered(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                            const registered_weight & w, const weight_opening & opening) {
    if (k != w.k || n != w.n || n_planes != w.n_planes || !verify_tile(h, m, k, n, n_planes, pf, target)) {
        return false;
    }
    const int subs = R / SUB;
    if ((int) opening.strips.size() != subs || (int) opening.paths.size() != subs || opening.strips[pf.sv] != pf.b_strip) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    std::vector<uint8_t> block((size_t) R * R);
    for (int s = 0; s < subs; ++s) {
        const std::vector<uint8_t> & strip = opening.strips[s];
        if (strip.size() != (size_t) R * SUB) {
            return false;
        }
        for (uint8_t b : strip) {
            if (b >= p) {
                return false;
            }
        }
        if (!merkle_verify(w.root, strip_leaf_hash('B', pf.t, pf.l, pf.j, s, strip.data(), strip.size()),
                           weight_leaf_index(k, n, pf.t, pf.l, pf.j, s), opening.paths[s])) {
            return false;
        }
        for (int row = 0; row < R; ++row) {
            memcpy(&block[(size_t) row * R + s * SUB], &strip[(size_t) row * SUB], SUB);
        }
    }
    return block_admissible(block.data(), R, p);
}

// ---------------------------------------------------------------- Freivalds settlement

static const uint64_t P61 = (1ULL << 61) - (1ULL << 54) + 1;
static const uint64_t M61 = (1ULL << 61) - 1;

static inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t q) { return (uint64_t) ((unsigned __int128) a * b % q); }
static inline uint64_t addmod(uint64_t a, uint64_t b, uint64_t q) { const uint64_t s = a + b; return s >= q ? s - q : s; }
static inline uint64_t submod(uint64_t a, uint64_t b, uint64_t q) { return a >= b ? a - b : a + q - b; }
static inline uint64_t from_i64(int64_t v, uint64_t q) { int64_t r = v % (int64_t) q; return (uint64_t) (r < 0 ? r + (int64_t) q : r); }
static inline uint64_t from_i128(__int128 v, uint64_t q) { __int128 r = v % (__int128) q; return (uint64_t) (r < 0 ? r + (__int128) q : r); }

uint64_t reduce_m61_u128(unsigned __int128 x) {
    const unsigned __int128 m = M61;
    unsigned __int128 y = (x & m) + (x >> 61);
    y = (y & m) + (y >> 61);
    const uint64_t z = (uint64_t) ((y & m) + (y >> 61));
    return z >= M61 ? z - M61 : z;
}

static size_t signed_width_bytes(uint64_t abs_max) {
    int bits = 1;
    uint64_t x = abs_max;
    while (x) {
        ++bits;
        x >>= 1;
    }
    return std::min<size_t>(8, (size_t) ((bits + 7) / 8));
}

digest signed_operand_digest(const int64_t * a, int64_t rows, int64_t cols, uint64_t abs_max) {
    const size_t total = (size_t) rows * (size_t) cols;
    const size_t width = signed_width_bytes(abs_max);
    constexpr size_t LEAF_ENTRIES = 1u << 16;
    const size_t n_leaves = (total + LEAF_ENTRIES - 1) / LEAF_ENTRIES;
    std::vector<digest> leaves(std::max<size_t>(n_leaves, 1));
    parallel_for((int64_t) n_leaves, [&](int64_t li) {
        const size_t beg = (size_t) li * LEAF_ENTRIES;
        const size_t end = std::min(total, beg + LEAF_ENTRIES);
        ts h(ds::FREIVALDS);
        const char * ltag = "dark-pouw/operand-leaf/v1";
        const uint8_t kind_tag = 'A';
        h.absorb(ltag, strlen(ltag)).absorb(&kind_tag, 1).absorb_u64((uint64_t) li);
        uint8_t buf[512 * 8 + 8];
        for (size_t pos = beg; pos < end; pos += 512) {
            const size_t cnt = std::min<size_t>(512, end - pos);
            for (size_t i = 0; i < cnt; ++i) {
                const uint64_t w64 = (uint64_t) a[pos + i];
                memcpy(buf + i * width, &w64, 8);
            }
            h.absorb(buf, cnt * width);
        }
        leaves[(size_t) li] = h.digest_out();
    });
    ts hr(ds::FREIVALDS);
    const char * rtag = "dark-pouw/operand/v1";
    const uint8_t hdr[2] = {'A', (uint8_t) width};
    hr.absorb(rtag, strlen(rtag)).absorb(hdr, 2).absorb_u64((uint64_t) rows).absorb_u64((uint64_t) cols);
    for (size_t i = 0; i < n_leaves; ++i) {
        hr.absorb(leaves[i].data(), 32);
    }
    return hr.digest_out();
}

weight_meta compute_weight_meta(const tern_weight & w) {
    const int64_t k = w.k, n = w.n, kt = k / R;
    std::vector<uint64_t> row_l1((size_t) n, 0);
    std::vector<digest> row_dig((size_t) n);
    parallel_for(n, [&](int64_t row) {
        ts h(ds::FREIVALDS);
        const char * ltag = "dark-pouw/weight-row/v2";
        h.absorb(ltag, strlen(ltag)).absorb_u64((uint64_t) row);
        int8_t vals[R];
        uint64_t l1 = 0;
        for (int64_t l = 0; l < kt; ++l) {
            w.decode_block(row, l, vals);
            for (int e = 0; e < R; ++e) {
                l1 += (uint64_t) std::abs((int) vals[e]);
            }
            h.absorb(vals, R);
        }
        row_l1[(size_t) row] = l1;
        row_dig[(size_t) row] = h.digest_out();
    });
    uint64_t l1_max = 1;
    ts hr(ds::FREIVALDS);
    const char * rtag = "dark-pouw/weight/v2";
    hr.absorb(rtag, strlen(rtag)).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n);
    for (int64_t r = 0; r < n; ++r) {
        l1_max = std::max(l1_max, row_l1[(size_t) r]);
        hr.absorb(row_dig[(size_t) r].data(), 32);
    }
    return {k, n, l1_max, hr.digest_out()};
}

uint64_t reduce_p61_u128(unsigned __int128 x) {
    // P61 = 2^61 - 2^54 + 1 -> 2^61 == 2^54 - 1 (mod P61)
    // Reduce until < 2^62 using shift-add, then at most 2 subtracts.
    const unsigned __int128 mask61 = ((unsigned __int128) 1 << 61) - 1;
    unsigned __int128 hi = x >> 61;
    unsigned __int128 lo = x & mask61;
    // First fold: hi < 2^67 -> hi * (2^54 - 1) < 2^121; split hi into hi2 (top) + hi1 (< 2^61)
    while (hi >= (1ULL << 7)) {
        const unsigned __int128 next = lo + (hi << 54) - hi;
        hi = next >> 61;
        lo = next & mask61;
    }
    uint64_t res = (uint64_t) lo + ((uint64_t) hi << 54) - (uint64_t) hi;
    if (res >= P61) res -= P61;
    if (res >= P61) res -= P61;
    return res;
}

static inline uint64_t mul_p61_small(uint64_t v, uint32_t qa) {
    const unsigned __int128 prod = (unsigned __int128) v * (uint64_t) qa;
    const uint64_t top = (uint64_t) (prod >> 61);
    const uint64_t low = (uint64_t) (prod & (((unsigned __int128) 1 << 61) - 1));
    uint64_t res = low + (top << 54) - top;
    if (res >= P61) res -= P61;
    if (res >= P61) res -= P61;
    return res;
}

static inline uint64_t mul_m61_small(uint64_t v, uint32_t qa) {
    const unsigned __int128 prod = (unsigned __int128) v * (uint64_t) qa;
    const uint64_t top = (uint64_t) (prod >> 61);
    const uint64_t low = (uint64_t) (prod & M61);
    uint64_t res = low + top;
    if (res >= M61) res -= M61;
    if (res >= M61) res -= M61;
    return res;
}

static inline uint64_t mod_m61_i128(__int128 v) {
    if (v >= 0) {
        return reduce_m61_u128((unsigned __int128) v);
    }
    const uint64_t r = reduce_m61_u128((unsigned __int128) (-v));
    return r == 0 ? 0 : M61 - r;
}

static inline uint64_t mod_p61_i128_fast(__int128 v) {
    if (v >= 0) {
        return reduce_p61_u128((unsigned __int128) v);
    }
    const uint64_t r = reduce_p61_u128((unsigned __int128) (-v));
    return r == 0 ? 0 : P61 - r;
}

static inline uint64_t from_i64_p61_fast(int64_t v) {
    if (v >= 0) {
        const uint64_t u = (uint64_t) v;
        return u < P61 ? u : u % P61;
    }
    const uint64_t u = (uint64_t) (-v);
    const uint64_t r = u < P61 ? u : u % P61;
    return r == 0 ? 0 : P61 - r;
}

static inline uint64_t from_i64_m61_fast(int64_t v) {
    if (v >= 0) {
        const uint64_t u = (uint64_t) v;
        return u < M61 ? u : reduce_m61_u128(u);
    }
    const uint64_t u = (uint64_t) (-v);
    const uint64_t r = u < M61 ? u : reduce_m61_u128(u);
    return r == 0 ? 0 : M61 - r;
}

// Single-pass W^T * v over P61 (and optionally M61 when vm != nullptr), pre-scaling v by |q| once per 128-trit block.
void weight_probe_products_cpu(const tern_weight & w, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m) {
    GGML_ASSERT(nprobe >= 1 && nprobe <= 3);
    const int64_t k = w.k, n = w.n, kt = k / R;
    const bool do_m61 = vm != nullptr;
    const int64_t band = 256;
    const int64_t nb = (n + band - 1) / band;
    std::vector<std::vector<uint64_t>> part_p((size_t) nb, std::vector<uint64_t>((size_t) k * (size_t) nprobe, 0));
    std::vector<std::vector<uint64_t>> part_m(do_m61 ? (size_t) nb : 0);
    if (do_m61) {
        for (int64_t b = 0; b < nb; ++b) part_m[(size_t) b].assign((size_t) k * (size_t) nprobe, 0);
    }
    parallel_for(nb, [&](int64_t b) {
        const int64_t r0 = b * band, r1 = std::min(n, r0 + band);
        auto & pp = part_p[(size_t) b];
        uint64_t * pm = do_m61 ? part_m[(size_t) b].data() : nullptr;
        int8_t trits[R];
        for (int64_t l = 0; l < kt; ++l) {
            for (int64_t rc = r0; rc < r1; rc += 64) {
                const int64_t re = std::min(r1, rc + 64);
                unsigned __int128 pos_p[R][3] = {}, neg_p[R][3] = {};
                unsigned __int128 pos_m[R][3] = {}, neg_m[R][3] = {};
                for (int64_t row = rc; row < re; ++row) {
                    const int qv = (int) w.qs(row, l);
                    if (qv == 0) continue;
                    const uint32_t qa = (uint32_t) (qv < 0 ? -qv : qv);
                    const bool neg_q = qv < 0;
                    ptq1_0_decode_trits(w.blocks + (size_t) (row * kt + l) * PTQ1_BLOCK_BYTES, trits);
                    const uint64_t * vpr = &vp[(size_t) row * (size_t) nprobe];
                    uint64_t vqp[3], vqm[3];
                    for (int s = 0; s < nprobe; ++s) vqp[s] = mul_p61_small(vpr[s], qa);
                    if (do_m61) {
                        const uint64_t * vmr = &vm[(size_t) row * (size_t) nprobe];
                        for (int s = 0; s < nprobe; ++s) vqm[s] = mul_m61_small(vmr[s], qa);
                        for (int e = 0; e < R; ++e) {
                            const int sv = neg_q ? -trits[e] : trits[e];
                            if (sv > 0) {
                                for (int s = 0; s < nprobe; ++s) {
                                    pos_p[e][s] += vqp[s];
                                    pos_m[e][s] += vqm[s];
                                }
                            } else if (sv < 0) {
                                for (int s = 0; s < nprobe; ++s) {
                                    neg_p[e][s] += vqp[s];
                                    neg_m[e][s] += vqm[s];
                                }
                            }
                        }
                    } else {
                        for (int e = 0; e < R; ++e) {
                            const int sv = neg_q ? -trits[e] : trits[e];
                            if (sv > 0) {
                                for (int s = 0; s < nprobe; ++s) pos_p[e][s] += vqp[s];
                            } else if (sv < 0) {
                                for (int s = 0; s < nprobe; ++s) neg_p[e][s] += vqp[s];
                            }
                        }
                    }
                }
                for (int e = 0; e < R; ++e) {
                    uint64_t * dp = &pp[(size_t) (l * R + e) * (size_t) nprobe];
                    for (int s = 0; s < nprobe; ++s) {
                        const uint64_t rp = submod(reduce_p61_u128(pos_p[e][s]), reduce_p61_u128(neg_p[e][s]), P61);
                        dp[s] = addmod(dp[s], rp, P61);
                    }
                    if (do_m61) {
                        uint64_t * dm = &pm[(size_t) (l * R + e) * (size_t) nprobe];
                        for (int s = 0; s < nprobe; ++s) {
                            const uint64_t rm = submod(reduce_m61_u128(pos_m[e][s]), reduce_m61_u128(neg_m[e][s]), M61);
                            dm[s] = addmod(dm[s], rm, M61);
                        }
                    }
                }
            }
        }
    });
    wv_p.assign((size_t) k * (size_t) nprobe, 0);
    wv_m.assign(do_m61 ? (size_t) k * (size_t) nprobe : 0, 0);
    for (int64_t b = 0; b < nb; ++b) {
        for (size_t i = 0; i < wv_p.size(); ++i) {
            wv_p[i] = addmod(wv_p[i], part_p[(size_t) b][i], P61);
        }
        if (do_m61) {
            for (size_t i = 0; i < wv_m.size(); ++i) {
                wv_m[i] = addmod(wv_m[i], part_m[(size_t) b][i], M61);
            }
        }
    }
}

static void weight_probe_products(const tern_weight & w, const uint64_t * vp, const uint64_t * vm,
                                  std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m) {
    weight_probe_products_cpu(w, 3, vp, vm, wv_p, wv_m);
}

bool settle_integer_gemm(const int64_t * a, int64_t m, int64_t k, const tern_weight & w, const int64_t * x, int64_t a_abs_max, const digest & ctx) {
    const int64_t n = w.n;
    GGML_ASSERT(w.k == k);
    if (m <= 0 || a_abs_max < 0 || (uint64_t) a_abs_max >= P61) {
        return false;
    }
    int64_t wmax = 1;
    for (int8_t q : w.q) {
        if (q == INT8_MIN) return false;
        wmax = std::max<int64_t>(wmax, std::abs((int) q));
    }
    const unsigned __int128 bound = (unsigned __int128) k * (uint64_t) std::max<int64_t>(a_abs_max, 1) * (uint64_t) wmax;
    if (2 * bound >= (unsigned __int128) P61 * M61) {
        return false;
    }
    for (int64_t q = 0; q < m * k; ++q) {
        if ((uint64_t) std::llabs(a[q]) > (uint64_t) a_abs_max) {
            return false;
        }
    }
    for (int64_t q = 0; q < m * n; ++q) {
        if ((unsigned __int128) std::llabs(x[q]) > bound) {
            return false;
        }
    }
    const digest a_dig = signed_operand_digest(a, m, k, (uint64_t) a_abs_max);
    const weight_meta wm = compute_weight_meta(w);
    ts h(ds::FREIVALDS);
    const char * tag = "dark-pouw/integer-gemm-settlement/v2";
    h.absorb(tag, strlen(tag)).absorb(ctx.data(), 32).absorb(a_dig.data(), 32).absorb(wm.w_digest.data(), 32);
    h.absorb_u64((uint64_t) m).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n).absorb_u64((uint64_t) a_abs_max);
    h.absorb(&bound, 16).absorb_u64(P61).absorb_u64(M61);
    for (int64_t q = 0; q < m * n; ++q) {
        const __int128 v = x[q];
        h.absorb(&v, 16);
    }
    field_stream rd = h.reader();
    constexpr int NPROBE = 3;
    std::vector<uint64_t> vp((size_t) n * NPROBE), vm((size_t) n * NPROBE);
    for (auto & e : vp) e = rd.next_below(P61);
    for (auto & e : vm) e = rd.next_below(M61);

    std::vector<uint64_t> wv_p, wv_m;
    weight_probe_products(w, vp.data(), vm.data(), wv_p, wv_m);
    std::atomic<bool> ok{true};
    parallel_for(m, [&](int64_t row) {
        uint64_t lp[NPROBE] = {}, rp[NPROBE] = {}, lm[NPROBE] = {}, rm[NPROBE] = {};
        for (int64_t c = 0; c < k; ++c) {
            const uint64_t ap = from_i64(a[row * k + c], P61);
            const uint64_t am = from_i64(a[row * k + c], M61);
            for (int s = 0; s < NPROBE; ++s) {
                lp[s] = addmod(lp[s], mulmod(ap, wv_p[(size_t) c * NPROBE + s], P61), P61);
                lm[s] = addmod(lm[s], reduce_m61_u128((unsigned __int128) am * wv_m[(size_t) c * NPROBE + s]), M61);
            }
        }
        for (int64_t c = 0; c < n; ++c) {
            const uint64_t xp = from_i64(x[row * n + c], P61);
            const uint64_t xm = from_i64(x[row * n + c], M61);
            for (int s = 0; s < NPROBE; ++s) {
                rp[s] = addmod(rp[s], mulmod(xp, vp[(size_t) c * NPROBE + s], P61), P61);
                rm[s] = addmod(rm[s], reduce_m61_u128((unsigned __int128) xm * vm[(size_t) c * NPROBE + s]), M61);
            }
        }
        for (int s = 0; s < NPROBE; ++s) {
            if (lp[s] != rp[s] || lm[s] != rm[s]) ok = false;
        }
    });
    return ok.load();
}

namespace {
struct crt_table {
    int np = 0;
    uint64_t q = 1, h = 0;
    uint64_t inv[9] = {};
    explicit crt_table(int n_planes) : np(n_planes) {
        for (int pl = 0; pl < np; ++pl) {
            const uint32_t pr = PRIMES[pl];
            const uint64_t pm = q % pr;
            uint64_t iv = 1;
            for (uint32_t e = pr - 2, b = (uint32_t) pm; e; e >>= 1, b = (uint32_t) ((uint64_t) b * b % pr)) {
                if (e & 1) iv = iv * b % pr;
            }
            inv[pl] = iv;
            q *= pr;
        }
        h = (q - 1) / 2;
    }
    uint64_t reconstruct_u64(const std::vector<std::vector<uint8_t>> & pl, size_t idx) const {
        uint64_t xv = pl[0][idx], P = PRIMES[0];
        for (int j = 1; j < np; ++j) {
            const uint32_t pr = PRIMES[j];
            const uint64_t diff = (pl[(size_t) j][idx] + pr - xv % pr) % pr;
            xv += (diff * inv[j] % pr) * P;
            P *= pr;
        }
        return xv;
    }
    int64_t reconstruct_centered(const std::vector<std::vector<uint8_t>> & pl, size_t idx) const {
        const uint64_t xv = reconstruct_u64(pl, idx);
        return xv > h ? (int64_t) xv - (int64_t) q : (int64_t) xv;
    }
};

// Decompose signed integer v into centered 7-bit int8 limbs in [-64, 64]: v = sum_m limbs[m] * 2^(7 m).
static int split_centered_7b(int64_t v, int n_limbs, int8_t * out) {
    for (int m = 0; m < n_limbs; ++m) {
        int64_t rem = v & 127;
        if (rem > 64) rem -= 128;
        out[m] = (int8_t) rem;
        v = (v - rem) / 128;
    }
    return (int) v;
}

static int limbs_7b_needed(uint64_t max_abs) {
    int m = 1;
    uint64_t cap = 64;
    while (cap < max_abs) {
        ++m;
        cap = (cap << 7) + 64;
    }
    return m;
}
} // namespace

void lift_ciphertext_prepare(const cmlwe_ct & ct, int n_planes, const tern_weight & w, uint64_t col_l1_max, lift_prep & out) {
    const int64_t t_tok = ct.t_tok, k = w.k;
    GGML_ASSERT(t_tok > 0 && k % 16 == 0);
    const crt_table crt(n_planes);
    const uint64_t Q = crt.q, H = crt.h;
    if (col_l1_max == 0) {
        int wmax = 1;
        for (int8_t qv : w.q) wmax = std::max(wmax, std::abs((int) qv));
        col_l1_max = (uint64_t) k * (uint64_t) wmax;
    }
    int S = 0;
    while (S < 40 && (((unsigned __int128) 1 << (S + 1)) * std::max<uint64_t>(col_l1_max, 1)) < H) {
        ++S;
    }
    const uint64_t max_bhi = S > 0 ? (H + (1ULL << (S - 1))) >> S : H;
    const int n_limbs = limbs_7b_needed(max_bhi);
    const int64_t rows = (int64_t) n_limbs * t_tok;
    out.shift = S;
    out.n_limbs = n_limbs;
    out.t_tok = t_tok;
    out.blimbs.assign((size_t) rows * (size_t) k, 0);
    const bool have_bq = ct.b_q.size() == (size_t) t_tok * (size_t) k;
    parallel_for(t_tok, [&](int64_t t) {
        int8_t dl[12];
        for (int64_t q = 0; q < k; ++q) {
            const size_t idx = (size_t) t * (size_t) k + (size_t) q;
            const int64_t bc = have_bq ? (ct.b_q[idx] > H ? (int64_t) ct.b_q[idx] - (int64_t) Q : (int64_t) ct.b_q[idx])
                                       : crt.reconstruct_centered(ct.b, idx);
            const int64_t half = S > 0 ? (1LL << (S - 1)) : 0;
            const int64_t bhi = S > 0 ? (bc >= 0 ? (bc + half) >> S : -((-bc + half) >> S)) : bc;
            split_centered_7b(bhi, n_limbs, dl);
            for (int m = 0; m < n_limbs; ++m) {
                out.blimbs[(size_t) (m * t_tok + t) * (size_t) k + (size_t) q] = dl[m];
            }
        }
    });
}

void lift_ciphertext_finish(const lift_prep & lp, int n_planes, int64_t n, const int32_t * acc,
                            const std::vector<std::vector<uint8_t>> & y_planes, std::vector<int32_t> & z_wrap) {
    const int64_t t_tok = lp.t_tok;
    const int n_limbs = lp.n_limbs, S = lp.shift;
    const crt_table crt(n_planes);
    const __int128 q128 = (__int128) crt.q;
    const __int128 hq = (__int128) (crt.q / 2);
    z_wrap.assign((size_t) t_tok * (size_t) n, 0);
    const int64_t chunk = 512;
    const int64_t nb = (n + chunk - 1) / chunk;
    parallel_for(t_tok * nb, [&](int64_t task) {
        const int64_t t = task / nb, b = task % nb;
        const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
        for (int64_t c = c0; c < c1; ++c) {
            __int128 yhi = 0;
            for (int m = n_limbs - 1; m >= 0; --m) {
                yhi = (yhi << 7) + acc[(size_t) (m * t_tok + t) * (size_t) n + (size_t) c];
            }
            const __int128 approx = yhi << S;
            const size_t o = (size_t) t * (size_t) n + (size_t) c;
            const int64_t yc = crt.reconstruct_centered(y_planes, o);
            const __int128 diff = approx - (__int128) yc;
            const __int128 zw = diff >= 0 ? (diff + hq) / q128 : -((-diff + hq) / q128);
            z_wrap[o] = (int32_t) zw;
        }
    });
}

void lift_ciphertext_quotient(const cmlwe_ct & ct, int n_planes, const tern_weight & w,
                              const std::vector<std::vector<uint8_t>> & y_planes, std::vector<int32_t> & z_wrap,
                              uint64_t col_l1_max) {
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n, kt = k / R;
    GGML_ASSERT(t_tok > 0 && k % 16 == 0 && (int) y_planes.size() >= n_planes);
    lift_prep lp;
    lift_ciphertext_prepare(ct, n_planes, w, col_l1_max, lp);
    const int64_t rows = (int64_t) lp.n_limbs * t_tok;
    std::vector<int32_t> acc_all((size_t) rows * (size_t) n, 0);
    const int64_t ntiles = (n + R - 1) / R;
    parallel_for(ntiles, [&](int64_t j) {
        const int64_t cols_here = std::min<int64_t>(R, n - j * R);
        const int64_t cols4 = (cols_here + 3) / 4 * 4;
        std::vector<int8_t> wtile((size_t) cols4 * k, 0);
        for (int64_t v = 0; v < cols_here; ++v) {
            for (int64_t l = 0; l < kt; ++l) {
                w.decode_block(j * R + v, l, &wtile[(size_t) v * k + l * R]);
            }
        }
        std::vector<int32_t> acc((size_t) rows * cols4, 0);
        gemm_i8_tn(lp.blimbs.data(), k, wtile.data(), k, rows, cols4, k, acc.data(), cols4);
        for (int64_t r = 0; r < rows; ++r) {
            memcpy(&acc_all[(size_t) r * (size_t) n + (size_t) j * R], &acc[(size_t) r * cols4], (size_t) cols_here * sizeof(int32_t));
        }
    });
    lift_ciphertext_finish(lp, n_planes, n, acc_all.data(), y_planes, z_wrap);
}

bool settle_ciphertext_gemm(const cmlwe_ct & ct, int n_planes, const tern_weight & w,
                            const std::vector<std::vector<uint8_t>> & y_planes, const int32_t * z_wrap,
                            const digest & root, settled_ct & out, const weight_meta * wm_in,
                            security_level sec, const probe_products_fn * probe_fn) {
    out = settled_ct{};
    if (n_planes < 1 || n_planes > 8 || ct.t_tok <= 0 || !z_wrap) {
        return false;
    }
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n;
    if ((int) ct.b.size() < n_planes || (int) y_planes.size() < n_planes) {
        return false;
    }
    for (int pl = 0; pl < n_planes; ++pl) {
        const uint32_t pr = PRIMES[pl];
        if (ct.b[(size_t) pl].size() < (size_t) t_tok * k || y_planes[(size_t) pl].size() < (size_t) t_tok * n) {
            return false;
        }
        for (size_t i = 0; i < (size_t) t_tok * k; ++i) {
            if (ct.b[(size_t) pl][i] >= pr) return false;
        }
        for (size_t i = 0; i < (size_t) t_tok * n; ++i) {
            if (y_planes[(size_t) pl][i] >= pr) return false;
        }
    }
    for (int8_t qv : w.q) {
        if (qv == INT8_MIN) return false;
    }
    const crt_table crt(n_planes);
    const uint64_t Q = crt.q, H = crt.h;
    const bool have_bq = ct.b_q.size() == (size_t) t_tok * k;

    std::vector<int64_t> bc((size_t) t_tok * k);
    std::vector<int64_t> yc((size_t) t_tok * n);
    std::atomic<bool> planes_ok{true};
    {
        const int64_t ck = 512, nck = (k + ck - 1) / ck;
        parallel_for(t_tok * nck, [&](int64_t task) {
            const int64_t t = task / nck, b = task % nck;
            const int64_t q0 = b * ck, q1 = std::min(k, q0 + ck);
            for (int64_t q = q0; q < q1; ++q) {
                const size_t idx = (size_t) t * k + q;
                const int64_t v = crt.reconstruct_centered(ct.b, idx);
                if (have_bq) {
                    const int64_t vq = ct.b_q[idx] > H ? (int64_t) ct.b_q[idx] - (int64_t) Q : (int64_t) ct.b_q[idx];
                    if (v != vq) planes_ok = false;
                }
                bc[idx] = v;
            }
        });
        const int64_t cn = 512, ncn = (n + cn - 1) / cn;
        parallel_for(t_tok * ncn, [&](int64_t task) {
            const int64_t t = task / ncn, b = task % ncn;
            const int64_t c0 = b * cn, c1 = std::min(n, c0 + cn);
            for (int64_t c = c0; c < c1; ++c) {
                const size_t idx = (size_t) t * n + c;
                yc[idx] = crt.reconstruct_centered(y_planes, idx);
            }
        });
    }
    if (!planes_ok.load()) {
        return false;
    }

    const weight_meta wm_local = (wm_in && wm_in->k == k && wm_in->n == n) ? *wm_in : compute_weight_meta(w);
    const uint64_t z_max = (uint64_t) (((unsigned __int128) H * (wm_local.col_l1_max + 1)) / Q + 1);
    const unsigned __int128 total_bound = (unsigned __int128) H * wm_local.col_l1_max + H + (unsigned __int128) Q * z_max;
    const bool is_80 = sec == security_level::everyday_80;
    const int nprobe = is_80 ? 2 : 3;
    // In everyday_80, skip M61 when 2 * total_bound < P61 (exact integer lift guaranteed mod P61 alone; 2^-121.9 soundness).
    const bool use_m61 = !(is_80 && 2 * total_bound < (unsigned __int128) P61);
    if (use_m61 && 2 * total_bound >= (unsigned __int128) P61 * M61) {
        return false;
    }
    for (size_t i = 0; i < (size_t) t_tok * n; ++i) {
        if ((uint64_t) std::llabs((long long) z_wrap[i]) > z_max) {
            return false;
        }
    }

    const digest a_dig = signed_operand_digest(bc.data(), t_tok, k, H);
    ts h(ds::FREIVALDS);
    const char * tag = is_80 ? "dark-pouw/ct-lift-settlement/v2-80" : "dark-pouw/ct-lift-settlement/v2";
    h.absorb(tag, strlen(tag)).absorb(root.data(), 32).absorb(a_dig.data(), 32).absorb(wm_local.w_digest.data(), 32);
    h.absorb_u64((uint64_t) t_tok).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n);
    h.absorb_u64(Q).absorb_u64(H).absorb_u64(z_max).absorb_u64(P61).absorb_u64(use_m61 ? M61 : 0ULL);
    uint8_t pair_buf[512 * 12];
    const size_t total_out = (size_t) t_tok * (size_t) n;
    for (size_t pos = 0; pos < total_out; pos += 512) {
        const size_t cnt = std::min<size_t>(512, total_out - pos);
        for (size_t i = 0; i < cnt; ++i) {
            memcpy(pair_buf + i * 12, &yc[pos + i], 8);
            memcpy(pair_buf + i * 12 + 8, &z_wrap[pos + i], 4);
        }
        h.absorb(pair_buf, cnt * 12);
    }
    field_stream rd = h.reader();
    std::vector<uint64_t> vp((size_t) n * (size_t) nprobe);
    std::vector<uint64_t> vm(use_m61 ? (size_t) n * (size_t) nprobe : 0);
    for (auto & e : vp) e = rd.next_below(P61);
    if (use_m61) {
        for (auto & e : vm) e = rd.next_below(M61);
    }

    std::vector<uint64_t> wv_p, wv_m;
    bool got_gpu = false;
    if (probe_fn && *probe_fn) {
        got_gpu = (*probe_fn)(nprobe, vp.data(), use_m61 ? vm.data() : nullptr, wv_p, wv_m);
    }
    if (!got_gpu) {
        weight_probe_products_cpu(w, nprobe, vp.data(), use_m61 ? vm.data() : nullptr, wv_p, wv_m);
    }
    std::atomic<bool> ok{true};
    parallel_for(t_tok, [&](int64_t row) {
        uint64_t lp[3] = {}, rp[3] = {}, lm[3] = {}, rm[3] = {};
        for (int64_t c = 0; c < k; ++c) {
            const uint64_t ap = from_i64_p61_fast(bc[(size_t) row * k + c]);
            for (int s = 0; s < nprobe; ++s) {
                lp[s] = addmod(lp[s], reduce_p61_u128((unsigned __int128) ap * wv_p[(size_t) c * (size_t) nprobe + (size_t) s]), P61);
            }
            if (use_m61) {
                const uint64_t am = from_i64_m61_fast(bc[(size_t) row * k + c]);
                for (int s = 0; s < nprobe; ++s) {
                    lm[s] = addmod(lm[s], reduce_m61_u128((unsigned __int128) am * wv_m[(size_t) c * (size_t) nprobe + (size_t) s]), M61);
                }
            }
        }
        for (int64_t c = 0; c < n; ++c) {
            const size_t idx = (size_t) row * n + c;
            const __int128 x_full = (__int128) yc[idx] + (__int128) Q * (__int128) z_wrap[idx];
            const uint64_t xp = mod_p61_i128_fast(x_full);
            for (int s = 0; s < nprobe; ++s) {
                rp[s] = addmod(rp[s], reduce_p61_u128((unsigned __int128) xp * vp[(size_t) c * (size_t) nprobe + (size_t) s]), P61);
            }
            if (use_m61) {
                const uint64_t xm = mod_m61_i128(x_full);
                for (int s = 0; s < nprobe; ++s) {
                    rm[s] = addmod(rm[s], reduce_m61_u128((unsigned __int128) xm * vm[(size_t) c * (size_t) nprobe + (size_t) s]), M61);
                }
            }
        }
        for (int s = 0; s < nprobe; ++s) {
            if (lp[s] != rp[s] || (use_m61 && lm[s] != rm[s])) ok = false;
        }
    });
    if (!ok.load()) {
        return false;
    }
    out.valid = true;
    out.t_tok = t_tok;
    out.k = k;
    out.n = n;
    out.q = Q;
    out.context = root;
    out.a_digest = a_dig;
    out.w_digest = wm_local.w_digest;
    out.y_c = std::move(yc);
    return true;
}

bool settle_ct_lift(const std::vector<std::vector<uint8_t>> & ct_b, const std::vector<std::vector<uint8_t>> & y_planes,
                    int n_planes, int64_t t_tok, const tern_weight & w, const digest & root) {
    if (n_planes < 1 || n_planes > 8 || t_tok <= 0 || (int) ct_b.size() < n_planes || (int) y_planes.size() < n_planes) {
        return false;
    }
    for (int pl = 0; pl < n_planes; ++pl) {
        const uint32_t pr = PRIMES[pl];
        if (ct_b[(size_t) pl].size() < (size_t) t_tok * w.k || y_planes[(size_t) pl].size() < (size_t) t_tok * w.n) {
            return false;
        }
        for (size_t i = 0; i < (size_t) t_tok * w.k; ++i) {
            if (ct_b[(size_t) pl][i] >= pr) return false;
        }
        for (size_t i = 0; i < (size_t) t_tok * w.n; ++i) {
            if (y_planes[(size_t) pl][i] >= pr) return false;
        }
    }
    cmlwe_ct tmp_ct;
    tmp_ct.t_tok = t_tok;
    tmp_ct.k = w.k;
    tmp_ct.b = ct_b;
    const weight_meta wm = compute_weight_meta(w);
    std::vector<int32_t> zw;
    lift_ciphertext_quotient(tmp_ct, n_planes, w, y_planes, zw, wm.col_l1_max);
    settled_ct sct;
    return settle_ciphertext_gemm(tmp_ct, n_planes, w, y_planes, zw.data(), root, sct, &wm);
}

void tern_weight_decode_all(const tern_weight & w, std::vector<int8_t> & out) {
    out.resize((size_t) w.n * w.k);
    const int64_t kt = w.k / R;
    parallel_for(w.n, [&](int64_t row) {
        for (int64_t l = 0; l < kt; ++l) {
            w.decode_block(row, l, &out[(size_t) row * w.k + l * R]);
        }
    });
}

int min_secure_d_lwe(int n_planes, security_level sec) {
    if (n_planes < 1 || n_planes > 9) {
        GGML_ABORT("dark-pouw: no Compact-MLWE dimension table entry for %d planes", n_planes);
    }
    return sec == security_level::everyday_80 ? CMLWE_D_LWE_80_BY_PLANES[n_planes] : CMLWE_D_LWE_BY_PLANES[n_planes];
}

std::string cmlwe_d_lwe_refusal(int d, int n_planes, security_level sec) {
    char buf[220];
    if (n_planes < 1 || n_planes > 9) {
        snprintf(buf, sizeof buf, "no Compact-MLWE dimension table entry for %d planes", n_planes);
        return buf;
    }
    const int need = sec == security_level::everyday_80 ? CMLWE_D_LWE_80_BY_PLANES[n_planes] : CMLWE_D_LWE_BY_PLANES[n_planes];
    if (d < need) {
        snprintf(buf, sizeof buf, "d_lwe = %d is below the %d-plane minimum %d (%d-bit core-SVP, one corrupt custodian)",
                 d, n_planes, need, (int) sec);
        return buf;
    }
    if (d % 16 != 0) {
        snprintf(buf, sizeof buf, "d_lwe = %d is not a multiple of 16", d);
        return buf;
    }
    return {};
}

namespace {
// 2-bit packed ternary lookup table: code 0->0, 1->+1, 2->-1, 3->0 (4 trits per byte).
struct trit_pack_lut {
    int8_t b4[256][4];
    trit_pack_lut() {
        static constexpr int8_t DEC[4] = {0, 1, -1, 0};
        for (int v = 0; v < 256; ++v) {
            b4[v][0] = DEC[(v >> 0) & 3];
            b4[v][1] = DEC[(v >> 2) & 3];
            b4[v][2] = DEC[(v >> 4) & 3];
            b4[v][3] = DEC[(v >> 6) & 3];
        }
    }
};
static const trit_pack_lut g_trit_pack;

inline uint8_t enc_trit_2b(int8_t v) { return v == 1 ? 1u : (v == -1 ? 2u : 0u); }

// Unpack rows [c0, c1) of S_p^T (K x d) from 2-bit packed st_packed[p] into int8 out[(c1 - c0) x d].
static void unpack_st_band(const uint8_t * packed, int64_t k, int d, int64_t c0, int64_t c1, int8_t * out) {
    const int d4 = d / 4;
    const int64_t ce = std::min(k, c1);
    for (int64_t c = c0; c < ce; ++c) {
        const uint8_t * src = packed + (size_t) c * (size_t) d4;
        int8_t * dst = out + (size_t) (c - c0) * (size_t) d;
        for (int g = 0; g < d4; ++g) {
            memcpy(dst + 4 * g, g_trit_pack.b4[src[g]], 4);
        }
    }
    if (ce < c1) {
        memset(out + (size_t) (ce - c0) * (size_t) d, 0, (size_t) (c1 - ce) * (size_t) d);
    }
}

// Unpack a row slab [dd0, dd0 + d_cnt) of S_p (d x K) from 2-bit packed st_packed[p] (K x d).
static void unpack_s_slab(const uint8_t * packed, int64_t k, int d, int dd0, int d_cnt, int8_t * out) {
    const int d4 = d / 4;
    const int g0 = dd0 / 4, g1 = (dd0 + d_cnt) / 4;
    GGML_ASSERT(dd0 % 4 == 0 && d_cnt % 4 == 0);
    parallel_for(d_cnt / 4, [&](int64_t gi) {
        const int g = g0 + (int) gi;
        int8_t * r0 = out + (size_t) (4 * gi + 0) * (size_t) k;
        int8_t * r1 = out + (size_t) (4 * gi + 1) * (size_t) k;
        int8_t * r2 = out + (size_t) (4 * gi + 2) * (size_t) k;
        int8_t * r3 = out + (size_t) (4 * gi + 3) * (size_t) k;
        for (int64_t c = 0; c < k; ++c) {
            const int8_t * q = g_trit_pack.b4[packed[(size_t) c * (size_t) d4 + (size_t) g]];
            r0[c] = q[0];
            r1[c] = q[1];
            r2[c] = q[2];
            r3[c] = q[3];
        }
    });
    (void) g1;
}
} // namespace

bool cmlwe_row_admissible(const cipher_params & cp, const int32_t * row, int64_t k) {
    uint64_t l2sq = 0, linf = 0;
    for (int64_t c = 0; c < k; ++c) {
        const int64_t v = row[c];
        const uint64_t av = (uint64_t) (v < 0 ? -v : v);
        if (av > 127) {
            return false;
        }
        linf = std::max(linf, av);
        l2sq += av * av;
    }
    if (cp.m_bias == 0 || cp.col_l2_max <= 0.0) {
        return true;
    }
    // Exact deterministic bounds: |X_t . W_j| <= min(||X_t||_inf * ||W_j||_1, ||X_t||_2 * ||W_j||_2).
    if (cp.col_l1_max > 0 && (unsigned __int128) linf * (unsigned __int128) cp.col_l1_max <= (unsigned __int128) cp.m_bias) {
        return true;
    }
    // Small 1e-12 IEEE-754 safety margin prevents rounding from admitting an out-of-window row.
    return std::sqrt((double) l2sq) * cp.col_l2_max <= (double) cp.m_bias * (1.0 - 1e-12);
}

bool cmlwe_keygen(cmlwe_key & key, int64_t k, int d, const cipher_params & cp, const digest & seed, security_level sec) {
    if (!cmlwe_d_lwe_refusal(d, cp.n_planes, sec).empty()) {
        key = cmlwe_key{};
        return false;
    }
    key.d = d;
    key.k = k;
    key.cp = cp;
    key.sec = sec;
    key.seed = seed;
    key.rows_used = 0;
    key.batches = 0;
    static std::atomic<uint64_t> g_key_gen{1};
    key.gen = g_key_gen.fetch_add(1);
    const int d4 = d / 4;
    for (int party = 0; party < 3; ++party) {
        auto & stp = key.st_packed[party];
        stp.assign((size_t) k * (size_t) d4, 0);
        parallel_for(d4, [&](int64_t g) {
            field_stream fs[4];
            for (int lane = 0; lane < 4; ++lane) {
                ts h(ds::KEYGEN);
                const char * tag = "compact_mlwe_sk";
                h.absorb(seed.data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) party).absorb_u32((uint32_t) (4 * g + lane));
                fs[lane] = h.reader();
            }
            for (int64_t col = 0; col < k; ++col) {
                uint8_t byte = 0;
                for (int lane = 0; lane < 4; ++lane) {
                    const uint32_t v = fs[lane].next_mod(6);
                    const int8_t sv = v == 0 ? -1 : (v == 1 ? 1 : 0);
                    byte |= (uint8_t) (enc_trit_2b(sv) << (2 * lane));
                }
                stp[(size_t) col * (size_t) d4 + (size_t) g] = byte;
            }
        });
    }
    return true;
}

void cmlwe_keygen_party(int party, int64_t k, int d, const cipher_params & cp, const digest & seed, security_level sec,
                        uint64_t gen, std::vector<uint8_t> & st_packed) {
    GGML_ASSERT(party >= 0 && party < 3 && cmlwe_d_lwe_refusal(d, cp.n_planes, sec).empty());
    const int d4 = d / 4;
    st_packed.assign((size_t) k * (size_t) d4, 0);
    parallel_for(d4, [&](int64_t g) {
        field_stream fs[4];
        for (int lane = 0; lane < 4; ++lane) {
            ts h(ds::KEYGEN);
            const char * tag = "compact_mlwe_sk";
            h.absorb(seed.data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) party).absorb_u32((uint32_t) (4 * g + lane));
            fs[lane] = h.reader();
        }
        for (int64_t col = 0; col < k; ++col) {
            uint8_t byte = 0;
            for (int lane = 0; lane < 4; ++lane) {
                const uint32_t v = fs[lane].next_mod(6);
                const int8_t sv = v == 0 ? -1 : (v == 1 ? 1 : 0);
                byte |= (uint8_t) (enc_trit_2b(sv) << (2 * lane));
            }
            st_packed[(size_t) col * (size_t) d4 + (size_t) g] = byte;
        }
    });
    (void) gen;
}

static void expand_a_rows(const digest & seed_a, uint64_t batch, int64_t t_tok, int d, uint64_t Q, std::vector<uint64_t> & a);

void cmlwe_party_as_mod_q(const std::vector<uint8_t> & st_packed, int64_t k, int d, const cipher_params & cp,
                          const digest & seed_a, uint64_t batch, int64_t t_tok, std::vector<uint64_t> & out) {
    GGML_ASSERT(t_tok > 0 && (int64_t) st_packed.size() == k * (d / 4));
    std::vector<uint64_t> a;
    expand_a_rows(seed_a, batch, t_tok, d, cp.q, a);
    const uint64_t Q = cp.q, H = (Q - 1) / 2;
    // Center A into [-H, H] to minimize 7-bit limb count (same limbs as cmlwe_prepare_encrypt)
    const int n_limbs = limbs_7b_needed(H);
    const int64_t rows = (int64_t) n_limbs * t_tok;
    std::vector<int8_t> alimbs((size_t) rows * (size_t) d, 0);
    parallel_for(t_tok, [&](int64_t t) {
        int8_t dl[12];
        for (int q = 0; q < d; ++q) {
            const uint64_t av = a[(size_t) t * (size_t) d + (size_t) q];
            const int64_t ac = av > H ? (int64_t) av - (int64_t) Q : (int64_t) av;
            split_centered_7b(ac, n_limbs, dl);
            for (int m = 0; m < n_limbs; ++m) {
                alimbs[(size_t) (m * t_tok + t) * (size_t) d + (size_t) q] = dl[m];
            }
        }
    });
    out.assign((size_t) t_tok * (size_t) k, 0);
    const int64_t cband = 256;
    const int64_t ncb = (k + cband - 1) / cband;
    const bool fits_i64 = Q < (1ULL << 50) && (unsigned __int128) d * (unsigned __int128) H < ((unsigned __int128) 1 << 62);
    parallel_for(ncb, [&](int64_t cb) {
        const int64_t c0 = cb * cband, c1 = std::min(k, c0 + cband);
        const int64_t width = c1 - c0;
        std::vector<int8_t> st_band((size_t) width * (size_t) d);
        unpack_st_band(st_packed.data(), k, d, c0, c1, st_band.data());
        std::vector<int32_t> tmp((size_t) rows * (size_t) width);
        gemm_i8_tn(alimbs.data(), d, st_band.data(), d, rows, width, d, tmp.data(), width);
        if (fits_i64) {
            const int64_t qs = (int64_t) Q;
            for (int64_t t = 0; t < t_tok; ++t) {
                uint64_t * dst = &out[(size_t) t * (size_t) k + (size_t) c0];
                for (int64_t c = 0; c < c1 - c0; ++c) {
                    int64_t acc = 0;
                    for (int m = n_limbs - 1; m >= 0; --m) {
                        acc = (acc << 7) + tmp[(size_t) (m * t_tok + t) * (size_t) width + (size_t) c];
                    }
                    int64_t rem = acc % qs;
                    if (rem < 0) rem += qs;
                    dst[c] = (uint64_t) rem;
                }
            }
        } else {
            for (int64_t t = 0; t < t_tok; ++t) {
                uint64_t * dst = &out[(size_t) t * (size_t) k + (size_t) c0];
                for (int64_t c = 0; c < c1 - c0; ++c) {
                    __int128 acc = 0;
                    for (int m = n_limbs - 1; m >= 0; --m) {
                        acc = (acc << 7) + tmp[(size_t) (m * t_tok + t) * (size_t) width + (size_t) c];
                    }
                    __int128 rem = acc % (__int128) Q;
                    if (rem < 0) rem += (__int128) Q;
                    dst[c] = (uint64_t) rem;
                }
            }
        }
    });
}

void cmlwe_hints::pack_i16() {
    if (compact) {
        return;
    }
    for (int p = 0; p < 3; ++p) {
        const size_t len = u[p].size();
        GGML_ASSERT(len <= UINT32_MAX);
        u16[p].resize(len);
        overflow[p].clear();
        const int32_t * src = u[p].data();
        int16_t * dst = u16[p].data();
        for (size_t i = 0; i < len; ++i) {
            const int32_t v = src[i];
            if (v >= -32767 && v <= 32767) {
                dst[i] = (int16_t) v;
            } else {
                dst[i] = 0;
                overflow[p].emplace_back((uint32_t) i, v);
            }
        }
        std::vector<int32_t>().swap(u[p]);
    }
    compact = true;
}

size_t cmlwe_hints::bytes() const {
    if (compact) {
        size_t b = 0;
        for (int p = 0; p < 3; ++p) {
            b += u16[p].size() * sizeof(int16_t) + overflow[p].size() * sizeof(std::pair<uint32_t, int32_t>);
        }
        return b;
    }
    return (u[0].size() + u[1].size() + u[2].size()) * sizeof(int32_t);
}

void cmlwe_precompute_hints(const cmlwe_key & key, const tern_weight & w, cmlwe_hints & hints,
                            bool pack_i16, const hint_gemm_fn * gpu_gemm) {
    GGML_ASSERT(key.k == w.k && key.d > 0 && key.d % 16 == 0 && w.k % 16 == 0);
    const int d = key.d;
    const int64_t k = w.k, n = w.n, kt = k / R;
    const size_t len = (size_t) n * (size_t) d;
    if (pack_i16) {
        GGML_ASSERT(len <= UINT32_MAX);
    }
    const weight_meta wm = compute_weight_meta(w);
    hints.key_gen = key.gen;
    hints.d = d;
    hints.k = k;
    hints.n = n;
    hints.col_l1_max = wm.col_l1_max;
    hints.w_digest = wm.w_digest;
    hints.compact = pack_i16;
    for (int p = 0; p < 3; ++p) {
        hints.u[p].clear();
        hints.u16[p].clear();
        hints.overflow[p].clear();
        if (pack_i16) {
            hints.u16[p].assign(len, 0);
        } else {
            hints.u[p].assign(len, 0);
        }
    }

    // GPU-native hint precomputation: batch rows of S_p in d_chunk slabs capped at <= 64 MiB output.
    if (gpu_gemm && *gpu_gemm) {
        const int64_t max_rows = std::max<int64_t>(16, (64LL * 1024 * 1024) / (std::max<int64_t>(n, 1) * (int64_t) sizeof(int32_t)));
        int d_chunk = (int) std::min<int64_t>(d, std::min<int64_t>(256, (max_rows / 16) * 16));
        if (d_chunk < 16) d_chunk = 16;
        std::vector<int8_t> s_slab((size_t) d_chunk * (size_t) k);
        std::vector<int32_t> slab_out;
        bool gpu_ok = true;
        for (int p = 0; p < 3 && gpu_ok; ++p) {
            for (int dd0 = 0; dd0 < d && gpu_ok; dd0 += d_chunk) {
                const int d_cnt = std::min(d_chunk, d - dd0);
                unpack_s_slab(key.st_packed[p].data(), k, d, dd0, d_cnt, s_slab.data());
                if (!(*gpu_gemm)(s_slab.data(), d_cnt, slab_out) || slab_out.size() != (size_t) d_cnt * (size_t) n) {
                    gpu_ok = false;
                    break;
                }
                if (pack_i16) {
                    std::mutex ov_mu;
                    const int64_t cchunk = 256;
                    const int64_t nb = (n + cchunk - 1) / cchunk;
                    parallel_for(nb, [&](int64_t bi) {
                        const int64_t c0 = bi * cchunk, c1 = std::min(n, c0 + cchunk);
                        std::vector<std::pair<uint32_t, int32_t>> local_ov;
                        for (int64_t col = c0; col < c1; ++col) {
                            int16_t * dst = &hints.u16[p][(size_t) col * (size_t) d + (size_t) dd0];
                            for (int r = 0; r < d_cnt; ++r) {
                                const int32_t v = slab_out[(size_t) r * (size_t) n + (size_t) col];
                                if (v >= -32767 && v <= 32767) {
                                    dst[r] = (int16_t) v;
                                } else {
                                    dst[r] = 0;
                                    local_ov.emplace_back((uint32_t) ((size_t) col * (size_t) d + (size_t) (dd0 + r)), v);
                                }
                            }
                        }
                        if (!local_ov.empty()) {
                            std::lock_guard<std::mutex> lk(ov_mu);
                            hints.overflow[p].insert(hints.overflow[p].end(), local_ov.begin(), local_ov.end());
                        }
                    });
                } else {
                    const int64_t cchunk = 256;
                    const int64_t nb = (n + cchunk - 1) / cchunk;
                    parallel_for(nb, [&](int64_t bi) {
                        const int64_t c0 = bi * cchunk, c1 = std::min(n, c0 + cchunk);
                        for (int64_t col = c0; col < c1; ++col) {
                            int32_t * dst = &hints.u[p][(size_t) col * (size_t) d + (size_t) dd0];
                            for (int r = 0; r < d_cnt; ++r) {
                                dst[r] = slab_out[(size_t) r * (size_t) n + (size_t) col];
                            }
                        }
                    });
                }
            }
            if (gpu_ok && pack_i16 && !hints.overflow[p].empty()) {
                std::sort(hints.overflow[p].begin(), hints.overflow[p].end(),
                          [](const auto & a, const auto & b) { return a.first < b.first; });
            }
        }
        if (gpu_ok) {
            return;
        }
        // Reset before CPU fallback if GPU failed.
        for (int p = 0; p < 3; ++p) {
            hints.overflow[p].clear();
            if (pack_i16) hints.u16[p].assign(len, 0);
            else hints.u[p].assign(len, 0);
        }
    }

    // CPU fallback: unpack [S_0 ; S_1 ; S_2] ((3 * d) x K) so each 128-row PTQ1_0 tile is decoded once across all 3 custodians.
    std::vector<int8_t> s_all((size_t) 3 * (size_t) d * (size_t) k);
    for (int p = 0; p < 3; ++p) {
        unpack_s_slab(key.st_packed[p].data(), k, d, 0, d, &s_all[(size_t) p * (size_t) d * (size_t) k]);
    }
    const int64_t ntiles = (n + R - 1) / R;
    std::array<std::mutex, 3> ov_mu;
    parallel_for(ntiles, [&](int64_t j) {
        const int64_t cols_here = std::min<int64_t>(R, n - j * R);
        const int64_t cols4 = (cols_here + 3) / 4 * 4;
        std::vector<int8_t> wtile((size_t) cols4 * (size_t) k, 0);
        for (int64_t v = 0; v < cols_here; ++v) {
            for (int64_t l = 0; l < kt; ++l) {
                w.decode_block(j * R + v, l, &wtile[(size_t) v * (size_t) k + (size_t) l * R]);
            }
        }
        std::vector<int32_t> tile_out((size_t) 3 * (size_t) d * (size_t) cols4);
        gemm_i8_tn(s_all.data(), k, wtile.data(), k, 3 * d, cols4, k, tile_out.data(), cols4);
        for (int p = 0; p < 3; ++p) {
            if (pack_i16) {
                std::vector<std::pair<uint32_t, int32_t>> local_ov;
                int16_t * dst_p = hints.u16[p].data();
                for (int64_t v = 0; v < cols_here; ++v) {
                    const size_t row_off = (size_t) (j * R + v) * (size_t) d;
                    int16_t * col_dst = &dst_p[row_off];
                    const int32_t * src_p = &tile_out[(size_t) p * (size_t) d * (size_t) cols4 + (size_t) v];
                    for (int dd = 0; dd < d; ++dd) {
                        const int32_t val = src_p[(size_t) dd * (size_t) cols4];
                        if (val >= -32767 && val <= 32767) {
                            col_dst[dd] = (int16_t) val;
                        } else {
                            col_dst[dd] = 0;
                            local_ov.emplace_back((uint32_t) (row_off + (size_t) dd), val);
                        }
                    }
                }
                if (!local_ov.empty()) {
                    std::lock_guard<std::mutex> lk(ov_mu[p]);
                    hints.overflow[p].insert(hints.overflow[p].end(), local_ov.begin(), local_ov.end());
                }
            } else {
                int32_t * dst_p = hints.u[p].data();
                for (int64_t v = 0; v < cols_here; ++v) {
                    int32_t * col_dst = &dst_p[(size_t) (j * R + v) * (size_t) d];
                    const int32_t * src_p = &tile_out[(size_t) p * (size_t) d * (size_t) cols4 + (size_t) v];
                    for (int dd = 0; dd < d; ++dd) {
                        col_dst[dd] = src_p[(size_t) dd * (size_t) cols4];
                    }
                }
            }
        }
    });
    if (pack_i16) {
        for (int p = 0; p < 3; ++p) {
            if (!hints.overflow[p].empty()) {
                std::sort(hints.overflow[p].begin(), hints.overflow[p].end(),
                          [](const auto & a, const auto & b) { return a.first < b.first; });
            }
        }
    }
}

void cmlwe_expand_a_public(const digest & seed_a, uint64_t batch, int64_t t_tok, int d, uint64_t q,
                           std::vector<uint64_t> & a) {
    expand_a_rows(seed_a, batch, t_tok, d, q, a);
}

static void expand_a_rows(const digest & seed_a, uint64_t batch, int64_t t_tok, int d, uint64_t Q, std::vector<uint64_t> & a) {
    a.resize((size_t) t_tok * d);
    parallel_for(t_tok, [&](int64_t t) {
        ts h(ds::KEYGEN);
        const char * tag = "compact_mlwe_a";
        h.absorb(seed_a.data(), 32).absorb(tag, strlen(tag)).absorb_u64(batch).absorb_u32((uint32_t) t);
        field_stream fs = h.reader();
        for (int q = 0; q < d; ++q) {
            a[(size_t) t * d + q] = fs.next_below(Q);
        }
    });
}

bool cmlwe_prepare_encrypt(cmlwe_key & key, int64_t t_tok, const digest & seed_a, cmlwe_enc_prep & prep) {
    if (t_tok <= 0 || key.rows_used + (uint64_t) t_tok > CMLWE_SAMPLE_CAP || !cmlwe_d_lwe_refusal(key.d, key.cp.n_planes, key.sec).empty()) {
        prep = cmlwe_enc_prep{};
        return false;
    }
    key.rows_used += (uint64_t) t_tok;
    prep.t_tok = t_tok;
    prep.k = key.k;
    prep.d = key.d;
    prep.key_gen = key.gen;
    prep.cp = key.cp;
    prep.sec = key.sec;
    prep.seed_a = seed_a;
    prep.batch = key.batches++;

    const int64_t k = key.k;
    const int d = key.d;
    const uint64_t Q = key.cp.q;
    const uint64_t H = (Q - 1) / 2;
    expand_a_rows(seed_a, prep.batch, t_tok, d, Q, prep.a);

    // Center A into [-H, H] to minimize 7-bit limb count (5 limbs for Q4, 6 for Q5, 7 for Q6).
    const int n_limbs = limbs_7b_needed(H);
    const int64_t rows = (int64_t) n_limbs * t_tok;
    std::vector<int8_t> alimbs((size_t) rows * (size_t) d, 0);
    parallel_for(t_tok, [&](int64_t t) {
        int8_t dl[12];
        for (int q = 0; q < d; ++q) {
            const uint64_t av = prep.a[(size_t) t * (size_t) d + (size_t) q];
            const int64_t ac = av > H ? (int64_t) av - (int64_t) Q : (int64_t) av;
            split_centered_7b(ac, n_limbs, dl);
            for (int m = 0; m < n_limbs; ++m) {
                alimbs[(size_t) (m * t_tok + t) * (size_t) d + (size_t) q] = dl[m];
            }
        }
    });

    const int64_t k4 = (k + 3) / 4 * 4;
    const int64_t cband = 256;
    const int64_t ncb = (k4 + cband - 1) / cband;
    for (int p = 0; p < 3; ++p) {
        GGML_ASSERT(key.st_packed[p].size() == (size_t) k * (size_t) (d / 4));
        prep.as_mod_q[p].assign((size_t) t_tok * (size_t) k, 0);
    }
    const bool fits_i64 = Q < (1ULL << 50) && (unsigned __int128) d * (unsigned __int128) H < ((unsigned __int128) 1 << 62);
    parallel_for(3 * ncb, [&](int64_t task) {
        const int p = (int) (task / ncb);
        const int64_t cb = task % ncb;
        const int64_t c0 = cb * cband, c1 = std::min(k4, c0 + cband);
        const int64_t width = c1 - c0;
        std::vector<int8_t> st_band((size_t) width * (size_t) d);
        unpack_st_band(key.st_packed[p].data(), k, d, c0, c1, st_band.data());
        std::vector<int32_t> tmp((size_t) rows * (size_t) width);
        gemm_i8_tn(alimbs.data(), d, st_band.data(), d, rows, width, d, tmp.data(), width);
        const int64_t ce = std::min(k, c1);
        if (fits_i64) {
            const int64_t qs = (int64_t) Q;
            for (int64_t t = 0; t < t_tok; ++t) {
                uint64_t * dst = &prep.as_mod_q[p][(size_t) t * (size_t) k + (size_t) c0];
                for (int64_t c = 0; c < ce - c0; ++c) {
                    int64_t acc = 0;
                    for (int m = n_limbs - 1; m >= 0; --m) {
                        acc = (acc << 7) + tmp[(size_t) (m * t_tok + t) * (size_t) width + (size_t) c];
                    }
                    int64_t rem = acc % qs;
                    if (rem < 0) rem += qs;
                    dst[c] = (uint64_t) rem;
                }
            }
        } else {
            for (int64_t t = 0; t < t_tok; ++t) {
                uint64_t * dst = &prep.as_mod_q[p][(size_t) t * (size_t) k + (size_t) c0];
                for (int64_t c = 0; c < ce - c0; ++c) {
                    __int128 acc = 0;
                    for (int m = n_limbs - 1; m >= 0; --m) {
                        acc = (acc << 7) + tmp[(size_t) (m * t_tok + t) * (size_t) width + (size_t) c];
                    }
                    __int128 rem = acc % (__int128) Q;
                    if (rem < 0) rem += (__int128) Q;
                    dst[c] = (uint64_t) rem;
                }
            }
        }
    });
    return true;
}

bool cmlwe_encrypt_prepared(const cmlwe_enc_prep & prep, const int32_t * x, const digest seed_e[3], cmlwe_ct & ct) {
    if (prep.t_tok <= 0 || prep.d <= 0 || !x || !cmlwe_d_lwe_refusal(prep.d, prep.cp.n_planes, prep.sec).empty()) {
        return false;
    }
    const int64_t t_tok = prep.t_tok, k = prep.k;
    for (int64_t t = 0; t < t_tok; ++t) {
        if (!cmlwe_row_admissible(prep.cp, x + (size_t) t * (size_t) k, k)) {
            return false;
        }
    }
    const int np = prep.cp.n_planes;
    const uint64_t Q = prep.cp.q;
    const uint64_t delta = prep.cp.delta;

    ct.t_tok = t_tok;
    ct.k = k;
    ct.seed_a = prep.seed_a;
    ct.batch = prep.batch;
    ct.a = prep.a;
    ct.as_mod_q = prep.as_mod_q;
    ct.b_q.resize((size_t) t_tok * (size_t) k);
    ct.b.assign((size_t) np, std::vector<uint8_t>((size_t) t_tok * (size_t) k));

    // Each custodian's noise row e_p[t] is its own TurboSHAKE stream, drawn in column order: sample the 3 T streams as
    // independent tasks (the rejection sampler reads ~96 bytes per entry, so this is most of the encryption time),
    // then combine over (row, column chunk). Same streams, same draw order: the ciphertext is bit-identical.
    std::vector<int8_t> e3((size_t) 3 * (size_t) t_tok * (size_t) k);
    parallel_for(3 * t_tok, [&](int64_t task) {
        const int p = (int) (task % 3);
        const int64_t t = task / 3;
        ts h(ds::NOISE);
        const char * tag = "cmlwe_3pc_e";
        h.absorb(seed_e[p].data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) p).absorb(ct.seed_a.data(), 32).absorb_u64(ct.batch).absorb_u32((uint32_t) t);
        field_stream fe = h.reader();
        int8_t * er = &e3[((size_t) t * 3 + (size_t) p) * (size_t) k];
        for (int64_t c = 0; c < k; ++c) {
            er[c] = fe.next_mod(4) == 0 ? (int8_t) ((int) fe.next_mod(2) * 2 - 1) : (int8_t) 0;
        }
    });
    const int64_t cchunk = 1024, ncc = (k + cchunk - 1) / cchunk;
    parallel_for(t_tok * ncc, [&](int64_t task) {
        const int64_t t = task / ncc;
        const int64_t c_beg = (task % ncc) * cchunk, c_end = std::min(k, c_beg + cchunk);
        const int8_t * e0 = &e3[((size_t) t * 3 + 0) * (size_t) k];
        const int8_t * e1 = &e3[((size_t) t * 3 + 1) * (size_t) k];
        const int8_t * e2 = &e3[((size_t) t * 3 + 2) * (size_t) k];
        for (int64_t c = c_beg; c < c_end; ++c) {
            const size_t q = (size_t) t * (size_t) k + (size_t) c;
            const int64_t xv = x[q];
            const int64_t e_sum = (int64_t) e0[c] + (int64_t) e1[c] + (int64_t) e2[c];
            // sum_p (A S_p + Delta m_p + e_p) == (sum_p A S_p) + Delta * x + sum_p e_p (mod Q) identically.
            uint64_t s = prep.as_mod_q[0][q] + prep.as_mod_q[1][q];
            if (s >= Q) s -= Q;
            s += prep.as_mod_q[2][q];
            if (s >= Q) s -= Q;
            const int64_t dx = xv * (int64_t) delta + e_sum;
            uint64_t bq;
            if (dx >= 0) {
                uint64_t udx = (uint64_t) dx;
                if (udx >= Q) udx %= Q;
                bq = s + udx;
                if (bq >= Q) bq -= Q;
            } else {
                uint64_t udx = (uint64_t) (-dx);
                if (udx >= Q) udx %= Q;
                bq = s >= udx ? s - udx : s + Q - udx;
            }
            ct.b_q[q] = bq;
            for (int pl = 0; pl < np; ++pl) {
                ct.b[(size_t) pl][q] = (uint8_t) (bq % PRIMES[pl]);
            }
        }
    });
    return true;
}

bool cmlwe_encrypt(cmlwe_key & key, const int32_t * x, int64_t t_tok, const digest & seed_a, const digest seed_e[3], cmlwe_ct & ct) {
    if (!x || t_tok <= 0) {
        return false;
    }
    for (int64_t t = 0; t < t_tok; ++t) {
        if (!cmlwe_row_admissible(key.cp, x + (size_t) t * (size_t) key.k, key.k)) {
            return false;
        }
    }
    cmlwe_enc_prep prep;
    if (!cmlwe_prepare_encrypt(key, t_tok, seed_a, prep)) {
        return false;
    }
    return cmlwe_encrypt_prepared(prep, x, seed_e, ct);
}

namespace {
static inline int64_t dot_i32_i32_simd(const int32_t * __restrict a, const int32_t * __restrict b, int d) {
    int dd = 0;
#if defined(__ARM_NEON)
    int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
    for (; dd + 8 <= d; dd += 8) {
        const int32x4_t a0 = vld1q_s32(a + dd), a1 = vld1q_s32(a + dd + 4);
        const int32x4_t b0 = vld1q_s32(b + dd), b1 = vld1q_s32(b + dd + 4);
        acc0 = vmlal_s32(acc0, vget_low_s32(a0), vget_low_s32(b0));
        acc1 = vmlal_high_s32(acc1, a0, b0);
        acc0 = vmlal_s32(acc0, vget_low_s32(a1), vget_low_s32(b1));
        acc1 = vmlal_high_s32(acc1, a1, b1);
    }
    const int64x2_t s = vaddq_s64(acc0, acc1);
    int64_t res = vgetq_lane_s64(s, 0) + vgetq_lane_s64(s, 1);
#elif defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (; dd + 8 <= d; dd += 8) {
        const __m256i va = _mm256_loadu_si256((const __m256i *) (a + dd));
        const __m256i vb = _mm256_loadu_si256((const __m256i *) (b + dd));
        acc0 = _mm256_add_epi64(acc0, _mm256_mul_epi32(va, vb));
        acc1 = _mm256_add_epi64(acc1, _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32)));
    }
    const __m256i tot = _mm256_add_epi64(acc0, acc1);
    const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
    int64_t lanes[2];
    _mm_storeu_si128((__m128i *) lanes, s);
    int64_t res = lanes[0] + lanes[1];
#else
    int64_t res = 0;
#endif
    for (; dd < d; ++dd) {
        res += (int64_t) a[dd] * b[dd];
    }
    return res;
}

static inline int64_t dot_i32_i16_simd(const int32_t * __restrict a, const int16_t * __restrict b, int d) {
    int dd = 0;
#if defined(__ARM_NEON)
    int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
    for (; dd + 8 <= d; dd += 8) {
        const int16x8_t bv = vld1q_s16(b + dd);
        const int32x4_t b0 = vmovl_s16(vget_low_s16(bv)), b1 = vmovl_high_s16(bv);
        const int32x4_t a0 = vld1q_s32(a + dd), a1 = vld1q_s32(a + dd + 4);
        acc0 = vmlal_s32(acc0, vget_low_s32(a0), vget_low_s32(b0));
        acc1 = vmlal_high_s32(acc1, a0, b0);
        acc0 = vmlal_s32(acc0, vget_low_s32(a1), vget_low_s32(b1));
        acc1 = vmlal_high_s32(acc1, a1, b1);
    }
    const int64x2_t s = vaddq_s64(acc0, acc1);
    int64_t res = vgetq_lane_s64(s, 0) + vgetq_lane_s64(s, 1);
#elif defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (; dd + 8 <= d; dd += 8) {
        const __m256i va = _mm256_loadu_si256((const __m256i *) (a + dd));
        const __m256i vb = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *) (b + dd)));
        acc0 = _mm256_add_epi64(acc0, _mm256_mul_epi32(va, vb));
        acc1 = _mm256_add_epi64(acc1, _mm256_mul_epi32(_mm256_srli_epi64(va, 32), _mm256_srli_epi64(vb, 32)));
    }
    const __m256i tot = _mm256_add_epi64(acc0, acc1);
    const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
    int64_t lanes[2];
    _mm_storeu_si128((__m128i *) lanes, s);
    int64_t res = lanes[0] + lanes[1];
#else
    int64_t res = 0;
#endif
    for (; dd < d; ++dd) {
        res += (int64_t) a[dd] * b[dd];
    }
    return res;
}
// Read each int16 hint row ONCE across both 24-bit limbs and up to 4 tokens (8x DRAM reduction at T=4).
static inline void dot_i16_2limb_batch(const int32_t * const * l0, const int32_t * const * l1, int nr,
                                       const int16_t * __restrict b, int d, int64_t s0[4], int64_t s1[4]) {
    int dd = 0;
#if defined(__AVX2__)
    __m256i a0[4], a1[4];
    for (int r = 0; r < nr; ++r) {
        a0[r] = _mm256_setzero_si256();
        a1[r] = _mm256_setzero_si256();
    }
    for (; dd + 8 <= d; dd += 8) {
        const __m256i vb = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *) (b + dd)));
        const __m256i vb_hi = _mm256_srli_epi64(vb, 32);
        for (int r = 0; r < nr; ++r) {
            const __m256i v0 = _mm256_loadu_si256((const __m256i *) (l0[r] + dd));
            const __m256i p0 = _mm256_add_epi64(_mm256_mul_epi32(v0, vb), _mm256_mul_epi32(_mm256_srli_epi64(v0, 32), vb_hi));
            a0[r] = _mm256_add_epi64(a0[r], p0);
            const __m256i v1 = _mm256_loadu_si256((const __m256i *) (l1[r] + dd));
            const __m256i p1 = _mm256_add_epi64(_mm256_mul_epi32(v1, vb), _mm256_mul_epi32(_mm256_srli_epi64(v1, 32), vb_hi));
            a1[r] = _mm256_add_epi64(a1[r], p1);
        }
    }
    for (int r = 0; r < nr; ++r) {
        const __m128i h0 = _mm_add_epi64(_mm256_castsi256_si128(a0[r]), _mm256_extracti128_si256(a0[r], 1));
        const __m128i h1 = _mm_add_epi64(_mm256_castsi256_si128(a1[r]), _mm256_extracti128_si256(a1[r], 1));
        int64_t t0[2], t1[2];
        _mm_storeu_si128((__m128i *) t0, h0);
        _mm_storeu_si128((__m128i *) t1, h1);
        s0[r] = t0[0] + t0[1];
        s1[r] = t1[0] + t1[1];
    }
#elif defined(__ARM_NEON)
    int64x2_t a0[4], a1[4];
    for (int r = 0; r < nr; ++r) {
        a0[r] = vdupq_n_s64(0);
        a1[r] = vdupq_n_s64(0);
    }
    for (; dd + 8 <= d; dd += 8) {
        const int16x8_t bv = vld1q_s16(b + dd);
        const int32x4_t b0 = vmovl_s16(vget_low_s16(bv)), b1 = vmovl_high_s16(bv);
        for (int r = 0; r < nr; ++r) {
            const int32x4_t x0 = vld1q_s32(l0[r] + dd), x1 = vld1q_s32(l0[r] + dd + 4);
            a0[r] = vmlal_s32(a0[r], vget_low_s32(x0), vget_low_s32(b0));
            a0[r] = vmlal_high_s32(a0[r], x0, b0);
            a0[r] = vmlal_s32(a0[r], vget_low_s32(x1), vget_low_s32(b1));
            a0[r] = vmlal_high_s32(a0[r], x1, b1);
            const int32x4_t y0 = vld1q_s32(l1[r] + dd), y1 = vld1q_s32(l1[r] + dd + 4);
            a1[r] = vmlal_s32(a1[r], vget_low_s32(y0), vget_low_s32(b0));
            a1[r] = vmlal_high_s32(a1[r], y0, b0);
            a1[r] = vmlal_s32(a1[r], vget_low_s32(y1), vget_low_s32(b1));
            a1[r] = vmlal_high_s32(a1[r], y1, b1);
        }
    }
    for (int r = 0; r < nr; ++r) {
        s0[r] = vgetq_lane_s64(a0[r], 0) + vgetq_lane_s64(a0[r], 1);
        s1[r] = vgetq_lane_s64(a1[r], 0) + vgetq_lane_s64(a1[r], 1);
    }
#else
    for (int r = 0; r < nr; ++r) { s0[r] = 0; s1[r] = 0; }
#endif
    for (; dd < d; ++dd) {
        const int64_t bv = b[dd];
        for (int r = 0; r < nr; ++r) {
            s0[r] += (int64_t) l0[r][dd] * bv;
            s1[r] += (int64_t) l1[r][dd] * bv;
        }
    }
}

static inline uint64_t combine_2limb24_mod_q(int64_t s0, int64_t s1, uint64_t Q) {
    // Q < 2^48: reduce s0 and s1 mod Q in native int64, then shift s1 by 12+12 bits (always < 2^60, zero u128 div).
    const int64_t qs = (int64_t) Q;
    int64_t r0 = s0 % qs; if (r0 < 0) r0 += qs;
    int64_t r1 = s1 % qs; if (r1 < 0) r1 += qs;
    uint64_t t1 = ((uint64_t) r1 << 12) % Q;
    uint64_t t2 = (t1 << 12) % Q;
    uint64_t sum = (uint64_t) r0 + t2;
    return sum >= Q ? sum - Q : sum;
}
} // namespace

// Computes -(A U_p) mod Q (or +(A U_p) mod Q when negate == false) for all 3 parties in one flat parallel pass.
static void hint_partial_mod_q_all(const uint64_t * a, int d, int64_t t_tok, uint64_t Q, const cmlwe_hints & hints,
                                   bool negate, std::array<std::vector<uint64_t>, 3> & out) {
    const int64_t n = hints.n;
    const size_t len = (size_t) t_tok * (size_t) n;
    for (int p = 0; p < 3; ++p) out[p].resize(len);
    const bool two_limb = Q < (1ULL << 48);
    const int n_limbs = two_limb ? 2 : 3;
    const int shift = two_limb ? 24 : 21;
    const uint64_t mask = (1ULL << shift) - 1;
    std::vector<int32_t> al((size_t) n_limbs * (size_t) t_tok * (size_t) d);
    for (int64_t t = 0; t < t_tok; ++t) {
        for (int q = 0; q < d; ++q) {
            const uint64_t v = a[(size_t) t * (size_t) d + (size_t) q];
            al[(size_t) (0 * t_tok + t) * (size_t) d + (size_t) q] = (int32_t) (v & mask);
            al[(size_t) (1 * t_tok + t) * (size_t) d + (size_t) q] = (int32_t) ((v >> shift) & mask);
            if (!two_limb) {
                al[(size_t) (2 * t_tok + t) * (size_t) d + (size_t) q] = (int32_t) (v >> (2 * shift));
            }
        }
    }
    const int64_t chunk = 64;
    const int64_t nb = (n + chunk - 1) / chunk;
    const bool is_compact = hints.compact;
    parallel_for(3 * nb, [&](int64_t task) {
        const int party = (int) (task / nb);
        const int64_t b = task % nb;
        const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
        uint64_t * dst_p = out[party].data();
        if (is_compact && two_limb) {
            const int16_t * u16 = hints.u16[party].data();
            for (int64_t t0 = 0; t0 < t_tok; t0 += 4) {
                const int nr = (int) std::min<int64_t>(4, t_tok - t0);
                const int32_t * l0[4], * l1[4];
                for (int r = 0; r < nr; ++r) {
                    l0[r] = &al[(size_t) (0 * t_tok + t0 + r) * (size_t) d];
                    l1[r] = &al[(size_t) (1 * t_tok + t0 + r) * (size_t) d];
                }
                for (int64_t c = c0; c < c1; ++c) {
                    int64_t s0[4], s1[4];
                    dot_i16_2limb_batch(l0, l1, nr, &u16[(size_t) c * (size_t) d], d, s0, s1);
                    for (int r = 0; r < nr; ++r) {
                        const uint64_t v = combine_2limb24_mod_q(s0[r], s1[r], Q);
                        dst_p[(size_t) (t0 + r) * (size_t) n + (size_t) c] = (negate && v != 0) ? (Q - v) : v;
                    }
                }
            }
        } else {
            const int32_t * u32 = is_compact ? nullptr : hints.u[party].data();
            const int16_t * u16 = is_compact ? hints.u16[party].data() : nullptr;
            for (int64_t t = 0; t < t_tok; ++t) {
                const int32_t * l0 = &al[(size_t) (0 * t_tok + t) * (size_t) d];
                const int32_t * l1 = &al[(size_t) (1 * t_tok + t) * (size_t) d];
                const int32_t * l2 = two_limb ? nullptr : &al[(size_t) (2 * t_tok + t) * (size_t) d];
                for (int64_t c = c0; c < c1; ++c) {
                    int64_t s0, s1, s2 = 0;
                    if (is_compact) {
                        const int16_t * ur = &u16[(size_t) c * (size_t) d];
                        s0 = dot_i32_i16_simd(l0, ur, d);
                        s1 = dot_i32_i16_simd(l1, ur, d);
                        if (!two_limb) s2 = dot_i32_i16_simd(l2, ur, d);
                    } else {
                        const int32_t * ur = &u32[(size_t) c * (size_t) d];
                        s0 = dot_i32_i32_simd(l0, ur, d);
                        s1 = dot_i32_i32_simd(l1, ur, d);
                        if (!two_limb) s2 = dot_i32_i32_simd(l2, ur, d);
                    }
                    uint64_t v;
                    if (two_limb) {
                        v = combine_2limb24_mod_q(s0, s1, Q);
                    } else {
                        __int128 acc = (__int128) s0 + ((__int128) s1 << shift) + ((__int128) s2 << (2 * shift));
                        __int128 rem = acc % (__int128) Q;
                        if (rem < 0) rem += (__int128) Q;
                        v = (uint64_t) rem;
                    }
                    dst_p[(size_t) t * (size_t) n + (size_t) c] = (negate && v != 0) ? (Q - v) : v;
                }
            }
        }
    });
    if (is_compact) {
        for (int party = 0; party < 3; ++party) {
            if (hints.overflow[party].empty()) continue;
            for (const auto & kv : hints.overflow[party]) {
                const int64_t col = kv.first / (uint32_t) d;
                const int dd = (int) (kv.first % (uint32_t) d);
                const int64_t val = negate ? -(int64_t) kv.second : (int64_t) kv.second;
                for (int64_t t = 0; t < t_tok; ++t) {
                    const size_t o = (size_t) t * (size_t) n + (size_t) col;
                    __int128 cur = (__int128) out[party][o] + (__int128) a[(size_t) t * (size_t) d + (size_t) dd] * (__int128) val;
                    __int128 rem = cur % (__int128) Q;
                    if (rem < 0) rem += (__int128) Q;
                    out[party][o] = (uint64_t) rem;
                }
            }
        }
    }
}

void cmlwe_precompute_hints_party(const std::vector<uint8_t> & st_packed, int64_t k, int d, const tern_weight & w,
                                  int party, uint64_t gen, cmlwe_hints & out) {
    GGML_ASSERT(party >= 0 && party < 3 && k == w.k && d > 0 && d % 16 == 0 && k % 16 == 0);
    const int64_t n = w.n, kt = k / R;
    const size_t len = (size_t) n * (size_t) d;
    GGML_ASSERT(len <= UINT32_MAX);
    const weight_meta wm = compute_weight_meta(w);
    out = cmlwe_hints{};
    out.key_gen = gen;
    out.d = d;
    out.k = k;
    out.n = n;
    out.col_l1_max = wm.col_l1_max;
    out.w_digest = wm.w_digest;
    out.compact = true;
    // the other parties' slots stay zero: cmlwe_party_neg_au routes through the shared hint kernel, and a zero
    // U_q contributes nothing (the remote custodian never uses those outputs)
    for (int q2 = 0; q2 < 3; ++q2) out.u16[q2].assign(len, 0);
    std::vector<int8_t> sp((size_t) d * (size_t) k);
    unpack_s_slab(st_packed.data(), k, d, 0, d, sp.data());
    const int64_t ntiles = (n + R - 1) / R;
    std::mutex ov_mu;
    parallel_for(ntiles, [&](int64_t j) {
        const int64_t cols_here = std::min<int64_t>(R, n - j * R);
        const int64_t cols4 = (cols_here + 3) / 4 * 4;
        std::vector<int8_t> wtile((size_t) cols4 * (size_t) k, 0);
        for (int64_t v = 0; v < cols_here; ++v) {
            for (int64_t l = 0; l < kt; ++l) {
                w.decode_block(j * R + v, l, &wtile[(size_t) v * (size_t) k + (size_t) l * R]);
            }
        }
        std::vector<int32_t> tile_out((size_t) d * (size_t) cols4);
        gemm_i8_tn(sp.data(), k, wtile.data(), k, d, cols4, k, tile_out.data(), cols4);
        std::vector<std::pair<uint32_t, int32_t>> local_ov;
        int16_t * dst_p = out.u16[party].data();
        for (int64_t v = 0; v < cols_here; ++v) {
            const size_t row_off = (size_t) (j * R + v) * (size_t) d;
            int16_t * col_dst = &dst_p[row_off];
            const int32_t * src_p = &tile_out[(size_t) v];
            for (int dd = 0; dd < d; ++dd) {
                const int32_t val = src_p[(size_t) dd * (size_t) cols4];
                if (val >= -32767 && val <= 32767) {
                    col_dst[dd] = (int16_t) val;
                } else {
                    col_dst[dd] = 0;
                    local_ov.emplace_back((uint32_t) (row_off + (size_t) dd), val);
                }
            }
        }
        if (!local_ov.empty()) {
            std::lock_guard<std::mutex> lk(ov_mu);
            out.overflow[party].insert(out.overflow[party].end(), local_ov.begin(), local_ov.end());
        }
    });
    if (!out.overflow[party].empty()) {
        std::sort(out.overflow[party].begin(), out.overflow[party].end(),
                  [](const auto & a, const auto & b) { return a.first < b.first; });
    }
}

void cmlwe_party_neg_au(const uint64_t * a, int d, int64_t t_tok, uint64_t q, const cmlwe_hints & party_hints,
                        int party, std::vector<uint64_t> & out) {
    std::array<std::vector<uint64_t>, 3> all;
    hint_partial_mod_q_all(a, d, t_tok, q, party_hints, true, all); // single-party hints: only [party] is nonzero
    out = std::move(all[party]);
}

void cmlwe_prepare_decrypt(const uint64_t * a, int64_t t_tok, int d, uint64_t q, const cmlwe_hints & hints, cmlwe_dec_prep & dprep) {
    GGML_ASSERT(a != nullptr && t_tok > 0 && d == hints.d);
    dprep.t_tok = t_tok;
    dprep.n = hints.n;
    dprep.q = q;
    dprep.key_gen = hints.key_gen;
    dprep.w_digest = hints.w_digest;
    hint_partial_mod_q_all(a, d, t_tok, q, hints, true, dprep.neg_au_mod_q);
}

// Single-pass uncached custodian partial -(A S_p W) mod Q via centered 7-bit limbs of (A S_p mod Q) x L2-tiled PTQ1_0.
static void uncached_neg_au_mod_q(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const int8_t * w_i8,
                                  std::array<std::vector<uint64_t>, 3> & neg_au) {
    const uint64_t Q = key.cp.q, H = (Q - 1) / 2;
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n, kt = k / R;

    std::array<std::vector<int64_t>, 3> as_centered;
    for (int p = 0; p < 3; ++p) {
        as_centered[p].resize((size_t) t_tok * k);
        GGML_ASSERT(ct.as_mod_q[p].size() == (size_t) t_tok * k);
        parallel_for(t_tok, [&](int64_t t) {
            for (int64_t q = 0; q < k; ++q) {
                const size_t idx = (size_t) t * k + q;
                const uint64_t v = ct.as_mod_q[p][idx];
                as_centered[p][idx] = v > H ? (int64_t) v - (int64_t) Q : (int64_t) v;
            }
        });
    }

    const int n_limbs = limbs_7b_needed(H);
    const int64_t rows_all = 3 * (int64_t) n_limbs * t_tok;
    std::vector<int8_t> limbs((size_t) rows_all * k, 0);
    for (int p = 0; p < 3; ++p) {
        parallel_for(t_tok, [&](int64_t t) {
            int8_t dl[12];
            for (int64_t q = 0; q < k; ++q) {
                split_centered_7b(as_centered[p][(size_t) t * k + q], n_limbs, dl);
                for (int m = 0; m < n_limbs; ++m) {
                    limbs[(size_t) ((p * n_limbs + m) * t_tok + t) * k + q] = dl[m];
                }
            }
        });
        neg_au[p].assign((size_t) t_tok * n, 0);
    }

    const int64_t ntiles = (n + R - 1) / R;
    parallel_for(ntiles, [&](int64_t j) {
        const int64_t cols_here = std::min<int64_t>(R, n - j * R);
        const int64_t cols4 = (cols_here + 3) / 4 * 4;
        std::vector<int8_t> wtile;
        const int8_t * wptr = (w_i8 && cols_here == R) ? (w_i8 + (size_t) j * R * k) : nullptr;
        if (!wptr) {
            wtile.assign((size_t) cols4 * k, 0);
            for (int64_t v = 0; v < cols_here; ++v) {
                for (int64_t l = 0; l < kt; ++l) {
                    w.decode_block(j * R + v, l, &wtile[(size_t) v * k + l * R]);
                }
            }
            wptr = wtile.data();
        }
        std::vector<int32_t> acc((size_t) rows_all * cols4, 0);
        gemm_i8_tn(limbs.data(), k, wptr, k, rows_all, cols4, k, acc.data(), cols4);
        for (int p = 0; p < 3; ++p) {
            for (int64_t t = 0; t < t_tok; ++t) {
                for (int64_t v = 0; v < cols_here; ++v) {
                    __int128 s = 0;
                    for (int m = n_limbs - 1; m >= 0; --m) {
                        s = (s << 7) + acc[(size_t) ((p * n_limbs + m) * t_tok + t) * cols4 + v];
                    }
                    __int128 rem = (-s) % (__int128) Q;
                    if (rem < 0) rem += (__int128) Q;
                    neg_au[p][(size_t) t * n + j * R + v] = (uint64_t) rem;
                }
            }
        }
    });
}

static void compute_custodian_neg_au(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const int8_t * w_i8,
                                     const cmlwe_hints * hints, const cmlwe_dec_prep * dprep,
                                     std::array<std::vector<uint64_t>, 3> & neg_au) {
    const int64_t t_tok = ct.t_tok, n = w.n;
    const uint64_t Q = key.cp.q;
    if (dprep && dprep->key_gen == key.gen && dprep->t_tok == t_tok && dprep->n == n && dprep->q == Q) {
        neg_au = dprep->neg_au_mod_q;
        return;
    }
    const bool use_hints = hints && hints->key_gen == key.gen && hints->d == key.d && hints->n == n;
    if (use_hints) {
        std::vector<uint64_t> a_local;
        const uint64_t * a_ptr = ct.a.size() == (size_t) t_tok * key.d ? ct.a.data() : nullptr;
        if (!a_ptr) {
            expand_a_rows(ct.seed_a, ct.batch, t_tok, key.d, Q, a_local);
            a_ptr = a_local.data();
        }
        hint_partial_mod_q_all(a_ptr, key.d, t_tok, Q, *hints, true, neg_au);
        return;
    }
    uncached_neg_au_mod_q(key, ct, w, w_i8, neg_au);
}

static bool check_settled_matches_ct(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w,
                                     const settled_ct & settled, const cmlwe_hints * hints, const cmlwe_dec_prep * dprep) {
    const int np = key.cp.n_planes;
    const uint64_t Q = key.cp.q, H = (Q - 1) / 2;
    if (!settled.valid || settled.t_tok != ct.t_tok || settled.k != w.k || settled.n != w.n || settled.q != Q ||
        settled.y_c.size() != (size_t) ct.t_tok * (size_t) w.n) {
        return false;
    }
    if (hints && hints->key_gen == key.gen && hints->w_digest != settled.w_digest) {
        return false;
    }
    if (dprep && dprep->key_gen == key.gen && dprep->w_digest != settled.w_digest) {
        return false;
    }
    const crt_table crt(np);
    std::vector<int64_t> bc((size_t) ct.t_tok * (size_t) w.k);
    const bool have_bq = ct.b_q.size() == bc.size();
    for (size_t i = 0; i < bc.size(); ++i) {
        bc[i] = have_bq ? (ct.b_q[i] > H ? (int64_t) ct.b_q[i] - (int64_t) Q : (int64_t) ct.b_q[i])
                        : crt.reconstruct_centered(ct.b, i);
    }
    return signed_operand_digest(bc.data(), ct.t_tok, w.k, H) == settled.a_digest;
}

static void cmlwe_decrypt_from_yq(const cmlwe_key & key, int64_t t_tok, int64_t n, const uint64_t * y_q,
                                  const std::array<std::vector<uint64_t>, 3> & neg_au, std::vector<int64_t> & z) {
    const uint64_t Q = key.cp.q;
    const int64_t delta = (int64_t) key.cp.delta;
    const size_t len = (size_t) t_tok * (size_t) n;
    z.resize(len);
    const int64_t chunk = 256;
    const int64_t nb = (n + chunk - 1) / chunk;
    parallel_for(t_tok * nb, [&](int64_t task) {
        const int64_t t = task / nb, b = task % nb;
        const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
        for (int64_t c = c0; c < c1; ++c) {
            const size_t q = (size_t) t * n + c;
            const unsigned __int128 s = (unsigned __int128) y_q[q] + neg_au[0][q] + neg_au[1][q] + neg_au[2][q];
            const uint64_t xv = (uint64_t) (s % Q);
            const int64_t cv = xv > Q / 2 ? (int64_t) xv - (int64_t) Q : (int64_t) xv;
            z[q] = cv >= 0 ? (cv + delta / 2) / delta : -((-cv + delta / 2) / delta);
        }
    });
}

void cmlwe_decrypt(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                   std::vector<int64_t> & z, cmlwe_dec_timing & tm, const int8_t * w_i8,
                   const cmlwe_hints * hints, const cmlwe_dec_prep * dprep) {
    const int np = key.cp.n_planes;
    const int64_t t_tok = ct.t_tok, n = w.n;
    double t0 = now_ms();
    std::array<std::vector<uint64_t>, 3> neg_au;
    compute_custodian_neg_au(key, ct, w, w_i8, hints, dprep, neg_au);
    tm.custodian_ms = now_ms() - t0;

    t0 = now_ms();
    const crt_table crt(np);
    std::vector<uint64_t> yq((size_t) t_tok * (size_t) n);
    parallel_for(t_tok, [&](int64_t t) {
        for (int64_t c = 0; c < n; ++c) {
            const size_t idx = (size_t) t * n + c;
            yq[idx] = crt.reconstruct_u64(y, idx);
        }
    });
    cmlwe_decrypt_from_yq(key, t_tok, n, yq.data(), neg_au, z);
    tm.combine_ms = now_ms() - t0;
}

bool cmlwe_decrypt_settled(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const settled_ct & settled,
                           std::vector<int64_t> & z, cmlwe_dec_timing & tm, const cmlwe_hints * hints,
                           const cmlwe_dec_prep * dprep) {
    if (!check_settled_matches_ct(key, ct, w, settled, hints, dprep)) {
        return false;
    }
    const int64_t t_tok = ct.t_tok, n = w.n;
    const uint64_t Q = key.cp.q;
    double t0 = now_ms();
    std::array<std::vector<uint64_t>, 3> neg_au;
    compute_custodian_neg_au(key, ct, w, nullptr, hints, dprep, neg_au);
    tm.custodian_ms = now_ms() - t0;

    t0 = now_ms();
    std::vector<uint64_t> yq(settled.y_c.size());
    for (size_t i = 0; i < yq.size(); ++i) {
        yq[i] = settled.y_c[i] >= 0 ? (uint64_t) settled.y_c[i] : Q - (uint64_t) (-settled.y_c[i]);
    }
    cmlwe_decrypt_from_yq(key, t_tok, n, yq.data(), neg_au, z);
    tm.combine_ms = now_ms() - t0;
    return true;
}

// ---------------------------------------------------------------- 3-party joint rounding

namespace {
inline uint64_t add_p61(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; }
inline uint64_t sub_p61(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P61_PRIME - b; }
inline uint64_t mul_p61(uint64_t a, uint64_t b) { return (uint64_t) ((unsigned __int128) a * b % P61_PRIME); }
uint64_t pow_p61(uint64_t b, uint64_t e) {
    uint64_t r = 1;
    for (; e; e >>= 1, b = mul_p61(b, b)) {
        if (e & 1) r = mul_p61(r, b);
    }
    return r;
}
int bit_len(uint64_t x) { int n = 0; while (x) { ++n; x >>= 1; } return n; }
__int128 signed_mask(field_stream & st, uint32_t bits) {
    const unsigned __int128 lo = st.next_u64(), hi = st.next_u64();
    const unsigned __int128 v = ((hi << 64) | lo) & ((((unsigned __int128) 1) << bits) - 1);
    return (__int128) v - (((__int128) 1) << (bits - 1));
}
__int128 rem_euclid(__int128 a, __int128 m) { const __int128 r = a % m; return r < 0 ? r + m : r; }
} // namespace

std::string joint_round::refusal(uint64_t q, uint32_t delta_bits, uint64_t m_bias) {
    if (q % 2 == 0 || q >= (1ULL << 62)) return "Q must be odd and below 2^62";
    if (delta_bits < 2 || delta_bits > 40) return "delta_bits outside 2..40";
    const uint64_t h = (q - 1) / 2, delta = 1ULL << delta_bits;
    if (!(delta < h && (unsigned __int128) m_bias * delta + delta < h)) return "empty message window";
    if (!((JR_BIT_MASK_BITS - 1) + bit_len(h) < 125 && JR_RLO_MASK_BITS < 125 && bit_len(h) + 40 < (int) JR_RLO_MASK_BITS)) return "mask widths";
    return "";
}

joint_round::joint_round(uint64_t q_, uint32_t db, uint64_t mb) : q(q_), h((q_ - 1) / 2), m_bias(mb), delta_bits(db) {
    const std::string why = refusal(q_, db, mb);
    GGML_ASSERT(why.empty());
    inv_delta = pow_p61(1ULL << db, P61_PRIME - 2);
}

void joint_round_streams(const digest & mask_seed, uint64_t blk, field_stream & stq, field_stream & stp) {
    ts hq(ds::NOISE);
    hq.absorb(mask_seed.data(), 32).absorb("cmlwe_dist_qpt6_blk", 19).absorb_u64(blk);
    stq = hq.reader();
    ts hp(ds::NOISE);
    hp.absorb(mask_seed.data(), 32).absorb("cmlwe_dist_po2_blk", 18).absorb_u64(blk);
    stp = hp.reader();
}

static inline uint64_t mod_p61_i128(__int128 v) {
    if (v >= 0) {
        return reduce_p61_u128((unsigned __int128) v);
    }
    const uint64_t r = reduce_p61_u128((unsigned __int128) (-v));
    return r == 0 ? 0 : P61_PRIME - r;
}

std::array<uint64_t, 3> joint_round::round_entry(size_t idx, const uint64_t u[3], field_stream & stq, field_stream & stp) const {
    const uint32_t db = delta_bits;
    const uint64_t lo_mask = (1ULL << (db - 1)) - 1, full_mask = (1ULL << db) - 1;
    const int d = (int) (idx % 3), a = (int) ((idx + 1) % 3), b = (int) ((idx + 2) % 3);
    const uint64_t r_lo = stq.next_below(h);
    const uint64_t bit = stq.next_u64() & 1;
    const uint64_t pad_q = r_lo + bit * (h + 1);
    const uint64_t pad_d = stq.next_below(q);
    const uint64_t pad_a = stq.next_below(q);
    const uint64_t pd_pa = addmod(pad_d, pad_a, q);
    const uint64_t pad_b = submod(pad_q, pd_pa, q);
    const __int128 r_lo_a = signed_mask(stq, JR_RLO_MASK_BITS);
    const __int128 r_lo_b = (__int128) r_lo - r_lo_a;
    const __int128 bit_a = signed_mask(stq, JR_BIT_MASK_BITS);
    const __int128 bit_b = (__int128) bit - bit_a;

    const uint64_t z_d = addmod(u[d], pad_d, q);
    const uint64_t z_a = addmod(u[a], pad_a, q);
    const uint64_t z_b = addmod(u[b], pad_b, q);
    const uint64_t z_open = addmod(addmod(z_d, z_a, q), z_b, q);
    const __int128 k_coeff = z_open >= h ? -(__int128) (h + 1) : (__int128) h;
    const __int128 x_pos_a = (__int128) z_open - r_lo_a + bit_a * k_coeff;
    const __int128 x_pos_b = -r_lo_b + bit_b * k_coeff;
    const uint64_t r_low = stp.next_u64() & lo_mask;
    const uint64_t b_low = stp.next_u64() & 1;
    const uint64_t pad_low = (r_low + (b_low << (db - 1))) & full_mask;
    const uint64_t p_low_a = stp.next_u64() & full_mask;
    const uint64_t p_low_b = (pad_low - p_low_a) & full_mask;
    // Two's complement bitmask equals Euclidean remainder mod 2^db for signed __int128.
    const uint64_t z_low = ((((uint64_t) x_pos_a & full_mask) + p_low_a) + (((uint64_t) x_pos_b & full_mask) + p_low_b)) & full_mask;
    const uint64_t u_low = z_low & lo_mask;
    const uint64_t z_top = (z_low >> (db - 1)) & 1;
    const uint64_t r_low_a = stp.next_below(P61_PRIME);
    const uint64_t r_low_b = sub_p61(r_low, r_low_a);
    const uint64_t b_low_a = stp.next_below(P61_PRIME);
    const uint64_t b_low_b = sub_p61(b_low, b_low_a);
    const uint64_t c_a = z_top == 0 ? b_low_a : sub_p61(1, b_low_a);
    const uint64_t c_b = z_top == 0 ? b_low_b : sub_p61(0, b_low_b);
    const uint64_t half = 1ULL << (db - 1);
    const uint64_t e_pos_a = sub_p61(add_p61(u_low, reduce_p61_u128((unsigned __int128) half * c_a)), r_low_a);
    const uint64_t e_pos_b = sub_p61(reduce_p61_u128((unsigned __int128) half * c_b), r_low_b);

    const uint64_t xp_a = mod_p61_i128(x_pos_a);
    const uint64_t xp_b = mod_p61_i128(x_pos_b);
    const uint64_t mb_a = reduce_p61_u128((unsigned __int128) sub_p61(xp_a, e_pos_a) * inv_delta);
    const uint64_t mb_b = reduce_p61_u128((unsigned __int128) sub_p61(xp_b, e_pos_b) * inv_delta);
    const uint64_t zm0 = stp.next_below(P61_PRIME);
    const uint64_t zm1 = stp.next_below(P61_PRIME);
    std::array<uint64_t, 3> out{};
    out[a] = add_p61(sub_p61(mb_a, m_bias), zm0);
    out[b] = add_p61(mb_b, zm1);
    out[d] = sub_p61(0, add_p61(zm0, zm1));
    return out;
}

uint64_t joint_round::mask_z(int party, size_t idx, const uint64_t u_p, field_stream & stq) const {
    // same draws in the same order as round_entry: every party consumes the identical stream prefix
    const uint64_t r_lo = stq.next_below(h);
    const uint64_t bit = stq.next_u64() & 1;
    const uint64_t pad_q = r_lo + bit * (h + 1);
    const uint64_t pad_d = stq.next_below(q);
    const uint64_t pad_a = stq.next_below(q);
    const uint64_t pd_pa = addmod(pad_d, pad_a, q);
    const uint64_t pad_b = submod(pad_q, pd_pa, q);
    signed_mask(stq, JR_RLO_MASK_BITS);
    signed_mask(stq, JR_BIT_MASK_BITS);
    const int d = (int) (idx % 3), a = (int) ((idx + 1) % 3), b = (int) ((idx + 2) % 3);
    const uint64_t pad = party == d ? pad_d : party == a ? pad_a : pad_b; // this party's role for this entry
    return addmod(u_p, pad, q);
}

uint64_t joint_round::share(int party, size_t idx, const uint64_t z[3], field_stream & stq, field_stream & stp) const {
    const uint32_t db = delta_bits;
    const uint64_t lo_mask = (1ULL << (db - 1)) - 1, full_mask = (1ULL << db) - 1;
    const uint64_t r_lo = stq.next_below(h);
    const uint64_t bit = stq.next_u64() & 1;
    const uint64_t pad_q = r_lo + bit * (h + 1);
    const uint64_t pad_d = stq.next_below(q);
    const uint64_t pad_a = stq.next_below(q);
    const uint64_t pd_pa = addmod(pad_d, pad_a, q);
    const uint64_t pad_b = submod(pad_q, pd_pa, q);
    const __int128 r_lo_a = signed_mask(stq, JR_RLO_MASK_BITS);
    const __int128 r_lo_b = (__int128) r_lo - r_lo_a;
    const __int128 bit_a = signed_mask(stq, JR_BIT_MASK_BITS);
    const __int128 bit_b = (__int128) bit - bit_a;
    const int d = (int) (idx % 3), a = (int) ((idx + 1) % 3), b = (int) ((idx + 2) % 3);

    // the opened value is the sum of the relayed masked partials, pads included: they are what makes each z_p
    // uniform, and the low-bit masks below (not the pads) carry the hiding inside the round
    uint64_t z_open = addmod(z[d], z[a], q);
    z_open = addmod(z_open, z[b], q);
    const __int128 k_coeff = z_open >= h ? -(__int128) (h + 1) : (__int128) h;
    const __int128 x_pos_a = (__int128) z_open - r_lo_a + bit_a * k_coeff;
    const __int128 x_pos_b = -r_lo_b + bit_b * k_coeff;
    const uint64_t r_low = stp.next_u64() & lo_mask;
    const uint64_t b_low = stp.next_u64() & 1;
    const uint64_t pad_low = (r_low + (b_low << (db - 1))) & full_mask;
    const uint64_t p_low_a = stp.next_u64() & full_mask;
    const uint64_t p_low_b = (pad_low - p_low_a) & full_mask;
    const uint64_t z_low = ((((uint64_t) x_pos_a & full_mask) + p_low_a) + (((uint64_t) x_pos_b & full_mask) + p_low_b)) & full_mask;
    const uint64_t u_low = z_low & lo_mask;
    const uint64_t z_top = (z_low >> (db - 1)) & 1;
    const uint64_t r_low_a2 = stp.next_below(P61_PRIME);
    const uint64_t r_low_b2 = sub_p61(r_low, r_low_a2);
    const uint64_t b_low_a = stp.next_below(P61_PRIME);
    const uint64_t b_low_b = sub_p61(b_low, b_low_a);
    const uint64_t c_a = z_top == 0 ? b_low_a : sub_p61(1, b_low_a);
    const uint64_t c_b = z_top == 0 ? b_low_b : sub_p61(0, b_low_b);
    const uint64_t half = 1ULL << (db - 1);
    const uint64_t e_pos_a = sub_p61(add_p61(u_low, reduce_p61_u128((unsigned __int128) half * c_a)), r_low_a2);
    const uint64_t e_pos_b = sub_p61(reduce_p61_u128((unsigned __int128) half * c_b), r_low_b2);

    const uint64_t xp_a = mod_p61_i128(x_pos_a);
    const uint64_t xp_b = mod_p61_i128(x_pos_b);
    const uint64_t mb_a = reduce_p61_u128((unsigned __int128) sub_p61(xp_a, e_pos_a) * inv_delta);
    const uint64_t mb_b = reduce_p61_u128((unsigned __int128) sub_p61(xp_b, e_pos_b) * inv_delta);
    const uint64_t zm0 = stp.next_below(P61_PRIME);
    const uint64_t zm1 = stp.next_below(P61_PRIME);
    std::array<uint64_t, 3> out{};
    out[a] = add_p61(sub_p61(mb_a, m_bias), zm0);
    out[b] = add_p61(mb_b, zm1);
    out[d] = sub_p61(0, add_p61(zm0, zm1));
    return out[party];
}

double bernstein_tail_log2(double variance, double max_abs, double tau) {
    if (tau <= 0.0) {
        return 1.0;
    }
    const double v = std::max(variance, 1e-12);
    const double b = std::max(max_abs, 0.0);
    return 1.0 - (tau * tau) / (2.0 * (v + b * tau / 3.0) * std::log(2.0));
}

static cipher_params choose_params_3pc_bounds(int64_t k, double col_l2sq_max, double col_l1_max, int wmax, int x_max, int e_max, int64_t entries,
                                              security_level sec, double x_rms_min) {
    // Bernstein tail bound is applied strictly to i.i.d. zero-mean LWE noise E W:
    //   standard_128: per-entry P <= 2^-80 AND union over entries <= 2^-64
    //   everyday_80:  per-entry P <= 2^-52 AND union over entries <= 2^-36
    const double log2_union = std::log2((double) std::max<int64_t>(entries, 1));
    const double per_entry = sec == security_level::everyday_80 ? -52.0 : -80.0;
    const double union_lim = sec == security_level::everyday_80 ? -36.0 : -64.0;
    const double target_log2 = std::min(per_entry, union_lim - log2_union);
    const double sigma_e2 = 0.75 * ((double) e_max / 3.0) * ((double) e_max / 3.0);
    const double var_e = sigma_e2 * std::max(col_l2sq_max, 1.0);
    const double b_e = (double) std::max(e_max, 1) * (double) std::max(wmax, 1);
    const double wc_noise = (double) std::max(e_max, 1) * std::max(col_l1_max, 1.0);
    uint32_t db = 2;
    for (; db <= 40; ++db) {
        const double tau = (double) ((1ULL << db) / 4) - 1.0;
        if (tau > wc_noise || (tau > 0.0 && bernstein_tail_log2(var_e, b_e, tau) <= target_log2)) {
            break;
        }
    }

    // Deterministic message window sizing via Cauchy-Schwarz (||X_t||_2 * ||W_j||_2) and Holder (||X_t||_inf * ||W_j||_1).
    // No statistical assumption on activations X: cmlwe_encrypt_prepared enforces this exact bound on every row.
    const double col_l2_max = std::sqrt(std::max(col_l2sq_max, 1.0));
    const uint64_t col_l1_u64 = std::max<uint64_t>(1, (uint64_t) std::ceil(std::max(col_l1_max, 1.0)));
    const double l1_m = (double) std::max(x_max, 1) * (double) col_l1_u64;
    const double cs_need = std::min((double) std::max(x_max, 1), x_rms_min) * std::sqrt((double) std::max<int64_t>(k, 1)) * col_l2_max;
    const uint64_t m_need = std::max<uint64_t>(1, (uint64_t) std::ceil(std::min(l1_m, cs_need)));

    uint64_t q = 1;
    for (int n = 1; n <= 9; ++n) {
        q *= PRIMES[n - 1];
        const uint64_t h = (q - 1) / 2, delta = 1ULL << db;
        if (delta >= h) continue;
        const uint64_t window = (h - delta / 2) / delta;
        const uint64_t max_sym = window >= 2 ? (window - 1) / 2 : 0;
        if (max_sym < m_need) continue;
        const uint64_t m_bias = std::min<uint64_t>((uint64_t) std::ceil(l1_m), max_sym);
        if (joint_round::refusal(q, db, m_bias).empty() && joint_round(q, db, m_bias).msg_max() >= (int64_t) m_bias) {
            const double x_l2_max = (double) m_bias / col_l2_max;
            return {n, q, delta, m_bias, col_l2_max, col_l1_u64, x_l2_max};
        }
    }
    GGML_ABORT("dark-pouw: no plane count covers the 3-party combine at K=%lld wmax=%d", (long long) k, wmax);
}

cipher_params choose_params_3pc(int64_t k, int L, int x_max, int e_max, security_level sec) {
    return choose_params_3pc_bounds(k, (double) k * (double) L * (double) L, (double) k * (double) L, L, x_max, e_max, 65536, sec, 14.0);
}

cipher_params choose_params_3pc_weight(const tern_weight & w, int x_max, int e_max, int64_t entries, security_level sec) {
    const int64_t kt = w.k / R;
    std::vector<double> l2s((size_t) w.n, 0.0), l1s((size_t) w.n, 0.0);
    std::vector<int> wmaxs((size_t) w.n, 1);
    parallel_for(w.n, [&](int64_t col) {
        int8_t tr[R];
        double s2 = 0.0, s1 = 0.0;
        int wm = 1;
        for (int64_t l = 0; l < kt; ++l) {
            const int sc = std::abs((int) w.qs(col, l));
            if (sc == 0) continue;
            wm = std::max(wm, sc);
            ptq1_0_decode_trits(w.blocks + (size_t) (col * kt + l) * PTQ1_BLOCK_BYTES, tr);
            int nnz = 0;
            for (int e = 0; e < R; ++e) nnz += tr[e] != 0;
            s1 += (double) nnz * sc;
            s2 += (double) nnz * sc * sc;
        }
        l2s[(size_t) col] = s2;
        l1s[(size_t) col] = s1;
        wmaxs[(size_t) col] = wm;
    });
    double max_l2 = 1.0, max_l1 = 1.0;
    int wmax = 1;
    for (int64_t c = 0; c < w.n; ++c) {
        max_l2 = std::max(max_l2, l2s[(size_t) c]);
        max_l1 = std::max(max_l1, l1s[(size_t) c]);
        wmax = std::max(wmax, wmaxs[(size_t) c]);
    }
    return choose_params_3pc_bounds(w.k, max_l2, max_l1, wmax, x_max, e_max, entries, sec, 16.0);
}

static bool cmlwe_combine_3pc_from_yq(const cmlwe_key & key, int64_t t_tok, int64_t k, int64_t n, const uint64_t * y_q,
                                      std::array<std::vector<uint64_t>, 3> & u, const digest & mask_seed,
                                      cmlwe_shares & sh, std::vector<int64_t> * z_client) {
    const uint64_t Q = key.cp.q;
    const size_t len = (size_t) t_tok * (size_t) n;
    uint32_t db = 0;
    while ((1ULL << db) < key.cp.delta) ++db;
    GGML_ASSERT((1ULL << db) == key.cp.delta);
    const uint64_t h = (Q - 1) / 2;
    const uint64_t window = (h - key.cp.delta / 2) / key.cp.delta;
    const uint64_t max_sym = window >= 2 ? (window - 1) / 2 : 0;
    const uint64_t m_bias = key.cp.m_bias ? key.cp.m_bias : std::min<uint64_t>((uint64_t) k * 127u * 127u, max_sym);
    const std::string why = joint_round::refusal(Q, db, m_bias);
    if (!why.empty()) {
        GGML_ABORT("dark-pouw: 3-party combine refused for K=%lld (%s); keys must come from choose_params_3pc", (long long) k, why.c_str());
    }
    const joint_round jr(Q, db, m_bias);
    GGML_ASSERT(jr.msg_max() >= (int64_t) m_bias);

    const uint64_t off = jr.offset();
    for (size_t q = 0; q < len; ++q) {
        u[0][q] = (uint64_t) (((unsigned __int128) u[0][q] + y_q[q] + off) % Q);
    }

    for (auto & v : sh.z) v.assign(len, 0);
    parallel_for((int64_t) ((len + 63) / 64), [&](int64_t blk) {
        field_stream stq, stp;
        joint_round_streams(mask_seed, (uint64_t) blk, stq, stp);
        for (size_t idx = (size_t) blk * 64; idx < std::min(len, (size_t) blk * 64 + 64); ++idx) {
            const uint64_t ua[3] = {u[0][idx], u[1][idx], u[2][idx]};
            const auto o = jr.round_entry(idx, ua, stq, stp);
            for (int p = 0; p < 3; ++p) sh.z[p][idx] = o[p];
        }
    });
    if (!z_client) {
        // Sealed-share mode (DPW_NONLIN=1): custodian F_p61 shares remain sealed without client plaintext reconstruction.
        return true;
    }
    z_client->resize(len);
    bool in_window = true;
    for (size_t q = 0; q < len; ++q) {
        const uint64_t s = add_p61(add_p61(sh.z[0][q], sh.z[1][q]), sh.z[2][q]);
        const int64_t v = s > P61_PRIME / 2 ? (int64_t) s - (int64_t) P61_PRIME : (int64_t) s;
        in_window &= v >= -(int64_t) m_bias && v <= (int64_t) m_bias;
        (*z_client)[q] = v;
    }
    return in_window;
}

bool cmlwe_decrypt_3pc(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                       const digest & mask_seed, cmlwe_shares & sh, std::vector<int64_t> * z_client, cmlwe_dec_timing & tm,
                       const int8_t * w_i8, const cmlwe_hints * hints, const cmlwe_dec_prep * dprep) {
    const int np = key.cp.n_planes;
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n;
    double t0 = now_ms();
    std::array<std::vector<uint64_t>, 3> u;
    compute_custodian_neg_au(key, ct, w, w_i8, hints, dprep, u);
    tm.custodian_ms = now_ms() - t0;

    t0 = now_ms();
    const crt_table crt(np);
    std::vector<uint64_t> yq((size_t) t_tok * (size_t) n);
    parallel_for(t_tok, [&](int64_t t) {
        for (int64_t c = 0; c < n; ++c) {
            const size_t idx = (size_t) t * n + c;
            yq[idx] = crt.reconstruct_u64(y, idx);
        }
    });
    const bool ok = cmlwe_combine_3pc_from_yq(key, t_tok, k, n, yq.data(), u, mask_seed, sh, z_client);
    tm.combine_ms = now_ms() - t0;
    return ok;
}

bool cmlwe_decrypt_3pc_settled(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const settled_ct & settled,
                               const digest & mask_seed, cmlwe_shares & sh, std::vector<int64_t> * z_client, cmlwe_dec_timing & tm,
                               const cmlwe_hints * hints, const cmlwe_dec_prep * dprep) {
    if (!check_settled_matches_ct(key, ct, w, settled, hints, dprep)) {
        return false;
    }
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n;
    const uint64_t Q = key.cp.q;
    double t0 = now_ms();
    std::array<std::vector<uint64_t>, 3> u;
    compute_custodian_neg_au(key, ct, w, nullptr, hints, dprep, u);
    tm.custodian_ms = now_ms() - t0;

    t0 = now_ms();
    std::vector<uint64_t> yq(settled.y_c.size());
    for (size_t i = 0; i < yq.size(); ++i) {
        yq[i] = settled.y_c[i] >= 0 ? (uint64_t) settled.y_c[i] : Q - (uint64_t) (-settled.y_c[i]);
    }
    const bool ok = cmlwe_combine_3pc_from_yq(key, t_tok, k, n, yq.data(), u, mask_seed, sh, z_client);
    tm.combine_ms = now_ms() - t0;
    return ok;
}

// ---------------------------------------------------------------- threads, misc

namespace {
struct pool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    const std::function<void(int64_t)> * fn = nullptr;
    std::atomic<int64_t> next{0};
    int64_t total = 0;
    int active = 0;
    uint64_t gen = 0;
    bool stop = false;

    explicit pool(int n) {
        for (int i = 0; i < n - 1; ++i) {
            workers.emplace_back([this] { loop(); });
        }
    }
    ~pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto & w : workers) {
            w.join();
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || gen != seen; });
            if (stop) {
                return;
            }
            seen = gen;
            const auto * f = fn;
            const int64_t tot = total;
            lk.unlock();
            for (int64_t i; (i = next.fetch_add(1)) < tot;) {
                (*f)(i);
            }
            lk.lock();
            if (--active == 0) {
                done_cv.notify_all();
            }
        }
    }
    void run(int64_t n, const std::function<void(int64_t)> & f) {
        std::unique_lock<std::mutex> lk(mu);
        fn = &f;
        total = n;
        next = 0;
        active = (int) workers.size();
        gen++;
        lk.unlock();
        cv.notify_all();
        for (int64_t i; (i = next.fetch_add(1)) < n;) {
            f(i);
        }
        lk.lock();
        done_cv.wait(lk, [&] { return active == 0; });
    }
};

int g_threads = 0;
pool * g_pool = nullptr;
std::mutex g_pool_mu;
thread_local bool tl_in_pool = false;
}

int n_threads() {
    if (g_threads <= 0) {
        g_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    }
    return g_threads;
}

void set_threads(int n) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    delete g_pool;
    g_pool = nullptr;
    g_threads = n;
}

void parallel_for(int64_t n, const std::function<void(int64_t)> & fn) {
    if (n <= 0) {
        return;
    }
    if (n == 1 || tl_in_pool || n_threads() == 1) {
        for (int64_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    std::lock_guard<std::mutex> lk(g_pool_mu);
    if (!g_pool) {
        g_pool = new pool(n_threads());
    }
    const std::function<void(int64_t)> wrapped = [&](int64_t i) {
        const bool prev = tl_in_pool;
        tl_in_pool = true;
        fn(i);
        tl_in_pool = prev;
    };
    g_pool->run(n, wrapped);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string hex(const uint8_t * d, size_t n) {
    static const char * hx = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += hx[d[i] >> 4];
        s += hx[d[i] & 15];
    }
    return s;
}

namespace {

uint32_t red31(uint64_t v) {
    v = (v & M31) + (v >> 31);
    v = (v & M31) + (v >> 31);
    return static_cast<uint32_t>(v >= M31 ? v - M31 : v);
}

uint32_t signed31(int64_t v) {
    const uint32_t r = red31(v < 0 ? -uint64_t(v) : uint64_t(v));
    return v < 0 && r ? M31 - r : r;
}

uint32_t add31(uint32_t a, uint32_t b) {
    const uint32_t v = a + b;
    return v >= M31 ? v - M31 : v;
}

uint32_t sub31(uint32_t a, uint32_t b) { return a >= b ? a - b : M31 - b + a; }

int rank31(std::vector<uint32_t> a, int r) {
    int rank = 0;
    for (int j = 0; j < r; ++j) {
        int pivot = rank;
        while (pivot < r && !a[pivot * r + j]) ++pivot;
        if (pivot == r) continue;
        for (int c = j; c < r; ++c) std::swap(a[pivot * r + c], a[rank * r + c]);
        uint32_t base = a[rank * r + j], inv = 1;
        for (uint32_t e = M31 - 2; e; e >>= 1) {
            if (e & 1) inv = red31(uint64_t(inv) * base);
            base = red31(uint64_t(base) * base);
        }
        for (int i = rank + 1; i < r; ++i) {
            const uint32_t f = red31(uint64_t(a[i * r + j]) * inv);
            for (int c = j + 1; c < r; ++c) a[i * r + c] = sub31(a[i * r + c], red31(uint64_t(f) * a[rank * r + c]));
        }
        ++rank;
    }
    return rank;
}

bool admissible31(const std::vector<uint32_t> & w) {
    if (rank31(w, R) < R - RANK_SLACK) return false;
    constexpr int side = R / 4;
    std::vector<uint32_t> part(side * side), unfold(16 * 16);
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < side; ++i) {
                std::copy_n(&w[(a * side + i) * R + b * side], side, &part[i * side]);
            }
            if (a != b && rank31(part, side) < MIN_OFFDIAG_SUB_RANK) return false;
            for (int i = 0; i < 4; ++i) {
                std::copy_n(&part[i * side], 4, &unfold[(a * 4 + b) * 16 + i * 4]);
            }
        }
    }
    return rank31(unfold, 16) >= KRON_MIN_RANK;
}

std::vector<uint32_t> noise31(const header & h, kind which, int idx) {
    std::vector<uint32_t> v(R * R);
    const uint8_t tag = which;
    for (uint32_t attempt = 0;; ++attempt) {
        auto stream = ts(ds::NOISE)
                          .absorb("lpn-pouw/noise/v1", 17)
                          .absorb(h.sigma.data(), 32)
                          .absorb_u64(h.eta)
                          .absorb(h.root.data(), 32)
                          .absorb(&tag, 1)
                          .absorb_u32(idx)
                          .absorb_u32(attempt)
                          .reader();
        for (auto & e : v) e = stream.next_below(M31);
        if ((which != ER && which != FL) || rank31(v, R) == R) return v;
    }
}

// A split at bit 16 lets each sum span up to 32768 products in uint64_t.
void product31(const uint32_t * a, int64_t lda, const uint32_t * b, int64_t ldb, int depth, uint32_t * out, int cols) {
    constexpr int lanes = 16;
    GGML_ASSERT(cols % lanes == 0 && depth <= 32768);
    for (int j = 0; j < cols; j += lanes) {
        uint64_t lo[lanes] = {}, hi[lanes] = {};
        for (int z = 0; z < depth; ++z) {
            uint32_t x = a[z * lda];
            for (int c = 0; c < lanes; ++c) {
                uint32_t y = b[z * ldb + j + c];
                lo[c] += uint64_t(x & 65535) * y;
                hi[c] += uint64_t(x >> 16) * y;
            }
        }
        for (int c = 0; c < lanes; ++c) out[j + c] = red31(lo[c] + (uint64_t(red31(hi[c])) << 16));
    }
}

uint32_t dot31(const uint32_t * a, const uint32_t * b, int64_t n) {
    uint64_t sum = 0;
    for (int64_t i = 0; i < n; ++i) sum += red31(uint64_t(a[i]) * b[i]);
    return red31(sum);
}

digest job_root31(const digest & a, const registered_ptq1_weight & w, int64_t m) {
    return ts(ds::NODE)
        .absorb("lpn-pouw/job-root/v1", 20)
        .absorb(a.data(), 32)
        .absorb(w.root.data(), 32)
        .absorb_u32(m)
        .absorb_u32(w.k)
        .absorb_u32(w.n)
        .absorb_u32(R)
        .digest_out();
}

digest strip_hash31(int bi, int bl, uint8_t su, const uint32_t * src, int64_t stride) {
    ts h(ds::LEAF);
    h.absorb("LA", 2).absorb(&su, 1).absorb_u32(bi).absorb_u32(bl);
    for (int row = 0; row < SUB; ++row) h.absorb(src + row * stride, R * sizeof(uint32_t));
    return h.digest_out();
}

void prefix31(const header & h, uint8_t pre[RATE]) {
    h.rate_prefix(pre);
    memset(pre + 72, 0, RATE - 72);
    memcpy(pre + 72, "LPN-POUW-V1", 11);
}

uint64_t ticket31(const header & h, const mine_stats & at, const uint32_t * tile, int stride) {
    uint8_t pre[RATE], meta[10] = {};
    prefix31(h, pre);
    memcpy(meta + 2, &at.bi, 2);
    memcpy(meta + 4, &at.bl, 2);
    memcpy(meta + 6, &at.bj, 2);
    meta[8] = at.su;
    meta[9] = at.sv;
    ts hash(ds::TICKET);
    hash.absorb(pre, RATE).absorb(meta, sizeof(meta));
    for (int i = 0; i < SUB; ++i) hash.absorb(tile + i * stride, SUB * sizeof(uint32_t));
    uint64_t value;
    memcpy(&value, hash.digest_out().data(), 8);
    return value;
}

} // namespace

bool lpn_shape(int64_t m, int64_t k, int64_t n) {
    return m > 0 && k > 0 && n > 0 && m % SUB == 0 && k % R == 0 && n % R == 0 && m <= 65535 * R && k / R <= 65535 && n / R <= 65535 &&
           m * k <= UINT32_MAX && m * n <= UINT32_MAX && n * (k / R) * PTQ1_BLOCK_BYTES <= UINT32_MAX;
}

void lpn_midstate(const header & h, uint64_t mid[25]) {
    uint8_t pre[RATE];
    prefix31(h, pre);
    memset(mid, 0, 25 * sizeof(uint64_t));
    memcpy(mid, pre, RATE);
    keccak_p12(mid);
}

void lpn_job::commit(header & h, const registered_ptq1_weight & weight) {
    GGML_ASSERT(lpn_shape(m, k, n) && weight.k == k && weight.n == n && a.size() == size_t(m * k));
    const int64_t kt = k / R;
    std::vector<digest> leaves(m / SUB * kt);
    parallel_for(leaves.size(), [&](int64_t idx) {
        int bi = idx / (kt * (R / SUB));
        int ns = strips_in_tile(m, bi);
        int rem = idx % (kt * (R / SUB));
        int bl = rem / ns, su = rem % ns;
        leaves[idx] = strip_hash31(bi, bl, su, &a[(bi * R + su * SUB) * k + bl * R], k);
    });
    a_tree.build(std::move(leaves));
    h.root = job_root31(a_tree.root(), weight, m);
}

lpn_operands lpn_prepare(const lpn_job & job, const header & h, gpu_ctx * g) {
    const auto m = job.m, k = job.k, n = job.n;
    GGML_ASSERT(lpn_shape(m, k, n) && job.a.size() == size_t(m * k));
    const int64_t kt = k / R;
    std::vector<uint32_t> el(row_tiles(m) * R * R);
    parallel_for(row_tiles(m), [&](int64_t i) {
        auto b = noise31(h, EL, i);
        std::copy(b.begin(), b.end(), el.begin() + i * R * R);
    });
    lpn_operands op;
    op.el.assign(el.begin(), el.begin() + m * R);
    op.er.resize(R * k);
    op.fr.resize(R * n);
#ifdef DPW_HAVE_GPU
    if (g) {
        std::vector<uint32_t> er_blocks((size_t) kt * R * R);
        std::vector<uint32_t> fl_blocks((size_t) kt * R * R);
        parallel_for(kt + n / R, [&](int64_t l) {
            if (l >= kt) {
                int j = (int) (l - kt);
                auto fr = noise31(h, FR, j);
                for (int z = 0; z < R; ++z) std::copy_n(&fr[z * R], R, &op.fr[z * n + j * R]);
                return;
            }
            auto er = noise31(h, ER, (int) l), fl = noise31(h, FL, (int) l);
            std::copy(er.begin(), er.end(), er_blocks.begin() + (size_t) l * R * R);
            std::copy(fl.begin(), fl.end(), fl_blocks.begin() + (size_t) l * R * R);
            for (int u = 0; u < R; ++u) std::copy_n(&er[u * R], R, &op.er[u * k + l * R]);
        });
        std::string err;
        if (!gpu_lpn_prepare_slabs(g, m, k, job.a.data(), op.el.data(), er_blocks.data(), fl_blocks.data(), op.a1, op.pl, nullptr, err)) {
            throw std::runtime_error(err);
        }
        return op;
    }
#else
    (void) g;
#endif
    op.a1.resize(m * k);
    op.pl.resize(m * k);
    parallel_for(kt + n / R, [&](int64_t l) {
        if (l >= kt) {
            int j = (int) (l - kt);
            auto fr = noise31(h, FR, j);
            for (int z = 0; z < R; ++z) std::copy_n(&fr[z * R], R, &op.fr[z * n + j * R]);
            return;
        }
        auto er = noise31(h, ER, (int) l), fl = noise31(h, FL, (int) l);
        for (int u = 0; u < R; ++u) std::copy_n(&er[u * R], R, &op.er[u * k + l * R]);
        for (int64_t i = 0; i < m; ++i) {
            const int64_t off = i * k + l * R;
            product31(&el[i * R], 1, er.data(), R, R, &op.a1[off], R);
            for (int z = 0; z < R; ++z) op.a1[off + z] = add31(op.a1[off + z], job.a[off + z]);
            product31(&op.a1[off], 1, fl.data(), R, R, &op.pl[off], R);
        }
    });
    return op;
}

void lpn_mine_cpu(const lpn_job & job, const header & h, const tern_weight & w, const lpn_operands & op, uint64_t target,
                  std::vector<uint32_t> & c, mine_stats & st) {
    const auto m = job.m, k = w.k, n = w.n;
    c.assign(m * n, 0);
    std::vector<mine_stats> stats(m / SUB * (n / R));
    parallel_for(stats.size(), [&](int64_t idx) {
        const int i = idx / (n / R), j = idx % (n / R);
        uint32_t tile[SUB * R];
        auto & best = stats[idx];
        for (int l = 0; l < k / R; ++l) {
            for (int u = 0; u < SUB; ++u) product31(&op.pl[(i * SUB + u) * k + l * R], 1, &op.fr[j * R], n, R, &tile[u * R], R);
            for (int v = 0; v < R; ++v) {
                int8_t wt[R];
                w.decode_block(j * R + v, l, wt);
                for (int u = 0; u < SUB; ++u) {
                    int64_t sum = 0;
                    const auto * a1 = &op.a1[(i * SUB + u) * k + l * R];
                    for (int z = 0; z < R; ++z) sum += int64_t(a1[z]) * wt[z];
                    auto & e = tile[u * R + v];
                    e = add31(e, signed31(sum));
                    auto & ce = c[(i * SUB + u) * n + j * R + v];
                    ce = add31(ce, e);
                }
            }
            for (int sv = 0; sv < R / SUB; ++sv) {
                mine_stats one;
                one.bi = i / (R / SUB);
                one.su = i % (R / SUB);
                one.bl = l;
                one.bj = j;
                one.sv = sv;
                one.best = ticket31(h, one, tile + sv * SUB, R);
                one.winners = one.best < target;
                one.subtiles = 1;
                best.merge(one);
            }
        }
    });
    st = {};
    for (const auto & tile : stats) st.merge(tile);
}

void lpn_denoise(const lpn_job & job, const tern_weight & w, const lpn_operands & op, int64_t rows, std::vector<uint32_t> & c,
                 const lpn_gemm_fn & gpu) {
    const auto k = w.k, n = w.n;
    GGML_ASSERT(rows > 0 && rows <= job.m && c.size() >= size_t(rows * n));
    const int64_t m = (rows + SUB - 1) / SUB * SUB;
    std::vector<uint32_t> d(m * k), dw;
    for (int64_t i = 0; i < rows * k; ++i) d[i] = sub31(op.a1[i], job.a[i]);
    if (gpu) {
        gpu(d.data(), m, rows, dw);
    } else {
        dw.resize(rows * n);
        parallel_for(n, [&](int64_t j) {
            std::vector<int8_t> col(k);
            for (int l = 0; l < k / R; ++l) w.decode_block(j, l, &col[l * R]);
            for (int64_t i = 0; i < rows; ++i) {
                int64_t sum = 0;
                for (int64_t z = 0; z < k; ++z) sum += int64_t(d[i * k + z]) * col[z];
                dw[i * n + j] = signed31(sum);
            }
        });
    }
    c.resize(rows * n);
    parallel_for(rows, [&](int64_t i) {
        uint32_t s[R] = {};
        for (int l = 0; l < k / R; ++l) {
            for (int z = 0; z < R; ++z) s[z] = add31(s[z], op.pl[i * k + l * R + z]);
        }
        for (int j = 0; j < n; j += R) {
            uint32_t corr[R];
            product31(s, 1, &op.fr[j], n, R, corr, R);
            for (int z = 0; z < R; ++z) c[i * n + j + z] = sub31(sub31(c[i * n + j + z], dw[i * n + j + z]), corr[z]);
        }
    });
}

namespace {
std::vector<uint32_t> opened_block31(const ptq1_weight_opening & opening) {
    std::vector<uint32_t> w(R * R);
    for (int v = 0; v < R; ++v) {
        int8_t tr[R];
        ptq1_0_decode_trits(&opening.blocks[v * PTQ1_BLOCK_BYTES], tr);
        for (int z = 0; z < R; ++z) w[z * R + v] = signed31(tr[z] * opening.q[v]);
    }
    return w;
}

std::array<uint32_t, SUB * SUB> opened_tile31(const header & h, const lpn_proof & pf, const std::vector<uint32_t> & w) {
    const auto & at = pf.at;
    auto el = noise31(h, EL, at.bi), er = noise31(h, ER, at.bl), fl = noise31(h, FL, at.bl), fr = noise31(h, FR, at.bj);
    uint32_t b[R * SUB];
    for (int z = 0; z < R; ++z) {
        product31(&fl[z * R], 1, &fr[at.sv * SUB], R, R, &b[z * SUB], SUB);
        for (int v = 0; v < SUB; ++v) b[z * SUB + v] = add31(b[z * SUB + v], w[z * R + at.sv * SUB + v]);
    }
    std::array<uint32_t, SUB * SUB> tile;
    for (int u = 0; u < SUB; ++u) {
        uint32_t a[R];
        product31(&el[(at.su * SUB + u) * R], 1, er.data(), R, R, a, R);
        for (int z = 0; z < R; ++z) a[z] = add31(a[z], pf.strip[u * R + z]);
        product31(a, 1, b, SUB, R, &tile[u * SUB], SUB);
    }
    return tile;
}
} // namespace

lpn_proof lpn_open(const lpn_job & job, const header & h, const tern_weight & w, const merkle & tree, const mine_stats & at) {
    if (!lpn_shape(job.m, job.k, job.n) || job.a.size() != size_t(job.m * job.k) || w.k != job.k || w.n != job.n || at.bi >= row_tiles(job.m) ||
        at.bl >= job.k / R || at.bj >= job.n / R || at.su >= strips_in_tile(job.m, at.bi) || at.sv >= R / SUB) {
        throw std::invalid_argument("invalid LPN tile coordinates");
    }
    lpn_proof pf;
    pf.at = at;
    pf.a_root = job.a_tree.root();
    pf.path = job.a_tree.path(act_leaf_index(job.m, job.k, 0, at.bi, at.bl, at.su));
    pf.strip.resize(SUB * R);
    for (int i = 0; i < SUB; ++i) std::copy_n(&job.a[(at.bi * R + at.su * SUB + i) * job.k + at.bl * R], R, &pf.strip[i * R]);
    tile_proof loc{};
    loc.l = at.bl;
    loc.j = at.bj;
    pf.weight = open_weight_block_ptq1(tree, w, loc);
    pf.tile = opened_tile31(h, pf, opened_block31(pf.weight));
    return pf;
}

bool lpn_verify(const header & h, int64_t m, const registered_ptq1_weight & w, const lpn_proof & pf, uint64_t target) {
    const auto & at = pf.at;
    if (!lpn_shape(m, w.k, w.n) || at.bi >= row_tiles(m) || at.bl >= w.k / R || at.bj >= w.n / R || at.su >= strips_in_tile(m, at.bi) ||
        at.sv >= R / SUB || pf.weight.blocks.size() != R * PTQ1_BLOCK_BYTES || pf.weight.q.size() != R || pf.strip.size() != SUB * R ||
        job_root31(pf.a_root, w, m) != h.root)
        return false;
    for (auto e : pf.strip)
        if (e >= M31) return false;
    const uint64_t ticket = ticket31(h, at, pf.tile.data(), SUB);
    if (ticket != at.best || ticket >= target) return false;
    auto depth = [](size_t leaves) {
        size_t d = 0;
        for (size_t n = 1; n < leaves; n *= 2) ++d;
        return d;
    };
    if (pf.path.size() != depth(m / SUB * (w.k / R)) || pf.weight.path.size() != depth(w.k / R * (w.n / R))) return false;
    if (!merkle_verify(pf.a_root, strip_hash31(at.bi, at.bl, at.su, pf.strip.data(), R), act_leaf_index(m, w.k, 0, at.bi, at.bl, at.su),
                       pf.path))
        return false;
    if (!merkle_verify(w.root, ptq1_block_leaf_hash(at.bl, at.bj, pf.weight.blocks.data(), pf.weight.q.data()), at.bl * (w.n / R) + at.bj,
                       pf.weight.path))
        return false;
    auto block = opened_block31(pf.weight);
    return admissible31(block) && pf.tile == opened_tile31(h, pf, block);
}

lpn_result lpn_solve(const lpn_job & job, const header & h, const tern_weight & w, const lpn_operands & op, int64_t rows, uint64_t target,
                     gpu_ctx * g, gpu_weight * gw) {
    lpn_result out;
    const double start = now_ms();
#ifdef DPW_HAVE_GPU
    if (g && gw) {
        double mine_gpu = 0, den_gpu = 0;
        std::string err;
        const uint32_t * el_ptr = op.el.size() >= (size_t) rows * R ? op.el.data() : nullptr;
        const uint32_t * er_ptr = op.er.size() == (size_t) R * (size_t) job.k ? op.er.data() : nullptr;
        if (!gpu_lpn_solve_and_denoise(g, gw, job.m, job.k, job.n, rows, h, job.a.data(), op.a1.data(), op.pl.data(),
                                       op.fr.data(), el_ptr, er_ptr, target, out.y, out.stats, mine_gpu, den_gpu, err)) {
            throw std::runtime_error(err);
        }
        const double total_wall = now_ms() - start;
        out.kernel_ms = mine_gpu;
        out.denoise_ms = den_gpu;
        out.mine_ms = std::max(mine_gpu, total_wall - den_gpu);
        return out;
    }
#endif
    (void) g;
    (void) gw;
    lpn_mine_cpu(job, h, w, op, target, out.y, out.stats);
    out.mine_ms = now_ms() - start;
    const double t0 = now_ms();
    lpn_denoise(job, w, op, rows, out.y);
    out.denoise_ms = now_ms() - t0;
    return out;
}

lpn_profile lpn_parameters(int64_t k, security_level sec) {
    if (k <= 2 * LPN_DIM || k > 65535 * R || k % R) throw std::invalid_argument("LPN requires a tiled K > 2048");
    lpn_profile p;
    double log_choose = 0, acc = -INFINITY;
    for (int w = 1; w <= k; ++w) {
        log_choose += std::log2(double(k - w + 1) / w);
        const double term = log_choose + (w - 1) * std::log2(double(M31 - 1)) - LPN_DIM * std::log2(double(M31));
        acc = std::max(acc, term) + std::log2(1 + std::exp2(-std::abs(acc - term)));
        if (acc > -40) {
            p.dual_weight = w;
            break;
        }
    }
    const double floor = sec == security_level::standard_128 ? 130 : 85;
    while (p.dual_bits < floor || p.prange_bits < floor) {
        const auto left = k - p.errors++;
        p.dual_bits -= std::log2(double(left - p.dual_weight) / left);
        p.prange_bits -= std::log2(double(left - LPN_DIM) / left);
    }
    return p;
}

lpn_basis::lpn_basis(int64_t width, const digest & seed, gpu_ctx * g) : k(width) {
    if (!lpn_shape(SUB, k, R) || k <= 2 * LPN_DIM) throw std::invalid_argument("invalid LPN basis dimension");
    lt.resize(LPN_DIM * k);
    parallel_for(LPN_DIM, [&](int64_t i) {
        auto st = ts(ds::KEYGEN).absorb(seed.data(), 32).absorb("lpn_mask/L", 10).absorb_u32(k).absorb_u32(LPN_DIM).absorb_u32(i).reader();
        for (int z = 0; z < k; ++z) lt[i * k + z] = st.next_below(M31);
    });
#ifdef DPW_HAVE_GPU
    if (g) {
        std::string err;
        g_lt = gpu_m31_upload(g, lt.data(), lt.size(), err);
        if (!g_lt) throw std::runtime_error("LPN basis GPU upload failed: " + err);
    }
#endif
}

lpn_basis::~lpn_basis() {
#ifdef DPW_HAVE_GPU
    if (g_lt) gpu_m31_free(g_lt);
#endif
}

namespace {
field_stream lpn_stream(const digest & key, const char * label, uint64_t sequence, uint32_t row, uint32_t party) {
    return ts(ds::NOISE).absorb(key.data(), 32).absorb(label, strlen(label)).absorb_u64(sequence).absorb_u32(row).absorb_u32(party).reader();
}

struct lpn_error {
    int block, byte, digit;
    uint32_t value;
};

// The dealer supplies Boolean Beaver triples to the other two custodians.
// Only those two open the differences from the random triple.
using xor_pair = std::array<uint32_t, 2>;
xor_pair and_shared(xor_pair x, xor_pair y, field_stream & random) {
    uint64_t r = random.next_u64();
    uint32_t a = uint32_t(r), b = uint32_t(r >> 32);
    r = random.next_u64();
    uint32_t a0 = uint32_t(r), b0 = uint32_t(r >> 32), c0 = uint32_t(random.next_u64());
    const uint32_t d = (x[0] ^ a0) ^ (x[1] ^ (a ^ a0));
    const uint32_t e = (y[0] ^ b0) ^ (y[1] ^ (b ^ b0));
    return {c0 ^ (d & b0) ^ (e & a0) ^ (d & e), (c0 ^ (a & b)) ^ (d & (b ^ b0)) ^ (e & (a ^ a0))};
}

// Centered M31 to F_p61. The dealer knows r. Only the evaluators open d = x + half + r (mod M31).
// Their private comparison [r > d] supplies the wrap bit in x = d - r + M31 [r > d] - half.
std::array<uint64_t, 3> lift_shared31(const std::array<uint32_t, 3> & x, int dealer, field_stream & rnd) {
    const int a = (dealer + 1) % 3, b = (dealer + 2) % 3;
    const uint32_t r = rnd.next_below(M31);
    std::array<uint32_t, 3> pad;
    pad[a] = rnd.next_below(M31);
    pad[b] = rnd.next_below(M31);
    pad[dealer] = sub31(sub31(r, pad[a]), pad[b]);
    uint32_t d = M31 / 2;
    for (int c = 0; c < 3; ++c) d = add31(d, add31(x[c], pad[c]));
    const uint32_t r0 = uint32_t(rnd.next_u64());
    xor_pair generate{r0 & ~d, (r ^ r0) & ~d}, propagate{~(r0 ^ d), r ^ r0};
    for (int shift = 1; shift <= 16; shift *= 2) {
        auto carries = and_shared(propagate, {generate[0] << shift, generate[1] << shift}, rnd);
        generate[0] ^= carries[0];
        generate[1] ^= carries[1];
        if (shift < 16) propagate = and_shared(propagate, {propagate[0] << shift, propagate[1] << shift}, rnd);
    }
    const uint32_t bit = rnd.next_u64() & 1, bit0 = rnd.next_u64() & 1;
    uint32_t opened = (((generate[0] >> 30) & 1) ^ bit0) ^ (((generate[1] >> 30) & 1) ^ (bit ^ bit0));
    uint64_t ba = rnd.next_below(P61_PRIME), bb = sub_p61(bit, ba);
    if (opened) {
        ba = sub_p61(1, ba);
        bb = sub_p61(0, bb);
    }
    const uint64_t ra = rnd.next_below(P61_PRIME), rb = sub_p61(r, ra);
    std::array<uint64_t, 3> out;
    out[a] = sub_p61(add_p61(d, reduce_p61_u128((unsigned __int128)M31 * ba)), add_p61(M31 / 2, ra));
    out[b] = sub_p61(reduce_p61_u128((unsigned __int128)M31 * bb), rb);
    out[dealer] = rnd.next_below(P61_PRIME);
    out[a] = sub_p61(out[a], out[dealer]);
    return out;
}
} // namespace

lpn_weight::lpn_weight(const tern_weight & w, security_level sec, const lpn_basis & pub, const digest & seed,
                       const hint_gemm_fn & gpu, gpu_ctx * g, gpu_weight * gw)
    : k(w.k), n(w.n), profile(lpn_parameters(w.k, sec)), basis(pub), weight(w), g_ctx(g), g_weight(gw) {
    if (k != pub.k || !lpn_shape(SUB, k, n) || !w.blocks || (!w.q.empty() && w.q.size() != size_t(n * (k / R))) ||
        std::find(w.q.begin(), w.q.end(), INT8_MIN) != w.q.end())
        throw std::invalid_argument("invalid LPN weight");
    auto meta = compute_weight_meta(w);
    output_bound = 128 * meta.col_l1_max;
    if (2 * output_bound >= M31) throw std::invalid_argument("LPN centered product may wrap");
    binding = ts(ds::KEYGEN).absorb(seed.data(), 32).absorb(meta.w_digest.data(), 32).digest_out();
    auto derive = [&](const char * label, uint32_t party) {
        return ts(ds::KEYGEN).absorb(seed.data(), 32).absorb(binding.data(), 32).absorb(label, strlen(label)).absorb_u32(party).digest_out();
    };
    input_seed = derive("lpn/input", 0);
    lift_seed = derive("lpn/lift", 0);
    for (int p = 0; p < 3; ++p) {
        custodian_seed[p] = derive("lpn/custodian", p);
        pair_seed[p] = derive("lpn/pair", p);
    }
    ltw.resize(LPN_DIM * n);
    std::vector<int8_t> wi8;
    if (!gpu) tern_weight_decode_all(w, wi8);
    for (int base = 0; base < LPN_DIM; base += 32) {
        std::vector<int8_t> limb(32 * k);
        for (int shift = 0; shift < 31; shift += 7) {
            for (int64_t j = 0; j < 32 * k; ++j) limb[j] = (basis.lt[base * k + j] >> shift) & 127;
            std::vector<int32_t> acc;
            if (gpu) {
                if (!gpu(limb.data(), 32, acc) || acc.size() != size_t(32 * n)) throw std::runtime_error("GPU LPN hint product failed");
            } else {
                acc.resize(32 * n);
                gemm_i8_tn(limb.data(), k, wi8.data(), k, 32, n, k, acc.data(), n);
            }
            const int64_t scale = int64_t(1) << shift;
            for (int64_t j = 0; j < 32 * n; ++j) ltw[base * n + j] = add31(ltw[base * n + j], signed31(acc[j] * scale));
        }
    }
    for (int p = 0; p < 3; ++p) {
        probe[p].resize(4 * n);
        wprobe[p].resize(4 * k);
        auto st = lpn_stream(pair_seed[p], "lpn/pair/probes", 0, 0, p);
        for (auto & v : probe[p]) v = st.next_below(M31);
    }
    parallel_for(k / R, [&](int64_t l) {
        int64_t sums[3][4][R] = {};
        for (int j = 0; j < n; ++j) {
            int8_t tr[R];
            w.decode_block(j, l, tr);
            for (int p = 0; p < 3; ++p)
                for (int z = 0; z < 4; ++z) {
                    const int64_t r = probe[p][z * n + j];
                    for (int i = 0; i < R; ++i) sums[p][z][i] += tr[i] * r;
                }
        }
        for (int p = 0; p < 3; ++p)
            for (int z = 0; z < 4; ++z)
                for (int i = 0; i < R; ++i) wprobe[p][z * k + l * R + i] = signed31(sums[p][z][i]);
    });
#ifdef DPW_HAVE_GPU
    if (g_ctx && g_weight && basis.g_lt) {
        std::string err;
        g_ltw = gpu_m31_upload(g_ctx, ltw.data(), ltw.size(), err);
        if (!g_ltw) throw std::runtime_error("LPN hint GPU upload failed: " + err);
        std::vector<uint32_t> wp_flat((size_t) 12 * (size_t) k);
        for (int p = 0; p < 3; ++p) {
            std::copy(wprobe[p].begin(), wprobe[p].end(), wp_flat.begin() + (size_t) p * 4 * (size_t) k);
        }
        g_wprobe = gpu_m31_upload(g_ctx, wp_flat.data(), wp_flat.size(), err);
        if (!g_wprobe) {
            gpu_m31_free(g_ltw);
            g_ltw = nullptr;
            throw std::runtime_error("LPN wprobe GPU upload failed: " + err);
        }
    }
#endif
}

lpn_weight::~lpn_weight() {
#ifdef DPW_HAVE_GPU
    if (g_ltw) gpu_m31_free(g_ltw);
    if (g_wprobe) gpu_m31_free(g_wprobe);
#endif
}

lpn_batch lpn_weight::mask(const int32_t * x, int64_t rows) {
    if (!x || rows <= 0 || rows > 65535 * R || !lpn_shape((rows + SUB - 1) / SUB * SUB, k, n) || pending || retired || sequence == UINT64_MAX)
        throw std::invalid_argument("invalid or retired LPN batch");
    for (int64_t i = 0; i < rows * k; ++i)
        if (x[i] < -128 || x[i] > 127) throw std::invalid_argument("LPN input outside int8");
    lpn_batch batch;
    batch.id = ++sequence;
    batch.binding = binding;
    batch.owner = this;
#ifdef DPW_HAVE_GPU
    if (g_ctx && g_weight && g_ltw && g_wprobe && basis.g_lt) {
        const int64_t total_rows = 3 * rows;
        const int64_t te = profile.errors;
        std::vector<uint32_t> h_all((size_t) total_rows * LPN_DIM);
        std::vector<uint32_t> err_pos((size_t) total_rows * (size_t) te);
        std::vector<uint32_t> err_val((size_t) total_rows * (size_t) te);
        parallel_for(total_rows, [&](int64_t idx) {
            const int c = (int) (idx / rows);
            const int64_t i = idx % rows;
            auto st = lpn_stream(custodian_seed[c], "lpn/custodian/mask", sequence, (uint32_t) i, (uint32_t) c);
            uint32_t * hp = &h_all[(size_t) idx * LPN_DIM];
            for (int z = 0; z < LPN_DIM; ++z) hp[z] = (uint32_t) st.next_below(M31);
            std::vector<uint64_t> seen((size_t) (k + 63) / 64, 0);
            std::vector<std::pair<uint32_t, uint32_t>> pairs;
            pairs.reserve((size_t) te);
            while ((int64_t) pairs.size() < te) {
                const uint32_t pos = (uint32_t) st.next_below((uint64_t) k);
                const uint64_t bit = 1ULL << (pos & 63u);
                if (seen[pos >> 6] & bit) continue;
                seen[pos >> 6] |= bit;
                pairs.push_back({pos, (uint32_t) (1 + st.next_below(M31 - 1))});
            }
            std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            uint32_t * pp = &err_pos[(size_t) idx * (size_t) te];
            uint32_t * vp = &err_val[(size_t) idx * (size_t) te];
            for (int64_t s = 0; s < te; ++s) {
                pp[s] = pairs[(size_t) s].first;
                vp[s] = pairs[(size_t) s].second;
            }
        });
        gpu_lpn_mask_in in{rows, k, n, te, x, h_all.data(), err_pos.data(), err_val.data()};
        gpu_lpn_mask_out out;
        std::string err;
        if (!gpu_lpn_mask_and_correct(g_ctx, g_weight, basis.g_lt, g_ltw, g_wprobe, in, out, err)) {
            throw std::runtime_error("GPU LPN mask failed: " + err);
        }
        batch.masked = std::move(out.masked);
        batch.correction = std::move(out.correction);
        batch.dots = std::move(out.dots);
        batch.gpu_ms = out.gpu_ms;
        pending = true;
        return batch;
    }
#endif
    batch.masked.assign(rows * k, 0);
    for (auto & v : batch.correction) v.resize(rows * n);
    for (auto & v : batch.dots) v.assign(rows * 4, 0);
    for (int c = 0; c < 3; ++c) {
        std::vector<uint32_t> h(rows * LPN_DIM);
        std::vector<std::vector<lpn_error>> errors(rows);
        parallel_for(rows, [&](int64_t i) {
            auto st = lpn_stream(custodian_seed[c], "lpn/custodian/mask", sequence, i, c);
            for (int z = 0; z < LPN_DIM; ++z) h[i * LPN_DIM + z] = st.next_below(M31);
            std::vector<bool> seen(k);
            auto & sparse = errors[i];
            std::vector<uint32_t> msg(k);
            product31(&h[i * LPN_DIM], 1, basis.lt.data(), k, LPN_DIM, msg.data(), k);
            while (sparse.size() < size_t(profile.errors)) {
                int pos = st.next_below(k);
                if (seen[pos]) continue;
                seen[pos] = true;
                uint32_t v = 1 + st.next_below(M31 - 1);
                msg[pos] = add31(msg[pos], v);
                int e = pos % R;
                int byte = e < 80 ? e % 16 : e < 120 ? 16 + (e - 80) % 8 : 24 + e % 2;
                int digit = e < 80 ? e / 16 : e < 120 ? (e - 80) / 8 : (e - 120) / 2;
                sparse.push_back({pos / R, byte, digit, v});
            }
            auto s1 = lpn_stream(input_seed, "lpn/input/share", sequence, i, 1);
            auto s2 = lpn_stream(input_seed, "lpn/input/share", sequence, i, 2);
            for (int z = 0; z < k; ++z) {
                uint32_t share;
                if (c == 0)
                    share = sub31(sub31(signed31(x[i * k + z]), s1.next_below(M31)), s2.next_below(M31));
                else
                    share = (c == 1 ? s1 : s2).next_below(M31);
                msg[z] = add31(msg[z], share);
                batch.masked[i * k + z] = add31(batch.masked[i * k + z], msg[z]);
            }
            for (int p = 0; p < 3; ++p)
                for (int z = 0; z < 4; ++z) {
                    auto & v = batch.dots[p][4 * i + z];
                    v = add31(v, dot31(msg.data(), &wprobe[p][z * k], k));
                }
        });
        parallel_for(rows * (n / R), [&](int64_t task) {
            const int i = task / (n / R), j0 = task % (n / R) * R;
            auto * corr = &batch.correction[c][i * n + j0];
            product31(&h[i * LPN_DIM], 1, &ltw[j0], n, LPN_DIM, corr, R);
            for (int v = 0; v < R; ++v) {
                int64_t sum = 0;
                size_t base = size_t(j0 + v) * (k / R);
                for (const auto & e : errors[i]) {
                    size_t block = base + e.block;
                    const int tr = g_trits.t[weight.blocks[block * PTQ1_BLOCK_BYTES + e.byte]][e.digit];
                    sum += int64_t(e.value) * tr * (weight.q.empty() ? 1 : weight.q[block]);
                }
                corr[v] = add31(corr[v], signed31(sum));
            }
        });
    }
    pending = true;
    return batch;
}

bool lpn_weight::settle(lpn_batch && batch, const std::vector<uint32_t> & y, cmlwe_shares * sealed, std::vector<int64_t> * clear) {
    if (!pending || retired || batch.owner != this || batch.binding != binding || batch.id != sequence) return false;
    pending = false;
    const auto count = batch.correction[0].size();
    if (!count || count % n || y.size() != count || std::any_of(y.begin(), y.end(), [](uint32_t v) { return v >= M31; })) {
        retired = true;
        return false;
    }
    const int64_t rows = count / n;
    std::atomic<bool> probes_ok{true};
    parallel_for(rows, [&](int64_t i) {
        if (!probes_ok.load(std::memory_order_relaxed)) return;
        for (int p = 0; p < 3; ++p)
            for (int z = 0; z < 4; ++z) {
                if (dot31(&y[i * n], &probe[p][z * n], n) != batch.dots[p][4 * i + z]) {
                    probes_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
    });
    if (!probes_ok.load(std::memory_order_relaxed)) {
        retired = true;
        return false;
    }
    if (sealed)
        for (auto & v : sealed->z) v.resize(count);
    if (clear) clear->resize(count);
    parallel_for((count + 63) / 64, [&](int64_t blk) {
        auto mask12 = lpn_stream(pair_seed[1], "lpn/pair12/output", sequence, blk, 1);
        auto lift = lpn_stream(lift_seed, "lpn/field-conversion", sequence, blk, 0);
        for (size_t i = blk * 64; i < std::min(count, size_t(blk + 1) * 64); ++i) {
            const uint32_t mask = mask12.next_below(M31);
            const uint32_t y0 = add31(y[i], mask);
            const std::array<uint32_t, 3> sh{sub31(y0, batch.correction[0][i]), sub31(sub31(0, mask), batch.correction[1][i]),
                                             sub31(0, batch.correction[2][i])};
            if (sealed) {
                auto s = lift_shared31(sh, i % 3, lift);
                for (int p = 0; p < 3; ++p) sealed->z[p][i] = s[p];
            }
            if (clear) {
                const uint32_t v = add31(add31(sh[0], sh[1]), sh[2]);
                (*clear)[i] = v > M31 / 2 ? int64_t(v) - M31 : int64_t(v);
            }
        }
    });
    return true;
}

} // namespace dpw
