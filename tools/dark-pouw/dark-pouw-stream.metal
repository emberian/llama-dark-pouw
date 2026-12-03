// StreamReinsPIRe server kernels, the Metal form of stream_common.glsl and stream_*.comp (see those for the layouts).
// Compiled at run time once per ring degree with DPW_N and DPW_LOGN.
#include <metal_stdlib>
using namespace metal;

#ifndef DPW_N
#define DPW_N 256
#define DPW_LOGN 8
#endif
#define N    uint(DPW_N)
#define LOGN uint(DPW_LOGN)
#define WG   256u
#define EPC  ((DPW_N) >= 256 ? (DPW_N) / 256 : 1)
#define BFPT ((DPW_N) >= 512 ? (DPW_N) / 512 : 1)

constant ulong QS = 18014398508400641UL;
constant ulong QC = 1081343UL;
constant ulong M54 = (1UL << 54) - 1UL;
constant ulong M27 = (1UL << 27) - 1UL;
constant ulong PAUX = 2104331932528386049UL;
constant ulong MU = 0x21d528a0abdd9fffUL;

inline void mul128(ulong a, ulong b, thread ulong & hi, thread ulong & lo) {
    const uint a0 = uint(a), a1 = uint(a >> 32), b0 = uint(b), b1 = uint(b >> 32);
    const ulong p00 = ulong(a0) * ulong(b0), p01 = ulong(a0) * ulong(b1), p10 = ulong(a1) * ulong(b0), p11 = ulong(a1) * ulong(b1);
    const ulong cross = (p00 >> 32) + (p01 & 0xFFFFFFFFUL) + (p10 & 0xFFFFFFFFUL);
    lo = (cross << 32) | (p00 & 0xFFFFFFFFUL);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (cross >> 32);
}
inline ulong mulhi64(ulong a, ulong b) {
    ulong hi, lo;
    mul128(a, b, hi, lo);
    return hi;
}
inline ulong addq(ulong a, ulong b) { const ulong s = a + b; return s >= QS ? s - QS : s; }
inline ulong fold64(ulong m) { const ulong t = (m >> 54) * QC + (m & M54); return t >= QS ? t - QS : t; }
inline ulong signed_to_q(long v) {
    const bool neg = v < 0;
    const ulong r = fold64(neg ? ulong(-v) : ulong(v));
    return (neg && r != 0) ? QS - r : r;
}
inline ulong mulq27(ulong h) { const ulong t = (h >> 27) * QC + ((h & M27) << 27); return t >= QS ? t - QS : t; }
inline ulong mulq(ulong a, ulong b) {
    ulong hi, lo, yh, yl;
    mul128(a, b, hi, lo);
    const ulong x1 = (hi << 10) | (lo >> 54), x0 = lo & M54;
    mul128(x1, QC, yh, yl);
    ulong t = (((yh << 10) | (yl >> 54)) * QC) + (yl & M54) + x0;
    for (uint i = 0; i < 3; ++i) t = t >= QS ? t - QS : t;
    return t;
}

inline uint rev(uint i) { return reverse_bits(i) >> (32u - LOGN); }
inline ulong addp(ulong a, ulong b) { const ulong s = a + b; return s >= PAUX ? s - PAUX : s; }
inline ulong subp(ulong a, ulong b) { return a >= b ? a - b : a + PAUX - b; }
inline ulong montmul(ulong a, ulong b) {
    ulong hi, lo;
    mul128(a, b, hi, lo);
    const ulong m = lo * MU;
    const ulong u = hi + mulhi64(m, PAUX) + (lo != 0 ? 1UL : 0UL);
    return u >= PAUX ? u - PAUX : u;
}
inline ulong mul_tw(device const ulong * tab, ulong x, uint w2) {
    const ulong r = x * tab[w2] - mulhi64(x, tab[w2 + 1]) * PAUX;
    return r >= PAUX ? r - PAUX : r;
}
inline ulong to_aux(long v) { return v >= 0 ? ulong(v) : PAUX - ulong(-v); }
inline long cen_aux(ulong v) { return v > (PAUX >> 1) ? long(v) - long(PAUX) : long(v); }

inline void cyc(device const ulong * tab, threadgroup ulong * sh, bool inv, uint t) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < LOGN; ++s) {
        const uint half_len = 1u << s;
        for (uint q = 0; q < BFPT; ++q) {
            const uint bf = t + WG * q;
            if (bf < N / 2) {
                const uint j = bf & (half_len - 1);
                const uint x = ((bf >> s) << (s + 1)) + j;
                uint idx = j * (N >> s);
                if (inv) idx = (2 * N - idx) & (2 * N - 1);
                const ulong u = sh[x];
                const ulong v = mul_tw(tab, sh[x + half_len], 2 * idx);
                sh[x] = addp(u, v);
                sh[x + half_len] = subp(u, v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct stream_push { uint a, b, c, d; };

kernel void stream_aux_col(constant stream_push & pc [[buffer(0)]], device const ulong * tab [[buffer(1)]], device ulong * S [[buffer(2)]],
                           device const uint * wp [[buffer(3)]], device const ulong * aspec [[buffer(4)]],
                           uint t [[thread_index_in_threadgroup]], uint i [[threadgroup_position_in_grid]]) {
    threadgroup ulong sh[DPW_N];
    const uint jb = pc.a, ncols = pc.b, kdim = pc.c, mode = pc.d;
    const uint col = jb * N + i;
    ulong fq[EPC];
    if (col >= ncols) {
        for (uint q = 0; q < EPC; ++q) fq[q] = 0;
    } else {
        const uint nb = (kdim + N - 1) / N;
        ulong alo[EPC], ahi[EPC];
        for (uint q = 0; q < EPC; ++q) { alo[q] = 0; ahi[q] = 0; }
        for (uint b = 0; b < nb; ++b) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = 0; q < EPC; ++q) {
                const uint idx = t + WG * q;
                const uint k = b * N + (idx == 0 ? 0 : N - idx);
                int w = 0;
                if (k < kdim) {
                    w = (mode & 2u) != 0 ? extract_bits(int(wp[(k >> 1) * ncols + col]), (k & 1u) * 16u, 16u)
                                         : extract_bits(int(wp[(k >> 2) * ncols + col]), (k & 3u) * 8u, 8u);
                }
                sh[rev(idx)] = mul_tw(tab, to_aux(idx == 0 ? long(w) : -long(w)), 2 * idx);
            }
            cyc(tab, sh, false, t);
            for (uint q = 0; q < EPC; ++q) {
                const uint j = t + WG * q;
                const ulong w = sh[j];
                alo[q] = addp(alo[q], montmul(aspec[(2 * b) * N + j], w));
                ahi[q] = addp(ahi[q], montmul(aspec[(2 * b + 1) * N + j], w));
            }
        }
        for (uint limb = 0; limb < 2; ++limb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = 0; q < EPC; ++q) sh[rev(t + WG * q)] = limb == 0 ? alo[q] : ahi[q];
            cyc(tab, sh, true, t);
            for (uint q = 0; q < EPC; ++q) {
                const uint idx = t + WG * q;
                const ulong c = ulong(cen_aux(mul_tw(tab, sh[idx], 4 * N + 2 * idx)));
                if (limb == 0) alo[q] = c; else ahi[q] = c;
            }
        }
        const ulong ninv = tab[6 * N + N / 2];
        for (uint q = 0; q < EPC; ++q) fq[q] = mulq(addq(signed_to_q(long(alo[q])), mulq27(signed_to_q(long(ahi[q])))), ninv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < EPC; ++q) {
        const uint idx = t + WG * q;
        const long c = fq[q] > (QS >> 1) ? long(fq[q]) - long(QS) : long(fq[q]);
        const long lo = long(ulong(c + (1L << 26)) & M27) - (1L << 26);
        const long hi = (c - lo) >> 27;
        sh[rev(idx)] = mul_tw(tab, to_aux((mode & 1u) != 0 ? hi : lo), 2 * idx);
    }
    cyc(tab, sh, false, t);
    for (uint q = 0; q < EPC; ++q) {
        const uint j = t + WG * q;
        S[ulong(j) * N + i] = sh[j];
    }
}

kernel void stream_aux_dft(constant stream_push & pc [[buffer(0)]], device const ulong * tab [[buffer(1)]], device ulong * S [[buffer(2)]],
                           uint t [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup ulong sh[DPW_N];
    for (uint q = 0; q < EPC; ++q) {
        const uint i = t + WG * q;
        sh[rev(i)] = mul_tw(tab, S[ulong(r) * N + i], 2 * i);
    }
    cyc(tab, sh, false, t);
    for (uint q = 0; q < EPC; ++q) {
        const uint j = t + WG * q;
        S[ulong(r) * N + j] = sh[j];
    }
}

kernel void stream_aux_out(constant stream_push & pc [[buffer(0)]], device const ulong * tab [[buffer(1)]], device const ulong * S [[buffer(2)]],
                           device ulong * O [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint p [[threadgroup_position_in_grid]]) {
    threadgroup ulong sh[DPW_N];
    const bool minus = p >= N / 2;
    const uint k = minus ? p - N / 2 : p;
    const uint hk = uint(tab[6 * N + k]);
    for (uint q = 0; q < EPC; ++q) {
        const uint s = t + WG * q;
        const uint r = minus ? N - 1 - s : s;
        uint e = ((2 * r + 1) * hk) & (2 * N - 1);
        if (minus) e = (2 * N - e) & (2 * N - 1);
        sh[rev(s)] = S[ulong(r) * N + ((e - 1) >> 1)];
    }
    cyc(tab, sh, true, t);
    for (uint q = 0; q < EPC; ++q) {
        const uint idx = t + WG * q;
        const ulong v = signed_to_q(cen_aux(mul_tw(tab, sh[idx], 4 * N + 2 * idx)));
        const ulong o = ulong(p) * N + idx;
        O[o] = pc.a == 0 ? v : addq(O[o], mulq27(v));
    }
}

kernel void stream_scan(constant stream_push & pc [[buffer(0)]], device const uint * wp [[buffer(1)]], device const uint * bp [[buffer(2)]],
                        device ulong * outv [[buffer(3)]], uint3 gid [[thread_position_in_grid]], uint3 wg [[threadgroup_position_in_grid]]) {
    const uint rows = pc.a, k4n = pc.b, ncols = pc.c, planes = pc.d & 255u;
    const uint col = gid.x, row0 = (pc.d >> 8) + wg.y * 4u;
    if (col >= ncols) return;
    int acc[4][7];
    for (uint r = 0; r < 4; ++r) for (uint u = 0; u < 7; ++u) acc[r][u] = 0;
    for (uint k4 = 0; k4 < k4n; ++k4) {
        const char4 w = as_type<char4>(wp[ulong(k4) * ncols + col]);
        const int4 wi = int4(w);
        for (uint r = 0; r < 4; ++r) {
            if (row0 + r >= rows) continue;
            for (uint u = 0; u < planes; ++u) {
                const int4 a = int4(as_type<char4>(bp[(ulong(u) * rows + row0 + r) * k4n + k4]));
                const int4 m = a * wi;
                acc[r][u] += m.x + m.y + m.z + m.w;
            }
        }
    }
    for (uint r = 0; r < 4; ++r) {
        if (row0 + r >= rows) continue;
        ulong s = 0;
        for (uint u = 0; u < planes; ++u) s = addq(s, mulq(signed_to_q(long(acc[r][u])), 1UL << (8 * u)));
        outv[ulong(row0 + r) * ncols + col] = s;
    }
}
