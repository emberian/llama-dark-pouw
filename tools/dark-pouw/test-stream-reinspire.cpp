// StreamReinsPIRe-PTQ1 and split-miner tests: exact recovery against the integer product, rejection of tampered answers
// and queries before any secret-key read, one use of a (row, layer) pair, the GPU limb scan against the CPU product,
// and the wire packing.
//   llama-dark-pouw-test-stream [--profiles]   (--profiles also runs one block at the production ring degrees)
#include "dpw-split.h"

#include <cstdio>
#include <cstring>
#include <random>

using namespace dpw;

static int failures = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                               \
        }                                                             \
    } while (0)

static digest dig_of(uint8_t v) {
    digest d{};
    d.fill(v);
    return d;
}

static zc_weight random_weight(int64_t k, int64_t n, int amp, std::mt19937_64 & rng) {
    zc_weight w;
    w.k = k;
    w.n = n;
    w.w.resize((size_t) (k * n));
    for (auto & v : w.w) v = (int8_t) ((int) (rng() % (2 * amp + 1)) - amp);
    return w;
}

static std::vector<uint64_t> answer(const zc_weight & w, const std::vector<uint64_t> & b, size_t rows, const stream_params & p,
                                    const std::vector<uint64_t> & pack) {
    std::vector<int64_t> bc(b.size());
    for (size_t i = 0; i < b.size(); ++i) bc[i] = b[i] > STREAM_Q / 2 ? (int64_t) b[i] - (int64_t) STREAM_Q : (int64_t) b[i];
    std::vector<__int128> y;
    exact_scan_cpu(bc.data(), rows, w, y);
    const size_t width = (size_t) p.blocks(w.n) * p.n;
    std::vector<uint64_t> out = pack;
    for (size_t t = 0; t < rows; ++t) {
        for (int64_t c = 0; c < w.n; ++c) {
            __int128 r = y[t * w.n + c] % (__int128) STREAM_Q;
            if (r < 0) r += STREAM_Q;
            out[t * width + c] = (out[t * width + c] + (uint64_t) r) % STREAM_Q;
        }
    }
    return out;
}

static void protocol(const stream_params & p, int64_t k, int64_t n0, int64_t n1, size_t rows, bool tamper) {
    std::mt19937_64 rng(1234 + p.n + k);
    const digest seed = dig_of(7);
    const zc_weight w[2] = {random_weight(k, n0, 90, rng), random_weight(k, n1, 90, rng)};
    stream_sketch sk[2];
    // sibling weights over one query share the layer id and Delta
    uint32_t bits = 4;
    for (int i = 0; i < 2; ++i) {
        CHECK(stream_derive(p, seed, 11, w[i], rows, 4, sk[i].lp));
        bits = std::max(bits, sk[i].lp.delta_bits);
    }
    std::vector<stream_sketch_job> sj;
    for (int i = 0; i < 2; ++i) {
        CHECK(stream_derive(p, seed, 11, w[i], rows, bits, sk[i].lp));
        sj.push_back({&w[i], &sk[i]});
    }
    double t0 = now_ms();
    stream_sketch_build(dig_of(9), sj);
    const double sketch_ms = now_ms() - t0;

    stream_session sess(p, seed, rows, dig_of(5));
    std::vector<const uint64_t *> keys;
    for (size_t t = 0; t < rows; ++t) keys.push_back(sess.upload(t).data());
    std::vector<stream_pack_job> jobs = {{11, &w[0], {}}, {11, &w[1], {}}};
    t0 = now_ms();
    stream_pack(p, seed, keys, jobs);
    const double pack_ms = now_ms() - t0;

    const int amp = (int) std::min<int64_t>(127, sk[0].lp.msg_abs_max / (int64_t) std::max(sk[0].lp.col_l1_max, sk[1].lp.col_l1_max));
    CHECK(amp >= 1);
    std::vector<int8_t> x(rows * (size_t) k);
    for (auto & v : x) v = (int8_t) ((int) (rng() % (2 * amp + 1)) - amp);
    std::vector<uint64_t> b;
    CHECK(sess.encrypt(sk[0].lp, x.data(), rows, b));
    std::vector<uint64_t> again;
    CHECK(!sess.encrypt(sk[0].lp, x.data(), rows, again)); // a (row, layer) pair is used once

    for (int i = 0; i < 2; ++i) {
        const std::vector<uint64_t> bs = answer(w[i], b, rows, p, jobs[i].out);
        stream_settled st;
        const uint64_t before = sess.sk_reads();
        CHECK(sess.verify(sk[i], b, rows, bs, st));
        CHECK(sess.sk_reads() == before); // verification reads no secret
        std::vector<int64_t> got;
        sess.decrypt(st, got);
        std::vector<int64_t> xi(x.begin(), x.end());
        std::vector<__int128> want;
        exact_scan_cpu(xi.data(), rows, w[i], want);
        bool exact = got.size() == want.size();
        for (size_t j = 0; exact && j < got.size(); ++j) exact = got[j] == (int64_t) want[j];
        CHECK(exact);
    }
    if (tamper) {
        const size_t width = (size_t) p.blocks(n0) * p.n;
        const uint64_t before = sess.sk_reads();
        // one flipped bit anywhere in b* (data or padding position), a tampered query, a swapped weight
        for (size_t at : {(size_t) 0, (size_t) n0 - 1, width - 1, rows * width - 1}) {
            stream_sketch copy = sk[0];
            std::vector<uint64_t> bs = answer(w[0], b, rows, p, jobs[0].out);
            bs[at] ^= 1;
            stream_settled st;
            CHECK(!sess.verify(copy, b, rows, bs, st));
            CHECK(copy.retired);
            bs[at] ^= 1;
            CHECK(!sess.verify(copy, b, rows, bs, st)); // one rejection retires the sketch
        }
        stream_sketch copy = sk[0];
        std::vector<uint64_t> b2 = b;
        b2[3] = (b2[3] + 1) % STREAM_Q;
        stream_settled st;
        CHECK(!sess.verify(copy, b, rows, answer(w[0], b2, rows, p, jobs[0].out), st));
        copy = sk[0];
        zc_weight other = w[0];
        other.w[5] = (int8_t) (other.w[5] + 1);
        CHECK(!sess.verify(copy, b, rows, answer(other, b, rows, p, jobs[0].out), st));
        CHECK(sess.sk_reads() == before);
    }
    printf("[run] stream n=%d K=%lld N=%lld,%lld rows=%zu delta_bits=%u sup<=%d: sketch %.0f ms, pack %.0f ms, sketch state %zu B, "
           "ksk %zu B/row, b* %zu B/row\n", p.n, (long long) k, (long long) n0, (long long) n1, rows, bits, amp, sketch_ms, pack_ms,
           sk[0].state_bytes(), p.upload_bytes_per_row(), p.response_row_bytes(n0));
}

static void scan_parity() {
#ifdef DPW_HAVE_GPU
    std::string err;
    gpu_ctx * g = gpu_init(err);
    if (!g) {
        printf("[skip] GPU scan parity: %s\n", err.c_str());
        return;
    }
    std::mt19937_64 rng(99);
    const int64_t k = 1024, n = 384;
    std::vector<uint8_t> blocks((size_t) n * (k / R) * PTQ1_BLOCK_BYTES);
    for (auto & v : blocks) v = (uint8_t) rng();
    for (int L : {1}) {
        tern_weight full;
        tern_weight_from_ptq1(blocks.data(), k, n, L, full);
        std::vector<zc_weight> parts;
        split_weight(tern_weight_kn(full), k, n, 4, 1, parts);
        for (int c = 0; c < 4; ++c) {
            chunk_scan scan(g, full, parts[c], c, 1);
            CHECK(scan.on_gpu());
            const size_t rows = 37;
            std::vector<int64_t> b(rows * (size_t) parts[c].k);
            for (auto & v : b) v = (int64_t) (rng() % STREAM_Q) - (int64_t) (STREAM_Q / 2);
            std::vector<__int128> gpu, cpu;
            CHECK(scan.run(b.data(), rows, gpu, err));
            exact_scan_cpu(b.data(), rows, parts[c], cpu);
            CHECK(gpu == cpu);
        }
    }
    printf("[run] GPU limb scan == CPU product on %s\n", gpu_desc(g).c_str());
    gpu_free(g);
#else
    printf("[skip] GPU scan parity: no GPU backend\n");
#endif
}

static void wire_roundtrip() {
    std::mt19937_64 rng(3);
    for (int bits : {32, 40, 54, 61}) {
        std::vector<uint64_t> v(1001), r(1001);
        for (auto & x : v) x = rng() & ((1ull << bits) - 1);
        wire_out o;
        o.packed(v.data(), v.size(), bits);
        CHECK(o.b.size() == packed_bytes(v.size(), bits));
        wire_in in(o.b);
        CHECK(in.packed(r.data(), r.size(), bits) && in.left == 0 && r == v);
        wire_in shorter(o.b);
        std::vector<uint64_t> more(1200);
        CHECK(!shorter.packed(more.data(), more.size(), bits));
    }
    CHECK(sign_extend((uint64_t) -5, 40) == -5);
}

int main(int argc, char ** argv) {
    wire_roundtrip();
    protocol(stream_params::insecure_test(64), 256, 150, 64, 3, true);
    protocol(stream_params::insecure_test(32), 128, 32, 100, 1, true);
    protocol(stream_params::insecure_test(64), 128, 70, 64, 40, false); // rows split across threads
    scan_parity();
    if (argc > 1 && !strcmp(argv[1], "--profiles")) {
        protocol(stream_params::everyday80(), 5120, 2048, 1024, 1, true);
        protocol(stream_params::standard128(), 5120, 4096, 1024, 1, false);
    }
    if (failures) {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    printf("llama-dark-pouw-test-stream PASS\n");
    return 0;
}
