// Tests of the C++ zero-custodian port: byte vectors against the Rust crate, the round trip, a sibling group sharing
// one query, and verify-before-decrypt under tampering.
#include "zero-custodian.h"

#include <cstdio>
#include <cstdlib>
#include <random>

using namespace dpw;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static zc_weight rand_weight(int64_t k, int64_t n, int amp, std::mt19937_64 & rng) {
    zc_weight w;
    w.k = k; w.n = n; w.w.resize((size_t) (k * n));
    for (auto & v : w.w) v = (int8_t) ((int) (rng() % (2 * amp + 1)) - amp);
    return w;
}

static void test_vectors() {
    const digest seed = [] { digest d; d.fill(7); return d; }();
    const auto a = zc_expand_lwe_a(seed, 3, 4, 5);
    const uint64_t want_a[8] = {205976286484ull, 610327797122ull, 130903620875ull, 142338994714ull, 758530747032ull, 647457033688ull, 310144244605ull, 4842699780ull};
    for (int i = 0; i < 8; ++i) CHECK(a[i] == want_a[i]);
    const zc_params p = zc_params::insecure_test(8, 64);
    std::vector<uint64_t> o(64);
    zc_expand_rlwe_a(seed, p, 2, 11, o.data());
    const uint64_t want_r[4] = {1638496141852370045ull, 1933631872598247505ull, 1293049875863751313ull, 1702631698294295685ull};
    for (int i = 0; i < 4; ++i) CHECK(o[i] == want_r[i]);
    std::vector<uint64_t> poly(64);
    for (uint64_t i = 0; i < 64; ++i) poly[i] = i * i + 1;
    const auto ntt = zc_ntt::for_degree(64);
    auto copy = poly;
    ntt->forward(copy.data());
    const uint64_t want_n[4] = {1428750301358793432ull, 370877585061530294ull, 272834473062934968ull, 1733394554643754918ull};
    for (int i = 0; i < 4; ++i) CHECK(copy[i] == want_n[i]);
    ntt->inverse(copy.data());
    CHECK(copy == poly);
    int8_t dg[5];
    zc_signed_digits(123456789012ll, dg);
    const int8_t w1[5] = {20, 26, -103, -65, 29};
    for (int i = 0; i < 5; ++i) CHECK(dg[i] == w1[i]);
    zc_signed_digits(-385700385296ll, dg);
    const int8_t w2[5] = {-16, 46, 119, 50, -90};
    for (int i = 0; i < 5; ++i) CHECK(dg[i] == w2[i]);
}

static std::vector<int64_t> clear_product(const std::vector<int8_t> & x, const zc_weight & w, size_t rows) {
    std::vector<int64_t> out(rows * w.n, 0);
    for (size_t m = 0; m < rows; ++m)
        for (int64_t kk = 0; kk < w.k; ++kk)
            for (int64_t c = 0; c < w.n; ++c) out[m * w.n + c] += (int64_t) x[m * w.k + kk] * w.w[kk * w.n + c];
    return out;
}

// One group of `members` sibling weights (same input X, same group matrix A_g, ONE query and ONE upload).
static void test_group(int members, bool tamper) {
    std::mt19937_64 rng(0x5EED + members);
    const zc_params p = zc_params::insecure_test(24, 64);
    digest seed; seed.fill(9);
    const int64_t k = 32;
    const size_t rows = 3;
    const uint64_t group = 41;
    const int64_t ncols[3] = {100, 70, 130};
    std::vector<zc_weight> ws;
    std::vector<zc_hint> hints((size_t) members);
    std::vector<zc_layer_params> lps((size_t) members);
    uint32_t common = 4;
    for (int i = 0; i < members; ++i) {
        ws.push_back(rand_weight(k, ncols[i], 3, rng));
        CHECK(zc_hint_setup(p, seed, group, ws[i], hints[i]));
        zc_layer_params own;
        CHECK(zc_derive(hints[i], ws[i], rows, 4, own));
        common = std::max(common, own.delta_bits);
    }
    for (int i = 0; i < members; ++i) CHECK(zc_derive(hints[i], ws[i], rows, common, lps[i]));
    int64_t xmax = 127;
    for (auto & lp : lps) xmax = std::min(xmax, std::max<int64_t>(lp.x_abs_max(), 1));
    std::vector<int8_t> x(rows * k);
    for (auto & v : x) v = (int8_t) ((int64_t) (rng() % (2 * xmax + 1)) - xmax);

    digest key; key.fill(0x33);
    zc_session sess(p, seed, rows, key);
    zc_query q;
    CHECK(sess.encrypt(lps[0], x.data(), q)); // ONE encryption for the whole group
    CHECK(!sess.encrypt(lps[0], x.data(), q)); // the same S must not meet the same A twice
    const std::vector<uint64_t> upload = [&] { std::vector<uint64_t> u; for (size_t m = 0; m < rows; ++m) { auto r = sess.upload_row(m); u.insert(u.end(), r.begin(), r.end()); } return u; }();

    for (int i = 0; i < members; ++i) {
        zc_response resp;
        CHECK(zc_respond(hints[i], ws[i], q, upload.data(), upload.size(), resp));
        std::vector<int64_t> got;
        if (!tamper) {
            const uint64_t before = sess.sk_decryptions();
            CHECK(sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, resp, got));
            CHECK(sess.sk_decryptions() == before + 1);
            CHECK(got == clear_product(x, ws[i], rows));
        } else {
            const uint64_t before = sess.sk_decryptions();
            auto bad_y = resp; bad_y.y5[5] = (bad_y.y5[5] + 1) % (int64_t) ZC_H5;
            CHECK(!sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, bad_y, got));
            auto bad_z = resp; bad_z.z[0] += 1;
            CHECK(!sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, bad_z, got));
            auto bad_b = resp; bad_b.b_star[7] = (bad_b.b_star[7] + 1) % ZC_Q_RLWE;
            CHECK(!sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, bad_b, got));
            // a wrong-but-consistent mask: evaluate against a different upload
            auto bad_up = upload; bad_up[3] = (bad_up[3] + 1) % ZC_Q_RLWE;
            zc_response other;
            CHECK(zc_respond(hints[i], ws[i], q, bad_up.data(), bad_up.size(), other));
            CHECK(!sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, other, got));
            CHECK(sess.sk_decryptions() == before); // the key is never read for a rejected answer
        }
    }
    // upload cost per member vs shared: one query for the group
    printf("  group of %d: query %zu B shared (would be %zu B unshared), upload %zu B shared\n", members, q.wire_bytes(),
           q.wire_bytes() * (size_t) members, upload.size() * 8);
}

int main() {
    test_vectors();
    test_group(1, false);
    test_group(3, false);
    test_group(2, true);
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    printf("zero-custodian: all tests passed\n");
    return 0;
}
