// Tests of the C++ zero-custodian port: byte vectors against the Rust crate, the round trip, a sibling group sharing
// one query, verify-before-decrypt under tampering, the precompute_pad/apply_pad split, and the ClientSettledSketch.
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

// One group of `members` sibling weights (same input X, same group matrix A_g, ONE query and ONE upload). When
// `sketch` is set the product settles through the ClientSettledSketch instead of the public W-reading check.
static void test_group(int members, bool tamper, bool sketch) {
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
    std::vector<zc_client_sketch> sketches((size_t) members);
    uint32_t common = 4;
    for (int i = 0; i < members; ++i) {
        ws.push_back(rand_weight(k, ncols[i], 3, rng));
        CHECK(zc_hint_setup(p, seed, group, ws[i], hints[i]));
        zc_layer_params own;
        CHECK(zc_derive(hints[i], ws[i], rows, 4, own));
        common = std::max(common, own.delta_bits); // the group takes the max over the members' own smallest
    }
    for (int i = 0; i < members; ++i) {
        CHECK(zc_derive(hints[i], ws[i], rows, common, lps[i]));
        digest pkey; pkey.fill(uint8_t(0x50 + i));
        CHECK(zc_client_sketch::build(lps[i], ws[i], hints[i], pkey, sketches[i]));
        CHECK(sketches[i].check_hint_binding(lps[i]));
    }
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
        const uint64_t before = sess.sk_decryptions();
        if (sketch) {
            // the public mask is input-independent: precompute it as the delay-tolerant path would
            const std::vector<uint64_t> a_prime = zc_public_mask(hints[i], rows);
            if (!tamper) {
                CHECK(sess.verify_and_decrypt_thin(lps[i], sketches[i], hints[i], q, resp, a_prime, got));
                CHECK(sess.sk_decryptions() == before + 1);
                CHECK(got == clear_product(x, ws[i], rows));
            } else {
                auto bad_y = resp; bad_y.y5[5] = (bad_y.y5[5] + 1) % (int64_t) ZC_H5;
                CHECK(!sess.verify_and_decrypt_thin(lps[i], sketches[i], hints[i], q, bad_y, a_prime, got));
                CHECK(sketches[i].is_retired()); // the mismatch retired the sketch
                CHECK(!sketches[i].settle(lps[i], {}, rows, resp.y5, resp.z)); // a retired sketch refuses everything
                // rebuild with a fresh key and settle the honest answer again
                digest pkey; pkey.fill(uint8_t(0x90 + i));
                CHECK(zc_client_sketch::build(lps[i], ws[i], hints[i], pkey, sketches[i]));
                CHECK(sess.verify_and_decrypt_thin(lps[i], sketches[i], hints[i], q, resp, a_prime, got));
                CHECK(got == clear_product(x, ws[i], rows));
                CHECK(sess.sk_decryptions() == before + 1); // only the retried honest answer read the key
            }
        } else if (!tamper) {
            CHECK(sess.verify_and_decrypt(lps[i], ws[i], hints[i], q, resp, got));
            CHECK(sess.sk_decryptions() == before + 1);
            CHECK(got == clear_product(x, ws[i], rows));
        } else {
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
    printf("  group of %d%s: query %zu B shared (would be %zu B unshared), upload %zu B shared\n", members,
           sketch ? " (sketch)" : "", q.wire_bytes(), q.wire_bytes() * (size_t) members, upload.size() * 8);
}

// precompute_pad/apply_pad split against the one-shot encrypt: two sessions under the same key draw the same S and
// the same noise, so the split path must land on the same query bytes; a refused window spends the pad but not the
// session's ability to answer later shapes (the layer stays reserved).
static void test_pad_split() {
    std::mt19937_64 rng(0xABCD);
    const zc_params p = zc_params::insecure_test(16, 64);
    digest seed; seed.fill(3);
    zc_weight w = rand_weight(48, 40, 3, rng);
    zc_hint hint;
    CHECK(zc_hint_setup(p, seed, 7, w, hint));
    zc_layer_params lp;
    CHECK(zc_derive(hint, w, 2, 4, lp));
    const int64_t xmax = std::max<int64_t>(lp.x_abs_max(), 1);
    std::vector<int8_t> x((size_t) 2 * lp.k);
    for (auto & v : x) v = (int8_t) ((int64_t) (rng() % (2 * xmax + 1)) - xmax);

    digest key; key.fill(0x11);
    zc_session one(p, seed, 2, key), two(p, seed, 2, key);
    zc_query q1, q2;
    CHECK(one.encrypt(lp, x.data(), q1));
    zc_pad pad;
    CHECK(two.precompute_pad(lp, pad));
    CHECK(pad.rows == 2 && pad.k == lp.k && pad.b_mask.size() == (size_t) 2 * lp.k);
    CHECK(two.apply_pad(lp, pad, x.data(), q2));
    CHECK(q1.b == q2.b); // byte-identical to the one-shot path
    CHECK(pad.b_mask.empty() && pad.rows == 0); // the pad is spent and erased

    // a second pad for the same layer is refused (LayerReused), but another layer still pads
    zc_pad again;
    CHECK(!two.precompute_pad(lp, again));
    zc_weight w2 = rand_weight(48, 30, 3, rng);
    zc_hint hint2;
    CHECK(zc_hint_setup(p, seed, 8, w2, hint2));
    zc_layer_params lp2;
    CHECK(zc_derive(hint2, w2, 2, lp2.delta_bits, lp2));
    CHECK(two.precompute_pad(lp2, again));
    // an out-of-window activation spends the pad and refuses: a copy of lp2 with a tiny window
    zc_layer_params lp_tight = lp2;
    lp_tight.msg_abs_max = 1;
    zc_pad pad_tight;
    zc_session three(p, seed, 2, key); // two already holds a pad of this layer
    CHECK(three.precompute_pad(lp_tight, pad_tight));
    {
        std::vector<int8_t> hot((size_t) 2 * lp_tight.k, 127);
        zc_query refused;
        CHECK(!three.apply_pad(lp_tight, pad_tight, hot.data(), refused));
        CHECK(pad_tight.b_mask.empty()); // the pad is spent anyway
    }
}

// The ClientSettledSketch on a realistic projection shape (K = 5120): the thin product settlement must run in well
// under 0.2 ms without reading W, and the dual-prime path must engage and stay exact when the l1 bound passes p61.
static void test_sketch() {
    const double t0 = now_ms();
    std::mt19937_64 rng(0x5E7);
    const zc_params p = zc_params::insecure_test(24, 256);
    digest seed; seed.fill(5);
    zc_weight w = rand_weight(5120, 512, 3, rng);
    zc_hint hint;
    CHECK(zc_hint_setup(p, seed, 11, w, hint));
    zc_layer_params lp;
    CHECK(zc_derive(hint, w, 1, 4, lp));
    digest pkey; pkey.fill(0x77);
    zc_client_sketch sk;
    CHECK(zc_client_sketch::build(lp, w, hint, pkey, sk));
    CHECK(!sk.dual); // small amp keeps the bound below p61
    CHECK(sk.state_bytes() == 8 * ((size_t) 5120 * 2 + 512 + 24) * ZC_SKETCH_TAU);

    zc_session sess(p, seed, 1, pkey);
    zc_query q;
    std::vector<int8_t> x((size_t) lp.k);
    const int64_t xmax = std::max<int64_t>(lp.x_abs_max(), 1);
    for (auto & v : x) v = (int8_t) ((int64_t) (rng() % (2 * xmax + 1)) - xmax);
    CHECK(sess.encrypt(lp, x.data(), q));
    std::vector<uint64_t> upload = sess.upload_row(0);
    zc_response resp;
    CHECK(zc_respond(hint, w, q, upload.data(), upload.size(), resp));
    std::vector<int64_t> b_c(q.b.size());
    for (size_t i = 0; i < b_c.size(); ++i) b_c[i] = (int64_t) q.b[i] - (q.b[i] > ZC_H5 ? ZC_Q5 : 0);

    double settle_ms = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
        const double t1 = now_ms();
        CHECK(sk.settle(lp, b_c, 1, resp.y5, resp.z));
        settle_ms = std::min(settle_ms, now_ms() - t1);
    }
    printf("  sketch settle K=5120 N=512 rows=1: %.3f ms (state %zu KB)\n", settle_ms, sk.state_bytes() / 1024);
    CHECK(settle_ms < 0.2);
    // the full public path and the thin path agree exactly
    std::vector<int64_t> full, thin;
    CHECK(sess.verify_and_decrypt(lp, w, hint, q, resp, full));
    zc_client_sketch sk2;
    digest pkey2; pkey2.fill(0x78);
    CHECK(zc_client_sketch::build(lp, w, hint, pkey2, sk2));
    const std::vector<uint64_t> a_prime = zc_public_mask(hint, 1);
    CHECK(sess.verify_and_decrypt_thin(lp, sk2, hint, q, resp, a_prime, thin));
    CHECK(full == thin);
    CHECK(full == clear_product(x, w, 1));
    // tamper: y5, z, and a consistent lift that cancels in one entry all retire the sketch
    zc_client_sketch bad = std::move(sk2);
    auto y_t = resp; y_t.y5[9] += 1;
    CHECK(!bad.settle(lp, b_c, 1, y_t.y5, y_t.z));
    CHECK(bad.is_retired());
    zc_client_sketch bad2;
    digest pkey3; pkey3.fill(0x79);
    CHECK(zc_client_sketch::build(lp, w, hint, pkey3, bad2));
    auto z_t = resp; z_t.z[9] += 1;
    CHECK(!bad2.settle(lp, b_c, 1, z_t.y5, z_t.z));
    CHECK(bad2.is_retired());
    // V_H binding: a doctored v_h is caught by check_hint_binding
    zc_client_sketch doct;
    digest pkey4; pkey4.fill(0x7A);
    CHECK(zc_client_sketch::build(lp, w, hint, pkey4, doct));
    doct.v_h[3] = (doct.v_h[3] + 1) % P61_PRIME;
    CHECK(!doct.check_hint_binding(lp));

    // dual-prime: dense +-127 weights at K = 10000 push H5 * l1 past p61, the sketch must still settle exactly
    zc_weight big;
    big.k = 48000; big.n = 64;
    big.w.assign((size_t) (big.k * big.n), 127);
    for (size_t i = 0; i < big.w.size(); i += 2) big.w[i] = -127;
    zc_hint hint_big;
    CHECK(zc_hint_setup(p, seed, 12, big, hint_big));
    zc_layer_params lp_big;
    CHECK(zc_derive(hint_big, big, 1, 4, lp_big));
    uint64_t zmax = 0;
    unsigned __int128 total = 0;
    zc_client_sketch::bounds(lp_big, zmax, total);
    CHECK(total >= (unsigned __int128) P61_PRIME); // this layer needs the second prime
    zc_client_sketch sk_big;
    digest pkey5; pkey5.fill(0x7B);
    CHECK(zc_client_sketch::build(lp_big, big, hint_big, pkey5, sk_big));
    CHECK(sk_big.dual);
    zc_session s5(p, seed, 1, pkey5);
    zc_query q5;
    std::vector<int8_t> x5((size_t) lp_big.k, 0); // the tight window admits the zero row
    CHECK(s5.encrypt(lp_big, x5.data(), q5));
    std::vector<uint64_t> up5 = s5.upload_row(0);
    zc_response r5;
    CHECK(zc_respond(hint_big, big, q5, up5.data(), up5.size(), r5));
    std::vector<int64_t> b5(q5.b.size());
    for (size_t i = 0; i < b5.size(); ++i) b5[i] = (int64_t) q5.b[i] - (q5.b[i] > ZC_H5 ? ZC_Q5 : 0);
    CHECK(sk_big.settle(lp_big, b5, 1, r5.y5, r5.z));
    auto r5_bad = r5;
    for (size_t i = 0; i < r5_bad.y5.size(); ++i) r5_bad.y5[i] = -r5_bad.y5[i]; // in-range but wrong
    zc_client_sketch sk_big2;
    digest pkey6; pkey6.fill(0x7C);
    CHECK(zc_client_sketch::build(lp_big, big, hint_big, pkey6, sk_big2));
    CHECK(!sk_big2.settle(lp_big, b5, 1, r5_bad.y5, r5_bad.z));
    CHECK(sk_big2.is_retired());
    printf("  sketch full test: %.0f ms\n", now_ms() - t0);
}

// The compact hint: expansion from digits must equal the pre-expanded table (the group tests round-trip through it);
// here the LRU is squeezed below one block so every read re-expands and the settlement still passes.
static void test_compact_hint_lru() {
    std::mt19937_64 rng(0xCC);
    const zc_params p = zc_params::insecure_test(16, 64);
    digest seed; seed.fill(21);
    zc_weight w = rand_weight(96, 300, 4, rng); // 5 blocks of 64 columns
    zc_hint hint;
    CHECK(zc_hint_setup(p, seed, 13, w, hint));
    CHECK(hint.compact_bytes() == (size_t) 300 * 16 * ZC_GADGET_T);
    hint.set_expand_budget(1); // every block read re-expands
    zc_layer_params lp;
    CHECK(zc_derive(hint, w, 2, 4, lp));
    digest key; key.fill(0x44);
    zc_session sess(p, seed, 2, key);
    zc_query q;
    const int64_t xmax = std::max<int64_t>(lp.x_abs_max(), 1);
    std::vector<int8_t> x((size_t) 2 * lp.k);
    for (auto & v : x) v = (int8_t) ((int64_t) (rng() % (2 * xmax + 1)) - xmax);
    CHECK(sess.encrypt(lp, x.data(), q));
    std::vector<uint64_t> upload;
    for (size_t m = 0; m < 2; ++m) {
        const auto r = sess.upload_row(m);
        upload.insert(upload.end(), r.begin(), r.end());
    }
    zc_response resp;
    CHECK(zc_respond(hint, w, q, upload.data(), upload.size(), resp));
    std::vector<int64_t> got;
    CHECK(sess.verify_and_decrypt(lp, w, hint, q, resp, got));
    CHECK(got == clear_product(x, w, 2));
    // h_c reconstruction from digits: spot-check against a direct centered product
    const auto a = zc_expand_lwe_a(seed, 13, p.d, (int) w.k);
    for (int dd = 0; dd < p.d; ++dd) {
        __int128 acc = 0;
        for (int64_t kk = 0; kk < w.k; ++kk) {
            const int64_t av = (int64_t) a[(size_t) dd * w.k + kk];
            const int64_t ac = av > (int64_t) ZC_H5 ? av - (int64_t) ZC_Q5 : av;
            acc += ac * (int64_t) w.w[(size_t) kk * w.n + 7];
        }
        __int128 r = acc % (__int128) ZC_Q5;
        if (r < 0) r += ZC_Q5;
        if (r > (__int128) ZC_H5) r -= ZC_Q5;
        CHECK((__int128) hint.at(dd, 7) == r);
    }
}

int main() {
    test_vectors();
    test_group(1, false, false);
    test_group(3, false, false);
    test_group(2, true, false);
    test_group(3, false, true);
    test_group(2, true, true);
    test_pad_split();
    test_sketch();
    test_compact_hint_lru();
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    printf("zero-custodian: all tests passed\n");
    return 0;
}
