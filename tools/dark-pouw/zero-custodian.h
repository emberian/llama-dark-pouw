// Zero-custodian Dark-PoUW (client + miner arithmetic): C++ port of crates/dark-pouw/src/zero_custodian_pouw.rs.
//
// The matrix A is public per registered weight (group), the hint H = A W mod Q5 is public, the client's secret S is
// ephemeral and encrypted under an independent RLWE key. The miner returns Y = B W mod Q5 and b* = sum (b^ . H^); the
// client settles both relations by public Freivalds-style checks BEFORE the RLWE key is read.
//
// Sibling groups: llama routes Q/K/V (and gate/up) as matmuls over one input X. One LWE query B = -S A + E + Delta X
// under ONE group matrix A_g serves every member W_i (hint H_i = A_g W_i per member): the miner sees one encryption of X
// and one RLWE upload, whatever the member count. `layer` in every function below is that group id.
#pragma once

#include "dark-pouw.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace dpw {

constexpr uint64_t ZC_Q5 = 251ull * 241 * 239 * 233 * 229;
constexpr uint64_t ZC_H5 = (ZC_Q5 - 1) / 2;
constexpr uint64_t ZC_RLWE_COFACTOR = 333;
constexpr uint64_t ZC_Q_RLWE = 1 + 8192 * ZC_RLWE_COFACTOR * ZC_Q5;
constexpr uint64_t ZC_DELTA_RLWE = (ZC_Q_RLWE - 1) / ZC_Q5;
constexpr int ZC_RING_N_MAX = 4096;
constexpr int ZC_GADGET_T = 5;
constexpr int ZC_RLWE_ERR_BITS = 13;
constexpr uint64_t ZC_SESSION_COLUMN_CAP = 1ull << 24;

struct zc_params {
    int d = 0, ring_n = 0;
    bool production = false;
    static zc_params standard128() { return {2560, 4096, true}; }
    static zc_params everyday80() { return {1536, 2048, true}; }
    static zc_params insecure_test(int d, int ring_n) { return {d, ring_n, false}; }
    int ct_per_row() const { return d * ZC_GADGET_T; }
    int blocks(int n_cols) const { return (n_cols + ring_n - 1) / ring_n; }
    size_t upload_bytes_per_row() const { return ((size_t) ct_per_row() * ring_n * 61 + 7) / 8; }
    uint64_t mask_error_bound(size_t entries) const;
    void absorb(ts & h) const;
    bool operator==(const zc_params & o) const { return d == o.d && ring_n == o.ring_n && production == o.production; }
};

class zc_ntt {
  public:
    static std::shared_ptr<const zc_ntt> for_degree(int n);
    explicit zc_ntt(int n);
    int degree() const { return n; }
    void forward(uint64_t * a) const; // coefficients -> slots, in place
    void inverse(uint64_t * a) const; // slots -> coefficients, in place
  private:
    int n;
    std::vector<uint64_t> psi_rev, psi_inv_rev;
    uint64_t n_inv_mont;
};

// Montgomery helpers (modulus ZC_Q_RLWE).
uint64_t zc_mont_mul(uint64_t a, uint64_t b);
uint64_t zc_to_mont(uint64_t a);

// Public A in Z_{Q5}^{D x K}, row-major; `layer` is the group id.
std::vector<uint64_t> zc_expand_lwe_a(const digest & seed, uint64_t layer, int d, int k);
// Public a component of ciphertext (m, r = d * 5 + k), directly in the NTT domain.
void zc_expand_rlwe_a(const digest & seed, const zc_params & p, int m, int r, uint64_t * out);
// Five signed base-2^8 digits of |v| <= H5.
void zc_signed_digits(int64_t v, int8_t out[ZC_GADGET_T]);

// The weight as the miner holds it: K x N int8, row-major.
struct zc_weight {
    int64_t k = 0, n = 0;
    std::vector<int8_t> w;
    digest w_digest() const;
};

// H = A_c W (centered mod Q5) and the lift quotient Z (A_c W = H + Q5 Z), then the digit polynomials in the NTT domain
// in Montgomery form, laid out [block j][r = d * 5 + k][slot i].
struct zc_hint {
    zc_params params;
    digest seed{};
    uint64_t layer = 0;
    int64_t k = 0, n_cols = 0;
    std::vector<uint64_t> data;
    std::vector<int64_t> h_c; // centered H (D x n_cols): public, kept for the verifier's settlement
    digest hint_digest{}, w_digest{};
    size_t bytes() const { return 8 * data.size(); }
    // out[j][i] = sum_r ct[r][i] * H^[j][r][i]  (ct_row: D * 5 polynomials in the NTT domain)
    std::vector<uint64_t> eval_row(const uint64_t * ct_row) const;
    const uint64_t * block(int j) const { return data.data() + (size_t) j * params.ct_per_row() * params.ring_n; }
};
// Miner/anyone holding W: compute H, then check it exactly against A_c W (the setup is checked exactly, not sampled).
bool zc_hint_setup(const zc_params & p, const digest & seed, uint64_t layer, const zc_weight & w, zc_hint & out);

// Public per-member record a client needs (no weights, no hint).
struct zc_layer_params {
    zc_params params;
    digest seed{};
    uint64_t layer = 0;
    int64_t k = 0, n_cols = 0;
    uint32_t delta_bits = 0;
    int64_t msg_abs_max = 0;
    uint64_t col_l1_max = 0, col_l2sq_max = 0;
    size_t max_rows = 0;
    digest w_digest{}, hint_digest{};
    uint64_t delta() const { return 1ull << delta_bits; }
    int64_t x_abs_max() const;
    digest dig() const;
};
// Smallest Delta (>= 2^min_delta_bits) whose quarter holds the LWE and RLWE noise. A sibling group derives each member
// with the group's common Delta: min_delta_bits = max over members of their own smallest.
bool zc_derive(const zc_hint & hint, const zc_weight & w, size_t max_rows, uint32_t min_delta_bits, zc_layer_params & out);

struct zc_query {
    uint64_t layer = 0;
    size_t rows = 0;
    int64_t k = 0;
    std::vector<uint64_t> b; // rows x K residues mod Q5
    size_t wire_bytes() const { return 8 + 5 * b.size(); }
};

struct zc_response {
    std::vector<int64_t> y5; // centered Y = B W mod Q5
    std::vector<int32_t> z;  // lift quotient
    std::vector<uint64_t> b_star; // rows x blocks x n, NTT domain
};

// Miner: Y = B W with its lift, and b* for every uploaded row. Holds no secret.
bool zc_respond(const zc_hint & hint, const zc_weight & w, const zc_query & q, const uint64_t * upload, size_t upload_len, zc_response & out);
// The public a' (same for every client and session), rows x blocks x n.
std::vector<uint64_t> zc_public_mask(const zc_hint & hint, size_t rows);

class zc_session {
  public:
    // `key` is the 32-byte session entropy (the caller draws it from the OS RNG).
    zc_session(const zc_params & p, const digest & seed, size_t rows, const digest & key);
    ~zc_session();
    size_t rows() const { return rows_; }
    uint64_t sk_decryptions() const { return sk_decs; }
    // b component of ciphertext (m, r) in the NTT domain; one row; the digests of all rows
    void upload_poly(size_t m, int r, uint64_t * out) const;
    std::vector<uint64_t> upload_row(size_t m) const;
    const std::vector<digest> & upload_digests() const { return up_digests; }

    // B = -S A + E + Delta X mod Q5 under group matrix A_layer. One S meets each group matrix at most once, so sibling
    // members that share a group call this ONCE and verify_and_decrypt() per member against the same pending.
    bool encrypt(const zc_layer_params & lp, const int8_t * x, zc_query & q);

    // Settles the product and the mask, and only then reads the RLWE key. Returns X W_i (rows x n_cols).
    bool verify_and_decrypt(const zc_layer_params & lp, const zc_weight & w, const zc_hint & hint, const zc_query & q,
                            const zc_response & resp, std::vector<int64_t> & out) const;

  private:
    zc_params p;
    digest seed;
    size_t rows_;
    digest key;
    std::vector<int8_t> s;
    std::vector<uint64_t> sk_hat;
    std::shared_ptr<const zc_ntt> ntt;
    std::vector<uint64_t> used_layers;
    uint64_t columns_used = 0;
    std::vector<digest> up_digests;
    mutable uint64_t sk_decs = 0;
};

digest zc_upload_row_digest(const zc_params & p, size_t m, const uint64_t * row);
// Mask settlement over `rows` rows: a'[m][j] = sum_r a^[m][r] . H^[j][r] and b* likewise (3 probes over Z_q).
bool zc_settle_mask(const zc_hint & hint, size_t rows, const std::vector<digest> & b_hat_digests,
                    const std::function<void(size_t, int, uint64_t *)> & b_hat, const std::vector<uint64_t> & a_prime,
                    const std::vector<uint64_t> & b_star, const digest & context);

} // namespace dpw
