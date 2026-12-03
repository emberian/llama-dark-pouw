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
#include <deque>
#include <map>
#include <memory>
#include <mutex>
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
// Client sketch probe columns (ClientSettledSketch): secret R in Z^(n_cols x tau). A long-lived client settles many
// answers against one sketch, so the per-answer soundness p61^-tau = 2^-1037 leaves margin across a whole session.
constexpr int ZC_SKETCH_TAU = 17;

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
    uint64_t root() const { return psi; } // primitive 2n-th root: slot i holds a(root^(2 bitrev(i) + 1))
    void forward(uint64_t * a) const; // coefficients -> slots, in place
    void inverse(uint64_t * a) const; // slots -> coefficients, in place
  private:
    int n;
    uint64_t psi = 0;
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

// H = A_c W (centered mod Q5), kept as the compact signed base-2^8 digit split (5 bytes per entry, layout
// [(col * d + row) * ZC_GADGET_T + t]). The NTT-domain Montgomery table a block needs is expanded from the digits on
// first use and kept in a byte-budgeted LRU: the pre-expanded table of every block would be d * 5 * n * 8 bytes per
// block (over 1 GiB per matrix at production D), while the digits are 5 * d bytes per column and fit the whole model.
struct zc_hint {
    zc_params params;
    digest seed{};
    uint64_t layer = 0;
    int64_t k = 0, n_cols = 0;
    std::vector<int8_t> dig; // compact signed digits of the centered H (D x n_cols)
    digest hint_digest{}, w_digest{};
    // Entry h_c[row * n_cols + col] reconstructed from the digits.
    int64_t at(int64_t row, int64_t col) const;
    size_t bytes() const; // the compact digits plus the expanded blocks currently cached
    size_t compact_bytes() const { return dig.size(); }
    void reset(); // drops the digits and every cached block (used by setup)
    void set_expand_budget(size_t bytes); // LRU budget for expanded blocks (default 8 GiB; 0 expands nothing)
    // Expanded block j: ct_per_row() polynomials of ring_n slots in the NTT domain, Montgomery form. Thread-safe; the
    // caller keeps the shared_ptr so the block stays alive while it reads.
    std::shared_ptr<const std::vector<uint64_t>> block_ptr(int j) const;
    // out[j][i] = sum_r ct[r][i] * H^[j][r][i]  (ct_row: D * 5 polynomials in the NTT domain)
    std::vector<uint64_t> eval_row(const uint64_t * ct_row) const;
  private:
    mutable std::mutex mu;
    mutable std::map<int, std::shared_ptr<std::vector<uint64_t>>> blocks;
    mutable std::deque<int> lru;
    mutable size_t cached_bytes = 0, budget_bytes = 8ull << 30;
    std::shared_ptr<std::vector<uint64_t>> expand(int j) const;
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

// Exact rows x N products of centered wide residues (rows x K) with W over Z. A scan function may run them on a GPU.
using exact_scan_fn = std::function<bool(const int64_t * b, size_t rows, std::vector<__int128> & out)>;
void exact_scan_cpu(const int64_t * b, size_t rows, const zc_weight & w, std::vector<__int128> & out);

// Miner: Y = B W with its lift, and b* for every uploaded row. Holds no secret.
bool zc_respond(const zc_hint & hint, const zc_weight & w, const zc_query & q, const uint64_t * upload, size_t upload_len, zc_response & out,
                const exact_scan_fn * scan = nullptr);
// The public a' (same for every client and session), rows x blocks x n.
std::vector<uint64_t> zc_public_mask(const zc_hint & hint, size_t rows);

// The input-independent part of one query, -S A + E mod Q5 (rows x K) for one layer: computable while no activation
// is at hand (a pad reservoir). apply_pad() spends it with one integer add per entry: B = b_mask + Delta X mod Q5.
// Dropping or spending the pad erases it; two activations under one pad would differ by exactly Delta (X1 - X2).
struct zc_pad {
    digest layer_digest{};
    uint64_t layer = 0;
    size_t rows = 0;
    int64_t k = 0;
    std::vector<uint64_t> b_mask;
    zc_pad() = default;
    ~zc_pad();
    zc_pad(zc_pad && o) noexcept;
    zc_pad & operator=(zc_pad && o) noexcept;
    zc_pad(const zc_pad &) = delete;
    zc_pad & operator=(const zc_pad &) = delete;
    void erase();
};

// ClientSettledSketch: a client-held sketch that settles B W = Y + Q5 Z without reading W or H online. The client
// draws ZC_SKETCH_TAU secret probe columns R in Z_p61^(n_cols x tau) from a 32-byte key and keeps V_W = W R and
// V_H = H R (K x tau and D x tau, built once while W and H are at hand). A query is checked per row as
// B_c V_W == (Y + Q5 Z) R mod p61: O((K + N) tau) work, no access to W or the hint's centered H.
// When the honest-range integer bound exceeds p61 (large K with dense int8 weights), the sketch stores V_W mod M61
// as well and checks both primes, so equality modulo both means equality over Z (the dual-prime pattern of
// settle_ciphertext_gemm).
//
// V_H lives in the Q5 domain with V_W_Q5 = W R mod Q5: h_c is only defined modulo Q5 (A_c W = h_c + Q5 Z_H), and
// check_hint_binding() verifies A_c V_W_Q5 == V_H mod Q5 from the public A expansion, which certifies that the
// hint the mask settlement will use is the centered image of the same W the product settlement checks - without
// the certifier reading W. The mask relation itself has no sketch (a per-slot check needs the hint-times-probe
// table, D * 5 * n words per probe), so it still runs against the public hint.
//
// Soundness is against a miner that does not know R: a fixed wrong answer passes with probability at most p61^-tau
// per row. R must never answer anything but pass/fail of the client's own check; the sketch retires itself (erasing
// the key and V_W) on the first mismatch, so a miner learns at most one rejection per sketch.
struct zc_client_sketch {
    digest layer_digest{}, w_digest{}, hint_digest{};
    int64_t k = 0, n_cols = 0;
    int d = 0;
    digest key{};                  // erased at the end of build(): nothing regenerates R afterwards
    std::vector<uint64_t> v_r;     // [n_cols][tau] secret probe integers below P61
    std::vector<uint64_t> v_w;     // [k][tau] residues mod P61
    std::vector<uint64_t> v_w_m;   // [k][tau] residues mod M61 (empty unless the dual-prime bound requires them)
    std::vector<uint64_t> v_w_q5;  // [k][tau] residues mod Q5 (hint binding)
    std::vector<uint64_t> v_h;     // [d][tau] residues mod Q5: h_c R
    bool dual = false, retired = false;

    zc_client_sketch() = default;
    ~zc_client_sketch();
    zc_client_sketch(zc_client_sketch && o) noexcept;
    zc_client_sketch & operator=(zc_client_sketch && o) noexcept;
    zc_client_sketch(const zc_client_sketch &) = delete;
    zc_client_sketch & operator=(const zc_client_sketch &) = delete;
    void erase(); // erases the probe key and the sketches, marks retired

    // (z_max, total) honest-range bound of the lift, as the public settlement computes it.
    static void bounds(const zc_layer_params & lp, uint64_t & z_max, unsigned __int128 & total);
    // Build from the weight and hint (each read once, not kept). False when w/hint do not match lp or the layer is
    // outside the dual-prime bound. Checks A_c V_W_Q5 == V_H mod Q5 internally before returning.
    static bool build(const zc_layer_params & lp, const zc_weight & w, const zc_hint & hint, const digest & probe_key,
                      zc_client_sketch & out);
    // Thin re-verification of a received sketch: A_c V_W_Q5 == V_H mod Q5 against the public A expansion.
    bool check_hint_binding(const zc_layer_params & lp) const;
    bool is_retired() const { return retired; }
    size_t state_bytes() const;
    // Settle the miner's (Y, Z) for the query body b_c (rows x K centered) without reading W. Any failure retires.
    bool settle(const zc_layer_params & lp, const std::vector<int64_t> & b_c, size_t rows,
                const std::vector<int64_t> & y5, const std::vector<int32_t> & z);
};

class zc_session;

// A settled answer; only zc_session::verify_thin makes one.
class zc_verdict {
    friend class zc_session;
    const zc_session * owner = nullptr;
    const zc_layer_params * lp = nullptr;
    const zc_response * resp = nullptr;
    const std::vector<uint64_t> * a_prime = nullptr;
};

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

    // The input-independent part of a query to lp: -S A + E mod Q5. Reserves the layer for this session (one S meets
    // each layer's A once) and counts its columns against the sample cap.
    bool precompute_pad(const zc_layer_params & lp, zc_pad & out);
    // The online step: B = pad.b_mask + Delta X mod Q5 for x (rows x K). Consumes the pad (also on refusal); the
    // layer stays reserved. A pure O(rows * K) integer add on the activation's critical path.
    bool apply_pad(const zc_layer_params & lp, zc_pad & pad, const int8_t * x, zc_query & q) const;
    // One-shot precompute_pad + apply_pad. The window check runs first, so an out-of-range activation does not
    // spend the layer.
    bool encrypt(const zc_layer_params & lp, const int8_t * x, zc_query & q);

    // Settles the product and the mask, and only then reads the RLWE key. Returns X W_i (rows x n_cols). `w` and
    // `hint` are the public operands (read, not kept); `a_prime` is computed here from the hint.
    bool verify_and_decrypt(const zc_layer_params & lp, const zc_weight & w, const zc_hint & hint, const zc_query & q,
                            const zc_response & resp, std::vector<int64_t> & out) const;
    // The product settled by the client sketch (no read of W or H; a failed settlement retires the sketch); the
    // mask relation still settles publicly against the hint. `a_prime` is the public mask (rows x blocks x n),
    // precomputable while no input is at hand. Both settlements precede the first read of the RLWE key.
    bool verify_and_decrypt_thin(const zc_layer_params & lp, zc_client_sketch & sketch, const zc_hint & hint,
                                 const zc_query & q, const zc_response & resp, const std::vector<uint64_t> & a_prime,
                                 std::vector<int64_t> & out) const;
    // The two halves of verify_and_decrypt_thin, so a caller can settle every part of an answer before the first read
    // of the key. verify_thin reads no secret; decrypt takes the same resp and a_prime that verify_thin accepted.
    bool verify_thin(const zc_layer_params & lp, zc_client_sketch & sketch, const zc_hint & hint, const zc_query & q,
                     const zc_response & resp, const std::vector<uint64_t> & a_prime, zc_verdict & out) const;
    bool decrypt(const zc_verdict & v, std::vector<int64_t> & out) const;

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
    // both settlements passed: the RLWE key is read only from here
    bool decrypt_settled(const zc_layer_params & lp, const zc_response & resp, const std::vector<uint64_t> & a_prime,
                         std::vector<int64_t> & out) const;
};

digest zc_upload_row_digest(const zc_params & p, size_t m, const uint64_t * row);
// Mask settlement over `rows` rows: a'[m][j] = sum_r a^[m][r] . H^[j][r] and b* likewise (3 probes over Z_q).
bool zc_settle_mask(const zc_hint & hint, size_t rows, const std::vector<digest> & b_hat_digests,
                    const std::function<void(size_t, int, uint64_t *)> & b_hat, const std::vector<uint64_t> & a_prime,
                    const std::vector<uint64_t> & b_star, const digest & context);

} // namespace dpw
