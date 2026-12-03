// Dark-PoUW: low-rank tile-transcript proof of useful work over ternary (PTQ1_0) weights.
// CPU reference + NEON miner. Transcript, noise and commitment formats follow the dark-pouw reference crate.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace dpw {

using digest = std::array<uint8_t, 32>;

constexpr int R    = 128; // K-slab rank, equal to the PTQ1_0 group size
constexpr int SUB  = 16;  // hashed sub-tile edge
constexpr int RATE = 136;
constexpr int TAIL_LEN = 10 + SUB * SUB;
constexpr int PTQ1_BLOCK_BYTES = 28;

namespace ds {
constexpr uint8_t LEAF = 0x10, NODE = 0x11, NOISE = 0x12, TICKET = 0x13, FREIVALDS = 0x14, KEYGEN = 0x15, SEED = 0x17;
}

// 7 byte primes; plane t uses PRIMES[t]
constexpr uint32_t PRIMES[9] = {251, 241, 239, 233, 229, 227, 223, 211, 199};

void keccak_p12(uint64_t st[25]);

// Fast shift-add reductions of a 128-bit value mod P61_PRIME and mod M61 (no division).
uint64_t reduce_p61_u128(unsigned __int128 x);
uint64_t reduce_m61_u128(unsigned __int128 x);

struct field_stream {
    uint64_t st[25];
    uint8_t  buf[RATE];
    int      pos = 0;

    uint8_t  next_byte();
    uint32_t next_mod(uint32_t p);
    uint64_t next_u64();
    uint64_t next_below(uint64_t q);
};

// TurboSHAKE256 (Keccak-p[1600,12], rate 136)
struct ts {
    uint64_t st[25] = {};
    uint8_t  buf[RATE] = {};
    int      pos = 0;
    uint8_t  domain;

    explicit ts(uint8_t domain) : domain(domain) {}
    ts & absorb(const void * data, size_t len);
    ts & absorb_u32(uint32_t x) { return absorb(&x, 4); }
    ts & absorb_u64(uint64_t x) { return absorb(&x, 8); }
    digest digest_out();
    field_stream reader();

  private:
    void xor_block();
    void finalize();
};

digest node_hash(const digest & l, const digest & r);

// Binary Merkle tree over the leaves padded with zero digests to a power of two. Level l stores only the nodes that
// are not pure padding; a node past the stored ones is the zero-subtree constant zero_node(l). The root and every
// path are those of the fully materialized tree.
struct merkle_suffix;
struct merkle {
    std::vector<std::vector<digest>> levels;
    int depth = 0; // log2 of the padded leaf count
    // Zero-copy suffix view for build_split: levels 0..sfx_cl store only prefix nodes; suffix nodes are read directly.
    const merkle *        sfx_tree = nullptr;
    const merkle_suffix * sfx_part = nullptr;
    int                   sfx_cl   = -1;
    void build(std::vector<digest> leaves);
    // Same tree for leaves = prefix ++ suffix leaves, reusing the suffix's cached levels 0 .. l for the largest
    // l <= cached_levels with 2^l dividing prefix.size() (so no suffix node straddles the boundary).
    void build_split(std::vector<digest> prefix, const merkle_suffix & suffix);
    void build_split(std::vector<digest> prefix, const merkle & suffix_tree);
    digest root() const { return levels.back()[0]; }
    digest node(int l, size_t i) const;
    std::vector<digest> path(size_t idx) const;
};
digest zero_node(int l);

// Lower levels 0 .. cached_levels of the tree over one weight's leaves alone (zero-padded at the end, as they sit at
// the end of every job's tree).
struct merkle_suffix {
    int cached_levels = 0;
    size_t n_leaves = 0;
    std::vector<std::vector<digest>> lv;
    void build(const std::vector<digest> & leaves, int cached_levels);
};
bool merkle_verify(const digest & root, digest leaf, size_t idx, const std::vector<digest> & path);

struct header {
    digest   sigma{};
    uint64_t eta = 0;
    digest   root{};
    void rate_prefix(uint8_t out[RATE]) const;
    void ticket_midstate(uint64_t st[25]) const; // state after absorbing the rate prefix
};

enum kind : uint8_t { EL = 0, ER = 1, FL = 2, FR = 3 };

// Row tiling of an M x K activation job. M is a multiple of SUB, not necessarily of R: the last row tile holds
// M - (row_tiles - 1) R rows and only its first rows / SUB sub-tile rows are mined, hashed and committed. For
// M % R == 0 every formula below is the full-tile one.
inline int64_t row_tiles(int64_t m) { return (m + R - 1) / R; }
inline int64_t rows_in_tile(int64_t m, int64_t i) { return m - i * R < R ? m - i * R : R; }
inline int64_t strips_in_tile(int64_t m, int64_t i) { return rows_in_tile(m, i) / SUB; }
// Merkle leaf index of the A strip (plane t, row tile bi, slab bl, sub-row su); A strips come first, plane-major.
size_t act_leaf_index(int64_t m, int64_t k, int t, int bi, int bl, int su);

bool is_invertible(const uint8_t * m, int r, uint32_t p);
std::vector<uint8_t> noise_block(const header & h, int t, kind k, int idx, uint32_t p, int r = R);

struct noise {
    std::vector<uint8_t> el; // M x r
    std::vector<uint8_t> er; // r x K
    std::vector<uint8_t> fl; // K x r
    std::vector<uint8_t> fr; // r x N
};
noise sample_noise(const header & h, int t, int64_t m, int64_t k, int64_t n, uint32_t p);

// ternary weight W, N rows of K in PTQ1_0 blocks; integer value w[n,k] = trit * q[n, k/128]
struct tern_weight {
    int64_t n = 0, k = 0;
    const uint8_t * blocks = nullptr; // n * (k/128) blocks of 28 bytes
    std::vector<int8_t> q;            // n * (k/128) integer group scales, empty means q = 1
    std::vector<float>  row_scale;    // n, float scale per integer unit: w_float = row_scale[n] * w_int

    int8_t qs(int64_t row, int64_t blk) const { return q.empty() ? 1 : q[row * (k / R) + blk]; }
    void decode_block(int64_t row, int64_t blk, int8_t out[R]) const; // trit * q
};

// trits of one PTQ1_0 block in element order, values in {-1, 0, 1}
void ptq1_0_decode_trits(const uint8_t * blk, int8_t out[R]);
float ptq1_0_scale(const uint8_t * blk);

// integerize group scales: q = round(L * d / max_row(d)), row_scale = max_row(d) / L
void tern_weight_set_scales(tern_weight & w, int L);

// smallest number of planes s.t. prod(primes) covers the message + noise window
struct cipher_params {
    int      n_planes = 0;
    uint64_t q = 0;          // product of plane primes
    uint64_t delta = 0;
    uint64_t m_bias = 0;     // symmetric message bound |X W_int| <= m_bias (0 => legacy choose_params)
    double   col_l2_max = 0; // exact max_j ||W_j||_2 used for deterministic Cauchy-Schwarz check
    uint64_t col_l1_max = 0; // exact max_j ||W_j||_1 used for deterministic Holder check
    double   x_l2_max = 0;   // exact deterministic row L2 bound: m_bias / col_l2_max (0 => unconstrained)
};
cipher_params choose_params(int64_t k, int L, int x_max = 127, int e_max = 3);
// Exact deterministic admissibility guard: true iff |X_t . W_j| <= m_bias is guaranteed for all columns W_j
// via Cauchy-Schwarz (||X_t||_2 * col_l2_max <= m_bias) or Holder (||X_t||_inf * col_l1_max <= m_bias).
bool cmlwe_row_admissible(const cipher_params & cp, const int32_t * row, int64_t k);

struct mine_stats {
    uint64_t subtiles = 0;
    uint64_t best     = UINT64_MAX;
    uint64_t winners  = 0;
    uint16_t bi = 0, bl = 0, bj = 0;
    uint8_t  su = 0, sv = 0;
    void merge(const mine_stats & o);
};

enum class transcript { product_tile = 0, running_sum = 1 };

uint64_t single_ticket(const header & h, int t, int i, int l, int j, int su, int sv, const uint8_t sub[256]);

// Commitment over A planes (M x K bytes each) and the weight planes (w mod p_t)
std::vector<digest> weight_leaves(const tern_weight & w, int n_planes, int a_planes_for_index = -1);
std::vector<digest> act_leaves(const std::vector<std::vector<uint8_t>> & a, int64_t m, int64_t k);
digest strip_leaf_hash(uint8_t which, int t, int b0, int b1, int sub, const uint8_t * data, size_t len);
void extract_a_strip(const uint8_t * plane, int64_t cols, int bi, int bl, int su, uint8_t * out);
void extract_w_strip(const tern_weight & w, uint32_t p, int bl, int bj, int sv, uint8_t * out);

struct job {
    int64_t m = 0, k = 0, n = 0;
    int     n_planes = 0;
    std::vector<std::vector<uint8_t>> a; // per plane, M x K, values < p_t
    const tern_weight * w = nullptr;
    const int8_t * w_i8 = nullptr; // optional decoded W (N x K), shared by the CPU miner and denoise
    merkle tree;

    // w_leaves: cached weight_leaves(*w, n_planes); computed here if empty
    void commit(const std::vector<digest> * w_leaves = nullptr);
    // Same root and paths as commit(), with the weight leaves' lower tree levels taken from a per-weight cache.
    void commit_cached(const merkle_suffix & w_tree);
    void commit_cached(const merkle & w_tree);
    size_t leaf_idx_a(int t, int bi, int bl, int su) const;
    size_t leaf_idx_b(int t, int bl, int bj, int sv) const;
};

struct plane_timing {
    double noise_ms = 0, prep_ms = 0, mine_ms = 0, denoise_ms = 0;
};

struct plane_out {
    std::vector<uint8_t> c; // n_out_rows x N, (A * W) mod p_t
    mine_stats st;
    plane_timing tm;
};

// Noised operands shared by the CPU and GPU miners
struct plane_prep {
    noise nz;
    std::vector<uint8_t> a1; // A' = A + E_L E_R mod p, M x K
    std::vector<uint8_t> pl; // P_{.,l} = A'_{.,l} F_{L,l} mod p, M x K
    double noise_ms = 0;     // header noise (E_L, E_R, F_L, F_R with the GL_r rejection) inside prepare_plane
};
plane_prep prepare_plane(const job & jb, const header & h, int t);
// Prepare all n_planes in one flat parallel pass; optionally writes D = E_L E_R mod p (first n_out_d rows) per plane.
void prepare_all_planes(const job & jb, const header & h, std::vector<plane_prep> & pps,
                        std::vector<std::vector<uint8_t>> * d_rows = nullptr, int64_t n_out_d = 0);
// Prepare plane subset [t_beg, t_end) in one flat parallel pass (for overlapping CPU prep with async GPU batches).
void prepare_planes_range(const job & jb, const header & h, int t_beg, int t_end, std::vector<plane_prep> & pps,
                          std::vector<std::vector<uint8_t>> * d_rows = nullptr, int64_t n_out_d = 0);

// C = C' - (A F_L) F_R - E_L (E_R B') mod p on the first n_out rows
// automatic: the n_out-row path when n_out < R (cost n_out K N), else the rank-2R path (cost R K N); both are exact.
enum class denoise_path { automatic, rank, rows };
void denoise_plane(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c,
                   denoise_path path = denoise_path::automatic);

// All planes of a job at once on the n_out-row path: (A' - A) W for every plane in one pass over W (stacked
// n_planes n_out rows), plus each plane's (sum_l P_l) F_R. Equals denoise_plane(..., denoise_path::rows) per plane.
// Needs jb.w_i8.
// dw: optional (A' - A) W mod p of every plane (n_out x N residues each, e.g. from the GPU); then only the
// (sum_l P_l) F_R terms run here. denoise_d_rows writes plane t's A' - A (n_out x K residues).
void denoise_planes_rows(const job & jb, const std::vector<plane_prep> & pps, const std::vector<std::vector<uint8_t>> & c_primes, int64_t n_out,
                         std::vector<std::vector<uint8_t>> & c, const std::vector<std::vector<uint8_t>> * dw = nullptr);
void denoise_d_rows(const job & jb, const plane_prep & pp, int t, int64_t n_out, uint8_t * d);

// fused K-loop mining on the noised operands: C' (first n_out rows) and transcript stats
void mine_plane_cpu(const job & jb, const header & h, int t, const plane_prep & pp, uint64_t target, transcript tm, bool do_hash, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile = nullptr);

plane_out solve_plane_cpu(const job & jb, const header & h, int t, uint64_t target, transcript tm, bool do_hash, int64_t n_out);

// Stacked-H cheater operands: H stack laid out like P (M x K, block (i, l) = E_{L,i} E_{R,l} F_{L,l})
void cheater_operands(int64_t m, int64_t k, int64_t n, const header & h, int t, std::vector<uint8_t> & hstack, noise & nz);
mine_stats mine_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, const std::vector<uint8_t> & hstack, const noise & nz, uint64_t target);

// A = B = 0 stacked-H cheater: M_{i,l,j} = H_{i,l} F_{R,j}, skips the weights and the denoise
mine_stats solve_plane_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, uint64_t target, double * ms);

// Winning sub-tile opening
struct tile_proof {
    uint16_t t, i, l, j;
    uint8_t  su, sv;
    uint8_t  m_sub[256];
    std::vector<uint8_t> a_strip, b_strip;
    std::vector<digest>  a_path, b_path;
    size_t bytes() const { return 12 + 256 + a_strip.size() + b_strip.size() + 32 * (a_path.size() + b_path.size()); }
};
tile_proof prove_tile(const job & jb, const header & h, int t, const mine_stats & st);
tile_proof prove_tile_prepared(const job & jb, const header & h, int t, const plane_prep & pp, const mine_stats & st);
bool verify_tile(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target);

// Registry record of one weight at one plane count: the Merkle root over weight_leaves(w, n_planes) on their own (the
// same leaves, order and zero padding as the B part of every job tree). Same root as the crate's
// weight_binding::WeightTree for the same weight planes. No summary of the weight is stored: admissibility is computed
// by the verifier from the opened winning block, so it is bound to the root.
struct registered_weight {
    int64_t k = 0, n = 0;
    int n_planes = 0;
    digest root{};
};
// A winning block W_{l,j} of plane t may have rank down to R - RANK_SLACK modulo p_t (a rank-(R - 1) block saves under
// 1 / R of its product). On a zero block the stacked
// factorization is exact and a low-rank block makes the A' W half cheap; this filters those. It does not make a
// structured block that passes it (a permutation) expensive.
constexpr int RANK_SLACK = 1; // real Bonsai 27B layer-0 blocks have rank >= 127 of 128
constexpr int SUB_BLOCK_R = 32;
constexpr int MIN_OFFDIAG_SUB_RANK = 24;
constexpr int KRON_MIN_RANK = 12;
static_assert(R >= RANK_SLACK, "tile size below the rank slack");
// Rank of a rows x cols or r x r matrix over GF(p) (entries reduced mod p first).
int rank_rect_mod_p(const uint8_t * m, int rows, int cols, uint32_t p);
int rank_mod_p(const uint8_t * m, int r, uint32_t p);
// Structural admissibility on an r x r block over GF(p): full rank >= r - RANK_SLACK,
// all 12 off-diagonal (r/4) x (r/4) sub-blocks >= 3*(r/4)/4, and multi-scale Van Loan-Pitsianis
// Kronecker rearrangement across all nontrivial power-of-two factorizations of r.
bool block_admissible(const uint8_t * block, int r, uint32_t p);
// The record and, if tree is given, the tree whose paths open B strips against it.
registered_weight register_weight(const tern_weight & w, int n_planes, merkle * tree = nullptr);
// Registrar's report: smallest rank of any block W_{l,j} modulo any plane prime (every block can win, so every block
// must pass). Not read by the verifier.
int min_block_rank(const tern_weight & w, int n_planes);
// The winning block W_{l,j} of plane t: its R / SUB strips (R x SUB residues each) and their paths in the weight tree.
struct weight_opening {
    std::vector<std::vector<uint8_t>> strips;
    std::vector<std::vector<digest>> paths;
};
weight_opening open_weight_block(const merkle & wtree, const tern_weight & w, const tile_proof & pf);
// verify_tile + strip opening + block_admissible.
bool verify_tile_registered(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                            const registered_weight & w, const weight_opening & opening);

// Plane-independent PTQ1_0-native weight binding: each leaf commits one 128 x 128 PTQ1_0 block (3584 B + 128 B q).
struct registered_ptq1_weight {
    int64_t k = 0, n = 0;
    digest root{};
};
struct ptq1_weight_opening {
    std::vector<uint8_t> blocks; // R * PTQ1_BLOCK_BYTES = 3584 bytes
    std::vector<int8_t>  q;      // R = 128 integer group scales
    std::vector<digest>  path;
};
digest ptq1_block_leaf_hash(int64_t bl, int64_t bj, const uint8_t * blocks, const int8_t * q);
registered_ptq1_weight register_weight_ptq1(const tern_weight & w, merkle * tree = nullptr);
ptq1_weight_opening open_weight_block_ptq1(const merkle & ptree, const tern_weight & w, const tile_proof & pf);
bool verify_tile_ptq1(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                      const registered_ptq1_weight & w, const ptq1_weight_opening & opening);

// Generic mod-p products (centered int8 operands, exact int32 accumulation)
// C[m][n] = sum_k X[m][k] Y[k][n] mod p; X is rows x depth, Yt is cols x depth (transposed), both centered int8
void gemm_i8_tn(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth, int32_t * out, int64_t ldo);
void center_bytes(const uint8_t * in, int8_t * out, size_t n, uint32_t p);
uint8_t mod_p(int64_t v, uint32_t p);

// Thread pool
void parallel_for(int64_t n, const std::function<void(int64_t)> & fn);
int  n_threads();
void set_threads(int n);

double now_ms();
std::string hex(const uint8_t * d, size_t n);

// Compact Matrix-LWE over Q = prod of the plane primes, keys split over 3 custodians.
// B = sum_p (A S_p + Delta m_p + E_p) mod Q with sum_p m_p = X; A in Z_Q^{T x d} from (seed_a, batch).
// Custodian p keeps G_p = A S_p; its partial decryption is G_p W. Every step runs per prime plane.
constexpr uint64_t CMLWE_SAMPLE_CAP = 1ull << 16;

// Security profile for Compact-MLWE and pre-decrypt settlement:
// - standard_128 (default): >= 128-bit classical AND >= 128-bit quantum core-SVP (one corrupt custodian, m <= 2^16),
//   Bernstein tail <= 2^-80 per entry (<= 2^-64 union), 3-probe dual-prime (p61, M61) settlement.
// - everyday_80: >= 88-bit classical AND >= 80-bit quantum core-SVP (one corrupt custodian, m <= 2^16, beta >= 307),
//   Bernstein tail <= 2^-52 per entry (<= 2^-36 union over 2^16), 2-probe settlement (single-prime p61 when 2*bound < p61).
enum class security_level { standard_128 = 128, everyday_80 = 80 };

// Smallest LWE dimension d for a key over Q = PRIMES[0] * ... * PRIMES[n_planes - 1]: at least 128-bit
// BOTH classical AND quantum core-SVP against one corrupt custodian (primal uSVP, dual, hybrid, m <= 2^16):
//   planes <= 4: 2560 (>= 236 classical / >= 213 quantum)   5: 2560 (187.6 / 168.6; d=2048 is 125.9 qu)
//   6: 2560 (149.5 / 134.8)   7: 3072 (157.0 / 141.6)   8: 3584 (162.9 / 147.0)   9: 4096 (167.9 / 151.6)
constexpr int CMLWE_D_LWE_BY_PLANES[10] = {0, 2560, 2560, 2560, 2560, 2560, 2560, 3072, 3584, 4096};
// Everyday 80-bit table (>= 88.8 classical AND >= 80.2 quantum core-SVP, one corrupt custodian, m <= 2^16):
//   4: 1216 (91.7 / 82.8)   5: 1472 (88.8 / 80.2)   6: 1792 (91.7 / 82.8)
//   7: 2048 (89.4 / 81.1)   8: 2368 (91.7 / 83.1)   9: 2624 (90.5 / 81.9)
constexpr int CMLWE_D_LWE_80_BY_PLANES[10] = {0, 512, 640, 960, 1216, 1472, 1792, 2048, 2368, 2624};
int min_secure_d_lwe(int n_planes, security_level sec = security_level::standard_128);
// Empty when a key of dimension d over n_planes planes is allowed (d % 16 == 0 and
// d >= min_secure_d_lwe(n_planes, sec); larger d is always allowed), else the reason it is refused.
std::string cmlwe_d_lwe_refusal(int d, int n_planes, security_level sec = security_level::standard_128);

// Per-party operations for the remote-custodian path (DPD2): the client process holds none of the three custodians'
// secret material; each custodian daemon holds exactly its own.
// Custodian `party`'s packed ternary share S_p (the per-party body of cmlwe_keygen under the caller's gen id).
void cmlwe_keygen_party(int party, int64_t k, int d, const cipher_params & cp, const digest & seed,
                        security_level sec, uint64_t gen, std::vector<uint8_t> & st_packed);
// The public A rows of one batch, T x d in [0, Q) (the remote-custodian client builds its prep from these).
void cmlwe_expand_a_public(const digest & seed_a, uint64_t batch, int64_t t_tok, int d, uint64_t q, std::vector<uint64_t> & a);
// Custodian `party`'s public-key part for one batch: (A S_p) mod Q, T x K (the answer to a DPD2 PREP request).
void cmlwe_party_as_mod_q(const std::vector<uint8_t> & st_packed, int64_t k, int d, const cipher_params & cp,
                          const digest & seed_a, uint64_t batch, int64_t t_tok, std::vector<uint64_t> & out);

struct cmlwe_key {
    int      d = 0;
    int64_t  k = 0;
    cipher_params cp{};
    security_level sec = security_level::standard_128;
    digest   seed{};
    // Compact 2-bit packed S_p^T (K x d, 4 trits/byte: 0->0, 1->+1, 2->-1), 8x smaller than uncompressed s + st.
    std::array<std::vector<uint8_t>, 3> st_packed;
    uint64_t rows_used = 0;
    uint64_t batches = 0;
    uint64_t gen = 0;
    bool remote_gen = false; // DPW_CUSTODIAN_ENDPOINTS: S_p lives at the custodians, st_packed stays empty here
    size_t bytes() const { return st_packed[0].size() + st_packed[1].size() + st_packed[2].size(); }
};
// Refuses (returns false, key left empty with d = 0 so cmlwe_encrypt refuses it too) any (d, cp.n_planes) pair
// cmlwe_d_lwe_refusal rejects.
[[nodiscard]] bool cmlwe_keygen(cmlwe_key & key, int64_t k, int d, const cipher_params & cp, const digest & seed,
                                security_level sec = security_level::standard_128);

// Precomputed custodian hints U_p = S_p W (stored N x d int32, or losslessly packed as int16 + sparse int32 outliers)
// for exact mod-Q partial decryption -(A U_p mod Q).
struct cmlwe_hints {
    uint64_t key_gen = 0;
    int      d = 0;
    int64_t  k = 0, n = 0;
    uint64_t col_l1_max = 0;
    digest   w_digest{};
    bool     compact = false;
    std::array<std::vector<int32_t>, 3> u;   // party p: N x d int32 when !compact
    std::array<std::vector<int16_t>, 3> u16; // party p: N x d int16 when compact
    std::array<std::vector<std::pair<uint32_t, int32_t>>, 3> overflow; // exact int32 outliers |v| > 32767
    void pack_i16();
    size_t bytes() const;
};
// Optional GPU callback for exact int8 x PTQ1_0 -> int32 GEMM: out[d_cnt x N] = s_chunk[d_cnt x K] * W^T.
using hint_gemm_fn = std::function<bool(const int8_t * s_chunk, int64_t d_cnt, std::vector<int32_t> & out)>;
void cmlwe_precompute_hints(const cmlwe_key & key, const tern_weight & w, cmlwe_hints & hints,
                            bool pack_i16 = false, const hint_gemm_fn * gpu_gemm = nullptr);
// Custodian `party`'s hint U_p = S_p W as a single-party cmlwe_hints (compact int16 + int32 outliers).
void cmlwe_precompute_hints_party(const std::vector<uint8_t> & st_packed, int64_t k, int d, const tern_weight & w,
                                  int party, uint64_t gen, cmlwe_hints & out);
// Custodian `party`'s partial decryption -(A U_p) mod Q, T x N (the core of a DPD2 DECRYPT response).
void cmlwe_party_neg_au(const uint64_t * a, int d, int64_t t_tok, uint64_t q, const cmlwe_hints & party_hints,
                        int party, std::vector<uint64_t> & out);


// Input-independent precomputation of (A, A S_p mod Q, -(A U_p) mod Q) from (seed_a, batch) before X arrives.
struct cmlwe_enc_prep {
    int64_t  t_tok = 0, k = 0;
    int      d = 0;
    uint64_t key_gen = 0;
    cipher_params cp{};
    security_level sec = security_level::standard_128;
    digest   seed_a{};
    uint64_t batch = 0;
    std::vector<uint64_t> a;                        // T x d in [0, Q)
    std::array<std::vector<uint64_t>, 3> as_mod_q;  // custodian p's (A S_p) mod Q, T x K
};
[[nodiscard]] bool cmlwe_prepare_encrypt(cmlwe_key & key, int64_t t_tok, const digest & seed_a, cmlwe_enc_prep & prep);

struct cmlwe_dec_prep {
    int64_t  t_tok = 0, n = 0;
    uint64_t q = 0;
    uint64_t key_gen = 0;
    digest   w_digest{};
    std::array<std::vector<uint64_t>, 3> neg_au_mod_q; // custodian p's -(A U_p) mod Q, T x N
};
void cmlwe_prepare_decrypt(const uint64_t * a, int64_t t_tok, int d, uint64_t q, const cmlwe_hints & hints, cmlwe_dec_prep & dprep);

struct cmlwe_ct {
    int64_t t_tok = 0, k = 0;
    digest  seed_a{};
    uint64_t batch = 0;
    std::vector<uint64_t> a;                       // T x d in [0, Q)
    std::vector<uint64_t> b_q;                     // T x K in [0, Q)
    std::vector<std::vector<uint8_t>> b;           // per plane, T x K: what the miner sees
    std::array<std::vector<uint64_t>, 3> as_mod_q; // custodian p's (A S_p) mod Q, T x K
};
// Encrypts x (T x K, |x| <= 127). Enforces cmlwe_row_admissible on every row so joint_round never wraps silently.
[[nodiscard]] bool cmlwe_encrypt_prepared(const cmlwe_enc_prep & prep, const int32_t * x, const digest seed_e[3], cmlwe_ct & ct);
[[nodiscard]] bool cmlwe_encrypt(cmlwe_key & key, const int32_t * x, int64_t t_tok, const digest & seed_a, const digest seed_e[3],
                                 cmlwe_ct & ct);

struct cmlwe_dec_timing {
    double custodian_ms = 0, combine_ms = 0;
};

// Rotating-dealer joint rounding Z_Q -> Z -> F_p61 (port of the reference crate's JointRoundParams, same streams and
// masks). Custodian shares u_p in [0, Q) of phase + offset (offset = m_bias Delta + Delta / 4, added by custodian 0)
// become additive F_p61 shares of floor((phase + offset) / Delta) - m_bias = m, exact whenever phase = Delta m + e with
// |e| < Delta / 4 and -m_bias <= m <= msg_max(). The dealer of entry idx is custodian idx mod 3; it sees only masked
// values, and the two others open only z = sum_p u_p + pad mod Q (uniform) and a masked low part mod 2^delta_bits.
constexpr uint32_t JR_RLO_MASK_BITS = 96, JR_BIT_MASK_BITS = 52;
constexpr uint64_t P61_PRIME = (1ULL << 61) - (1ULL << 54) + 1;
struct joint_round {
    uint64_t q = 0, h = 0, m_bias = 0, inv_delta = 0;
    uint32_t delta_bits = 0;
    // empty when (q, delta_bits, m_bias) is a valid instance, else why not
    static std::string refusal(uint64_t q, uint32_t delta_bits, uint64_t m_bias);
    joint_round(uint64_t q, uint32_t delta_bits, uint64_t m_bias);
    uint64_t delta() const { return 1ULL << delta_bits; }
    uint64_t offset() const { return m_bias * delta() + delta() / 4; }
    int64_t msg_max() const { return (int64_t) ((h - delta() / 2) / delta()) - (int64_t) m_bias; }
    std::array<uint64_t, 3> round_entry(size_t idx, const uint64_t u[3], field_stream & stq, field_stream & stp) const;
    // Distributed slices (the DPD2 remote custodians): every party consumes the same per-block streams in the same
    // order. mask_z() returns party p's masked partial z_p = u_p + pad_p (uniform, safe to relay through the
    // client); share() turns the relayed z triple into party p's F_p61 output share. sum_p share == the message.
    uint64_t mask_z(int party, size_t idx, const uint64_t u_p, field_stream & stq) const;
    uint64_t share(int party, size_t idx, const uint64_t z[3], field_stream & stq, field_stream & stp) const;
};
// Per-64-entry dealer streams of the crate's distributed decryption ("cmlwe_dist_qpt6_blk" / "cmlwe_dist_po2_blk").
void joint_round_streams(const digest & mask_seed, uint64_t blk, field_stream & stq, field_stream & stp);

// Bernstein log2 tail bound on Pr[|sum_i z_i| >= tau] for independent zero-mean z_i with total variance `variance`
// and |z_i| <= max_abs: 1 - tau^2 / (2 * (variance + max_abs * tau / 3) * ln 2).
double bernstein_tail_log2(double variance, double max_abs, double tau);
// Parameters of the 3-party combine using Bernstein sub-Gaussian tail bounds (standard_128: P < 2^-80;
// everyday_80: P < 2^-52), selecting 4 planes at L=1, 5 planes at L<=16, and 6 planes at L=127.
cipher_params choose_params_3pc(int64_t k, int L, int x_max = 127, int e_max = 3,
                                security_level sec = security_level::standard_128);
cipher_params choose_params_3pc_weight(const tern_weight & w, int x_max = 127, int e_max = 3, int64_t entries = 65536,
                                       security_level sec = security_level::standard_128);

struct weight_meta {
    int64_t  k = 0, n = 0;
    uint64_t col_l1_max = 0;
    digest   w_digest{};
};
weight_meta compute_weight_meta(const tern_weight & w);
digest signed_operand_digest(const int64_t * a, int64_t rows, int64_t cols, uint64_t abs_max);

struct settled_ct {
    bool     valid = false;
    int64_t  t_tok = 0, k = 0, n = 0;
    uint64_t q = 0;
    digest   context{};
    digest   a_digest{};
    digest   w_digest{};
    std::vector<int64_t> y_c; // settled centered Y_c in [-(Q-1)/2, (Q-1)/2], T x N
};
// Split helpers for lift_ciphertext_quotient so a GPU can compute blimbs * W^T and share exact shift/limb math.
struct lift_prep {
    int shift = 0;
    int n_limbs = 0;
    int64_t t_tok = 0;
    std::vector<int8_t> blimbs; // (n_limbs * t_tok) x K centered 7-bit limbs
};
void lift_ciphertext_prepare(const cmlwe_ct & ct, int n_planes, const tern_weight & w, uint64_t col_l1_max, lift_prep & out);
void lift_ciphertext_finish(const lift_prep & lp, int n_planes, int64_t n, const int32_t * acc,
                            const std::vector<std::vector<uint8_t>> & y_planes, std::vector<int32_t> & z_wrap);
// Miner's integer quotient Z_wrap with B_c * W = Y_c + Q * Z_wrap, recovered via a rounded high-limb int8 GEMM.
void lift_ciphertext_quotient(const cmlwe_ct & ct, int n_planes, const tern_weight & w,
                              const std::vector<std::vector<uint8_t>> & y_planes, std::vector<int32_t> & z_wrap,
                              uint64_t col_l1_max = 0);
// Optional hook to offload W^T * v mod (P61, M61) in settle_ciphertext_gemm onto the GPU (returns true if computed).
using probe_products_fn = std::function<bool(int nprobe, const uint64_t * vp, const uint64_t * vm,
                                             std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m)>;
// CPU reference for W^T * v mod P61 (and optionally mod M61 when vm != nullptr).
void weight_probe_products_cpu(const tern_weight & w, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m);
// O(K N) Freivalds settlement of B_c * W = Y_c + Q * Z_wrap with v2 Fiat-Shamir binding (root, a_digest, w_digest).
// standard_128 uses 3 probes mod (p61, M61); everyday_80 uses 2 probes (mod p61 alone when 2*total_bound < p61).
[[nodiscard]] bool settle_ciphertext_gemm(const cmlwe_ct & ct, int n_planes, const tern_weight & w,
                                          const std::vector<std::vector<uint8_t>> & y_planes, const int32_t * z_wrap,
                                          const digest & root, settled_ct & out, const weight_meta * wm = nullptr,
                                          security_level sec = security_level::standard_128,
                                          const probe_products_fn * probe_fn = nullptr);

struct cmlwe_shares {
    std::array<std::vector<uint64_t>, 3> z; // custodian p's F_p61 share of X W_int, T x N
};
// Verify-before-decrypt combines consuming a settled_ct token (refuses unsettled or mismatched ciphertext/weight).
// When z_client == nullptr, custodian F_p61 shares remain sealed in `sh` without client plaintext reconstruction.
[[nodiscard]] bool cmlwe_decrypt_3pc_settled(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const settled_ct & settled,
                                             const digest & mask_seed, cmlwe_shares & sh, std::vector<int64_t> * z_client, cmlwe_dec_timing & tm,
                                             const cmlwe_hints * hints = nullptr, const cmlwe_dec_prep * dprep = nullptr);
[[nodiscard]] bool cmlwe_decrypt_settled(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const settled_ct & settled,
                                         std::vector<int64_t> & z, cmlwe_dec_timing & tm, const cmlwe_hints * hints = nullptr,
                                         const cmlwe_dec_prep * dprep = nullptr);
// 3-party combine: uses exact mod-Q offline hints U_p = S_p W when provided, else 1-pass (A S_p mod Q) W mod Q.
[[nodiscard]] bool cmlwe_decrypt_3pc(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                       const digest & mask_seed, cmlwe_shares & sh, std::vector<int64_t> * z_client, cmlwe_dec_timing & tm,
                       const int8_t * w_i8 = nullptr, const cmlwe_hints * hints = nullptr, const cmlwe_dec_prep * dprep = nullptr);
// y: per plane, T x N residues of B W (miner output). z: T x N exact X W_int.
void cmlwe_decrypt(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                   std::vector<int64_t> & z, cmlwe_dec_timing & tm, const int8_t * w_i8 = nullptr,
                   const cmlwe_hints * hints = nullptr, const cmlwe_dec_prep * dprep = nullptr);

// all of W as int8 (N x K), trit * q
void tern_weight_decode_all(const tern_weight & w, std::vector<int8_t> & out);

// Freivalds settlement of X = A W over the integers, modulo p61 and M61 (v2 Fiat-Shamir binding ctx, a_digest, w_digest)
bool settle_integer_gemm(const int64_t * a, int64_t m, int64_t k, const tern_weight & w, const int64_t * x, int64_t a_abs_max, const digest & ctx);

// Convenience wrapper: lifts Z_wrap via lift_ciphertext_quotient and settles via settle_ciphertext_gemm.
bool settle_ct_lift(const std::vector<std::vector<uint8_t>> & ct_b, const std::vector<std::vector<uint8_t>> & y_planes,
                    int n_planes, int64_t t_tok, const tern_weight & w, const digest & root);


// Exact single-plane delegation over GF(2^31 - 1).
constexpr uint32_t M31 = 0x7fffffff;
constexpr int LPN_DIM = 1024;
struct lpn_profile {
    int dual_weight = 0, errors = 0;
    double dual_bits = 0, prange_bits = 0;
};
lpn_profile lpn_parameters(int64_t k, security_level sec);

bool lpn_shape(int64_t m, int64_t k, int64_t n);

struct lpn_job {
    int64_t m, k, n;
    std::vector<uint32_t> a;
    merkle a_tree;
    void commit(header & h, const registered_ptq1_weight & weight);
};

struct gpu_ctx;
struct gpu_weight;
struct gpu_m31_buf;

struct lpn_operands {
    std::vector<uint32_t> a1, pl, fr;
    std::vector<uint32_t> el, er; // M x R and R x K (row-major) for rank-128 GPU denoise
};
void lpn_midstate(const header & h, uint64_t mid[25]);
lpn_operands lpn_prepare(const lpn_job & job, const header & h, gpu_ctx * g = nullptr);
void lpn_mine_cpu(const lpn_job & job, const header & h, const tern_weight & w, const lpn_operands & op, uint64_t target,
                  std::vector<uint32_t> & c, mine_stats & st);
using lpn_gemm_fn = std::function<void(const uint32_t *, int64_t, int64_t, std::vector<uint32_t> &)>;
void lpn_denoise(const lpn_job & job, const tern_weight & w, const lpn_operands & op, int64_t rows, std::vector<uint32_t> & c,
                 const lpn_gemm_fn & gpu = {});

struct lpn_result {
    std::vector<uint32_t> y;
    mine_stats stats;
    double mine_ms = 0, kernel_ms = 0, denoise_ms = 0;
};
lpn_result lpn_solve(const lpn_job & job, const header & h, const tern_weight & w, const lpn_operands & op, int64_t rows, uint64_t target,
                     gpu_ctx * g, gpu_weight * gw);

struct lpn_proof {
    mine_stats at;
    digest a_root;
    std::vector<digest> path;
    std::vector<uint32_t> strip;
    ptq1_weight_opening weight;
    std::array<uint32_t, SUB * SUB> tile;
};
lpn_proof lpn_open(const lpn_job & job, const header & h, const tern_weight & w, const merkle & tree, const mine_stats & at);
bool lpn_verify(const header & h, int64_t m, const registered_ptq1_weight & w, const lpn_proof & proof, uint64_t target);

struct lpn_batch {
    std::vector<uint32_t> masked;
    double gpu_ms = 0;

  private:
    friend class lpn_weight;
    std::array<std::vector<uint32_t>, 3> correction, dots;
    uint64_t id = 0;
    digest binding{};
    const class lpn_weight * owner = nullptr;
};

class lpn_basis {
  public:
    lpn_basis(int64_t k, const digest & public_seed, gpu_ctx * g = nullptr);
    ~lpn_basis();
    lpn_basis(const lpn_basis &) = delete;
    lpn_basis & operator=(const lpn_basis &) = delete;

  private:
    friend class lpn_weight;
    int64_t k;
    std::vector<uint32_t> lt;
    gpu_m31_buf * g_lt = nullptr;
};

// The registered weight, its packed storage and the public basis must stay immutable for this key's lifetime.
class lpn_weight {
  public:
    lpn_weight(const tern_weight & w, security_level sec, const lpn_basis & basis, const digest & secret_seed,
               const hint_gemm_fn & gpu = {}, gpu_ctx * g = nullptr, gpu_weight * gw = nullptr);
    ~lpn_weight();
    lpn_weight(const lpn_weight &) = delete;
    lpn_weight & operator=(const lpn_weight &) = delete;
    // Serialized by the caller. Only one outstanding batch can be settled.
    lpn_batch mask(const int32_t * x, int64_t rows);
    bool settle(lpn_batch && batch, const std::vector<uint32_t> & y, cmlwe_shares * sealed, std::vector<int64_t> * clear);
    size_t hint_bytes() const { return ltw.size() * sizeof(uint32_t); }
    uint64_t bound() const { return output_bound; }
    bool has_gpu_mask() const { return g_ctx != nullptr && g_weight != nullptr && g_ltw != nullptr && g_wprobe != nullptr; }

  private:
    int64_t k, n;
    lpn_profile profile;
    uint64_t sequence = 0, output_bound = 0;
    bool pending = false, retired = false;
    digest binding, input_seed, lift_seed;
    std::array<digest, 3> custodian_seed, pair_seed;
    const lpn_basis & basis;
    const tern_weight & weight;
    std::vector<uint32_t> ltw;
    std::array<std::vector<uint32_t>, 3> probe, wprobe;
    gpu_ctx * g_ctx = nullptr;
    gpu_weight * g_weight = nullptr;
    gpu_m31_buf * g_ltw = nullptr;
    gpu_m31_buf * g_wprobe = nullptr;
};

} // namespace dpw
