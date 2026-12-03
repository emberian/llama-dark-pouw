// Dark-PoUW mul_mat hook for libllama (LLAMA_MUL_MAT_HOOK_LIB=libdark-pouw-hook.dylib).
// Each routed PTQ1_0 matmul: int8 row quantization -> 3-custodian Compact-MLWE encryption -> commitment + header ->
// fused mining of every prime plane (Metal or Vulkan when available, else CPU) -> denoise -> custodian partial decryption ->
// CRT + rounding -> optional Freivalds settlement -> rescale to f32.
//
// Environment:
//   DPW_UNMASK=rlwe        zero-custodian RLWE pipeline for the routed matmuls (tools/dark-pouw/zero-custodian.*):
//                          one LWE query per K-chunk and one RLWE upload per sibling group, the miner's Y = B W and
//                          b* = sum b^ . H^, the thin product settlement through the ClientSettledSketch (no read of
//                          W or H online) and the public mask settlement, both before the RLWE key is read. No
//                          custodians, no planes, no tickets (the verified product is the work)
//   DPW_UNMASK=stream      zero-custodian StreamReinsPIRe (tools/dark-pouw/stream-reinspire.*): one ksk upload per
//                          session (54 KiB / row at everyday80, the default here; DPW_SECURITY=128: standard128, 108 KiB),
//                          one query per K-chunk and sibling group, an answer of b* alone, no hint kept by the miner. The
//                          client settles every part of an answer with its own sketch before it reads s
//   DPW_STREAM_PARAMS=n    ring degree override (INSECURE, testing only)     DPW_STREAM_CHUNKS=c  force the K-chunk count
//   DPW_STREAM_PRESTAGE=0|1  compute H' vec(ksk) ahead of the queries and send the next session's key early (default 1)
//   DPW_WORKER_ENDPOINT=host:port  the miner is a llama-dark-pouw-worker process: with DPW_UNMASK=stream or rlwe, or
//                          DPW_SCHEME=lpn. This process keeps embeddings, norms, attention, nonlinearities and, unless
//                          DPW_HEAD=1, the output head; it sends registrations of public weights, ciphertexts and keys
//   DPW_ZC_PARAMS=d,n      zc_params override (INSECURE, testing only; default: standard128 or everyday80 by
//                          DPW_SECURITY). The compact hint is 5 * D bytes per column and every block's NTT table is
//                          expanded from it on demand under the DPW_ZC_EXPAND_MB budget (default 8192)
//   DPW_SCHEME=mlwe|lpn    masking and mining protocol (default mlwe)
//   DPW_LAYERS=all|a-b,c   layers to route (default all)      DPW_HEAD=0|1        route output.weight (default 1)
//   DPW_L=127              integer group-scale levels         DPW_D_LWE=0         LWE dimension (0: min_secure_d_lwe
//                                                                                    per plane count; a smaller value aborts)
//   DPW_SETTLE=n           Freivalds every n-th call (0 off)   DPW_CHECK=n         compare with f32 every n-th call
//   DPW_GPU=0|1            use the GPU miner if it loads       DPW_STATS=path      JSON written at exit
//   DPW_SEED=n             fixed seeds (benchmark only)        DPW_TARGET_BITS=20  ticket target 2^(64-bits)
//   DPW_PAD=16|128         job rows = T rounded up to 16 (default) or to 128
//   DPW_NONLIN=0|1         RMS_NORM, SILU, SWIGLU, SOFT_MAX through three custodian processes (DPW_NONLIN_BIN,
//                          DPW_NONLIN_THREADS=2); DPW_NONLIN_CHECK=n compares every n-th call per op with f32 (measurement)
//   DPW_CUSTODIAN_ENDPOINTS=h0:p0,h1:p1,h2:p2  with DPW_NONLIN=1: use three already-running remote custodians over an
//                          authenticated encrypted TCP channel (DPW_CUSTODIAN_PSK_FILE, 32 raw bytes or 64 hex digits)
//                          instead of spawning DPW_NONLIN_BIN; each custodian is sent only its own share stream
//   DPW_DENOISE=auto|rank|rows  denoise path (auto: n_out-row path below 128 active rows; rank: the E_R B' path always)
//   DPW_OVERLAP=0|1        run the hooked matmuls that read one input (llama lists them on the first node) as one
//                          pipeline: one call's CPU phases while its sibling mines on the GPU, for both schemes
//                          (default 1)
//   DPW_COMBINE=3pc|client final combine: rotating-dealer joint rounding into custodian F_p61 shares (default), or
//                          the client subtracts the three partials and rounds (single-party view of the phase)
#include "dark-pouw.h"
#include "dark-nonlin-client.h"
#include "dpw-split.h"
#include "zero-custodian.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#if defined(DPW_HAVE_METAL)
#define DPW_GPU_NAME "metal"
#else
#define DPW_GPU_NAME "vulkan"
#endif
#endif
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace dpw;

namespace {

struct weight_entry {
    tern_weight w;
    cipher_params cp{};
    weight_meta wm;
    registered_weight w_reg;
    merkle w_reg_tree; // full Merkle tree over weight_leaves: serves both job::commit_cached and open_weight_block
    cmlwe_key key;     // per-weight Compact-MLWE key (own 65,536-row budget, 2-bit packed st_packed)
    cmlwe_hints hints;
    std::unique_ptr<lpn_weight> lpn;
    registered_ptq1_weight ptq1;
    double setup_ms = 0;
    bool remote_weight_sent = false; // endpoint mode: the public weight was shipped for custodian-side U_p hints
#ifdef DPW_HAVE_GPU
    gpu_weight * gw = nullptr;
#endif
};

struct sealed_tensor_entry {
    const ggml_tensor * producer = nullptr;
    int64_t rows = 0, cols = 0;
    cmlwe_shares sh;             // 3 custodians' additive F_p61 shares (rows x cols)
    std::vector<float> sx;       // public per-row input scale (empty when already fixed-point at frac_bits)
    std::vector<float> sw;       // public per-col weight scale (empty when already fixed-point at frac_bits)
    int frac_bits = 0;           // 0 for raw integer Z_int, DNL_OUT_FRAC for nonlin output shares
    double pub_abs_bound = 64.0; // data-independent public envelope (never derived from cleartext Z/amax)
};

struct phase_sum {
    double quant = 0, enc = 0, commit = 0, prep = 0, mine = 0, denoise = 0, custodian = 0, combine = 0, settle = 0, check = 0, total = 0;
    void add(const phase_sum & o) {
        quant += o.quant; enc += o.enc; commit += o.commit; prep += o.prep; mine += o.mine; denoise += o.denoise;
        custodian += o.custodian; combine += o.combine; settle += o.settle; check += o.check; total += o.total;
    }
};

struct bucket {
    int64_t calls = 0, rows = 0, planes = 0;
    // bytes on the wire if the parties were separate machines: ciphertext residues to the miner (n_planes T K), the
    // miner's denoised residues back (n_planes T N), and the custodians' F_p61 shares to the client (3 T N 8)
    double bytes_to_miner = 0, bytes_from_miner = 0, bytes_shares = 0;
    double useful_ops = 0;
    phase_sum ms;
};

struct nl_rec {
    int kind = 0;
    float eps = 0, scale = 1, max_bias = 0;
    int32_t swapped = 0;
};

// ---------------------------------------------------------------- zero-custodian RLWE (DPW_UNMASK=rlwe)

// One member W_i of a sibling group, split into `chunks` independent zc layers over consecutive K-chunks: the
// decrypted chunk outputs sum to the full product. `gain` (fallback for weights no chunk count tames) requantizes
// the chunk weights by a power of two that the public rescale divides back out.
struct zc_member {
    weight_entry * we = nullptr; // owned by S->weights
    std::vector<zc_weight> w;    // per chunk: K/C x N row-major
    std::vector<uint64_t> layer; // per chunk zc layer id
    int gain = 1;
    int chunks = 1;
    std::deque<zc_hint> hints;             // per chunk (move-only)
    std::deque<zc_layer_params> lps;       // per chunk, derived with the chunk's common Delta
    std::deque<zc_client_sketch> sketches; // per chunk (move-only)
    double setup_ms = 0;
};

// Window bound of one (member, chunk) layer for the quantizer: the integer row must satisfy sup * l1 <= msg and
// l2^2 * l2sq <= msg^2 in every chunk of every member before the pad is applied.
struct zc_win {
    uint64_t l1 = 0, l2sq = 0, msg = 0;
    int64_t begin = 0, len = 0; // the K range the l2 bound covers (len 0: the whole row)
};

// A sibling group of hooked matmuls over one input X: every member shares K, the chunk count and the per-chunk
// layer ids; one query per chunk and one RLWE upload (it encodes S, which every layer shares) serve the group.
struct zc_group {
    uint64_t id = 0;
    zc_params params;
    int64_t k = 0;               // the shared input width
    size_t max_rows = 0;         // the row count the layer params were derived for; a larger call re-derives
    int chunks = 1;
    int64_t chunk_k = 0;
    std::vector<uint32_t> delta_bits; // per chunk: max over the members' own smallest
    std::deque<zc_member> members;    // deque: a member holds the move-only hints and sketches and must not relocate
    std::vector<const void *> wptr;   // member weight data pointer, order as first seen
    std::vector<std::string> names;   // same order, for messages
    std::vector<zc_win> win;          // (member, chunk) window bounds for the quantizer
    const char * wptr_name(size_t i) const { return names[i].c_str(); }
};

// One group-call: the session, one pad, query and response per chunk, and the upload (CT_S, input-independent,
// one per session: every chunk layer reads the same S).
struct zc_call {
    zc_group * grp = nullptr;
    std::unique_ptr<zc_session> sess;
    std::vector<zc_query> q;          // per chunk
    std::vector<zc_pad> pads;         // per chunk, spent by apply_pad in the front stage
    std::vector<int8_t> x8;           // the quantized rows as the queries take them
    std::vector<uint64_t> upload;     // rows * ct_per_row * ring_n, shared by every chunk layer
};

// ---------------------------------------------------------------- zero-custodian StreamReinsPIRe (DPW_UNMASK=stream)

struct stream_member {
    weight_entry * we = nullptr;
    std::vector<stream_sketch> sketches; // per chunk
};

// A sibling group over one input X: one query per K-chunk serves every member.
struct stream_group {
    uint64_t id = 0;
    int64_t k = 0, chunk_k = 0;
    int chunks = 1;
    std::vector<uint64_t> layers; // per chunk
    std::deque<stream_member> members;
    std::vector<const void *> wptr;
    std::vector<std::string> names;
    std::vector<zc_win> win; // (member, chunk)
};

// Traffic and latency of one group at the miner boundary.
struct wire_rec {
    uint64_t queries = 0, rows = 0;
    double up = 0, down = 0;      // frame payload bytes of the queries and answers
    double down_with_scan = 0;    // stream: what an answer carrying Y (5 B) and Z (3 B) beside b* would cost
    double down_unpacked = 0;     // stream: one unpacked LWE ciphertext per output entry instead of the packed b*
    double roundtrip_ms = 0, miner_scan_ms = 0, miner_wait_ms = 0, miner_pack_ms = 0, verify_ms = 0, decrypt_ms = 0;
};

struct stream_state {
    stream_params p;
    digest seed{};
    bool seed_drawn = false, prestage = true;
    int force_chunks = 0;
    std::map<uint64_t, std::unique_ptr<stream_group>> groups;
    std::unique_ptr<stream_session> cur, next;
    uint64_t next_sid = 1, cur_sid = 0, nx_sid = 0;
    uint64_t sessions = 0, rollovers = 0, queries = 0, settles = 0, settle_fail = 0, sk_reads = 0;
    double ksk_bytes = 0, register_ms = 0, sketch_ms = 0, keygen_ms = 0, encrypt_ms = 0;
};

struct state {
    std::mutex mu;
    bool all_layers = true;
    std::set<int> layers;
    bool head = true;
    int L = 127, d_lwe = 0, settle_every = 1, check_every = 0, target_bits = 20, pad = SUB;
    security_level sec = security_level::standard_128;
    bool lpn = false;
    std::map<int64_t, std::unique_ptr<lpn_basis>> bases;
    bool use_gpu = true, fixed_seed = false, combine_3pc = true;
    // zero-custodian RLWE pipeline (DPW_UNMASK=rlwe)
    bool zc = false, zc_seed_drawn = false;
    zc_params zc_p;
    digest zc_seed{};
    int zc_expand_mb = 8192;
    std::map<uint64_t, std::unique_ptr<zc_group>> zc_groups;
    uint64_t zc_member_calls = 0, zc_sessions = 0, zc_settles = 0, zc_settle_fail = 0, zc_sk_reads = 0;
    uint64_t zc_pad_pre = 0, zc_queries = 0, zc_uploads = 0, zc_rebuilds = 0;
    double zc_pad_ms = 0, zc_apply_ms = 0, zc_mine_ms = 0, zc_settle_ms = 0, zc_setup_ms = 0;
    // StreamReinsPIRe (DPW_UNMASK=stream) and the split miner (DPW_WORKER_ENDPOINT)
    bool stream = false;
    stream_state st;
    std::string worker_endpoint, miner_backend, aborted;
    std::unique_ptr<miner_link> link;
    std::map<std::string, const ggml_tensor *> public_weights; // what an in-process miner may read
    std::set<uint64_t> lpn_registered;
    std::map<std::string, wire_rec> wire;
    // nonlinear ops through the three custodians (DPW_NONLIN=1)
    bool nonlin = false;
    int nonlin_threads = 2, nonlin_check_every = 0;
    std::string nonlin_bin;
    std::vector<std::string> custodian_endpoints; // DPW_CUSTODIAN_ENDPOINTS: remote TCP custodians instead of spawned ones
    std::string custodian_psk_file;
    dnl_client * dnl = nullptr;
    uint64_t remote_decrypts = 0, remote_out_ids = 0;
    std::map<const ggml_tensor *, struct nl_rec> nl_recs;
    std::map<const void *, sealed_tensor_entry> sealed_shares;
    uint64_t nl_calls[5] = {}, nl_checks[5] = {}, nl_sealed_routed = 0;
    double nl_err_max[5] = {}, nl_ref_abs_max[5] = {};
    std::vector<std::string> custodian_stats;
    denoise_path denoise = denoise_path::automatic;
    uint64_t seed = 0;
    std::string stats_path = "dark_pouw_stats.json";

    std::map<const void *, weight_entry> weights;
    int64_t rekeys = 0, hint_budget_mb = 16384;
    size_t hints_bytes_used = 0, hints_nonprio_bytes = 0, keys_bytes_used = 0;
    uint64_t hints_cached = 0;
    bool verify_tiles = true;
    uint64_t calls = 0, settles = 0, settle_fail = 0, tile_verifies = 0, tile_fail = 0, checks = 0, winners = 0;
    double check_err_max = 0, check_err_sum = 0, setup_ms = 0, tile_verify_ms = 0;
    uint64_t best = UINT64_MAX;
    std::string best_where;
    digest chain{};
    std::map<int64_t, bucket> by_t;
    std::map<std::string, bucket> by_kind;
    std::string backend = "cpu";
#ifdef DPW_HAVE_GPU
    gpu_ctx * g = nullptr;
#endif
    bool gpu_checked = false;
    bool gpu_ok = true;
    bool gpu_lift_checked = false;
    bool gpu_settle_checked = false;
    bool gpu_hints_checked = false;
    std::set<int64_t> gpu_checked_m; // job row counts whose first plane was compared with the CPU miner
    std::set<int64_t> gpu_wonly_checked_m; // row counts whose first GPU denoise was compared with the CPU denoise
    double gpu_kernel_ms = 0;
    bool overlap = true; // DPW_OVERLAP: run sibling calls (same input, listed by llama) as one CPU/GPU pipeline
    uint64_t overlap_groups = 0, overlap_calls = 0, overlap_dropped = 0;
};

state * S = nullptr;

int layer_of(const char * name) {
    int il = -1;
    if (sscanf(name, "blk.%d.", &il) == 1) {
        return il;
    }
    return -1;
}

std::string kind_of(const char * name) {
    const char * p = strchr(name, '.');
    if (strncmp(name, "blk.", 4) == 0 && p) {
        p = strchr(p + 1, '.');
        return p ? std::string(p + 1) : name;
    }
    return name;
}

digest draw(const char * label, uint64_t ctr) {
    if (S->fixed_seed) {
        ts h(ds::SEED);
        h.absorb_u64(S->seed).absorb(label, strlen(label)).absorb_u64(ctr);
        return h.digest_out();
    }
    digest d;
    FILE * f = fopen("/dev/urandom", "rb");
    GGML_ASSERT(f && fread(d.data(), 1, 32, f) == 32);
    fclose(f);
    return d;
}

bool want(const ggml_tensor * w, void *) {
    if (strcmp(w->name, "output.weight") == 0) {
        return S->head;
    }
    const int il = layer_of(w->name);
    if (il < 0) {
        return false;
    }
    return S->all_layers || S->layers.count(il) > 0;
}

weight_entry & get_weight(const ggml_tensor * w) {
    auto it = S->weights.find(w->data);
    if (it != S->weights.end()) {
        return it->second;
    }
    const double t0 = now_ms();
    weight_entry & e = S->weights[w->data];
    S->public_weights[w->name] = w;
    tern_weight_from_ptq1((const uint8_t *) w->data, w->ne[0], w->ne[1], S->L, e.w);
    if (S->zc || S->stream) {
        // the zero-custodian paths keep only the parsed tern weight: operands, hints and sketches are per sibling
        // group; nothing is mined in this function
        e.setup_ms = now_ms() - t0;
        S->setup_ms += e.setup_ms;
        return e;
    }
#ifdef DPW_HAVE_GPU
    if (S->g) {
        e.gw = gpu_weight_upload(S->g, e.w);
    }
#endif
    if (S->lpn) {
        gpu_ctx * g = nullptr;
        gpu_weight * gw = nullptr;
#ifdef DPW_HAVE_GPU
        g = S->g;
        gw = e.gw;
        if (g && !gw) GGML_ABORT("dark-pouw: GPU weight upload failed");
#endif
        auto & basis = S->bases[e.w.k];
        if (!basis) basis = std::make_unique<lpn_basis>(e.w.k, draw("lpn/public", e.w.k), g);
        hint_gemm_fn gemm;
#ifdef DPW_HAVE_GPU
        if (gw)
            gemm = [&](const int8_t * a, int64_t rows, std::vector<int32_t> & out) {
                std::string err;
                return gpu_int8_gemm(g, gw, a, rows, out, nullptr, err);
            };
#endif
        e.ptq1 = register_weight_ptq1(e.w, &e.w_reg_tree);
        e.lpn = std::make_unique<lpn_weight>(e.w, S->sec, *basis, draw("lpn/weight", S->weights.size()), gemm, g, gw);
        S->hints_bytes_used += e.lpn->hint_bytes();
        ++S->hints_cached;
    } else {
        e.cp = S->combine_3pc ? choose_params_3pc_weight(e.w, 127, 3, 65536, S->sec) : choose_params(e.w.k, S->L);
        if (S->d_lwe > 0) {
            const std::string why = cmlwe_d_lwe_refusal(S->d_lwe, e.cp.n_planes, S->sec);
            if (!why.empty()) {
                GGML_ABORT("dark-pouw: weight K=%lld L=%d needs %d planes: %s (DPW_D_LWE)", (long long)e.w.k, S->L, e.cp.n_planes, why.c_str());
            }
        }
        e.wm = compute_weight_meta(e.w);
        e.w_reg = register_weight(e.w, e.cp.n_planes, &e.w_reg_tree);
    }
    e.setup_ms = now_ms() - t0;
    S->setup_ms += e.setup_ms;
    return e;
}

void write_stats_locked();

// An answer failed a check: record it and stop. No part of the failed answer reached a secret key.
[[noreturn]] void abort_unsettled(const std::string & what) {
    S->aborted = what;
    fprintf(stderr, "dark-pouw: %s\n", what.c_str());
    write_stats_locked();
    GGML_ABORT("dark-pouw: %s", what.c_str());
}

// The miner: a worker process (DPW_WORKER_ENDPOINT) or, for DPW_UNMASK=stream without one, the same service in process.
miner_link & miner() {
    if (S->link) return *S->link;
    if (!S->worker_endpoint.empty()) {
        S->link = make_tcp_link(S->worker_endpoint);
    } else {
        miner_options opt;
        opt.prestage = S->st.prestage;
        gpu_ctx * g = nullptr;
#ifdef DPW_HAVE_GPU
        g = S->g;
#endif
        auto provider = [](const std::string & name, int64_t k, int64_t n) -> const uint8_t * {
            const auto it = S->public_weights.find(name);
            return it != S->public_weights.end() && it->second->ne[0] == k && it->second->ne[1] == n ? (const uint8_t *) it->second->data : nullptr;
        };
        S->link = make_local_link(std::make_unique<miner_service>(g, S->backend, provider, opt));
    }
    wire_out o;
    o.u32(WIRE_VERSION);
    const bytes r = S->link->call(MSG_HELLO, o.b);
    wire_in in(r);
    S->miner_backend = in.str();
    fprintf(stderr, "dark-pouw: miner %s (%s)\n", S->worker_endpoint.empty() ? "in process" : S->worker_endpoint.c_str(), S->miner_backend.c_str());
    return *S->link;
}

std::string group_label(const std::vector<std::string> & names) {
    std::string s;
    for (const auto & n : names) s += (s.empty() ? "" : "+") + (s.empty() ? n : kind_of(n.c_str()));
    return s;
}

uint64_t lpn_wire_id(const char * name) {
    const digest nd = ts(ds::SEED).absorb(name, strlen(name)).digest_out();
    uint64_t id = 0;
    memcpy(&id, nd.data(), 8);
    return id;
}

void register_lpn_weight(const ggml_tensor * w, const weight_entry & e) {
    group_desc d;
    d.scheme = split_scheme::lpn;
    d.id = lpn_wire_id(w->name);
    d.L = (uint32_t) S->L;
    d.layers = {0};
    d.members = {{w->name, w->ne[0], w->ne[1], 1, {e.ptq1.root}}};
    wire_out o;
    d.write(o);
    miner().call(MSG_REGISTER, o.b);
}

bool is_direct_nonlin_producer(const char * name) {
    const std::string k = kind_of(name);
    return k == "ffn_gate.weight" || k == "ffn_up.weight" || k == "ffn_gate_up.weight";
}

// One routed matmul, from quantization to the rescaled output. Both schemes run in stages so that a group of sibling
// calls can share the machine: llama lists in dst->src[2..] the weights of the later hooked matmuls of the graph that read
// the same input with no other hooked matmul between them, and run_group() runs those calls as a pipeline on this one
// thread. Call i + 1's quantization, encryption and commitment (MLWE) or quantization (LPN) run while call i mines on
// the GPU; call i's denoise, tile proof, settlement and custodian decryption run while call i + 1 mines. The LPN mask
// and operands use the same GPU slot as the solve, so a sibling's mask runs after the previous solve is waited for.
// Call numbers, headers (each header still takes the ticket chain after the call before it), mining, verification and
// every check run in the same order as one call after another, under each weight's own key: the transcript and the
// outputs are the ones the calls make one by one.
struct routed_call {
    weight_entry * we = nullptr;
    const ggml_tensor * wt = nullptr;
    const float * x = nullptr;
    float * y = nullptr;         // the leader's node output, or y_stash for a sibling until its own node runs
    std::vector<float> y_stash;
    int64_t T = 0;
    uint64_t call = 0;
    bool seal_only = false;
    double t_start = 0, setup_in_call = 0;
    phase_sum ms;
    std::vector<int32_t> xi;
    std::vector<float> sx;
    std::vector<int64_t> z;
    cmlwe_shares sh;
    // MLWE stages
    cmlwe_ct ct;
    digest jb_seed_a{}; // drawn in the front: the public A seed of this call's batch (remote prep needs it early)
    const cmlwe_hints * hp = nullptr;
    job jb;
    header h;
    bool do_settle = false, fused_denoise = false, use_gpu_batch = false, split = false, in_flight = false;
    std::vector<plane_prep> pps;
    std::vector<std::vector<uint8_t>> d_rows, yp, c_primes;
    lift_prep lp;
#ifdef DPW_HAVE_GPU
    gpu_batch_out bout; // the whole batch, or its first half while the second is in flight
#endif
    mine_stats st_all;
    int best_t = -1;
    bool have_gpu_lift = false;
    std::vector<int32_t> gpu_lift_acc;
    double gpu_ms = 0;
    bool grouped = false;
    // LPN stages: the masked batch and its job are made in the front, the solve is left in flight at launch
    lpn_batch lbatch;
    lpn_job ljob;
    lpn_operands lop;
    lpn_result lres;
    bool lpn_flight = false;
    // zero-custodian stages: the group call (shared with the siblings) and this member's per-chunk responses
    std::shared_ptr<zc_call> zcc;
    std::vector<zc_response> zresp;
    int zc_member = -1; // index of this weight in the sibling group (zc and stream)
    stream_group * stg = nullptr;
};

// sibling calls a group's first node computed, in node order, with the input they read
struct sibling_stash {
    std::deque<std::unique_ptr<routed_call>> calls;
    const void * x_data = nullptr;
    std::vector<uint8_t> x;
} g_sib;

// The remote-custodian client (endpoint mode): shared by the decrypt path and the nonlinear ops. The first use
// connects to the three daemons and runs the authenticated channel handshake.
dnl_client & ensure_dnl() {
    if (!S->dnl) {
        if (!S->custodian_endpoints.empty()) {
            S->dnl = new dnl_client(S->custodian_endpoints, chan_key_from_file(S->custodian_psk_file));
        } else {
            GGML_ABORT("dark-pouw: DPW_NONLIN_BIN not set"); // unreachable: nl_compute checks first
        }
    }
    return *S->dnl;
}

// 2. encryption under this weight's own Compact-MLWE key (independent 65,536-row budget per tensor). With
// DPW_CUSTODIAN_ENDPOINTS the custodians draw their own S_p remotely (GEN) and answer the public-key part of the
// batch (PREP); this process never sees a secret key share.
void mlwe_encrypt(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & cp = we.cp;
    const int64_t K = we.w.k, T = rc.T;
    const double t0 = now_ms();
    cmlwe_key & key = we.key;
    if (key.k != K || key.rows_used + (uint64_t) T > CMLWE_SAMPLE_CAP) {
        const size_t old_kb = key.bytes();
        if (key.k == K) S->rekeys++;
        const int d = S->d_lwe > 0 ? S->d_lwe : min_secure_d_lwe(cp.n_planes, S->sec);
        const std::string why = cmlwe_d_lwe_refusal(d, cp.n_planes, S->sec);
        if (!why.empty()) {
            GGML_ABORT("dark-pouw: refusing Compact-MLWE key for %s (K=%lld): %s (DPW_D_LWE)", rc.wt->name, (long long) K, why.c_str());
        }
        if (!S->custodian_endpoints.empty()) {
            // remote keygen: every custodian draws and keeps only its own S_p; the key struct stays empty
            static std::atomic<uint64_t> g_remote_gen{1};
            const uint64_t gen = g_remote_gen.fetch_add(1);
            ensure_dnl().dpd2_keygen(gen, K, d, cp, S->sec, draw("cmlwe/keygen", rc.call));
            key = cmlwe_key{};
            key.d = d;
            key.k = K;
            key.cp = cp;
            key.sec = S->sec;
            key.gen = gen;
            key.remote_gen = true;
            S->keys_bytes_used = S->keys_bytes_used - old_kb + 0;
        } else if (!cmlwe_keygen(key, K, d, cp, draw("cmlwe/keygen", rc.call), S->sec)) {
            GGML_ABORT("dark-pouw: refusing Compact-MLWE key for %s (K=%lld): %s (DPW_D_LWE)", rc.wt->name, (long long) K,
                       cmlwe_d_lwe_refusal(d, cp.n_planes, S->sec).c_str());
        } else {
            S->keys_bytes_used = S->keys_bytes_used - old_kb + key.bytes();
        }
    }
    const digest se[3] = {draw("cmlwe/seed_e0", rc.call), draw("cmlwe/seed_e1", rc.call), draw("cmlwe/seed_e2", rc.call)};
    if (!S->custodian_endpoints.empty()) {
        // remote prep: the custodians return their public (A S_p) mod Q parts; A itself is public and expands here
        const uint64_t batch = key.batches++;
        key.rows_used += (uint64_t) T;
        std::array<std::vector<uint64_t>, 3> as_mod_q;
        ensure_dnl().dpd2_prep(key.gen, rc.jb_seed_a, batch, T, K, key.d, cp, as_mod_q);
        cmlwe_enc_prep prep;
        prep.t_tok = T;
        prep.k = K;
        prep.d = key.d;
        prep.key_gen = key.gen;
        prep.cp = cp;
        prep.sec = S->sec;
        prep.seed_a = rc.jb_seed_a;
        prep.batch = batch;
        cmlwe_expand_a_public(rc.jb_seed_a, batch, T, key.d, cp.q, prep.a);
        prep.as_mod_q = std::move(as_mod_q);
        GGML_ASSERT(cmlwe_encrypt_prepared(prep, rc.xi.data(), se, rc.ct));
        rc.ms.enc = now_ms() - t0;
        return;
    }
    GGML_ASSERT(cmlwe_encrypt(key, rc.xi.data(), T, rc.jb_seed_a, se, rc.ct));
    rc.ms.enc = now_ms() - t0;
}

// Precompute compact (int16 + sparse int32) custodian hints U_p = S_p W once per (weight, key generation) within budget.
// Uses GPU int8 x PTQ1_0 kernel directly on VRAM-resident we.gw when available, so it runs with no batch in flight.
void mlwe_hints(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & w = we.w;
    const int64_t K = w.k, N = w.n;
    cmlwe_key & key = we.key;
    if (key.remote_gen) {
        rc.hp = nullptr; // the remote custodians hold their own U_p (DPD2 WEIGHT); nothing to precompute here
        return;
    }
    if (we.hints.key_gen != key.gen && S->hint_budget_mb > 0) {
        const size_t approx_need = 3ull * (size_t) N * (size_t) key.d * sizeof(int16_t);
        const size_t old_b = we.hints.bytes();
        const bool prio = (K > key.d) || (N >= 65536);
        const size_t total_cap = (size_t) S->hint_budget_mb * 1024ull * 1024ull;
        const size_t prio_reserve = 3ull * 920000ull * (size_t) key.d * sizeof(int16_t);
        const size_t nonprio_cap = (S->all_layers && S->head && total_cap > prio_reserve)
                                       ? (total_cap - prio_reserve)
                                       : total_cap;
        const bool fits_total = S->hints_bytes_used - old_b + approx_need <= total_cap;
        const bool fits_tier = prio || (S->hints_nonprio_bytes - (old_b ? old_b : 0) + approx_need <= nonprio_cap);
        if (fits_total && fits_tier) {
            const double th = now_ms();
            hint_gemm_fn gpu_hint;
            const hint_gemm_fn * gpu_hint_ptr = nullptr;
#ifdef DPW_HAVE_GPU
            if (S->g != nullptr && we.gw != nullptr) {
                gpu_hint = [&](const int8_t * s_chunk, int64_t d_cnt, std::vector<int32_t> & out) -> bool {
                    std::string herr;
                    double gms = 0.0;
                    if (!gpu_int8_gemm(S->g, we.gw, s_chunk, d_cnt, out, &gms, herr)) {
                        fprintf(stderr, "dark-pouw: GPU hint precompute fallback (%s)\n", herr.c_str());
                        return false;
                    }
                    S->gpu_kernel_ms += gms;
                    return true;
                };
                gpu_hint_ptr = &gpu_hint;
            }
#endif
            cmlwe_precompute_hints(key, w, we.hints, /*pack_i16=*/true, gpu_hint_ptr);
#ifdef DPW_HAVE_GPU
            if (gpu_hint_ptr && !S->gpu_hints_checked) {
                cmlwe_hints cpu_ref;
                cmlwe_precompute_hints(key, w, cpu_ref, /*pack_i16=*/true, nullptr);
                if (cpu_ref.u16 != we.hints.u16 || cpu_ref.overflow != we.hints.overflow) {
                    GGML_ABORT("dark-pouw: GPU hint precompute differs from CPU reference on %s", rc.wt->name);
                }
                S->gpu_hints_checked = true;
                fprintf(stderr, "dark-pouw: GPU hint precompute matches CPU reference (%s)\n", rc.wt->name);
            }
#endif
            const size_t new_b = we.hints.bytes();
            S->hints_bytes_used = S->hints_bytes_used - old_b + new_b;
            if (!prio) {
                S->hints_nonprio_bytes = S->hints_nonprio_bytes - old_b + new_b;
            }
            if (old_b == 0) S->hints_cached++;
            const double hms = now_ms() - th;
            we.setup_ms += hms;
            S->setup_ms += hms;
            rc.setup_in_call += hms;
        }
    }
    rc.hp = (we.hints.key_gen == key.gen) ? &we.hints : nullptr;
}

// 3. miner: commitment over the ciphertext planes and the weight planes (the header takes the chain at launch)
void mlwe_commit(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & cp = we.cp;
    const double t0 = now_ms();
    const int64_t M = (rc.T + S->pad - 1) / S->pad * S->pad;
    job & jb = rc.jb;
    jb.m = M; jb.k = we.w.k; jb.n = we.w.n; jb.n_planes = cp.n_planes; jb.w = &we.w; jb.w_i8 = nullptr;
    jb.a.assign(cp.n_planes, std::vector<uint8_t>());
    for (int t = 0; t < cp.n_planes; ++t) {
        jb.a[t].assign((size_t) (M * jb.k), 0);
        std::copy(rc.ct.b[t].begin(), rc.ct.b[t].end(), jb.a[t].begin());
    }
    jb.commit_cached(we.w_reg_tree);
    rc.h.eta = rc.call;
    rc.h.root = jb.tree.root();
    rc.ms.commit = now_ms() - t0;
}

// 4a. header on the current ticket chain, prepare all planes, and start the GPU batch (mine + GPU_WONLY denoise + lift).
// With the GPU the last part of the batch is left in flight for mlwe_finish_mine.
void mlwe_launch(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & w = we.w;
    const auto & cp = we.cp;
    const int64_t K = w.k, N = w.n, T = rc.T, M = rc.jb.m;
    job & jb = rc.jb;
    header & h = rc.h;
    h.sigma = S->chain;
    const uint64_t target = UINT64_MAX >> S->target_bits;
    rc.do_settle = S->settle_every > 0 && rc.call % (uint64_t) S->settle_every == 0;
    rc.fused_denoise = S->denoise != denoise_path::rank && (S->denoise == denoise_path::rows || (T + 3) / 4 * 4 < R);
    rc.yp.assign((size_t) cp.n_planes, std::vector<uint8_t>());
    double t0;
#ifdef DPW_HAVE_GPU
    rc.use_gpu_batch = S->g != nullptr && we.gw != nullptr;
    if (rc.use_gpu_batch) {
        if (rc.do_settle) {
            t0 = now_ms();
            lift_ciphertext_prepare(rc.ct, cp.n_planes, w, we.wm.col_l1_max, rc.lp);
            rc.ms.settle += now_ms() - t0;
        }
        std::string err;
        auto planes = [&](int t_beg, int t_end) {
            std::vector<gpu_batch_plane> bp((size_t) (t_end - t_beg));
            for (int t = t_beg; t < t_end; ++t) {
                bp[(size_t) (t - t_beg)] = {t, rc.pps[(size_t) t].a1.data(), rc.pps[(size_t) t].pl.data(), rc.pps[(size_t) t].nz.fr.data(),
                                            rc.fused_denoise ? rc.d_rows[(size_t) t].data() : nullptr};
            }
            return bp;
        };
        const bool async = gpu_async(S->g);
        rc.split = async && cp.n_planes >= 3;
        if (rc.split) {
            // 2-half CPU/GPU overlap: prep planes [0, mid) -> launch GPU half 1 (+ lift) -> prep [mid, np) in parallel -> wait half 1 -> launch half 2.
            const int mid = cp.n_planes >= 5 ? 2 : 1;
            t0 = now_ms();
            prepare_planes_range(jb, h, 0, mid, rc.pps, rc.fused_denoise ? &rc.d_rows : nullptr, T);
            rc.ms.prep += now_ms() - t0;
            t0 = now_ms();
            const bool ok1 = gpu_mine_batch_begin(S->g, we.gw, M, K, N, h, planes(0, mid), target, GPU_HASH, T,
                                                  rc.do_settle ? rc.lp.blimbs.data() : nullptr,
                                                  rc.do_settle ? (int64_t) rc.lp.n_limbs * T : 0, err);
            rc.ms.mine += now_ms() - t0;
            if (!ok1) {
                GGML_ABORT("dark-pouw: GPU batch half-1 failed on %s (M=%lld): %s", rc.wt->name, (long long) M, err.c_str());
            }
            t0 = now_ms();
            prepare_planes_range(jb, h, mid, cp.n_planes, rc.pps, rc.fused_denoise ? &rc.d_rows : nullptr, T);
            rc.ms.prep += now_ms() - t0;
            t0 = now_ms();
            if (!gpu_mine_batch_end(S->g, rc.bout, err)) {
                GGML_ABORT("dark-pouw: GPU batch half-1 end failed on %s: %s", rc.wt->name, err.c_str());
            }
            if (!gpu_mine_batch_begin(S->g, we.gw, M, K, N, h, planes(mid, cp.n_planes), target, GPU_HASH, T, nullptr, 0, err)) {
                GGML_ABORT("dark-pouw: GPU batch half-2 failed on %s: %s", rc.wt->name, err.c_str());
            }
            rc.ms.mine += now_ms() - t0;
            rc.in_flight = true;
        } else {
            t0 = now_ms();
            prepare_all_planes(jb, h, rc.pps, rc.fused_denoise ? &rc.d_rows : nullptr, T);
            rc.ms.prep += now_ms() - t0;
            t0 = now_ms();
            const int8_t * limbs = rc.do_settle ? rc.lp.blimbs.data() : nullptr;
            const int64_t lift_rows = rc.do_settle ? (int64_t) rc.lp.n_limbs * T : 0;
            const bool ok = async ? gpu_mine_batch_begin(S->g, we.gw, M, K, N, h, planes(0, cp.n_planes), target, GPU_HASH, T, limbs, lift_rows, err)
                                  : gpu_mine_batch(S->g, we.gw, M, K, N, h, planes(0, cp.n_planes), target, GPU_HASH, T, limbs, lift_rows, rc.bout, err);
            rc.ms.mine += now_ms() - t0;
            if (!ok) {
                GGML_ABORT("dark-pouw: GPU batch miner failed on %s (M=%lld): %s (DPW_GPU=0 runs the CPU miner)", rc.wt->name, (long long) M, err.c_str());
            }
            rc.in_flight = async;
        }
        return;
    }
#endif
    (void) K; (void) N; (void) M; (void) target;
    t0 = now_ms();
    prepare_all_planes(jb, h, rc.pps);
    rc.ms.prep += now_ms() - t0;
}

// 4b. wait for the batch (or mine on the CPU), check the GPU against the CPU reference once per row count, and fold the
// call's best ticket into the chain that the next call's header takes.
void mlwe_finish_mine(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & cp = we.cp;
    const ggml_tensor * wt = rc.wt;
    const int64_t M = rc.jb.m;
    const uint64_t target = UINT64_MAX >> S->target_bits;
    (void) M;
    double t0;
#ifdef DPW_HAVE_GPU
    if (rc.use_gpu_batch) {
        gpu_batch_out & bout = rc.bout;
        if (rc.in_flight) {
            std::string err;
            gpu_batch_out tail;
            t0 = now_ms();
            if (!gpu_mine_batch_end(S->g, rc.split ? tail : bout, err)) {
                GGML_ABORT("dark-pouw: GPU batch end failed on %s: %s", wt->name, err.c_str());
            }
            rc.ms.mine += now_ms() - t0;
            rc.in_flight = false;
            if (rc.split) {
                bout.gpu_ms += tail.gpu_ms;
                bout.c_primes.insert(bout.c_primes.end(), std::make_move_iterator(tail.c_primes.begin()), std::make_move_iterator(tail.c_primes.end()));
                bout.dw.insert(bout.dw.end(), std::make_move_iterator(tail.dw.begin()), std::make_move_iterator(tail.dw.end()));
                bout.stats.insert(bout.stats.end(), tail.stats.begin(), tail.stats.end());
                bout.per_tile.insert(bout.per_tile.end(), std::make_move_iterator(tail.per_tile.begin()), std::make_move_iterator(tail.per_tile.end()));
            }
        }
        S->gpu_kernel_ms += bout.gpu_ms;
        rc.gpu_ms = bout.gpu_ms;
        if (rc.do_settle && !bout.lift_acc.empty()) {
            rc.have_gpu_lift = true;
            rc.gpu_lift_acc = std::move(bout.lift_acc);
        }
        if (S->gpu_checked_m.insert(M).second) {
            std::vector<uint8_t> c_cpu;
            mine_stats st_cpu;
            std::vector<mine_stats> tiles_cpu;
            mine_plane_cpu(rc.jb, rc.h, 0, rc.pps[0], target, transcript::product_tile, true, rc.T, c_cpu, st_cpu, &tiles_cpu);
            bool same = c_cpu == bout.c_primes[0] && tiles_cpu.size() == bout.per_tile[0].size();
            for (size_t q = 0; same && q < tiles_cpu.size(); ++q) {
                const mine_stats & x = tiles_cpu[q];
                const mine_stats & y = bout.per_tile[0][q];
                same = x.best == y.best && x.winners == y.winners && x.subtiles == y.subtiles &&
                       (x.best == UINT64_MAX || (x.bi == y.bi && x.bl == y.bl && x.bj == y.bj && x.su == y.su && x.sv == y.sv));
            }
            S->gpu_checked = true;
            if (!same) {
                S->gpu_ok = false;
                GGML_ABORT("dark-pouw: GPU batch transcript differs from the CPU reference on %s (M=%lld, plane 0)", wt->name, (long long) M);
            }
            fprintf(stderr, "dark-pouw: GPU batch miner matches the CPU reference at M=%lld (%s, plane 0)\n", (long long) M, wt->name);
        }
        for (int t = 0; t < cp.n_planes; ++t) {
            const bool new_best = bout.stats[(size_t) t].best < rc.st_all.best;
            rc.st_all.merge(bout.stats[(size_t) t]);
            if (new_best) {
                rc.best_t = t;
                S->best_where = std::string(wt->name) + " plane " + std::to_string(t) + " call " + std::to_string(rc.call);
            }
        }
    } else
#endif
    {
        rc.c_primes.assign((size_t) cp.n_planes, std::vector<uint8_t>());
        for (int t = 0; t < cp.n_planes; ++t) {
            mine_stats st;
            t0 = now_ms();
            mine_plane_cpu(rc.jb, rc.h, t, rc.pps[(size_t) t], target, transcript::product_tile, true, rc.T, rc.c_primes[(size_t) t], st);
            rc.ms.mine += now_ms() - t0;
            const bool new_best = st.best < rc.st_all.best;
            rc.st_all.merge(st);
            if (new_best) {
                rc.best_t = t;
                S->best_where = std::string(wt->name) + " plane " + std::to_string(t) + " call " + std::to_string(rc.call);
            }
        }
    }
    S->winners += rc.st_all.winners;
    if (rc.st_all.best < S->best) S->best = rc.st_all.best;
    {
        ts hc(ds::TICKET);
        hc.absorb(S->chain.data(), 32).absorb(rc.h.root.data(), 32).absorb_u64(rc.st_all.best);
        S->chain = hc.digest_out();
    }
}

// 4c-6. denoise, verify the winning tile proof and settle the ciphertext BEFORE decryption, then the custodians decrypt.
void mlwe_settle_decrypt(routed_call & rc) {
    weight_entry & we = *rc.we;
    const auto & w = we.w;
    const auto & cp = we.cp;
    const ggml_tensor * wt = rc.wt;
    const int64_t K = w.k, N = w.n, T = rc.T, M = rc.jb.m;
    const job & jb = rc.jb;
    const header & h = rc.h;
    const uint64_t target = UINT64_MAX >> S->target_bits;
    auto & yp = rc.yp;
    double t0 = now_ms();
#ifdef DPW_HAVE_GPU
    if (rc.use_gpu_batch) {
        const gpu_batch_out & bout = rc.bout;
        if (rc.fused_denoise) {
            for (int t = 0; t < cp.n_planes; ++t) {
                const uint32_t pr = PRIMES[t];
                const auto & cpr = bout.c_primes[(size_t) t];
                const auto & cor = bout.dw[(size_t) t];
                yp[(size_t) t].resize((size_t) T * (size_t) N);
                uint8_t * dst = yp[(size_t) t].data();
                for (size_t q = 0; q < (size_t) T * (size_t) N; ++q) {
                    const uint32_t v = (uint32_t) cpr[q] + pr - cor[q];
                    dst[q] = (uint8_t) (v >= pr ? v - pr : v);
                }
            }
            if (S->gpu_wonly_checked_m.insert(M).second) {
                std::vector<uint8_t> ref;
                denoise_plane(jb, 0, rc.pps[0], bout.c_primes[0], T, ref, denoise_path::rows);
                if (ref != yp[0]) {
                    GGML_ABORT("dark-pouw: GPU batch denoise differs from CPU denoise on %s (M=%lld, plane 0)", wt->name, (long long) M);
                }
                fprintf(stderr, "dark-pouw: GPU batch denoise matches CPU denoise at M=%lld (%s, plane 0)\n", (long long) M, wt->name);
            }
        } else {
            for (int t = 0; t < cp.n_planes; ++t) {
                denoise_plane(jb, t, rc.pps[(size_t) t], bout.c_primes[(size_t) t], T, yp[(size_t) t], S->denoise);
            }
        }
    } else
#endif
    {
        if (rc.fused_denoise) {
            denoise_planes_rows(jb, rc.pps, rc.c_primes, T, yp);
        } else {
            for (int t = 0; t < cp.n_planes; ++t) {
                denoise_plane(jb, t, rc.pps[(size_t) t], rc.c_primes[(size_t) t], T, yp[(size_t) t], S->denoise);
            }
        }
    }
    rc.ms.denoise += now_ms() - t0;

    // 5. verify winning tile proof (registered root + full & off-diagonal 32x32 + Kronecker rank) and settle ciphertext BEFORE decryption
    if (S->verify_tiles && rc.best_t >= 0) {
        t0 = now_ms();
        const tile_proof pf = prove_tile_prepared(jb, h, rc.best_t, rc.pps[(size_t) rc.best_t], rc.st_all);
        const weight_opening wopen = open_weight_block(we.w_reg_tree, w, pf);
        const uint64_t vtarget = rc.st_all.winners > 0 ? target : (rc.st_all.best < UINT64_MAX ? rc.st_all.best + 1 : UINT64_MAX);
        const bool ok = verify_tile_registered(h, M, K, N, cp.n_planes, pf, vtarget, we.w_reg, wopen);
        S->tile_verifies++;
        S->tile_fail += !ok;
        const double vms = now_ms() - t0;
        S->tile_verify_ms += vms;
        rc.ms.settle += vms;
        if (!ok) {
            GGML_ABORT("dark-pouw: winning tile proof failed registered verification on %s (call %llu) before decryption",
                       wt->name, (unsigned long long) rc.call);
        }
    }
    settled_ct sct;
    if (rc.do_settle) {
        t0 = now_ms();
        std::vector<int32_t> z_wrap;
        if (rc.have_gpu_lift) {
            lift_ciphertext_finish(rc.lp, cp.n_planes, N, rc.gpu_lift_acc.data(), yp, z_wrap);
            if (!S->gpu_lift_checked) {
                std::vector<int32_t> z_cpu;
                lift_ciphertext_quotient(rc.ct, cp.n_planes, w, yp, z_cpu, we.wm.col_l1_max);
                if (z_cpu != z_wrap) {
                    GGML_ABORT("dark-pouw: GPU lift_ciphertext_quotient differs from CPU reference on %s", wt->name);
                }
                S->gpu_lift_checked = true;
                fprintf(stderr, "dark-pouw: GPU lift_ciphertext_quotient matches CPU reference (%s)\n", wt->name);
            }
        } else {
            lift_ciphertext_quotient(rc.ct, cp.n_planes, w, yp, z_wrap, we.wm.col_l1_max);
        }
        probe_products_fn gpu_probe;
        const probe_products_fn * probe_ptr = nullptr;
#ifdef DPW_HAVE_GPU
        if (rc.use_gpu_batch) {
            gpu_probe = [&](int nprobe, const uint64_t * vp, const uint64_t * vm,
                            std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m) -> bool {
                std::string perr;
                double gms = 0.0;
                if (!gpu_weight_probe_products(S->g, we.gw, nprobe, vp, vm, wv_p, wv_m, &gms, perr)) {
                    fprintf(stderr, "dark-pouw: GPU settle probe fallback (%s)\n", perr.c_str());
                    return false;
                }
                S->gpu_kernel_ms += gms;
                if (!S->gpu_settle_checked) {
                    std::vector<uint64_t> ref_p, ref_m;
                    weight_probe_products_cpu(w, nprobe, vp, vm, ref_p, ref_m);
                    if (ref_p != wv_p || ref_m != wv_m) {
                        GGML_ABORT("dark-pouw: GPU settle probe differs from CPU reference on %s", wt->name);
                    }
                    S->gpu_settle_checked = true;
                    fprintf(stderr, "dark-pouw: GPU settle probe matches CPU reference (%s, nprobe=%d, m61=%d)\n",
                            wt->name, nprobe, vm != nullptr ? 1 : 0);
                }
                return true;
            };
            probe_ptr = &gpu_probe;
        }
#endif
        const bool ok = settle_ciphertext_gemm(rc.ct, cp.n_planes, w, yp, z_wrap.data(), h.root, sct, &we.wm, S->sec, probe_ptr);
        S->settles++;
        S->settle_fail += !ok;
        rc.ms.settle += now_ms() - t0;
        if (!ok) {
            GGML_ABORT("dark-pouw: public ciphertext settlement failed on %s (call %llu) before decryption",
                       wt->name, (unsigned long long) rc.call);
        }
    }

    // 6. custodians decrypt the active rows using offline mod-Q hints U_p = S_p W (after tile + ciphertext verification)
    cmlwe_dec_timing dt;
    const cmlwe_key & key = we.key;
    if (!S->custodian_endpoints.empty()) {
        // miner-blind: the partial decryptions and the 3PC rounding run at the three remote custodians (DPD2);
        // this process receives only the summed F_p61 output (or, sealed, nothing but the out_id ack)
        const double tr = now_ms();
        if (!we.remote_weight_sent) {
            ensure_dnl().dpd2_weight(key.gen, we.wm.w_digest, we.w);
            we.remote_weight_sent = true;
        }
        uint32_t db = 0;
        while ((1ULL << db) < cp.delta) ++db;
        const uint64_t hq = (cp.q - 1) / 2;
        const uint64_t window = (hq - cp.delta / 2) / cp.delta;
        const uint64_t max_sym = window >= 2 ? (window - 1) / 2 : 0;
        const uint64_t m_bias = cp.m_bias ? cp.m_bias : std::min<uint64_t>((uint64_t) K * 127u * 127u, max_sym);
        GGML_ASSERT(rc.do_settle && !rc.seal_only && "remote custodians decrypt only settled tokens (DPW_SETTLE=1)");
        const digest nonce = draw("cmlwe/dec-nonce", rc.call);
        std::vector<int64_t> zr;
        const bool ok = ensure_dnl().dpd2_decrypt(key.gen, we.wm.w_digest, rc.ct.seed_a, rc.ct.batch, T, K, w.n, cp,
                                                  m_bias, sct.a_digest, rc.ct.b_q, sct.y_c, nonce, false,
                                                  ++S->remote_out_ids, &zr);
        S->remote_decrypts++;
        if (!ok) {
            GGML_ABORT("dark-pouw: remote 3-party decrypt of %s (call %llu) failed or left the message window",
                       wt->name, (unsigned long long) rc.call);
        }
        rc.z = std::move(zr); // the shares were summed one at a time at the client; no triple was ever held here
        rc.ms.custodian = now_ms() - tr;
        return;
    }
    if (S->combine_3pc) {
        const digest dmask = draw("cmlwe/dec-mask", rc.call);
        std::vector<int64_t> * z_ptr = rc.seal_only ? nullptr : &rc.z;
        const bool dec_ok = rc.do_settle
            ? cmlwe_decrypt_3pc_settled(key, rc.ct, w, sct, dmask, rc.sh, z_ptr, dt, rc.hp)
            : cmlwe_decrypt_3pc(key, rc.ct, w, yp, dmask, rc.sh, z_ptr, dt, nullptr, rc.hp);
        if (!dec_ok) {
            GGML_ABORT("dark-pouw: 3-party combine of %s (call %llu) failed or left the message window", wt->name, (unsigned long long) rc.call);
        }
    } else {
        if (rc.do_settle) {
            if (!cmlwe_decrypt_settled(key, rc.ct, w, sct, rc.z, dt, rc.hp)) {
                GGML_ABORT("dark-pouw: settled decrypt of %s (call %llu) refused mismatched token", wt->name, (unsigned long long) rc.call);
            }
        } else {
            cmlwe_decrypt(key, rc.ct, w, yp, rc.z, dt, nullptr, rc.hp);
        }
    }
    rc.ms.custodian = dt.custodian_ms;
    rc.ms.combine = dt.combine_ms;
}

// LPN 2: mask the int8 rows and commit them. The header takes the chain at launch; commit only fixes eta and the root.
void lpn_front(routed_call & rc) {
    weight_entry & we = *rc.we;
    double t0 = now_ms();
    rc.lbatch = we.lpn->mask(rc.xi.data(), rc.T);
    rc.ms.enc = now_ms() - t0;
    const int64_t m = (rc.T + S->pad - 1) / S->pad * S->pad;
    if (!lpn_shape(m, we.w.k, we.w.n)) GGML_ABORT("dark-pouw: invalid padded LPN dimensions on %s", rc.wt->name);
    rc.ljob = lpn_job{m, we.w.k, we.w.n, std::move(rc.lbatch.masked), {}};
    rc.ljob.a.resize(m * rc.ljob.k);
    t0 = now_ms();
    rc.ljob.commit(rc.h, we.ptq1);
    rc.h.eta = rc.call;
    rc.ms.commit = now_ms() - t0;
}

// LPN 3-4a: operands, then the solve on the GPU, left in flight when the driver can overlap it with the CPU.
void lpn_launch(routed_call & rc) {
    weight_entry & we = *rc.we;
    rc.h.sigma = S->chain;
    if (!S->worker_endpoint.empty()) {
        return; // the worker prepares and solves in lpn_mine_end
    }
    gpu_ctx * g = nullptr;
    gpu_weight * gw = nullptr;
#ifdef DPW_HAVE_GPU
    g = S->g;
    gw = we.gw;
#endif
    const double t0 = now_ms();
    rc.lop = lpn_prepare(rc.ljob, rc.h, g);
    rc.ms.prep = now_ms() - t0;
#ifdef DPW_HAVE_GPU
    if (g && gw && gpu_async(g)) {
        const uint32_t * el = rc.lop.el.size() >= (size_t) rc.T * R ? rc.lop.el.data() : nullptr;
        const uint32_t * er = rc.lop.er.size() == (size_t) R * (size_t) rc.ljob.k ? rc.lop.er.data() : nullptr;
        std::string err;
        if (!gpu_lpn_solve_and_denoise_begin(g, gw, rc.ljob.m, rc.ljob.k, rc.ljob.n, rc.T, rc.h, rc.ljob.a.data(),
                                             rc.lop.a1.data(), rc.lop.pl.data(), rc.lop.fr.data(), el, er,
                                             UINT64_MAX >> S->target_bits, err)) {
            GGML_ABORT("dark-pouw: GPU LPN solve failed on %s: %s (DPW_GPU=0 runs the CPU miner)", rc.wt->name, err.c_str());
        }
        rc.lpn_flight = true;
    }
#endif
}

// LPN 4 at a worker: the masked operand and the header go out, Y and the ticket statistics come back.
void lpn_remote_solve(routed_call & rc) {
    weight_entry & we = *rc.we;
    if (S->lpn_registered.insert(lpn_wire_id(rc.wt->name)).second) register_lpn_weight(rc.wt, we);
    wire_out o;
    o.u64(lpn_wire_id(rc.wt->name));
    o.dig(rc.h.sigma);
    o.u64(rc.h.eta);
    o.dig(rc.h.root);
    o.u64((uint64_t) rc.T);
    o.u64((uint64_t) rc.ljob.m);
    o.u64(UINT64_MAX >> S->target_bits);
    o.raw(rc.ljob.a.data(), rc.ljob.a.size() * 4);
    const double t0 = now_ms();
    const bytes r = miner().call(MSG_LPN_QUERY, o.b);
    const double rtt = now_ms() - t0;
    wire_in in(r);
    const double miner_ms = in.f64();
    rc.lres.kernel_ms = in.f64();
    rc.lres.denoise_ms = in.f64();
    rc.lres.mine_ms = rc.lres.kernel_ms;
    rc.lres.stats.subtiles = in.u64();
    rc.lres.stats.best = in.u64();
    rc.lres.stats.winners = in.u64();
    uint32_t at[5] = {};
    in.raw(at, sizeof(at));
    rc.lres.stats.bi = (uint16_t) at[0];
    rc.lres.stats.bl = (uint16_t) at[1];
    rc.lres.stats.bj = (uint16_t) at[2];
    rc.lres.stats.su = (uint8_t) at[3];
    rc.lres.stats.sv = (uint8_t) at[4];
    const uint64_t len = in.u64();
    if (!in.ok || len != (uint64_t) (rc.T * we.w.n) || in.left != len * 4) abort_unsettled(std::string("malformed LPN answer for ") + rc.wt->name);
    rc.lres.y.resize(len);
    in.raw(rc.lres.y.data(), len * 4);
    rc.ms.mine = rtt;
    rc.ms.denoise = 0;
    wire_rec & w = S->wire[rc.wt->name];
    ++w.queries;
    w.rows += (uint64_t) rc.T;
    w.up += (double) o.b.size();
    w.down += (double) r.size();
    w.roundtrip_ms += rtt;
    w.miner_scan_ms += miner_ms;
}

// LPN 4b: wait for the in-flight solve (or run the whole solve now), then fold the call's ticket into the chain the next
// call's header takes. The fold needs only sigma, root and the best ticket, so it runs before the settlement without
// changing the value a serial run produces.
void lpn_mine_end(routed_call & rc) {
    weight_entry & we = *rc.we;
    if (!S->worker_endpoint.empty()) {
        lpn_remote_solve(rc);
    } else if (rc.lpn_flight) {
        rc.lpn_flight = false;
        std::string err;
#ifdef DPW_HAVE_GPU
        if (!gpu_lpn_solve_and_denoise_end(S->g, rc.lres.y, rc.lres.stats, rc.lres.kernel_ms, rc.lres.denoise_ms, err)) {
            GGML_ABORT("dark-pouw: GPU LPN solve end failed on %s: %s", rc.wt->name, err.c_str());
        }
#endif
        rc.lres.mine_ms = rc.lres.kernel_ms;
        rc.ms.mine = rc.lres.kernel_ms;
        rc.ms.denoise = rc.lres.denoise_ms;
        S->gpu_kernel_ms += rc.lbatch.gpu_ms + rc.lres.kernel_ms;
    } else {
        gpu_ctx * g = nullptr;
        gpu_weight * gw = nullptr;
#ifdef DPW_HAVE_GPU
        g = S->g;
        gw = we.gw;
#endif
        rc.lres = lpn_solve(rc.ljob, rc.h, we.w, rc.lop, rc.T, UINT64_MAX >> S->target_bits, g, gw);
        rc.ms.mine = rc.lres.mine_ms;
        rc.ms.denoise = rc.lres.denoise_ms;
        S->gpu_kernel_ms += rc.lbatch.gpu_ms + rc.lres.kernel_ms;
    }
    S->winners += rc.lres.stats.winners;
    if (rc.lres.stats.best < S->best) {
        S->best = rc.lres.stats.best;
        S->best_where = std::string(rc.wt->name) + " call " + std::to_string(rc.call);
    }
    S->chain = ts(ds::TICKET).absorb(rc.h.sigma.data(), 32).absorb(rc.h.root.data(), 32).absorb_u64(rc.lres.stats.best).digest_out();
}

// LPN 5-6: verify the winning tile and settle the masked product into shares and rows.
void lpn_settle(routed_call & rc) {
    weight_entry & we = *rc.we;
    const uint64_t target = UINT64_MAX >> S->target_bits;
    double t0 = now_ms();
    if (S->verify_tiles) {
        auto proof = lpn_open(rc.ljob, rc.h, we.w, we.w_reg_tree, rc.lres.stats);
        ++S->tile_verifies;
        if (!lpn_verify(rc.h, rc.ljob.m, we.ptq1, proof, rc.lres.stats.winners ? target : UINT64_MAX)) {
            ++S->tile_fail;
            abort_unsettled(std::string("LPN tile rejected on ") + rc.wt->name);
        }
        S->tile_verify_ms += now_ms() - t0;
    }
    ++S->settles;
    if (!we.lpn->settle(std::move(rc.lbatch), rc.lres.y, S->nonlin ? &rc.sh : nullptr, rc.seal_only ? nullptr : &rc.z)) {
        ++S->settle_fail;
        abort_unsettled(std::string("LPN product rejected before unmasking on ") + rc.wt->name);
    }
    rc.ms.settle = now_ms() - t0;
}

// ---------------------------------------------------------------- zero-custodian RLWE stages

void call_front(routed_call & rc); // 1. quantization and the scheme front (defined below)
void call_output(routed_call & rc); // 7. rescale, accuracy check, accounting

// Stable id of a sibling group: the sorted member names. The group matrix A_g, the hints and the sketches are all
// keyed by it, so the same set of hooked matmuls meets the same A_g in every call.
uint64_t zc_group_id_of(const std::vector<const ggml_tensor *> & ws) {
    std::vector<std::string> names;
    for (const ggml_tensor * w : ws) names.emplace_back(w->name);
    std::sort(names.begin(), names.end());
    ts h(ds::SEED);
    h.absorb("dark-pouw/zc/group/v1", 24);
    for (const std::string & n : names) h.absorb_u32((uint32_t) n.size()).absorb(n.data(), n.size());
    const digest d = h.digest_out();
    uint64_t id = 0;
    for (int i = 0; i < 8; ++i) id |= (uint64_t) d[i] << (8 * i);
    return id;
}

// Layer id of one K-chunk of a group: each chunk is its own zc layer with its own A_c, so its worst column bounds
// only K/C entries of the query row and the message window admits |x| = 127 where the full row could not.
uint64_t zc_chunk_layer(uint64_t group, int chunk) {
    ts h(ds::SEED);
    h.absorb("dark-pouw/zc/chunk/v1", 24);
    h.absorb_u64(group).absorb_u64((uint64_t) chunk);
    const digest d = h.digest_out();
    uint64_t id = 0;
    for (int i = 0; i < 8; ++i) id |= (uint64_t) d[i] << (8 * i);
    return id;
}

// Derive every (member, chunk) with its chunk's common Delta and rebuild the sketches (the layer digest covers
// max_rows, so a grown row count forces both). The chunk weights themselves do not depend on the row count.
void zc_derive_group(zc_group & g, size_t rows) {
    g.delta_bits.assign((size_t) g.chunks, 4);
    for (size_t i = 0; i < g.members.size(); ++i) {
        zc_member & m = g.members[i];
        for (int c = 0; c < g.chunks; ++c) {
            zc_layer_params lp;
            if (!zc_derive(m.hints[(size_t) c], m.w[(size_t) c], rows, 4, lp)) {
                GGML_ABORT("dark-pouw: no Delta holds the zc noise for %s chunk %d at %zu rows (K=%lld)",
                           g.wptr_name(i), c, rows, (long long) m.w[(size_t) c].k);
            }
            g.delta_bits[(size_t) c] = std::max(g.delta_bits[(size_t) c], lp.delta_bits);
        }
    }
    for (size_t i = 0; i < g.members.size(); ++i) {
        zc_member & m = g.members[i];
        m.sketches.clear();
        m.lps.clear();
        const double t0 = now_ms();
        for (int c = 0; c < g.chunks; ++c) {
            zc_layer_params lp;
            if (!zc_derive(m.hints[(size_t) c], m.w[(size_t) c], rows, g.delta_bits[(size_t) c], lp)) {
                GGML_ABORT("dark-pouw: zc re-derive with the common Delta refused for %s chunk %d", g.wptr_name(i), c);
            }
            m.lps.push_back(lp);
            digest pkey = draw("zc/sketch", g.id * 131072 + (uint64_t) i * 1024 + (uint64_t) c);
            zc_client_sketch sk;
            if (!zc_client_sketch::build(lp, m.w[(size_t) c], m.hints[(size_t) c], pkey, sk)) {
                GGML_ABORT("dark-pouw: zc ClientSettledSketch build refused for %s chunk %d (bounds outside the dual-prime range)",
                           g.wptr_name(i), c);
            }
            m.sketches.push_back(std::move(sk));
        }
        const double dt = now_ms() - t0;
        m.setup_ms += dt;
        S->zc_setup_ms += dt;
    }
    // the quantizer's per-(member, chunk) window bounds
    g.win.clear();
    for (size_t i = 0; i < g.members.size(); ++i) {
        for (int c = 0; c < g.chunks; ++c) {
            const zc_layer_params & lp = g.members[i].lps[(size_t) c];
            g.win.push_back({lp.col_l1_max, lp.col_l2sq_max, (uint64_t) lp.msg_abs_max});
        }
    }
    g.max_rows = rows;
}

// Decode the PTQ1_0 weight, split it, and search (gain, chunks) for the first combination whose every chunk layer
// admits |x| = 127: gain costs weight precision, chunk count costs per-chunk settle work, so gain stays last.
zc_group & zc_ensure_group(const std::vector<const ggml_tensor *> & ws, size_t rows) {
    const uint64_t id = zc_group_id_of(ws);
    auto it = S->zc_groups.find(id);
    if (it != S->zc_groups.end()) {
        zc_group & g = *it->second;
        if (rows > g.max_rows) {
            ++S->zc_rebuilds;
            zc_derive_group(g, rows); // the first call (prefill) usually fixes the largest row count
        }
        return g;
    }
    if (!S->zc_seed_drawn) {
        S->zc_seed = draw("zc/seed", 0);
        S->zc_seed_drawn = true;
    }
    auto g = std::make_unique<zc_group>();
    g->id = id;
    g->params = S->zc_p;
    g->k = ws[0]->ne[0];
    GGML_ASSERT(g->k % 128 == 0 && "dark-pouw: zc chunking needs K in multiples of 128");
    const int max_chunks = (int) std::min<int64_t>(64, g->k / 128);
    for (size_t i = 0; i < ws.size(); ++i) {
        zc_member & m = g->members.emplace_back();
        m.we = &get_weight(ws[i]);
        g->wptr.push_back(ws[i]->data);
        g->names.push_back(ws[i]->name);
        const double t0 = now_ms();
        // the miner's int8 operand: trit * q of every PTQ1_0 block, K x N row-major
        const std::vector<int8_t> full = tern_weight_kn(m.we->w);
        bool ok = false;
        for (m.gain = 1; m.gain <= 256 && !ok; m.gain <<= 1) {
            for (int chunks = 1; chunks <= max_chunks && !ok; chunks <<= 1) {
                if (g->k % chunks != 0) continue;
                split_weight(full, m.we->w.k, m.we->w.n, chunks, m.gain, m.w);
                m.chunks = chunks;
                m.layer.assign((size_t) chunks, 0);
                for (int c = 0; c < chunks; ++c) m.layer[(size_t) c] = zc_chunk_layer(id, c);
                m.hints.clear();
                bool all = true;
                for (int c = 0; c < chunks && all; ++c) {
                    m.hints.emplace_back();
                    if (!zc_hint_setup(g->params, S->zc_seed, m.layer[(size_t) c], m.w[(size_t) c], m.hints.back())) {
                        all = false;
                        break;
                    }
                    m.hints.back().set_expand_budget((size_t) S->zc_expand_mb * 1024ull * 1024ull);
                    zc_layer_params lp;
                    if (!zc_derive(m.hints.back(), m.w[(size_t) c], rows, 4, lp) || lp.x_abs_max() < 127) all = false;
                }
                ok = all;
                if (!ok) m.hints.clear();
            }
        }
        m.gain = std::max(1, m.gain >> 1); // the loop leaves one past the accepted value
        if (!ok) {
            GGML_ABORT("dark-pouw: no (weight gain, chunk count) gives %s a zc window that admits |x| = 127 at %zu rows (K=%lld)",
                       ws[i]->name, rows, (long long) m.we->w.k);
        }
        m.setup_ms = now_ms() - t0;
        S->zc_setup_ms += m.setup_ms;
    }
    // every member searched independently: the group runs with the heaviest chunk count
    g->chunks = 1;
    for (const zc_member & m : g->members) g->chunks = std::max(g->chunks, m.chunks);
    g->chunk_k = g->k / g->chunks;
    // members that stopped at fewer chunks re-split to the group count (the heavier count only tightens their
    // windows: more, smaller chunks bound less of each row at once)
    for (size_t i = 0; i < g->members.size(); ++i) {
        zc_member & m = g->members[i];
        if (m.chunks == g->chunks) continue;
        split_weight(tern_weight_kn(m.we->w), m.we->w.k, m.we->w.n, g->chunks, m.gain, m.w);
        m.chunks = g->chunks;
        m.layer.assign((size_t) g->chunks, 0);
        m.hints.clear();
        for (int c = 0; c < g->chunks; ++c) {
            m.layer[(size_t) c] = zc_chunk_layer(id, c);
            m.hints.emplace_back();
            if (!zc_hint_setup(g->params, S->zc_seed, m.layer[(size_t) c], m.w[(size_t) c], m.hints.back())) {
                GGML_ABORT("dark-pouw: zc hint setup refused for %s chunk %d", g->wptr_name(i), c);
            }
            m.hints.back().set_expand_budget((size_t) S->zc_expand_mb * 1024ull * 1024ull);
        }
    }
    zc_group & ref = *g;
    S->zc_groups.emplace(id, std::move(g));
    zc_derive_group(ref, rows); // derives each (member, chunk) with the chunk's common Delta and builds the sketches
    if (!S->worker_endpoint.empty()) {
        group_desc d;
        d.scheme = split_scheme::zc;
        d.id = ref.id;
        d.L = (uint32_t) S->L;
        d.seed = S->zc_seed;
        d.n = (uint32_t) ref.params.ring_n;
        d.d = (uint32_t) ref.params.d;
        d.production = ref.params.production;
        d.layers = ref.members[0].layer;
        for (size_t i = 0; i < ref.members.size(); ++i) {
            const zc_member & m = ref.members[i];
            member_desc md{ref.names[i], ref.k, m.we->w.n, (uint32_t) m.gain, {}};
            for (const zc_weight & w : m.w) md.chunk_digests.push_back(w.w_digest());
            d.members.push_back(std::move(md));
        }
        wire_out o;
        d.write(o);
        miner().call(MSG_REGISTER, o.b);
    }
    for (size_t i = 0; i < ref.members.size(); ++i) {
        const zc_member & m = ref.members[i];
        fprintf(stderr, "dark-pouw: zc group %llu member %s: chunks=%d gain=%d delta_bits<=%u K=%lld N=%lld (rows<=%zu)\n",
                (unsigned long long) ref.id, ref.wptr_name(i), m.chunks, m.gain,
                *std::max_element(ref.delta_bits.begin(), ref.delta_bits.end()),
                (long long) m.we->w.k, (long long) m.we->w.n, rows);
    }
    return ref;
}

// The front stage of one group-call: the session, one pad per chunk (the input-independent query part), the pure-add
// online step against each chunk's slice of the quantized rows, and the upload CT_S (one per session: every chunk
// layer reads the same S).
void zc_front(routed_call & rc, std::vector<std::unique_ptr<routed_call>> & g) {
    zc_call & c = *rc.zcc;
    zc_group & grp = *c.grp;
    const size_t T = rc.T;
    double t0 = now_ms();
    c.sess = std::make_unique<zc_session>(grp.params, S->zc_seed, T, draw("zc/session", rc.call));
    c.pads.resize((size_t) grp.chunks); // zc_pad is move-only: default-construct, precompute_pad moves in
    c.q.resize((size_t) grp.chunks);
    for (int chunk = 0; chunk < grp.chunks; ++chunk) {
        if (!c.sess->precompute_pad(grp.members[0].lps[(size_t) chunk], c.pads[(size_t) chunk])) {
            GGML_ABORT("dark-pouw: zc pad refused for group %llu chunk %d (row cap or sample cap)",
                       (unsigned long long) grp.id, chunk);
        }
    }
    S->zc_pad_ms += now_ms() - t0;
    S->zc_pad_pre += (uint64_t) grp.chunks;
    t0 = now_ms();
    c.x8.assign(rc.xi.begin(), rc.xi.end()); // narrow the quantized rows: |xi| <= sup <= 127
    std::vector<int8_t> xc((size_t) T * (size_t) grp.chunk_k);
    for (int chunk = 0; chunk < grp.chunks; ++chunk) {
        // gather the chunk's slice of every row: apply_pad takes the chunk's rows contiguously
        parallel_for((int64_t) T, [&](int64_t m) {
            memcpy(&xc[(size_t) m * grp.chunk_k], &c.x8[(size_t) m * grp.k + (size_t) chunk * grp.chunk_k],
                   (size_t) grp.chunk_k);
        });
        if (!c.sess->apply_pad(grp.members[0].lps[(size_t) chunk], c.pads[(size_t) chunk], xc.data(), c.q[(size_t) chunk])) {
            GGML_ABORT("dark-pouw: zc activation of group %llu chunk %d outside the derived window",
                       (unsigned long long) grp.id, chunk);
        }
    }
    rc.ms.enc = now_ms() - t0;
    S->zc_apply_ms += rc.ms.enc;
    t0 = now_ms();
    const int cpr = grp.params.ct_per_row(), n = grp.params.ring_n;
    c.upload.resize(T * (size_t) cpr * n);
    parallel_for((int64_t) T, [&](int64_t m) {
        const auto row = c.sess->upload_row((size_t) m);
        memcpy(&c.upload[(size_t) m * cpr * n], row.data(), row.size() * 8);
    });
    S->zc_uploads++;
    S->zc_sessions++;
    S->zc_queries += (uint64_t) grp.chunks;
}

// The miner stage per member: Y = B W with its lift and b* = sum b^ . H^ for the uploaded rows, per chunk.
void zc_respond(routed_call & rc) {
    zc_call & c = *rc.zcc;
    zc_member & m = c.grp->members[rc.zc_member];
    rc.zresp.assign((size_t) m.chunks, zc_response{});
    const double t0 = now_ms();
    for (int chunk = 0; chunk < m.chunks; ++chunk) {
        if (!zc_respond(m.hints[(size_t) chunk], m.w[(size_t) chunk], c.q[(size_t) chunk], c.upload.data(), c.upload.size(),
                        rc.zresp[(size_t) chunk])) {
            GGML_ABORT("dark-pouw: zc miner response refused for %s chunk %d", rc.wt->name, chunk);
        }
    }
    rc.ms.mine = now_ms() - t0;
    S->zc_mine_ms += rc.ms.mine;
    ++S->zc_member_calls;
}

// The miner stage at a worker: one query per group-call carries every chunk's B and the upload.
void zc_remote_respond(std::vector<std::unique_ptr<routed_call>> & g) {
    zc_call & c = *g[0]->zcc;
    zc_group & grp = *c.grp;
    const size_t T = (size_t) g[0]->T;
    wire_out o;
    o.u64(grp.id);
    o.u32((uint32_t) T);
    for (const zc_query & q : c.q) o.packed(q.b.data(), q.b.size(), 40);
    o.packed(c.upload.data(), c.upload.size(), 61);
    const double t0 = now_ms();
    const bytes r = miner().call(MSG_ZC_QUERY, o.b);
    const double rtt = now_ms() - t0;
    wire_in in(r);
    const double miner_ms = in.f64();
    for (auto & rc : g) {
        zc_member & m = grp.members[(size_t) rc->zc_member];
        const size_t n = (size_t) m.we->w.n, bs = T * (size_t) grp.params.blocks((int) n) * grp.params.ring_n;
        rc->zresp.assign((size_t) m.chunks, zc_response{});
        for (zc_response & resp : rc->zresp) {
            std::vector<uint64_t> y(T * n), z(T * n);
            resp.b_star.resize(bs);
            if (!in.packed(y.data(), y.size(), 40) || !in.packed(z.data(), z.size(), 32) || !in.packed(resp.b_star.data(), bs, 61)) {
                abort_unsettled(std::string("truncated zc answer for ") + rc->wt->name);
            }
            resp.y5.resize(y.size());
            resp.z.resize(z.size());
            for (size_t i = 0; i < y.size(); ++i) resp.y5[i] = sign_extend(y[i], 40);
            for (size_t i = 0; i < z.size(); ++i) resp.z[i] = (int32_t) (uint32_t) z[i];
        }
        rc->ms.mine = rtt / (double) g.size();
        ++S->zc_member_calls;
    }
    S->zc_mine_ms += miner_ms;
    wire_rec & w = S->wire[group_label(grp.names)];
    ++w.queries;
    w.rows += T;
    w.up += (double) o.b.size();
    w.down += (double) r.size();
    w.roundtrip_ms += rtt;
    w.miner_scan_ms += miner_ms;
}

// The settlement stage of a group-call: for every (member, chunk) the product through the ClientSettledSketch (no read
// of W or H) and the public mask settlement; only after all of them passed is the RLWE key read. The chunk products sum
// to the full row product.
void zc_settle(std::vector<std::unique_ptr<routed_call>> & g) {
    zc_call & c = *g[0]->zcc;
    const uint64_t sk_before = c.sess->sk_decryptions();
    std::deque<std::vector<uint64_t>> a_prime;
    std::vector<zc_verdict> ok;
    for (auto & rcp : g) {
        routed_call & rc = *rcp;
        zc_member & m = c.grp->members[(size_t) rc.zc_member];
        const double t0 = now_ms();
        for (int chunk = 0; chunk < m.chunks; ++chunk) {
            a_prime.push_back(zc_public_mask(m.hints[(size_t) chunk], (size_t) rc.T));
            ok.emplace_back();
            S->zc_settles += 2; // the sketch product settlement and the public mask settlement
            if (!c.sess->verify_thin(m.lps[(size_t) chunk], m.sketches[(size_t) chunk], m.hints[(size_t) chunk], c.q[(size_t) chunk],
                                     rc.zresp[(size_t) chunk], a_prime.back(), ok.back())) {
                S->zc_settle_fail += 2;
                abort_unsettled("zero-custodian settlement failed on " + std::string(rc.wt->name) + " chunk " + std::to_string(chunk) +
                                " (call " + std::to_string(rc.call) + ") before the RLWE key was read: zc_sk_reads on this query = " +
                                std::to_string(c.sess->sk_decryptions() - sk_before) + ", total = " + std::to_string(S->zc_sk_reads));
            }
        }
        rc.ms.settle = now_ms() - t0;
        S->zc_settle_ms += rc.ms.settle;
    }
    size_t v = 0;
    for (auto & rcp : g) {
        routed_call & rc = *rcp;
        zc_member & m = c.grp->members[(size_t) rc.zc_member];
        const double t0 = now_ms();
        rc.z.assign((size_t) rc.T * m.we->w.n, 0);
        for (int chunk = 0; chunk < m.chunks; ++chunk) {
            std::vector<int64_t> part;
            GGML_ASSERT(c.sess->decrypt(ok[v++], part));
            for (size_t i = 0; i < part.size(); ++i) rc.z[i] += part[i];
        }
        if (m.gain > 1) {
            for (int64_t & x : rc.z) x *= m.gain; // the public rescale divides by the same power of two
        }
        const double dt = now_ms() - t0;
        rc.ms.settle += dt;
        S->zc_settle_ms += dt;
    }
    S->zc_sk_reads += c.sess->sk_decryptions() - sk_before; // +chunks per member, only after the whole group settled
}

void zc_run_group(std::vector<std::unique_ptr<routed_call>> & g) {
    const size_t n = g.size();
    for (size_t i = 0; i < n; ++i) g[i]->call = S->calls++; // call numbers in node order, as one-by-one calls take them
    call_front(*g[0]); // quantization of the shared input; the zc branch stops after it
    for (size_t i = 1; i < n; ++i) { // the siblings share the quantized rows and the group call below
        g[i]->xi = g[0]->xi;
        g[i]->sx = g[0]->sx;
    }
    zc_front(*g[0], g);
    if (S->worker_endpoint.empty()) {
        for (size_t i = 0; i < n; ++i) zc_respond(*g[i]);
    } else {
        zc_remote_respond(g);
    }
    zc_settle(g);
    for (size_t i = 0; i < n; ++i) call_output(*g[i]);
}

// ---------------------------------------------------------------- StreamReinsPIRe stages

constexpr size_t STREAM_MAX_ROWS = 4096;

stream_group & stream_ensure_group(const std::vector<const ggml_tensor *> & ws) {
    stream_state & st = S->st;
    const uint64_t id = zc_group_id_of(ws);
    const auto it = st.groups.find(id);
    if (it != st.groups.end()) return *it->second;
    if (!st.seed_drawn) {
        st.seed = draw("stream/seed", 0);
        st.seed_drawn = true;
    }
    auto g = std::make_unique<stream_group>();
    g->id = id;
    g->k = ws[0]->ne[0];
    GGML_ASSERT(g->k % R == 0);
    std::vector<std::vector<int8_t>> full;
    for (const ggml_tensor * w : ws) {
        stream_member & m = g->members.emplace_back();
        m.we = &get_weight(w);
        g->wptr.push_back(w->data);
        g->names.push_back(w->name);
        full.push_back(tern_weight_kn(m.we->w));
    }
    // The fewest K-chunks whose window admits |x| = 127 on a row whose RMS is an eighth of its maximum; the quantizer
    // lowers the sup of the rows that need it.
    std::vector<std::vector<zc_weight>> parts(ws.size());
    std::vector<uint32_t> bits;
    auto layer_of_chunk = [&](int c) { return zc_chunk_layer(id, c); };
    for (int chunks = 1; chunks <= 64 && (chunks == 1 || (g->k % chunks == 0 && (g->k / chunks) % R == 0)); chunks <<= 1) {
        if (st.force_chunks > 0 && chunks != st.force_chunks) continue;
        g->chunks = chunks;
        g->chunk_k = g->k / chunks;
        for (size_t i = 0; i < ws.size(); ++i) split_weight(full[i], g->k, ws[i]->ne[1], chunks, 1, parts[i]);
        bool roomy = true;
        bits.assign((size_t) chunks, 4);
        for (int c = 0; c < chunks; ++c) {
            std::vector<stream_layer> lp(ws.size());
            for (size_t i = 0; i < ws.size(); ++i) {
                if (!stream_derive(st.p, st.seed, layer_of_chunk(c), parts[i][c], STREAM_MAX_ROWS, 4, lp[i])) {
                    GGML_ABORT("dark-pouw: no Delta holds the stream noise for %s", ws[i]->name);
                }
                bits[c] = std::max(bits[c], lp[i].delta_bits);
            }
            for (size_t i = 0; i < ws.size(); ++i) {
                GGML_ASSERT(stream_derive(st.p, st.seed, layer_of_chunk(c), parts[i][c], STREAM_MAX_ROWS, bits[c], lp[i]));
                roomy &= 127.0 * std::sqrt((double) g->chunk_k / 64.0 * (double) lp[i].col_l2sq_max) <= (double) lp[i].msg_abs_max;
            }
        }
        if (roomy) break;
    }
    GGML_ASSERT(!bits.empty() && "dark-pouw: DPW_STREAM_CHUNKS does not divide this K into 128-column chunks");
    for (int c = 0; c < g->chunks; ++c) g->layers.push_back(layer_of_chunk(c));

    group_desc d;
    d.scheme = split_scheme::stream;
    d.id = id;
    d.L = (uint32_t) S->L;
    d.seed = st.seed;
    d.n = (uint32_t) st.p.n;
    d.z_bits = (uint32_t) st.p.z_bits;
    d.ell = (uint32_t) st.p.ell;
    d.production = st.p.production;
    d.layers = g->layers;
    for (size_t i = 0; i < ws.size(); ++i) {
        member_desc md{ws[i]->name, g->k, ws[i]->ne[1], 1, {}};
        for (const zc_weight & w : parts[i]) md.chunk_digests.push_back(w.w_digest());
        d.members.push_back(std::move(md));
    }
    miner_link & link = miner();
    double t0 = now_ms();
    wire_out o;
    d.write(o);
    link.call(MSG_REGISTER, o.b);
    st.register_ms += now_ms() - t0;

    t0 = now_ms();
    std::vector<stream_sketch_job> jobs;
    for (size_t i = 0; i < ws.size(); ++i) {
        stream_member & m = g->members[i];
        m.sketches.resize((size_t) g->chunks);
        for (int c = 0; c < g->chunks; ++c) {
            GGML_ASSERT(stream_derive(st.p, st.seed, g->layers[c], parts[i][c], STREAM_MAX_ROWS, bits[c], m.sketches[c].lp));
            const stream_layer & lp = m.sketches[c].lp;
            g->win.push_back({lp.col_l1_max, lp.col_l2sq_max, (uint64_t) lp.msg_abs_max, c * g->chunk_k, g->chunk_k});
            jobs.push_back({&parts[i][c], &m.sketches[c]});
        }
    }
    stream_sketch_build(draw("stream/sketch", id), jobs);
    const double dt = now_ms() - t0;
    st.sketch_ms += dt;
    for (size_t i = 0; i < ws.size(); ++i) {
        fprintf(stderr, "dark-pouw: stream group %s member %s: chunks=%d delta_bits<=%u K=%lld N=%lld blocks=%d (group sketch %.0f ms)\n",
                group_label(g->names).c_str(), ws[i]->name, g->chunks, *std::max_element(bits.begin(), bits.end()), (long long) g->k,
                (long long) ws[i]->ne[1], st.p.blocks(ws[i]->ne[1]), dt);
    }
    stream_group & ref = *g;
    st.groups.emplace(id, std::move(g));
    return ref;
}

bool stream_usable(const stream_session * s, const stream_group & g, size_t rows) {
    if (!s || s->rows() < rows) return false;
    for (uint64_t l : g.layers) {
        if (!s->can_use(l, g.chunk_k)) return false;
    }
    return true;
}

// A new session: its key goes to the miner at once, before any activation that will use it exists.
std::unique_ptr<stream_session> stream_new_session(size_t rows, uint64_t & sid) {
    stream_state & st = S->st;
    sid = st.next_sid++;
    const double t0 = now_ms();
    auto s = std::make_unique<stream_session>(st.p, st.seed, rows, draw("stream/session", sid));
    wire_out o;
    o.u64(sid);
    o.u32((uint32_t) st.p.n);
    o.u32((uint32_t) st.p.z_bits);
    o.u32((uint32_t) st.p.ell);
    o.u8(st.p.production ? 1 : 0);
    o.dig(st.seed);
    o.u32((uint32_t) rows);
    for (size_t t = 0; t < rows; ++t) o.packed(s->upload(t).data(), s->upload(t).size(), STREAM_Q_BITS);
    miner().post(MSG_SESSION, o.b);
    st.keygen_ms += now_ms() - t0;
    st.ksk_bytes += (double) rows * (double) st.p.upload_bytes_per_row();
    ++st.sessions;
    return s;
}

void stream_run_group(std::vector<std::unique_ptr<routed_call>> & g) {
    stream_state & st = S->st;
    stream_group & grp = *g[0]->stg;
    for (auto & rc : g) rc->call = S->calls++;
    call_front(*g[0]);
    for (size_t i = 1; i < g.size(); ++i) {
        g[i]->xi = g[0]->xi;
        g[i]->sx = g[0]->sx;
    }
    const size_t T = (size_t) g[0]->T;
    GGML_ASSERT(T <= STREAM_MAX_ROWS && "dark-pouw: more rows in one call than the stream layers are derived for");
    if (!stream_usable(st.cur.get(), grp, T)) {
        if (st.cur) ++st.rollovers;
        if (stream_usable(st.next.get(), grp, T)) {
            st.cur = std::move(st.next);
            st.cur_sid = st.nx_sid;
        } else {
            st.next.reset();
            st.cur = stream_new_session(T, st.cur_sid);
        }
    }

    double t0 = now_ms();
    std::vector<std::vector<uint64_t>> b((size_t) grp.chunks);
    std::vector<int8_t> xc(T * (size_t) grp.chunk_k);
    for (int c = 0; c < grp.chunks; ++c) {
        for (size_t t = 0; t < T; ++t) {
            for (int64_t q = 0; q < grp.chunk_k; ++q) xc[t * grp.chunk_k + q] = (int8_t) g[0]->xi[t * grp.k + c * grp.chunk_k + q];
        }
        // members share the layer id and Delta of a chunk; the quantizer enforced every member's window
        if (!st.cur->encrypt(grp.members[0].sketches[c].lp, xc.data(), T, b[c])) {
            GGML_ABORT("dark-pouw: stream activation of %s chunk %d refused (window or layer reuse)", grp.names[0].c_str(), c);
        }
    }
    const double enc_ms = now_ms() - t0;
    st.encrypt_ms += enc_ms;

    wire_out o;
    o.u64(st.cur_sid);
    o.u64(grp.id);
    o.u32((uint32_t) T);
    for (const auto & bc : b) o.packed(bc.data(), bc.size(), STREAM_Q_BITS);
    t0 = now_ms();
    const bytes r = miner().call(MSG_STREAM_QUERY, o.b);
    const double rtt = now_ms() - t0;
    wire_in in(r);
    const double scan_ms = in.f64(), wait_ms = in.f64(), pack_ms = in.f64();
    const uint64_t query = ++st.queries;

    // every (member, chunk) of the answer is verified before the secret is read for any of them
    const uint64_t sk_before = st.cur->sk_reads();
    std::vector<stream_settled> settled(g.size() * (size_t) grp.chunks);
    t0 = now_ms();
    wire_rec & w = S->wire[group_label(grp.names)];
    for (size_t i = 0; i < g.size(); ++i) {
        stream_member & m = grp.members[(size_t) g[i]->zc_member];
        const int64_t n = m.we->w.n;
        const size_t len = T * (size_t) st.p.blocks(n) * st.p.n;
        for (int c = 0; c < grp.chunks; ++c) {
            std::vector<uint64_t> bs(len);
            if (!in.packed(bs.data(), len, STREAM_Q_BITS)) abort_unsettled("truncated stream answer for " + grp.names[i]);
            ++st.settles;
            if (!st.cur->verify(m.sketches[c], b[c], T, std::move(bs), settled[i * grp.chunks + c])) {
                ++st.settle_fail;
                abort_unsettled("stream settlement failed on " + std::string(g[i]->wt->name) + " chunk " + std::to_string(c) + " (query " +
                                std::to_string(query) + ") before the secret key was read: zc_sk_reads on this query = " +
                                std::to_string(st.cur->sk_reads() - sk_before) + ", total = " + std::to_string(st.sk_reads));
            }
        }
        const double bstar = (double) T * grp.chunks * (double) st.p.response_row_bytes(n);
        w.down_with_scan += bstar + 8.0 * T * grp.chunks * n;
        w.down_unpacked += (double) T * grp.chunks * n * (st.p.n + 1) * STREAM_Q_BITS / 8.0;
    }
    if (in.left != 0) abort_unsettled("trailing bytes in a stream answer");
    const double verify_ms = now_ms() - t0;
    t0 = now_ms();
    for (size_t i = 0; i < g.size(); ++i) {
        routed_call & rc = *g[i];
        rc.z.assign(T * (size_t) rc.we->w.n, 0);
        for (int c = 0; c < grp.chunks; ++c) {
            std::vector<int64_t> part;
            st.cur->decrypt(settled[i * grp.chunks + c], part);
            for (size_t j = 0; j < part.size(); ++j) rc.z[j] += part[j];
        }
    }
    const double dec_ms = now_ms() - t0;
    st.sk_reads += st.cur->sk_reads() - sk_before;
    ++w.queries;
    w.rows += T;
    w.up += (double) o.b.size();
    w.down += (double) r.size();
    w.roundtrip_ms += rtt;
    w.miner_scan_ms += scan_ms;
    w.miner_wait_ms += wait_ms;
    w.miner_pack_ms += pack_ms;
    w.verify_ms += verify_ms;
    w.decrypt_ms += dec_ms;
    g[0]->ms.enc = enc_ms;
    g[0]->ms.mine = rtt;
    g[0]->ms.settle = verify_ms;
    g[0]->ms.combine = dec_ms;
    for (auto & rc : g) call_output(*rc);

    // once a pass has used every known group, send the key of the next one (one row: the decoding case)
    if (st.prestage && st.rollovers > 0 && !st.next) {
        bool done = true;
        for (const auto & kv : st.groups) done &= !stream_usable(st.cur.get(), *kv.second, 1);
        if (done) st.next = stream_new_session(1, st.nx_sid);
    }
}

// 1. int8 rows with exact deterministic Cauchy-Schwarz norm guard (never silently wraps joint_round), then the MLWE
// front (encryption and commitment). The LPN mask cannot run here in a group: it uses the GPU slot the leader's solve
// holds, so lpn_front runs after the previous solve is waited for.
void call_front(routed_call & rc) {
    weight_entry & we = *rc.we;
    const cipher_params & cp = we.cp;
    const int64_t K = we.w.k, T = rc.T;
    const float * x = rc.x;
    rc.call = S->calls++;
    double t0 = now_ms();
    std::vector<int32_t> & xi = rc.xi;
    std::vector<float> & sx = rc.sx;
    xi.resize((size_t) (T * K));
    sx.resize((size_t) T);
    const std::vector<zc_win> * wins = S->zc ? &rc.zcc->grp->win : S->stream ? &rc.stg->win : nullptr;
    for (int64_t t = 0; t < T; ++t) {
        float amax = 0.0f;
        double l2sq_f = 0.0;
        for (int64_t q = 0; q < K; ++q) {
            amax = std::max(amax, std::fabs(x[t * K + q]));
            l2sq_f += (double) x[t * K + q] * (double) x[t * K + q];
        }
        if (wins) {
            // scale to the tightest window of the group: every (member, chunk) layer must admit the row (sup * l1
            // and the Cauchy-Schwarz l2 bound), so the integer row passes apply_pad's exact check
            const double rho2 = amax > 0.0f ? l2sq_f / ((double) amax * (double) amax) : 1.0;
            int64_t sup = 127;
            for (const zc_win & w : *wins) {
                double r2 = rho2;
                if (w.len > 0 && amax > 0.0f) {
                    double part = 0.0;
                    for (int64_t q = w.begin; q < w.begin + w.len; ++q) part += (double) x[t * K + q] * (double) x[t * K + q];
                    r2 = part / ((double) amax * (double) amax);
                }
                // a row inside either bound is admitted: sup * l1, or sup * sqrt(r2 * l2sq)
                int64_t by_l1 = sup, by_l2 = sup;
                if (w.l1 > 0 && (__int128) sup * (__int128) w.l1 > (__int128) w.msg) {
                    by_l1 = (int64_t) ((__int128) w.msg / (__int128) w.l1);
                }
                const double l2b = std::sqrt(r2 * (double) w.l2sq);
                // stream rows may rest on this bound alone, so it leaves room for the rounding of every entry
                const double round_room = S->stream ? 0.5 * std::sqrt((double) w.len * (double) w.l2sq) : 0.0;
                if (w.l2sq > 0 && (double) sup * l2b + round_room > (double) w.msg) {
                    by_l2 = std::max<int64_t>(0, (int64_t) (((double) w.msg - round_room) / l2b));
                }
                sup = std::min(sup, S->stream ? std::max(by_l1, by_l2) : std::min(by_l1, by_l2));
            }
            sup = std::max<int64_t>(sup, 1);
            sx[t] = amax > 0.0f ? amax / (float) sup : 1.0f;
            const float inv = 1.0f / sx[t];
            for (int64_t q = 0; q < K; ++q) {
                xi[t * K + q] = std::clamp((int32_t) std::lround(x[t * K + q] * inv), (int32_t) -sup, (int32_t) sup);
            }
            continue;
        }
        sx[t] = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / sx[t];
        for (int64_t q = 0; q < K; ++q) xi[t * K + q] = (int32_t) std::lround(x[t * K + q] * inv);
        if (!S->lpn && cp.x_l2_max > 0.0 && !cmlwe_row_admissible(cp, &xi[t * K], K)) {
            const float min_sx = (float) (std::sqrt(l2sq_f) / (cp.x_l2_max * 0.985));
            sx[t] = std::max(sx[t], min_sx);
            const float inv2 = 1.0f / sx[t];
            for (int64_t q = 0; q < K; ++q) {
                const int32_t v = (int32_t) std::trunc(x[t * K + q] * inv2);
                xi[t * K + q] = std::clamp(v, -127, 127);
            }
        }
    }
    rc.ms.quant = now_ms() - t0;
    rc.seal_only = S->nonlin && S->combine_3pc && is_direct_nonlin_producer(rc.wt->name);
    if (S->lpn || S->zc || S->stream) {
        return; // the LPN front runs after the leader's solve; the zero-custodian fronts run in their group functions
    }
    rc.jb_seed_a = draw("cmlwe/seed_a", rc.call);
    mlwe_encrypt(rc);
    mlwe_commit(rc);
}

// rescale to f32, 7. accuracy check, accounting
void call_output(routed_call & rc) {
    const tern_weight & w = rc.we->w;
    const int64_t K = w.k, N = w.n, T = rc.T;
    const float * x = rc.x;
    float * y = rc.y;
    if (rc.seal_only) {
        memset(y, 0, (size_t) T * (size_t) N * sizeof(float));
    } else {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < N; ++c) {
                y[t * N + c] = rc.sx[t] * w.row_scale[c] * (float) rc.z[t * N + c];
            }
        }
    }

    // 7. accuracy against the f32 PTQ1_0 product on 64 sampled columns
    if (!rc.seal_only && S->check_every > 0 && rc.call % (uint64_t) S->check_every == 0) {
        const double t0 = now_ms();
        double num = 0, den = 0;
        int8_t tr[R];
        for (int s = 0; s < 64; ++s) {
            const int64_t c = (int64_t) ((rc.call * 7919 + (uint64_t) s * 104729) % (uint64_t) N);
            for (int64_t t = 0; t < T; ++t) {
                double ref = 0;
                for (int64_t l = 0; l < K / R; ++l) {
                    const uint8_t * blk = w.blocks + (size_t) (c * (K / R) + l) * PTQ1_BLOCK_BYTES;
                    ptq1_0_decode_trits(blk, tr);
                    double sb = 0;
                    for (int e = 0; e < R; ++e) sb += tr[e] * (double) x[t * K + l * R + e];
                    ref += sb * ptq1_0_scale(blk);
                }
                const double d = y[t * N + c] - ref;
                num += d * d;
                den += ref * ref;
            }
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
        S->checks++;
        S->check_err_sum += rel;
        S->check_err_max = std::max(S->check_err_max, rel);
        rc.ms.check = now_ms() - t0;
    }
    // a grouped call's phases overlap its siblings', so its total is the sum of its own phases rather than a wall span
    phase_sum & ms = rc.ms;
    ms.total = rc.grouped ? ms.quant + ms.enc + ms.commit + ms.prep + ms.mine + ms.denoise + ms.settle + ms.custodian + ms.combine
                          : now_ms() - rc.t_start - ms.check - rc.setup_in_call;

    const cipher_params & cp = rc.we->cp;
    const double ops = 2.0 * (double) T * K * N;
    for (bucket * b : {&S->by_t[T], &S->by_kind[kind_of(rc.wt->name)]}) {
        if (S->stream) {
            const stream_group & sg = *rc.stg;
            b->bytes_to_miner += rc.zc_member == 0 ? (double) T * K * STREAM_Q_BITS / 8.0 : 0.0;
            b->bytes_from_miner += (double) T * sg.chunks * (double) S->st.p.response_row_bytes(N);
        } else if (S->zc) {
            // one query per chunk and one upload serve the whole group; every member returns (Y, Z) and b* per chunk
            const zc_params & zp = rc.zcc->grp->params;
            const int chunks = rc.zcc->grp->chunks;
            const double blocks = zp.blocks((int) N);
            b->bytes_to_miner += rc.zc_member == 0 ? 5.0 * T * K + 8.0 * (double) rc.zcc->upload.size() : 0.0;
            b->bytes_from_miner += 12.0 * T * N + 8.0 * chunks * T * blocks * zp.ring_n;
            b->bytes_shares += 0.0;
        } else {
            b->bytes_to_miner += (S->lpn ? 12.0 : double(cp.n_planes)) * T * K;
            b->bytes_from_miner += (S->lpn ? 4.0 : double(cp.n_planes)) * T * N;
            b->bytes_shares += S->combine_3pc && !rc.seal_only ? 3.0 * T * N * 8 : 0.0;
        }
        b->calls++;
        b->rows += T;
        b->planes += S->lpn ? 1 : cp.n_planes;
        b->useful_ops += ops;
        b->ms.add(ms);
    }
}

// the call's output reaches its own node: the sibling's stashed rows, and the sealed shares keyed by the node
void call_deliver(routed_call & rc, ggml_tensor * dst) {
    const tern_weight & w = rc.we->w;
    const int64_t T = rc.T, N = w.n;
    if (rc.y != (float *) dst->data) {
        memcpy(dst->data, rc.y, (size_t) T * (size_t) N * sizeof(float));
    }
    if (S->nonlin && S->combine_3pc) {
        sealed_tensor_entry se_out;
        se_out.producer = dst;
        se_out.rows = T;
        se_out.cols = N;
        se_out.sh = std::move(rc.sh);
        se_out.sx = rc.sx;
        se_out.sw = w.row_scale;
        se_out.frac_bits = 0;
        // Data-independent public envelope from sx, w.row_scale, and cp.m_bias (never reads Z).
        float max_sx = 0.0f, max_sw = 0.0f;
        for (float v : rc.sx) max_sx = std::max(max_sx, v);
        for (float v : w.row_scale) max_sw = std::max(max_sw, v);
        se_out.pub_abs_bound = std::clamp((double) max_sx * (double) max_sw * (double) (S->lpn ? rc.we->lpn->bound() : rc.we->cp.m_bias), 1.0, 256.0);
        S->sealed_shares[dst->data] = std::move(se_out);
    }
}

// The calls of one group, in call order (a single call is a group of one).
void run_group(std::vector<std::unique_ptr<routed_call>> & g) {
    if (S->zc) {
        zc_run_group(g);
        return;
    }
    if (S->stream) {
        stream_run_group(g);
        return;
    }
    const size_t n = g.size();
    call_front(*g[0]);
    if (S->lpn) {
        lpn_front(*g[0]);
        lpn_launch(*g[0]);
    } else {
        mlwe_hints(*g[0]);
        mlwe_launch(*g[0]);
    }
    for (size_t i = 0; i < n; ++i) {
        routed_call & rc = *g[i];
        if (i + 1 < n) {
            call_front(*g[i + 1]); // while call i mines
        }
        if (S->lpn) {
            lpn_mine_end(rc); // call i's ticket enters the chain before call i + 1's header is made
            if (i + 1 < n) {
                lpn_front(*g[i + 1]); // the GPU mask needs the solve slot, free here
                lpn_launch(*g[i + 1]);
            }
            lpn_settle(rc); // while call i + 1 solves
        } else {
            mlwe_finish_mine(rc);
            if (i + 1 < n) {
                mlwe_hints(*g[i + 1]); // the GPU hint precompute needs the batch slot, idle here
                mlwe_launch(*g[i + 1]);
            }
            mlwe_settle_decrypt(rc); // while call i + 1 mines
        }
        call_output(rc);
    }
}

void compute(ggml_tensor * dst, const ggml_tensor * wt, const ggml_tensor * xt, void *) {
    std::lock_guard<std::mutex> lk(S->mu);
    GGML_ASSERT(xt->type == GGML_TYPE_F32 && ggml_is_contiguous(xt) && ggml_is_contiguous(dst));
    const int64_t T = ggml_nelements(xt) / wt->ne[0];
    const size_t x_bytes = (size_t) ggml_nbytes(xt);

    // a sibling an earlier node of this graph already computed
    if (!g_sib.calls.empty()) {
        std::unique_ptr<routed_call> rc = std::move(g_sib.calls.front());
        g_sib.calls.pop_front();
        if (rc->wt == wt && xt->data == g_sib.x_data) {
            if (g_sib.x.size() != x_bytes || memcmp(g_sib.x.data(), xt->data, x_bytes) != 0) {
                GGML_ABORT("dark-pouw: the input of %s changed after its sibling group was computed", wt->name);
            }
            call_deliver(*rc, dst);
            return;
        }
        fprintf(stderr, "dark-pouw: dropping %zu precomputed sibling call(s): %s ran instead of %s\n", g_sib.calls.size() + 1,
                wt->name, rc->wt->name);
        g_sib.calls.clear();
        S->overlap_dropped++;
    }

    std::vector<const ggml_tensor *> ws = {wt};
    if (S->overlap) {
        for (int s = 2; s < GGML_MAX_SRC && dst->src[s]; ++s) {
            const ggml_tensor * sw = dst->src[s];
            if (sw->ne[0] != wt->ne[0] || std::find(ws.begin(), ws.end(), sw) != ws.end() || !want(sw, nullptr)) {
                break;
            }
            ws.push_back(sw);
        }
    }
    std::vector<std::unique_ptr<routed_call>> g;
    std::shared_ptr<zc_call> zcc;
    if (S->zc) {
        zc_group & grp = zc_ensure_group(ws, T);
        zcc = std::make_shared<zc_call>();
        zcc->grp = &grp;
    }
    stream_group * stg = S->stream ? &stream_ensure_group(ws) : nullptr;
    for (size_t i = 0; i < ws.size(); ++i) {
        auto rc = std::make_unique<routed_call>();
        rc->t_start = now_ms();
        const double setup_before = S->setup_ms;
        rc->we = &get_weight(ws[i]);
        rc->setup_in_call = (S->lpn || S->zc || S->stream) ? S->setup_ms - setup_before : 0.0;
        rc->wt = ws[i];
        rc->x = (const float *) xt->data;
        rc->T = T;
        rc->grouped = ws.size() > 1;
        if (S->zc) {
            const zc_group & grp = *zcc->grp;
            const auto me = std::find(grp.wptr.begin(), grp.wptr.end(), (const void *) ws[i]->data);
            GGML_ASSERT(me != grp.wptr.end() && "dark-pouw: a zc group member is missing from its own group");
            rc->zc_member = (int) (me - grp.wptr.begin());
            rc->zcc = zcc;
        }
        if (stg) {
            const auto me = std::find(stg->wptr.begin(), stg->wptr.end(), (const void *) ws[i]->data);
            GGML_ASSERT(me != stg->wptr.end() && "dark-pouw: a stream group member is missing from its own group");
            rc->zc_member = (int) (me - stg->wptr.begin());
            rc->stg = stg;
        }
        if (i == 0) {
            rc->y = (float *) dst->data;
        } else {
            rc->y_stash.resize((size_t) T * (size_t) rc->we->w.n);
            rc->y = rc->y_stash.data();
        }
        g.push_back(std::move(rc));
    }
    // two siblings must not share a weight: the MLWE encryption of one would run before the other's decryption, and a
    // second LPN mask on the same weight would find the previous batch still pending
    for (size_t i = 1; i < g.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            GGML_ASSERT(g[i]->we != g[j]->we);
        }
    }
    run_group(g);
    call_deliver(*g[0], dst);
    if (g.size() > 1) {
        S->overlap_groups++;
        S->overlap_calls += g.size();
        g_sib.x_data = xt->data;
        g_sib.x.resize(x_bytes);
        memcpy(g_sib.x.data(), xt->data, x_bytes);
        for (size_t i = 1; i < g.size(); ++i) {
            g_sib.calls.push_back(std::move(g[i]));
        }
    }
}

void write_stats_locked() {
    auto phases = [](const phase_sum & p) {
        std::ostringstream o;
        o << "{\"quant\": " << p.quant << ", \"encrypt\": " << p.enc << ", \"commit\": " << p.commit << ", \"prep\": " << p.prep << ", \"mine\": " << p.mine
          << ", \"denoise\": " << p.denoise << ", \"custodian_decrypt\": " << p.custodian << ", \"crt_round\": " << p.combine << ", \"settle\": " << p.settle
          << ", \"total\": " << p.total << "}";
        return o.str();
    };
    std::string backend = S->backend;
    for (char & c : backend) {
        if (c == '"' || c == '\\' || c == '\n') c = ' ';
    }
    std::ostringstream js;
    js << "{\n  \"scheme\": \"" << (S->stream ? "stream" : S->zc ? "rlwe" : S->lpn ? "lpn" : "mlwe") << "\",\n  \"backend\": \"" << backend << "\",\n  \"security_level\": \""
       << (S->sec == security_level::everyday_80 ? "everyday_80" : "standard_128") << "\", \"security_bits\": " << (int) S->sec
       << ", \"L\": " << S->L << ", \"d_lwe_override\": " << S->d_lwe << ", \"route_head\": " << (S->head ? "true" : "false")
       << ", \"threads\": " << n_threads() << ", \"pad\": " << S->pad << ", \"combine\": \"" << (S->combine_3pc ? "3pc" : "client") << "\""
       << ", \"denoise\": \"" << (S->denoise == denoise_path::rank ? "rank" : S->denoise == denoise_path::rows ? "rows" : "auto") << "\""
       << ", \"gpu_checked_vs_cpu\": " << (S->gpu_checked ? "true" : "false") << ", \"gpu_matches_cpu\": " << (S->gpu_checked ? (S->gpu_ok ? "true" : "false") : "null")
       << ", \"gpu_checked_row_counts\": " << S->gpu_checked_m.size() << ", \"gpu_kernel_ms_total\": " << S->gpu_kernel_ms
       << ", \"overlap\": " << (S->overlap ? "true" : "false") << ", \"overlap_groups\": " << S->overlap_groups
       << ", \"overlap_calls\": " << S->overlap_calls << ", \"overlap_dropped\": " << S->overlap_dropped << ",\n  \"calls\": " << S->calls << ", \"rekeys\": " << S->rekeys << ", \"weights_prepared\": " << S->weights.size()
       << ", \"weight_setup_ms_total\": " << S->setup_ms << ", \"hints_cached_weights\": " << S->hints_cached
       << ", \"hints_mb\": " << (double) S->hints_bytes_used / (1024.0 * 1024.0)
       << ", \"per_weight_keys\": " << S->weights.size()
       << ", \"keys_mb\": " << (double) S->keys_bytes_used / (1024.0 * 1024.0)
       << ",\n  \"tile_verifies\": " << S->tile_verifies << ", \"tile_failures\": " << S->tile_fail << ", \"tile_verify_ms_total\": " << S->tile_verify_ms
       << ", \"settlements\": " << S->settles << ", \"settlement_failures\": " << S->settle_fail
       << ", \"checks\": " << S->checks << ", \"rel_err_mean\": " << (S->checks ? S->check_err_sum / S->checks : 0.0) << ", \"rel_err_max\": " << S->check_err_max
       << ",\n  \"best_ticket\": " << S->best << ", \"best_at\": \"" << S->best_where << "\", \"winners\": " << S->winners << ",\n  \"ticket_chain\": \"";
    {
        char hex[65];
        for (int i = 0; i < 32; ++i) snprintf(hex + 2 * i, 3, "%02x", S->chain[i]);
        js << hex;
    }
    js << "\",\n  \"by_tokens\": {";
    bool first = true;
    for (const auto & kv : S->by_t) {
        const bucket & b = kv.second;
        js << (first ? "\n" : ",\n") << "    \"" << kv.first << "\": {\"calls\": " << b.calls << ", \"rows\": " << b.rows << ", \"useful_gops\": " << b.useful_ops / 1e9
           << ", \"bytes_to_miner\": " << b.bytes_to_miner << ", \"bytes_from_miner\": " << b.bytes_from_miner << ", \"bytes_shares_to_client\": " << b.bytes_shares
           << ", \"ms\": " << phases(b.ms) << "}";
        first = false;
    }
    js << "\n  },\n  \"keys_by_k\": {";
    first = true;
    std::map<std::tuple<int64_t, int, int>, const cmlwe_key *> key_profiles;
    for (const auto & wkv : S->weights) {
        const cmlwe_key & k = wkv.second.key;
        if (k.d > 0) {
            key_profiles[std::make_tuple(k.k, k.cp.n_planes, k.d)] = &k;
        }
    }
    for (const auto & kv : key_profiles) {
        static const double CLASSICAL_128[10] = {0, 0, 0, 0, 243.9, 187.6, 149.5, 157.0, 162.9, 167.9};
        static const double QUANTUM_128[10]   = {0, 0, 0, 0, 218.0, 168.6, 134.8, 141.6, 147.0, 151.6};
        static const double CLASSICAL_80[10]  = {0, 145.1, 92.7, 96.4, 91.7, 88.8, 91.7, 89.4, 91.7, 90.5};
        static const double QUANTUM_80[10]    = {0, 128.0, 83.2, 86.7, 82.8, 80.2, 82.8, 81.1, 83.1, 81.9};
        const cmlwe_key & key = *kv.second;
        const bool is_80 = key.sec == security_level::everyday_80;
        const int64_t kk = key.k;
        const int np = key.cp.n_planes;
        const int d_tbl = min_secure_d_lwe(np, key.sec);
        const bool at_table = (is_80 ? np >= 1 : np >= 4) && key.d == d_tbl;
        const double cl_b = is_80 ? CLASSICAL_80[np] : CLASSICAL_128[np];
        const double qu_b = is_80 ? QUANTUM_80[np] : QUANTUM_128[np];
        js << (first ? "\n" : ",\n") << "    \"" << kk << "_p" << np << "\": {\"k\": " << kk << ", \"n_planes\": " << np << ", \"log2_q\": " << std::log2((double) key.cp.q)
           << ", \"delta\": " << key.cp.delta << ", \"d_lwe\": " << key.d << ", \"d_lwe_table\": " << d_tbl
           << ", \"security_bits\": " << (int) key.sec
           << ", \"core_svp_classical_bits_at_table_d\": " << (at_table ? std::to_string(cl_b) : "null")
           << ", \"core_svp_quantum_bits_at_table_d\": " << (at_table ? std::to_string(qu_b) : "null") << "}";
        first = false;
    }
    js << "\n  },\n  \"by_tensor_kind\": {";
    first = true;
    for (const auto & kv : S->by_kind) {
        const bucket & b = kv.second;
        js << (first ? "\n" : ",\n") << "    \"" << kv.first << "\": {\"calls\": " << b.calls << ", \"rows\": " << b.rows << ", \"useful_gops\": " << b.useful_ops / 1e9
           << ", \"bytes_to_miner\": " << b.bytes_to_miner << ", \"bytes_from_miner\": " << b.bytes_from_miner << ", \"bytes_shares_to_client\": " << b.bytes_shares
           << ", \"ms\": " << phases(b.ms) << "}";
        first = false;
    }
    js << "\n  }";
    if (S->zc) {
        size_t compact = 0, expanded = 0;
        uint32_t delta_bits = 0;
        int chunks = 0;
        for (const auto & gv : S->zc_groups) {
            for (uint32_t db : gv.second->delta_bits) delta_bits = std::max(delta_bits, db);
            chunks = std::max(chunks, gv.second->chunks);
            for (const zc_member & m : gv.second->members) {
                for (const zc_hint & h : m.hints) {
                    compact += h.compact_bytes();
                    expanded += h.bytes() - h.compact_bytes();
                }
            }
        }
        js << ",\n  \"zc\": {\"params\": {\"d\": " << S->zc_p.d << ", \"ring_n\": " << S->zc_p.ring_n
           << ", \"production\": " << (S->zc_p.production ? "true" : "false") << "}"
           << ", \"sketch_tau\": " << ZC_SKETCH_TAU << ", \"groups\": " << S->zc_groups.size()
           << ", \"member_calls\": " << S->zc_member_calls << ", \"sessions\": " << S->zc_sessions
           << ", \"queries\": " << S->zc_queries << ", \"uploads\": " << S->zc_uploads
           << ", \"settlements\": " << S->zc_settles << ", \"settlement_failures\": " << S->zc_settle_fail
           << ", \"sk_reads\": " << S->zc_sk_reads << ", \"custodians\": 0"
           << ", \"delta_bits_max\": " << delta_bits << ", \"chunks_max\": " << chunks
           << ", \"rebuilds\": " << S->zc_rebuilds
           << ", \"hint_compact_mb\": " << (double) compact / 1048576.0 << ", \"hint_expanded_mb\": " << (double) expanded / 1048576.0
           << ", \"ms\": {\"setup\": " << S->zc_setup_ms << ", \"pad_precompute\": " << S->zc_pad_ms
           << ", \"apply\": " << S->zc_apply_ms << ", \"mine\": " << S->zc_mine_ms << ", \"settle\": " << S->zc_settle_ms
           << "}}";
    }
    if (S->stream) {
        const stream_state & st = S->st;
        int chunks = 0;
        uint32_t delta_bits = 0;
        size_t sketch = 0;
        for (const auto & gv : st.groups) {
            chunks = std::max(chunks, gv.second->chunks);
            for (const auto & m : gv.second->members) {
                for (const auto & sk : m.sketches) {
                    delta_bits = std::max(delta_bits, sk.lp.delta_bits);
                    sketch += sk.state_bytes();
                }
            }
        }
        js << ",\n  \"stream\": {\"params\": {\"ring_n\": " << st.p.n << ", \"q_bits\": " << STREAM_Q_BITS << ", \"production\": "
           << (st.p.production ? "true" : "false") << "}, \"upload_bytes_per_row\": " << st.p.upload_bytes_per_row()
           << ", \"prestage\": " << (st.prestage ? "true" : "false") << ", \"groups\": " << st.groups.size() << ", \"chunks_max\": " << chunks
           << ", \"delta_bits_max\": " << delta_bits << ", \"sessions\": " << st.sessions << ", \"ksk_bytes\": " << st.ksk_bytes
           << ", \"queries\": " << st.queries << ", \"settlements\": " << st.settles << ", \"settlement_failures\": " << st.settle_fail
           << ", \"sk_reads\": " << st.sk_reads << ", \"custodians\": 0, \"client_sketch_mb\": " << (double) sketch / 1048576.0
           << ", \"ms\": {\"register\": " << st.register_ms << ", \"sketch_build\": " << st.sketch_ms << ", \"keygen\": " << st.keygen_ms
           << ", \"encrypt\": " << st.encrypt_ms << "}}";
    }
    if (S->link) {
        js << ",\n  \"split\": {\"miner\": \"" << (S->worker_endpoint.empty() ? "in-process" : "worker") << "\", \"frame_bytes_sent\": " << S->link->sent
           << ", \"frame_bytes_received\": " << S->link->received << ", \"aborted\": " << (S->aborted.empty() ? std::string("null") : "\"" + S->aborted + "\"")
           << ", \"groups\": {";
        bool fw = true;
        for (const auto & kv : S->wire) {
            const wire_rec & w = kv.second;
            js << (fw ? "\n" : ",\n") << "    \"" << kv.first << "\": {\"queries\": " << w.queries << ", \"rows\": " << w.rows
               << ", \"bytes_up\": " << w.up << ", \"bytes_down\": " << w.down;
            if (S->stream) js << ", \"bytes_down_with_scan\": " << w.down_with_scan << ", \"bytes_down_unpacked\": " << w.down_unpacked;
            js << ", \"ms\": {\"roundtrip\": " << w.roundtrip_ms << ", \"miner_scan\": " << w.miner_scan_ms
               << ", \"miner_wait\": " << w.miner_wait_ms << ", \"miner_pack\": " << w.miner_pack_ms << ", \"verify\": " << w.verify_ms
               << ", \"decrypt\": " << w.decrypt_ms << "}}";
            fw = false;
        }
        js << "}}";
    }
    if (S->dnl && !S->nonlin) {
        S->custodian_stats = S->dnl->finish();
        js << ",\n  \"remote_custodians\": {\"decrypts\": " << S->remote_decrypts
           << ", \"out_ids\": " << S->remote_out_ids << ", \"in_process_share_triples\": 0}";
    }
    if (S->nonlin) {
        if (S->dnl) {
            S->custodian_stats = S->dnl->finish();
        }
        static const char * NAMES[5] = {"", "rms_norm", "silu", "swiglu", "soft_max"};
        js << ",\n  \"nonlin\": {\"custodian_threads\": " << S->nonlin_threads << ", \"check_every\": " << S->nonlin_check_every
           << ", \"sealed_share_routed_calls\": " << S->nl_sealed_routed;
        if (S->dnl) {
            js << ", \"client_bytes_sent\": " << S->dnl->bytes_sent << ", \"client_bytes_recv\": " << S->dnl->bytes_recv << ", \"mac_checked_outputs\": " << S->dnl->mac_checked_outputs;
        }
        js << ",\n    \"ops\": {";
        for (int k = 1; k <= 4; ++k) {
            const dnl_op_stat st = S->dnl ? S->dnl->stat[k] : dnl_op_stat{};
            js << (k > 1 ? ",\n      " : "\n      ") << "\"" << NAMES[k] << "\": {\"calls\": " << st.calls << ", \"elements\": " << st.elements << ", \"ms\": " << st.ms
               << ", \"checked_calls\": " << S->nl_checks[k] << ", \"max_abs_err_vs_f32\": " << S->nl_err_max[k] << ", \"max_abs_ref\": " << S->nl_ref_abs_max[k] << "}";
        }
        js << "\n    },\n    \"custodians\": [";
        for (size_t i = 0; i < S->custodian_stats.size(); ++i) js << (i ? ", " : "") << S->custodian_stats[i];
        js << "]\n  }";
    }
    js << "\n}\n";
    std::ofstream(S->stats_path) << js.str();
    fprintf(stderr, "dark-pouw: %llu calls, stats in %s\n", (unsigned long long) S->calls, S->stats_path.c_str());
}

void write_stats() {
    if (!S) return;
    std::lock_guard<std::mutex> lk(S->mu);
    write_stats_locked();
    S->st.next.reset();
    S->link.reset(); // stops an in-process miner's packing thread before static destructors run
}

// ---------------------------------------------------------------- nonlinear ops through the custodians

// Row-major copy of an F32 tensor of any strides (rows of ne[0]).
std::vector<float> f32_rows(const ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    std::vector<float> out((size_t) ggml_nelements(t));
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const char * row = (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) out[o++] = *(const float *) (row + i0 * t->nb[0]);
            }
    return out;
}

void put_f32_rows(ggml_tensor * t, const std::vector<float> & v) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && (int64_t) v.size() == ggml_nelements(t));
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                char * row = (char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) *(float *) (row + i0 * t->nb[0]) = v[o++];
            }
}

void * nl_prepare(int kind, const ggml_tensor * node, void *) {
    nl_rec r;
    r.kind = kind;
    if (node->type != GGML_TYPE_F32 || node->src[0]->type != GGML_TYPE_F32 || (node->src[1] && kind != LLAMA_NONLIN_SOFT_MAX && node->src[1]->type != GGML_TYPE_F32)) {
        GGML_ABORT("dark-pouw: nonlinear op %s (%s) is not F32; the custodian service takes F32 only", node->name, ggml_op_desc(node));
    }
    if (kind == LLAMA_NONLIN_RMS_NORM) {
        memcpy(&r.eps, node->op_params, sizeof(float));
    } else if (kind == LLAMA_NONLIN_SWIGLU) {
        memcpy(&r.swapped, (const int32_t *) node->op_params + 1, sizeof(int32_t)); // ggml_get_op_params_i32(node, 1)
    } else if (kind == LLAMA_NONLIN_SOFT_MAX) {
        memcpy(&r.scale, (const float *) node->op_params + 0, sizeof(float));
        memcpy(&r.max_bias, (const float *) node->op_params + 1, sizeof(float));
        if (r.max_bias != 0.0f || node->src[2]) {
            GGML_ABORT("dark-pouw: SOFT_MAX %s with ALiBi or attention sinks is not implemented by the custodian service", node->name);
        }
    }
    std::lock_guard<std::mutex> lk(S->mu);
    nl_rec & slot = S->nl_recs[node];
    slot = r;
    return &slot;
}

void nl_compute(ggml_tensor * dst, void * data, void *) {
    std::lock_guard<std::mutex> lk(S->mu);
    const nl_rec & r = *(const nl_rec *) data;
    if (!S->dnl) {
        if (!S->custodian_endpoints.empty()) {
            S->dnl = new dnl_client(S->custodian_endpoints, chan_key_from_file(S->custodian_psk_file));
        } else {
            S->dnl = new dnl_client(S->nonlin_bin, S->nonlin_threads);
        }
    }
    const int k = r.kind;
    S->nl_calls[k]++;
    const size_t n_out = (size_t) ggml_nelements(dst);
    std::vector<float> y(n_out, 0.0f);
    std::array<std::vector<uint64_t>, 3> out_sh;

    auto find_sealed = [&](const ggml_tensor * t) -> const sealed_tensor_entry * {
        if (!t || !ggml_is_contiguous(t)) return nullptr;
        auto it = S->sealed_shares.find(t->data);
        if (it == S->sealed_shares.end() || it->second.producer != t) return nullptr;
        if (it->second.rows * it->second.cols != ggml_nelements(t)) return nullptr;
        return &it->second;
    };

    if (k == LLAMA_NONLIN_RMS_NORM) {
        const ggml_tensor * src0 = dst->src[0];
        const int64_t d = src0->ne[0], rows = ggml_nelements(src0) / d;
        if (const sealed_tensor_entry * se = find_sealed(src0)) {
            S->nl_sealed_routed++;
            const int e_pub = dnl_public_rms_exp(r.eps, d, se->pub_abs_bound);
            std::array<std::vector<uint64_t>, 3> x24_sh, x20_sh;
            if (se->frac_bits == 0) {
                dnl_scale_int_shares(se->sh.z, rows, d, se->sx.data(), se->sw.data(), DNL_X_FRAC, e_pub, x24_sh);
                dnl_scale_int_shares(se->sh.z, rows, d, se->sx.data(), se->sw.data(), 20, e_pub, x20_sh);
            } else {
                const float one_r = 1.0f;
                std::vector<float> ones_r((size_t) rows, one_r), ones_c((size_t) d, one_r);
                dnl_scale_int_shares(se->sh.z, rows, d, ones_r.data(), ones_c.data(), DNL_X_FRAC - se->frac_bits, e_pub, x24_sh);
                dnl_scale_int_shares(se->sh.z, rows, d, ones_r.data(), ones_c.data(), 20 - se->frac_bits, e_pub, x20_sh);
            }
            S->dnl->rms_norm_shares(x24_sh, x20_sh, rows, d, r.eps, e_pub, &out_sh, y.data());
        } else {
            const auto x = f32_rows(src0);
            S->dnl->rms_norm(x.data(), rows, d, r.eps, &out_sh, y.data());
        }
    } else if (k == LLAMA_NONLIN_SILU) {
        const ggml_tensor * src0 = dst->src[0];
        if (const sealed_tensor_entry * se = find_sealed(src0)) {
            S->nl_sealed_routed++;
            std::array<std::vector<uint64_t>, 3> g_sh;
            if (se->frac_bits == 0) {
                dnl_scale_int_shares(se->sh.z, se->rows, se->cols, se->sx.data(), se->sw.data(), DNL_GATE_FRAC, 0, g_sh);
            } else {
                g_sh = se->sh.z;
            }
            S->dnl->silu_shares(g_sh, (int64_t) n_out, &out_sh, y.data());
        } else {
            const auto g = f32_rows(src0);
            S->dnl->silu(g.data(), (int64_t) g.size(), &out_sh, y.data());
        }
    } else if (k == LLAMA_NONLIN_SWIGLU) {
        const ggml_tensor * a = dst->src[0];
        const ggml_tensor * b = dst->src[1];
        const sealed_tensor_entry * sa = find_sealed(a);
        const sealed_tensor_entry * sb = b ? find_sealed(b) : nullptr;
        if (b && sa && sb && sa->frac_bits == 0 && sb->frac_bits == 0) {
            S->nl_sealed_routed++;
            std::array<std::vector<uint64_t>, 3> g_sh, u_sh;
            dnl_scale_int_shares(sa->sh.z, sa->rows, sa->cols, sa->sx.data(), sa->sw.data(), DNL_GATE_FRAC, 0, g_sh);
            dnl_scale_int_shares(sb->sh.z, sb->rows, sb->cols, sb->sx.data(), sb->sw.data(), DNL_UP_FRAC, 0, u_sh);
            S->dnl->swiglu_shares(g_sh, u_sh, (int64_t) n_out, &out_sh, y.data());
        } else if (!b && sa && sa->frac_bits == 0) {
            S->nl_sealed_routed++;
            const int64_t nc = dst->ne[0], nr = ggml_nrows(dst);
            std::array<std::vector<uint64_t>, 3> g_raw, u_raw, g_sh, u_sh;
            for (int p = 0; p < 3; ++p) {
                g_raw[p].resize((size_t) (nr * nc));
                u_raw[p].resize((size_t) (nr * nc));
                for (int64_t i = 0; i < nr; ++i) {
                    for (int64_t j = 0; j < nc; ++j) {
                        g_raw[p][(size_t) (i * nc + j)] = sa->sh.z[p][(size_t) (i * 2 * nc + (r.swapped ? nc : 0) + j)];
                        u_raw[p][(size_t) (i * nc + j)] = sa->sh.z[p][(size_t) (i * 2 * nc + (r.swapped ? 0 : nc) + j)];
                    }
                }
            }
            const float * sw_g = sa->sw.data() + (r.swapped ? nc : 0);
            const float * sw_u = sa->sw.data() + (r.swapped ? 0 : nc);
            dnl_scale_int_shares(g_raw, nr, nc, sa->sx.data(), sw_g, DNL_GATE_FRAC, 0, g_sh);
            dnl_scale_int_shares(u_raw, nr, nc, sa->sx.data(), sw_u, DNL_UP_FRAC, 0, u_sh);
            S->dnl->swiglu_shares(g_sh, u_sh, nr * nc, &out_sh, y.data());
        } else {
            const auto av = f32_rows(a);
            const int64_t nc = dst->ne[0], nr = ggml_nrows(dst);
            std::vector<float> g((size_t) (nr * nc)), u((size_t) (nr * nc));
            if (b) {
                g = av;
                u = f32_rows(b);
            } else {
                for (int64_t i = 0; i < nr; ++i)
                    for (int64_t j = 0; j < nc; ++j) {
                        g[(size_t) (i * nc + j)] = av[(size_t) (i * 2 * nc + (r.swapped ? nc : 0) + j)];
                        u[(size_t) (i * nc + j)] = av[(size_t) (i * 2 * nc + (r.swapped ? 0 : nc) + j)];
                    }
            }
            S->dnl->swiglu(g.data(), u.data(), (int64_t) g.size(), &out_sh, y.data());
        }
    } else if (k == LLAMA_NONLIN_SOFT_MAX) {
        const ggml_tensor * kq = dst->src[0];
        const ggml_tensor * mk = dst->src[1];
        const int64_t len = kq->ne[0];
        const int64_t rows = ggml_nelements(kq) / len;
        if (const sealed_tensor_entry * se = find_sealed(kq); se && !mk && se->frac_bits == 0) {
            S->nl_sealed_routed++;
            std::vector<float> sx_scaled = se->sx;
            for (float & v : sx_scaled) v *= r.scale;
            std::array<std::vector<uint64_t>, 3> s_sh;
            dnl_scale_int_shares(se->sh.z, rows, len, sx_scaled.data(), se->sw.data(), DNL_SCORE_FRAC, 0, s_sh);
            S->dnl->soft_max_shares(s_sh, nullptr, rows, len, &out_sh, y.data());
        } else {
            const auto sv = f32_rows(kq);
            std::vector<float> s(sv.size());
            std::vector<uint8_t> masked(sv.size(), 0);
            size_t o = 0;
            for (int64_t i3 = 0; i3 < kq->ne[3]; ++i3)
                for (int64_t i2 = 0; i2 < kq->ne[2]; ++i2)
                    for (int64_t i1 = 0; i1 < kq->ne[1]; ++i1) {
                        const char * mrow = mk ? (const char *) mk->data + i1 * mk->nb[1] + (i2 % mk->ne[2]) * mk->nb[2] + (i3 % mk->ne[3]) * mk->nb[3] : nullptr;
                        for (int64_t i0 = 0; i0 < len; ++i0, ++o) {
                            float m = 0.0f;
                            if (mrow) {
                                m = mk->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) (mrow + i0 * mk->nb[0])) : *(const float *) (mrow + i0 * mk->nb[0]);
                            }
                            s[o] = sv[o] * r.scale + m;
                            masked[o] = std::isinf(s[o]) && s[o] < 0;
                        }
                    }
            S->dnl->soft_max(s.data(), masked.data(), rows, len, &out_sh, y.data());
        }
    }
    sealed_tensor_entry se_dst;
    se_dst.producer = dst;
    se_dst.rows = ggml_nrows(dst);
    se_dst.cols = dst->ne[0];
    se_dst.sh.z = std::move(out_sh);
    se_dst.frac_bits = DNL_OUT_FRAC;
    se_dst.pub_abs_bound = 64.0;
    S->sealed_shares[dst->data] = std::move(se_dst);
    put_f32_rows(dst, y);
}

llama_nonlin_hook_i g_nl_hook;

int env_int(const char * k, int def) {
    const char * v = getenv(k);
    return v ? atoi(v) : def;
}

llama_mul_mat_hook_i g_hook;

} // namespace

// The nonlinear-op hook is installed only with DPW_NONLIN=1 (after llama_mul_mat_hook_register, which reads the env).
extern "C" __attribute__((visibility("default"))) const llama_nonlin_hook_i * llama_nonlin_hook_register(void) {
    if (!S || !S->nonlin) {
        return nullptr;
    }
    g_nl_hook.prepare = nl_prepare;
    g_nl_hook.compute = nl_compute;
    g_nl_hook.user_data = nullptr;
    return &g_nl_hook;
}

extern "C" __attribute__((visibility("default"))) const llama_mul_mat_hook_i * llama_mul_mat_hook_register(void) {
    if (!S) {
        S = new state();
        if (const char * v = getenv("DPW_LAYERS")) {
            const std::string s = v;
            if (s != "all") {
                S->all_layers = false;
                std::stringstream ss(s);
                std::string it;
                while (std::getline(ss, it, ',')) {
                    int a = 0, b = 0;
                    if (sscanf(it.c_str(), "%d-%d", &a, &b) == 2) {
                        for (int q = a; q <= b; ++q) S->layers.insert(q);
                    } else {
                        S->layers.insert(atoi(it.c_str()));
                    }
                }
            }
        }
        if (const char * scheme = getenv("DPW_SCHEME")) {
            if (!strcmp(scheme,"lpn")) S->lpn = true;
            else if (strcmp(scheme,"mlwe")) GGML_ABORT("DPW_SCHEME must be lpn or mlwe");
        }
        if (const char * v = getenv("DPW_WORKER_ENDPOINT")) S->worker_endpoint = v;
        const char * unmask = getenv("DPW_UNMASK");
        // with a miner behind a link the output head stays here unless asked for
        S->head = env_int("DPW_HEAD", S->worker_endpoint.empty() && !(unmask && !strcmp(unmask, "stream")) ? 1 : 0) != 0;
        S->L = env_int("DPW_L", 127);
        const int sec_bits = env_int("DPW_SECURITY", 128);
        if (sec_bits == 128) {
            S->sec = security_level::standard_128;
        } else if (sec_bits == 80) {
            S->sec = security_level::everyday_80;
        } else {
            GGML_ABORT("dark-pouw: DPW_SECURITY=%d must be 128 (standard) or 80 (everyday)", sec_bits);
        }
        S->d_lwe = env_int("DPW_D_LWE", 0);
        if (S->d_lwe < 0 || S->d_lwe % 16 != 0) {
            GGML_ABORT("dark-pouw: DPW_D_LWE=%d must be 0 (per-plane-count minimum) or a positive multiple of 16", S->d_lwe);
        }
        S->settle_every = env_int("DPW_SETTLE", 1);
        S->verify_tiles = env_int("DPW_VERIFY_TILES", 1) != 0;
        S->hint_budget_mb = env_int("DPW_HINT_MB", 16384);
        S->check_every = env_int("DPW_CHECK", 0);
        S->target_bits = env_int("DPW_TARGET_BITS", 20);
        if (S->target_bits < 0 || S->target_bits > 63 || S->L < 1 || S->L > 127) GGML_ABORT("invalid DPW_TARGET_BITS or DPW_L");
        S->pad = env_int("DPW_PAD", SUB);
        if (const char * v = getenv("DPW_UNMASK")) {
            if (!strcmp(v, "rlwe")) S->zc = true;
            else if (!strcmp(v, "stream")) S->stream = true;
            else if (strcmp(v, "mlwe")) GGML_ABORT("dark-pouw: DPW_UNMASK=%s must be stream, rlwe or mlwe", v);
        }
        if (S->stream) {
            if (S->lpn) GGML_ABORT("dark-pouw: DPW_UNMASK=stream replaces the pipeline; DPW_SCHEME=lpn cannot combine with it");
            if (S->settle_every == 0) GGML_ABORT("dark-pouw: DPW_UNMASK=stream settles before every decryption; DPW_SETTLE=0 is not available");
            if (!getenv("DPW_SECURITY")) S->sec = security_level::everyday_80;
            S->st.p = S->sec == security_level::everyday_80 ? stream_params::everyday80() : stream_params::standard128();
            if (const char * v = getenv("DPW_STREAM_PARAMS")) {
                S->st.p = stream_params::insecure_test(atoi(v));
                if (!S->st.p.valid()) GGML_ABORT("dark-pouw: DPW_STREAM_PARAMS=%s must be a power of two from 16 to %d", v, ZC_RING_N_MAX);
                fprintf(stderr, "dark-pouw: DPW_STREAM_PARAMS=%s overrides the stream ring degree: INSECURE, testing only\n", v);
            }
            S->st.force_chunks = env_int("DPW_STREAM_CHUNKS", 0);
            S->st.prestage = env_int("DPW_STREAM_PRESTAGE", 1) != 0;
            fprintf(stderr, "dark-pouw: zero-custodian StreamReinsPIRe (ring_n=%d, %s), %zu B key per row and session, sketch tau=%d, settle before every sk read\n",
                    S->st.p.n, S->st.p.production ? "production" : "INSECURE test parameters", S->st.p.upload_bytes_per_row(), STREAM_SKETCH_TAU);
        }
        if (!S->worker_endpoint.empty() && !S->zc && !S->stream && !S->lpn) {
            GGML_ABORT("dark-pouw: DPW_WORKER_ENDPOINT serves DPW_UNMASK=stream, DPW_UNMASK=rlwe and DPW_SCHEME=lpn");
        }
        if (S->zc) {
            if (S->lpn) GGML_ABORT("dark-pouw: DPW_UNMASK=rlwe replaces the pipeline; DPW_SCHEME=lpn cannot combine with it");
            if (S->settle_every == 0) {
                GGML_ABORT("dark-pouw: the zero-custodian protocol settles before every decryption; DPW_SETTLE=0 is not available with DPW_UNMASK=rlwe");
            }
            S->zc_p = S->sec == security_level::everyday_80 ? zc_params::everyday80() : zc_params::standard128();
            if (const char * v = getenv("DPW_ZC_PARAMS")) {
                int d = 0, n = 0;
                if (sscanf(v, "%d,%d", &d, &n) != 2 || d < 8 || d % 8 != 0 || n < 16 || (n & (n - 1)) != 0 || n > ZC_RING_N_MAX) {
                    GGML_ABORT("dark-pouw: DPW_ZC_PARAMS=%s must be d,n (d a multiple of 8, n a power of two up to %d)", v, ZC_RING_N_MAX);
                }
                S->zc_p = zc_params::insecure_test(d, n);
                fprintf(stderr, "dark-pouw: DPW_ZC_PARAMS=%s overrides the zc parameters: INSECURE, testing only\n", v);
            }
            S->zc_expand_mb = env_int("DPW_ZC_EXPAND_MB", 8192);
            fprintf(stderr, "dark-pouw: zero-custodian RLWE unmasking (d=%d, ring_n=%d, %s), sketch tau=%d, settle before every sk read\n",
                    S->zc_p.d, S->zc_p.ring_n, S->zc_p.production ? "production" : "INSECURE test parameters", ZC_SKETCH_TAU);
        }
        S->nonlin = env_int("DPW_NONLIN", 0) != 0;
        S->nonlin_threads = env_int("DPW_NONLIN_THREADS", 2);
        S->nonlin_check_every = env_int("DPW_NONLIN_CHECK", 0);
        if (const char * eps = getenv("DPW_CUSTODIAN_ENDPOINTS")) {
            std::stringstream ss(eps);
            for (std::string e; std::getline(ss, e, ',');) S->custodian_endpoints.push_back(e);
            const char * psk = getenv("DPW_CUSTODIAN_PSK_FILE");
            if (S->custodian_endpoints.size() != 3 || !psk) {
                GGML_ABORT("dark-pouw: DPW_CUSTODIAN_ENDPOINTS=host0:port0,host1:port1,host2:port2 needs DPW_CUSTODIAN_PSK_FILE");
            }
            if (S->zc) {
                GGML_ABORT("dark-pouw: DPW_UNMASK=rlwe is zero-custodian; DPW_CUSTODIAN_ENDPOINTS serves the MLWE path");
            }
            if (S->lpn) {
                GGML_ABORT("dark-pouw: the remote custodian decrypt (DPD2) serves the Compact-MLWE path; DPW_SCHEME=lpn cannot combine with DPW_CUSTODIAN_ENDPOINTS");
            }
            if (S->settle_every != 1) {
                GGML_ABORT("dark-pouw: the remote custodians verify the settled token before decrypting; DPW_CUSTODIAN_ENDPOINTS needs DPW_SETTLE=1");
            }
            S->custodian_psk_file = psk;
        }
        if (S->nonlin && S->custodian_endpoints.empty()) {
            const char * b = getenv("DPW_NONLIN_BIN");
            if (!b) {
                GGML_ABORT("dark-pouw: DPW_NONLIN=1 needs DPW_NONLIN_BIN (the dark_custodiand binary of the dark-pouw crate)");
            }
            S->nonlin_bin = b;
        }
        if (const char * v = getenv("DPW_DENOISE")) {
            if (strcmp(v, "auto") == 0) S->denoise = denoise_path::automatic;
            else if (strcmp(v, "rank") == 0) S->denoise = denoise_path::rank;
            else if (strcmp(v, "rows") == 0) S->denoise = denoise_path::rows;
            else GGML_ABORT("dark-pouw: DPW_DENOISE=%s must be auto, rank or rows", v);
        }
        if (const char * v = getenv("DPW_COMBINE")) {
            if (strcmp(v, "3pc") == 0) {
                S->combine_3pc = true;
            } else if (strcmp(v, "client") == 0) {
                S->combine_3pc = false;
            } else {
                GGML_ABORT("dark-pouw: DPW_COMBINE=%s must be 3pc or client", v);
            }
        }
        if (S->pad != SUB && S->pad != R) {
            GGML_ABORT("dark-pouw: DPW_PAD=%d must be %d or %d", S->pad, SUB, R);
        }
        if (S->stream && (S->nonlin || !S->custodian_endpoints.empty())) GGML_ABORT("dark-pouw: DPW_UNMASK=stream has no custodians");
        if (S->zc && S->nonlin) GGML_ABORT("dark-pouw: DPW_NONLIN=1 needs the custodians of the MLWE path; DPW_UNMASK=rlwe has none");
        if (S->lpn && S->nonlin && !S->combine_3pc) GGML_ABORT("sealed LPN outputs require DPW_COMBINE=3pc");
        S->use_gpu = env_int("DPW_GPU", 1) != 0;
        if (!S->worker_endpoint.empty() && !S->lpn) S->use_gpu = false; // the GPU work is the worker's
        S->overlap = env_int("DPW_OVERLAP", 1) != 0;
        if (const char * v = getenv("DPW_SEED")) {
            S->fixed_seed = true;
            S->seed = strtoull(v, nullptr, 0);
        }
        if (const char * v = getenv("DPW_STATS")) S->stats_path = v;
        if (const char * v = getenv("DPW_THREADS")) set_threads(atoi(v));
#ifdef DPW_HAVE_GPU
        if (S->use_gpu) {
            std::string err;
            S->g = gpu_init(err);
            if (S->g) {
                S->backend = std::string(DPW_GPU_NAME) + ": " + gpu_desc(S->g);
            } else {
                S->backend = std::string("cpu (") + DPW_GPU_NAME + " unavailable: " + err.substr(0, 160) + ")";
            }
        }
#endif
#ifdef DPW_HAVE_GPU
        if (S->g && S->pad % gpu_row_multiple(S->g) != 0) {
            if (getenv("DPW_PAD")) {
                GGML_ABORT("dark-pouw: DPW_PAD=%d but the %s kernel needs job rows in multiples of %d", S->pad, DPW_GPU_NAME, gpu_row_multiple(S->g));
            }
            S->pad = gpu_row_multiple(S->g);
            fprintf(stderr, "dark-pouw: %s kernel mines full row tiles only; job rows padded to %d\n", DPW_GPU_NAME, S->pad);
        }
#endif
        fprintf(stderr, "dark-pouw: %s %s backend %s, security=%s (%d-bit), L=%d, d_lwe=%s, pad %d, combine %s, threads %d\n", S->stream ? "stream" : S->zc ? "rlwe" : S->lpn ? "lpn" : "mlwe", S->worker_endpoint.empty() ? "miner" : "client", S->backend.c_str(),
                S->sec == security_level::everyday_80 ? "everyday_80" : "standard_128", (int) S->sec, S->L,
                S->lpn ? "unused" : S->d_lwe > 0 ? std::to_string(S->d_lwe).c_str() : "per plane count", S->pad, S->combine_3pc ? "3pc" : "client", n_threads());
        atexit(write_stats);
    }
    g_hook.want = want;
    g_hook.compute = compute;
    g_hook.user_data = nullptr;
    return &g_hook;
}
