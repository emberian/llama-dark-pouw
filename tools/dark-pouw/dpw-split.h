// Split client <-> untrusted miner. The client sends registrations of public weights (by tensor name, with digests),
// ciphertexts and keys; the miner answers from its own copy of the public weights. One request/reply code path serves
// both the in-process miner and llama-dark-pouw-worker over a persistent TCP connection (TCP_NODELAY, binary frames).
// The miner never receives a secret key or a plaintext activation. The channel is not authenticated: the client trusts
// nothing it reads from it before the settlement of the scheme.
//
// Frame: magic u32 | type u32 | length u64 | payload. All integers little endian; residues are bit packed.
#pragma once

#include "stream-reinspire.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#endif

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dpw {

#ifndef DPW_HAVE_GPU
struct gpu_ctx;
struct gpu_weight;
#endif

using bytes = std::vector<uint8_t>;

enum msg_type : uint32_t {
    MSG_HELLO = 1,        // -> HELLO: backend description
    MSG_REGISTER = 2,     // group_desc -> OK: setup ms
    MSG_SESSION = 3,      // stream session keys; no reply
    MSG_STREAM_QUERY = 4, // -> b* of every (member, chunk)
    MSG_ZC_QUERY = 5,     // -> (Y, Z, b*) of every (member, chunk)
    MSG_LPN_QUERY = 6,    // -> Y and the ticket statistics
    MSG_DROP_OPEN = 7,    // dead-drop epoch (dead-drop.h) -> OK
    MSG_DROP_PUT = 8,     // epoch, slot, sealed record -> OK
    MSG_DROP_SEAL = 9,    // epoch -> board digest, setup ms
    MSG_DROP_QUERY = 10,  // epoch, ksk, b -> scan ms, pack ms, b*, A1, A2
    MSG_OK = 100,
    MSG_ERROR = 101,
};

constexpr uint32_t WIRE_MAGIC = 0x31575044; // "DPW1"
constexpr uint64_t WIRE_MAX_FRAME = 1ull << 32;
constexpr uint32_t WIRE_VERSION = 1;

struct wire_out {
    bytes b;
    void raw(const void * p, size_t n) { const uint8_t * q = (const uint8_t *) p; b.insert(b.end(), q, q + n); }
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void f64(double v) { raw(&v, 8); }
    void dig(const digest & d) { raw(d.data(), d.size()); }
    void str(const std::string & s) { u32((uint32_t) s.size()); raw(s.data(), s.size()); }
    // n values of `bits` bits each, LSB first (two's complement values are truncated to `bits`)
    void packed(const uint64_t * v, size_t n, int bits);
};

struct wire_in {
    const uint8_t * p;
    size_t left;
    bool ok = true;
    explicit wire_in(const bytes & b) : p(b.data()), left(b.size()) {}
    bool raw(void * out, size_t n);
    uint8_t u8() { uint8_t v = 0; raw(&v, 1); return v; }
    uint32_t u32() { uint32_t v = 0; raw(&v, 4); return v; }
    uint64_t u64() { uint64_t v = 0; raw(&v, 8); return v; }
    double f64() { double v = 0; raw(&v, 8); return v; }
    digest dig() { digest d{}; raw(d.data(), d.size()); return d; }
    std::string str();
    bool packed(uint64_t * out, size_t n, int bits);
};

inline size_t packed_bytes(size_t n, int bits) { return (n * (size_t) bits + 7) / 8; }
inline int64_t sign_extend(uint64_t v, int bits) { return (int64_t) (v << (64 - bits)) >> (64 - bits); }

// ---------------------------------------------------------------- public weights, shared by client and miner

// The PTQ1_0 weight (N rows of K) as a tern_weight: L > 1 integerizes the group scales, L == 1 keeps their signs.
void tern_weight_from_ptq1(const uint8_t * blocks, int64_t k, int64_t n, int L, tern_weight & w);
// trit * q, K x N row-major
std::vector<int8_t> tern_weight_kn(const tern_weight & w);
// `chunks` consecutive K-chunks of full (K x N), every entry rounded after division by gain.
void split_weight(const std::vector<int8_t> & full, int64_t k, int64_t n, int chunks, int gain, std::vector<zc_weight> & out);

// Exact scan of one K-chunk of a weight on the GPU through 7-bit limbs of the wide operand (gain 1 only: the GPU
// holds the PTQ1_0 form), else on the CPU. The first GPU scan of a weight is compared with the CPU product.
class chunk_scan {
  public:
    chunk_scan(gpu_ctx * g, const tern_weight & full, const zc_weight & chunk, int chunk_index, int gain);
    ~chunk_scan();
    chunk_scan(const chunk_scan &) = delete;
    chunk_scan & operator=(const chunk_scan &) = delete;
    bool run(const int64_t * b, size_t rows, std::vector<__int128> & out, std::string & err);
    bool on_gpu() const { return gw != nullptr; }
    double gpu_ms = 0;

  private:
    gpu_ctx * g = nullptr;
    gpu_weight * gw = nullptr;
    const zc_weight & w;
    bool checked = false;
};

// ---------------------------------------------------------------- messages

enum class split_scheme : uint8_t { stream = 1, zc = 2, lpn = 3 };

struct member_desc {
    std::string name;
    int64_t k = 0, n = 0;
    uint32_t gain = 1;
    std::vector<digest> chunk_digests;
};

// A sibling group over one input: every member shares K, the chunk count and the per-chunk layer ids.
struct group_desc {
    split_scheme scheme = split_scheme::stream;
    uint64_t id = 0;
    uint32_t L = 127;
    digest seed{};
    uint32_t n = 0, d = 0, z_bits = 0, ell = 0; // ring degree; d for zc; gadget for stream
    bool production = false;
    std::vector<uint64_t> layers; // per chunk
    std::vector<member_desc> members;
    int chunks() const { return (int) layers.size(); }
    stream_params stream() const { return {(int) n, (int) z_bits, (int) ell, production}; }
    zc_params zc() const { return {(int) d, (int) n, production}; }
    void write(wire_out & o) const;
    bool read(wire_in & in);
};

// ---------------------------------------------------------------- miner

class dead_drop_store;

struct miner_options {
    std::string mode = "any";   // any | stream | zc | lpn
    bool prestage = true;       // compute H' vec(ksk) of the registered groups before their queries arrive
    int64_t fault_call = 0;     // > 0: flip one bit in the answer to this query (testing)
    int zc_expand_mb = 8192;
    // compute the stream chain inputs on the GPU. Off by default on Vulkan: on one RADV iGPU the kernels returned a wrong
    // block about once in 20000, which the client refuses (DARK_POUW_ARCHITECTURE.md).
#ifdef DPW_HAVE_METAL
    bool stream_gpu = true;
#else
    bool stream_gpu = false;
#endif
    int pack_batch_rows = 256;  // pack the same group for several waiting sessions in one pass, up to this many rows
    int weight_cache_mb = 2048; // device copies of public weights kept between packs
    bool verbose = false;
    dead_drop_store * drop = nullptr; // serve the dead-drop messages from this board
};

// PTQ1_0 blocks of a public weight by tensor name; nullptr when unknown or the shape differs. The pointer must stay
// valid for the miner's lifetime.
using weight_provider = std::function<const uint8_t *(const std::string & name, int64_t k, int64_t n)>;

class miner_service {
  public:
    miner_service(gpu_ctx * g, const std::string & backend, weight_provider provider, const miner_options & opt);
    ~miner_service();
    // false when the message has no reply
    bool handle(uint32_t type, const bytes & in, uint32_t & reply_type, bytes & reply);

  private:
    struct impl;
    std::unique_ptr<impl> m;
};

// ---------------------------------------------------------------- transport

class miner_link {
  public:
    virtual ~miner_link() = default;
    // one-way message
    virtual void post(uint32_t type, const bytes & payload) = 0;
    // request/reply; aborts on a transport failure or a MSG_ERROR reply
    virtual bytes call(uint32_t type, const bytes & payload) = 0;
    uint64_t sent = 0, received = 0; // frame bytes
};

std::unique_ptr<miner_link> make_local_link(std::unique_ptr<miner_service> service);
std::unique_ptr<miner_link> make_tcp_link(const std::string & host_port);

// frame IO over a connected socket; false on EOF or a malformed frame
bool wire_send(int fd, uint32_t type, const bytes & payload);
bool wire_recv(int fd, uint32_t & type, bytes & payload);
void wire_tune_socket(int fd);

} // namespace dpw
