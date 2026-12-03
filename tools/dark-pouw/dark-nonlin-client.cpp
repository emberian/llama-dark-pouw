// Client of the three-custodian nonlinear-op service; protocol in dark_custodiand.rs of the dark-pouw reference crate.
// Keeps 3-custodian F_p61 shares sealed per custodian across linear -> nonlinear boundaries without client cleartext Z/amax/row-max.
#include "dark-nonlin-client.h"
#include "dark-pouw.h"
#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fstream>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/ucred.h>
#include <CommonCrypto/CommonCryptor.h>
#else
#include <openssl/evp.h>
#endif

extern char ** environ;

namespace dpw {

namespace {

inline uint64_t padd(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; }
inline uint64_t psub(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P61_PRIME - b; }
inline uint64_t pmul(uint64_t a, uint64_t b) { return (uint64_t) ((unsigned __int128) a * b % P61_PRIME); }

inline uint64_t fp_of_i64(int64_t v) {
    const uint64_t m = (uint64_t) (v < 0 ? -(__int128) v : (__int128) v) % P61_PRIME;
    return v < 0 && m ? P61_PRIME - m : m;
}

inline uint64_t fp_of(double v, int frac) {
    return fp_of_i64((int64_t) std::llround(std::ldexp(v, frac)));
}

inline double fp_to(uint64_t v, int frac) {
    const int64_t s = v > P61_PRIME / 2 ? (int64_t) v - (int64_t) P61_PRIME : (int64_t) v;
    return std::ldexp((double) s, -frac);
}

void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}

// The service expands a per-opening seed into AES-128 blocks with little-endian counters.
void add_output_mask(const uint8_t * seed, uint64_t opening, std::vector<uint64_t> & sum) {
    constexpr char domain[] = "bonsai3proc/stream/v1";
    const auto key = ts(0x1f).absorb(domain, sizeof(domain) - 1).absorb(seed, 32).absorb("out/r", 5).absorb_u64(opening).digest_out();
    std::vector<uint64_t> blocks(2 * sum.size(), 0);
    for (size_t i = 0; i < sum.size(); ++i) blocks[2 * i] = i;
    const size_t bytes = blocks.size() * sizeof(uint64_t);
#if defined(__APPLE__)
    size_t written = 0;
    GGML_ASSERT(CCCrypt(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, key.data(), 16, nullptr,
                        blocks.data(), bytes, blocks.data(), bytes, &written) == kCCSuccess && written == bytes);
#else
    EVP_CIPHER_CTX * ctx = EVP_CIPHER_CTX_new();
    auto * data = reinterpret_cast<uint8_t *>(blocks.data());
    GGML_ASSERT(ctx && EVP_EncryptInit_ex(ctx, EVP_aes_128_ecb(), nullptr, key.data(), nullptr) && EVP_CIPHER_CTX_set_padding(ctx, 0));
    for (size_t off = 0; off < bytes;) {
        const int count = (int) std::min<size_t>(bytes - off, 1 << 20);
        int written = 0;
        GGML_ASSERT(EVP_EncryptUpdate(ctx, data + off, &written, data + off, count) && written == count);
        off += count;
    }
    EVP_CIPHER_CTX_free(ctx);
#endif
    for (size_t i = 0; i < sum.size(); ++i) {
        const unsigned __int128 block = (static_cast<unsigned __int128>(blocks[2 * i + 1]) << 64) | blocks[2 * i];
        sum[i] = padd(sum[i], (uint64_t) (block % P61_PRIME));
    }
}

} // namespace

void dnl_scale_int_shares(const std::array<std::vector<uint64_t>, 3> & z_int, int64_t rows, int64_t cols,
                          const float * row_scale_x, const float * col_scale_w, int frac_bits, int shift_exp,
                          std::array<std::vector<uint64_t>, 3> & out_sh) {
    const size_t len = (size_t) rows * (size_t) cols;
    const int eff_frac = frac_bits - shift_exp;
    for (int p = 0; p < 3; ++p) {
        GGML_ASSERT(z_int[p].size() == len);
        out_sh[p].resize(len);
    }
    // Scale each custodian's F_p61 share locally by the public fixed-point multiplier; never sum shares.
    for (int64_t r = 0; r < rows; ++r) {
        const double sx = row_scale_x ? (double) row_scale_x[r] : 1.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double sw = col_scale_w ? (double) col_scale_w[c] : 1.0;
            const uint64_t mul = fp_of_i64((int64_t) std::llround(std::ldexp(sx * sw, eff_frac)));
            const size_t idx = (size_t) r * (size_t) cols + (size_t) c;
            for (int p = 0; p < 3; ++p) {
                out_sh[p][idx] = pmul(z_int[p][idx], mul);
            }
        }
    }
}

int dnl_public_rms_exp(float eps, int64_t d, double pub_abs_bound) {
    GGML_ASSERT(eps > 0.0f && d > 0);
    // Choose a data-independent power-of-two exponent e from public (eps, d, pub_abs_bound) only:
    // ensures c = d * eps * 2^(-2e) < d / 2 and |x * 2^-e| <= 1 for all |x| <= pub_abs_bound.
    int ex = -1024;
    if (pub_abs_bound > 0.0 && std::isfinite(pub_abs_bound)) {
        const double m = std::frexp(pub_abs_bound, &ex);
        if (m == 0.5) ex -= 1;
    }
    int ec = (int) std::floor(std::log2((double) eps) / 2.0) + 1;
    while ((double) d * eps * std::ldexp(1.0, -2 * ec) >= (double) d / 2.0) ++ec;
    while (ec > -1000 && (double) d * eps * std::ldexp(1.0, -2 * (ec - 1)) < (double) d / 2.0) --ec;
    return std::max(ex, ec);
}

std::vector<uint8_t> dnl_encode_shares_frame(dnl_op op, int64_t rows, int64_t cols, int party,
                                             const std::vector<const std::array<std::vector<uint64_t>, 3> *> & share_arrays,
                                             const std::vector<uint8_t> * mask_bits) {
    GGML_ASSERT(party >= 0 && party < 3);
    std::vector<uint8_t> m = {'D', 'N', 'L', '2', (uint8_t) op};
    put_u32(m, (uint32_t) rows);
    put_u32(m, (uint32_t) cols);
    for (const auto * arr : share_arrays) {
        const auto & v = (*arr)[(size_t) party];
        put_u64(m, (uint64_t) v.size());
        const size_t o = m.size();
        m.resize(o + 8 * v.size());
        memcpy(m.data() + o, v.data(), 8 * v.size());
    }
    if (mask_bits) {
        m.insert(m.end(), mask_bits->begin(), mask_bits->end());
    }
    return m;
}

struct dnl_client::link {
    int fd = -1;
    uint64_t sent = 0, recv = 0;
    dark_chan * chan = nullptr; // remote custodians: authenticated encrypted frames

    void write_all(const void * p, size_t n) {
        const uint8_t * q = (const uint8_t *) p;
        while (n) {
            const ssize_t w = ::write(fd, q, n);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) GGML_ABORT("dark-nonlin: custodian link write failed (%s)", strerror(errno));
            q += w;
            n -= (size_t) w;
        }
    }
    void read_all(void * p, size_t n) {
        uint8_t * q = (uint8_t *) p;
        while (n) {
            const ssize_t r = ::read(fd, q, n);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) GGML_ABORT("dark-nonlin: a custodian closed its link (it aborted a check or failed); see its stderr");
            q += r;
            n -= (size_t) r;
        }
    }
    ~link() { delete chan; }
    void send(const std::vector<uint8_t> & b) {
        if (chan) {
            chan->send(b);
            sent = chan->sent;
            return;
        }
        uint8_t l[8];
        for (int i = 0; i < 8; ++i) l[i] = (uint8_t) ((uint64_t) b.size() >> (8 * i));
        write_all(l, 8);
        write_all(b.data(), b.size());
        sent += 8 + b.size();
    }
    std::vector<uint8_t> recv_frame() {
        if (chan) {
            std::vector<uint8_t> b;
            if (!chan->recv(b)) GGML_ABORT("dark-nonlin: remote custodian link failed authentication or closed");
            recv = chan->received;
            return b;
        }
        uint8_t l[8];
        read_all(l, 8);
        const uint64_t n = get_u64(l);
        if (n > (1ull << 30)) GGML_ABORT("dark-nonlin: custodian frame of %llu bytes refused", (unsigned long long) n);
        std::vector<uint8_t> b(n);
        read_all(b.data(), n);
        recv += 8 + n;
        return b;
    }
};

// PID of the process at the other end of a connected Unix socket (kernel-supplied, not claimed by the peer).
static int peer_pid(int fd) {
#if defined(__linux__)
    struct ucred cr{};
    socklen_t len = sizeof(cr);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cr, &len) == 0) return (int) cr.pid;
#elif defined(__APPLE__)
    pid_t pid = 0;
    socklen_t len = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &len) == 0) return (int) pid;
#endif
    return -1;
}

dnl_client::dnl_client(const std::string & bin, int threads) {
    char tmpl[] = "/tmp/dnl-XXXXXX";
    if (!mkdtemp(tmpl)) GGML_ABORT("dark-nonlin: mkdtemp failed");
    dir = tmpl;
    const std::string sock = dir + "/client.sock";
    const int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    GGML_ASSERT(sock.size() < sizeof(addr.sun_path));
    memcpy(addr.sun_path, sock.c_str(), sock.size() + 1);
    if (lfd >= 0) fcntl(lfd, F_SETFD, FD_CLOEXEC);
    if (lfd < 0 || bind(lfd, (sockaddr *) &addr, sizeof(addr)) != 0 || listen(lfd, 3) != 0) {
        GGML_ABORT("dark-nonlin: cannot listen on %s (%s)", sock.c_str(), strerror(errno));
    }
    {
        FILE * f = fopen("/dev/urandom", "rb");
        GGML_ASSERT(f && fread(rng_seed, 1, 32, f) == 32);
        fclose(f);
    }
    const std::string th = std::to_string(threads);
    for (int i = 0; i < 3; ++i) {
        const std::string id = std::to_string(i);
        const char * argv[] = {bin.c_str(), "--custodian", id.c_str(), "--dir", dir.c_str(), "--threads", th.c_str(), nullptr};
        const char * envp[] = {"PATH=/usr/bin:/bin", nullptr};
        pid_t pid = 0;
        if (posix_spawn(&pid, bin.c_str(), nullptr, nullptr, (char * const *) argv, (char * const *) envp) != 0) {
            GGML_ABORT("dark-nonlin: cannot start custodian %d from %s (DPW_NONLIN_BIN)", i, bin.c_str());
        }
        pids.push_back((int) pid);
        std::ofstream(dir + "/custodians.pid", std::ios::app) << pid << "\n";
    }
    links.assign(3, nullptr);
    for (int k = 0; k < 3; ++k) {
        const int fd = accept(lfd, nullptr, nullptr);
        if (fd < 0) GGML_ABORT("dark-nonlin: accept failed (%s)", strerror(errno));
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        link * l = new link();
        l->fd = fd;
        const auto idf = l->recv_frame();
        if (idf.size() != 1 || idf[0] >= 3 || links[idf[0]]) GGML_ABORT("dark-nonlin: bad custodian id frame");
        const int pp = peer_pid(fd);
        if (pp != pids[idf[0]]) GGML_ABORT("dark-nonlin: link claiming custodian %d comes from pid %d, not the spawned %d", idf[0], pp, pids[idf[0]]);
        links[idf[0]] = l;
    }
    close(lfd);
    for (link * l : links) {
        const auto r = l->recv_frame();
        if (std::string(r.begin(), r.end()) != "READY") GGML_ABORT("dark-nonlin: custodian did not send READY");
    }
}

dnl_client::dnl_client(const std::vector<std::string> & endpoints, const chan_key & psk) : remote(true) {
    if (endpoints.size() != 3) GGML_ABORT("dark-nonlin: DPW_CUSTODIAN_ENDPOINTS needs exactly 3 host:port entries, got %zu", endpoints.size());
    {
        FILE * f = fopen("/dev/urandom", "rb");
        GGML_ASSERT(f && fread(rng_seed, 1, 32, f) == 32);
        fclose(f);
    }
    for (int i = 0; i < 3; ++i) {
        const std::string & ep = endpoints[i];
        const size_t c = ep.rfind(':');
        if (c == std::string::npos || c == 0) GGML_ABORT("dark-nonlin: endpoint '%s' is not host:port", ep.c_str());
        const std::string host = ep.substr(0, c), port = ep.substr(c + 1);
        addrinfo hints{}, * res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) GGML_ABORT("dark-nonlin: cannot resolve custodian %d at %s", i, ep.c_str());
        int fd = -1;
        for (addrinfo * a = res; a; a = a->ai_next) {
            fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd < 0) continue;
            if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
            close(fd);
            fd = -1;
        }
        freeaddrinfo(res);
        if (fd < 0) GGML_ABORT("dark-nonlin: cannot connect to custodian %d at %s (%s)", i, ep.c_str(), strerror(errno));
        const int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        link * l = new link();
        l->fd = fd;
        l->chan = dark_chan::client(fd, i, psk);
        links.push_back(l);
    }
    for (link * l : links) {
        const auto r = l->recv_frame();
        if (std::string(r.begin(), r.end()) != "READY") GGML_ABORT("dark-nonlin: custodian did not send READY");
    }
}

dnl_client::~dnl_client() {
    if (!done) finish();
    for (link * l : links) delete l;
}

std::vector<std::string> dnl_client::finish() {
    std::vector<std::string> out;
    if (done) return out;
    done = true;
    for (link * l : links) {
        std::vector<uint8_t> m = {'D', 'N', 'L', '2', DNL_QUIT};
        put_u32(m, 0);
        put_u32(m, 0);
        l->send(m);
    }
    for (link * l : links) {
        const auto s = l->recv_frame();
        GGML_ASSERT(s.size() >= 5 && memcmp(s.data(), "STATS", 5) == 0);
        out.emplace_back(s.begin() + 5, s.end());
        bytes_sent += l->sent;
        bytes_recv += l->recv;
        close(l->fd);
    }
    if (remote) return out;
    for (int p : pids) {
        int st = 0;
        pid_t r;
        while ((r = waitpid(p, &st, 0)) < 0 && errno == EINTR) {}
        if (r != p) GGML_ABORT("dark-nonlin: waitpid(%d) failed (%s)", p, strerror(errno));
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) GGML_ABORT("dark-nonlin: custodian %d exited with status %d", p, st);
    }
    for (const char * f : {"/client.sock", "/peer0.sock", "/peer1.sock", "/peer2.sock", "/custodians.pid"}) unlink((dir + f).c_str());
    rmdir(dir.c_str());
    return out;
}

void dnl_client::share_values(const std::vector<uint64_t> & x, std::array<std::vector<uint64_t>, 3> & out) {
    ts h(ds::SEED);
    h.absorb(rng_seed, 32).absorb("dnl/share", 9).absorb_u64(rng_ctr++);
    field_stream st = h.reader();
    for (int p = 0; p < 3; ++p) out[p].resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const uint64_t a = st.next_below(P61_PRIME), b = st.next_below(P61_PRIME);
        out[0][i] = a;
        out[1][i] = b;
        out[2][i] = psub(psub(x[i], a), b);
    }
}

void dnl_client::call_shares(dnl_op op, int64_t rows, int64_t cols,
                             const std::vector<const std::array<std::vector<uint64_t>, 3> *> & share_arrays,
                             const std::vector<uint8_t> * mask_bits,
                             std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    const double t0 = now_ms();
    for (int p = 0; p < 3; ++p) {
        links[p]->send(dnl_encode_shares_frame(op, rows, cols, p, share_arrays, mask_bits));
    }

    const size_t n_want = (size_t) (rows * cols);
    std::array<std::vector<uint64_t>, 3> recv_sh;
    for (int p = 0; p < 3; ++p) {
        const auto r = links[p]->recv_frame();
        if (r.size() < 8) GGML_ABORT("dark-nonlin: short output frame");
        uint32_t tl = 0, fr = 0;
        memcpy(&tl, r.data(), 4);
        if (tl > r.size() - 8 || (r.size() - 8 - tl) % 8 != 0) GGML_ABORT("dark-nonlin: malformed output frame from custodian %d", p);
        memcpy(&fr, r.data() + 4 + tl, 4);
        const size_t n = (r.size() - 8 - tl) / 8;
        if (n != n_want) GGML_ABORT("dark-nonlin: custodian %d returned %zu values for %zu", p, n, n_want);
        if ((int) fr != DNL_OUT_FRAC) GGML_ABORT("dark-nonlin: custodian %d reports output scale 2^-%u, not 2^-%d: output rejected", p, fr, DNL_OUT_FRAC);
        recv_sh[p].resize(n);
        for (size_t i = 0; i < n; ++i) {
            recv_sh[p][i] = get_u64(r.data() + 8 + tl + 8 * i);
            if (recv_sh[p][i] >= P61_PRIME) GGML_ABORT("dark-nonlin: noncanonical output share");
        }
    }

    std::array<std::vector<uint8_t>, 3> mac;
    for (int p = 0; p < 3; ++p) {
        mac[p] = links[p]->recv_frame();
        if (mac[p].size() != 76 + (p ? 8 * n_want : 0) || memcmp(mac[p].data(), "MAC2", 4)) {
            GGML_ABORT("dark-nonlin: invalid output authentication frame from custodian %d", p);
        }
    }
    const uint64_t opening = get_u64(mac[0].data() + 4);
    std::vector<uint64_t> masked(n_want);
    for (int p = 0; p < 3; ++p) {
        if (get_u64(mac[p].data() + 4) != opening || memcmp(mac[p].data() + 12, mac[(p+1)%3].data() + 44, 32)) {
            GGML_ABORT("dark-nonlin: output opening or pair seeds disagree");
        }
        add_output_mask(mac[p].data() + 12, opening, masked);
    }
    if (memcmp(mac[1].data() + 76, mac[2].data() + 76, 8 * n_want)) GGML_ABORT("dark-nonlin: output evaluators disagree");
    for (size_t i = 0; i < n_want; ++i) {
        uint64_t u = masked[i];
        for (const auto & share : recv_sh) u = padd(u, share[i]);
        if (u != get_u64(mac[1].data() + 76 + 8 * i)) GGML_ABORT("dark-nonlin: output authentication failed at %zu", i);
        if (y_opt) y_opt[i] = (float) fp_to(psub(u, masked[i]), DNL_OUT_FRAC);
    }
    if (out_shares) {
        *out_shares = std::move(recv_sh);
    }
    mac_checked_outputs += n_want;
    sealed_share_calls++;
    stat[op].calls++;
    stat[op].elements += (uint64_t) (rows * cols);
    stat[op].ms += now_ms() - t0;
}

void dnl_client::rms_norm_shares(const std::array<std::vector<uint64_t>, 3> & x24_sh,
                                 const std::array<std::vector<uint64_t>, 3> & x20_sh,
                                 int64_t rows, int64_t d, float eps, int pub_scale_exp,
                                 std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    if (!(eps > 0)) GGML_ABORT("dark-nonlin: RMS_NORM eps %g must be positive", (double) eps);
    if (d > 8192) GGML_ABORT("dark-nonlin: RMS_NORM rows of %lld > 8192 entries are outside the custodians' rsqrt bound", (long long) d);
    const double c = (double) d * (double) eps * std::ldexp(1.0, -2 * pub_scale_exp);
    std::vector<uint64_t> cs((size_t) rows, fp_of(c, DNL_C_FRAC));
    std::array<std::vector<uint64_t>, 3> cs_sh;
    share_values(cs, cs_sh);
    call_shares(DNL_RMS_NORM, rows, d, {&x24_sh, &x20_sh, &cs_sh}, nullptr, out_shares, y_opt);
}

void dnl_client::silu_shares(const std::array<std::vector<uint64_t>, 3> & g_sh, int64_t n,
                             std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    call_shares(DNL_SILU, 1, n, {&g_sh}, nullptr, out_shares, y_opt);
}

void dnl_client::swiglu_shares(const std::array<std::vector<uint64_t>, 3> & g_sh,
                               const std::array<std::vector<uint64_t>, 3> & u_sh, int64_t n,
                               std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    call_shares(DNL_SWIGLU, 1, n, {&g_sh, &u_sh}, nullptr, out_shares, y_opt);
}

void dnl_client::soft_max_shares(const std::array<std::vector<uint64_t>, 3> & s_sh, const uint8_t * masked,
                                 int64_t rows, int64_t len,
                                 std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    if (len > 8192) GGML_ABORT("dark-nonlin: SOFT_MAX rows of %lld > 8192 entries are outside the custodians' rsqrt bound", (long long) len);
    std::vector<uint8_t> bits((size_t) ((rows * len + 7) / 8), 0);
    if (masked) {
        for (int64_t i = 0; i < rows * len; ++i) {
            if (masked[i]) bits[(size_t) (i / 8)] |= (uint8_t) (1u << (i % 8));
        }
    }
    call_shares(DNL_SOFT_MAX, rows, len, {&s_sh}, &bits, out_shares, y_opt);
}

void dnl_client::rms_norm(const float * x, int64_t rows, int64_t d, float eps,
                          std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    GGML_ASSERT(d > 0 && d <= 8192 && rows > 0 && eps > 0);
    std::vector<uint64_t> x24(rows * d), x20(rows * d), cs(rows);
    for (int64_t row = 0; row < rows; ++row) {
        double bound = 0;
        for (int64_t j = 0; j < d; ++j) {
            const double v = x[row * d + j];
            if (!std::isfinite(v)) GGML_ABORT("dark-nonlin: RMS_NORM non-finite entry");
            bound = std::max(bound, std::fabs(v));
        }
        const int e = dnl_public_rms_exp(eps, d, bound);
        cs[row] = fp_of(std::ldexp(d * (double) eps, -2 * e), DNL_C_FRAC);
        for (int64_t j = 0; j < d; ++j) {
            const size_t i = row * d + j;
            const double v = std::ldexp((double) x[i], -e);
            x24[i] = fp_of(v, DNL_X_FRAC);
            x20[i] = fp_of(v, 20);
        }
    }
    std::array<std::vector<uint64_t>, 3> x24_sh, x20_sh, cs_sh;
    share_values(x24, x24_sh);
    share_values(x20, x20_sh);
    share_values(cs, cs_sh);
    call_shares(DNL_RMS_NORM, rows, d, {&x24_sh, &x20_sh, &cs_sh}, nullptr, out_shares, y_opt);
}

void dnl_client::silu(const float * g, int64_t n, std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    std::vector<uint64_t> gs((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(g[i]) < DNL_GATE_ABS)) GGML_ABORT("dark-nonlin: SILU input %g outside (-63.5, 63.5)", (double) g[i]);
        gs[(size_t) i] = fp_of(g[i], DNL_GATE_FRAC);
    }
    std::array<std::vector<uint64_t>, 3> g_sh;
    share_values(gs, g_sh);
    silu_shares(g_sh, n, out_shares, y_opt);
}

void dnl_client::swiglu(const float * g, const float * u, int64_t n,
                        std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    std::vector<uint64_t> gs((size_t) n), us((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        if (!(std::fabs(g[i]) < DNL_GATE_ABS)) GGML_ABORT("dark-nonlin: SWIGLU gate %g outside (-63.5, 63.5)", (double) g[i]);
        if (!(std::fabs(u[i]) < DNL_UP_ABS)) GGML_ABORT("dark-nonlin: SWIGLU up %g outside (-256, 256)", (double) u[i]);
        gs[(size_t) i] = fp_of(g[i], DNL_GATE_FRAC);
        us[(size_t) i] = fp_of(u[i], DNL_UP_FRAC);
    }
    std::array<std::vector<uint64_t>, 3> g_sh, u_sh;
    share_values(gs, g_sh);
    share_values(us, u_sh);
    swiglu_shares(g_sh, u_sh, n, out_shares, y_opt);
}

void dnl_client::soft_max(const float * s, const uint8_t * masked, int64_t rows, int64_t len,
                          std::array<std::vector<uint64_t>, 3> * out_shares, float * y_opt) {
    std::vector<uint64_t> ss(rows * len);
    for (int64_t row = 0; row < rows; ++row) {
        double max_score = -INFINITY;
        for (int64_t j = 0; j < len; ++j) {
            const size_t i = row * len + j;
            if (masked && masked[i]) continue;
            if (!std::isfinite(s[i])) GGML_ABORT("dark-nonlin: nonfinite attention score");
            max_score = std::max(max_score, (double) s[i]);
        }
        if (!std::isfinite(max_score)) GGML_ABORT("dark-nonlin: fully masked attention row");
        for (int64_t j = 0; j < len; ++j) {
            const size_t i = row * len + j;
            const double v = (masked && masked[i]) ? DNL_SCORE_MIN : std::max(DNL_SCORE_MIN, (double) s[i] - max_score);
            ss[i] = fp_of(v, DNL_SCORE_FRAC);
        }
    }
    std::array<std::vector<uint64_t>, 3> s_sh;
    share_values(ss, s_sh);
    soft_max_shares(s_sh, masked, rows, len, out_shares, y_opt);
}

// ---------------------------------------------------------------- remote custodian decryption (DPD2)

namespace {

constexpr uint8_t DPD2_GEN = 1, DPD2_PREP = 2, DPD2_WGT = 3, DPD2_DEC = 4, DPD2_ZRL = 5, DPD2_GETS = 6;
constexpr size_t DPD2_CHUNK = 16u << 20;

void put_digest(std::vector<uint8_t> & b, const digest & d) { b.insert(b.end(), d.begin(), d.end()); }
void put_i64(std::vector<uint8_t> & b, int64_t v) { put_u64(b, (uint64_t) v); }

digest get_digest(const uint8_t * p) {
    digest d;
    memcpy(d.data(), p, 32);
    return d;
}

} // namespace

void dnl_client::dpd2_keygen(uint64_t gen, int64_t k, int d, const cipher_params & cp, security_level sec,
                            const digest & seed) {
    std::vector<uint8_t> m = {'D', 'P', 'D', '2', DPD2_GEN};
    put_u64(m, gen);
    put_i64(m, k);
    put_u64(m, (uint64_t) d);
    put_u32(m, (uint32_t) cp.n_planes);
    put_u64(m, cp.q);
    put_u64(m, cp.delta);
    put_u32(m, (uint32_t) sec);
    put_digest(m, seed);
    for (int p = 0; p < 3; ++p) {
        links[(size_t) p]->send(m);
    }
    for (int p = 0; p < 3; ++p) {
        const auto r = links[(size_t) p]->recv_frame();
        GGML_ASSERT(r.size() == 3 && !memcmp(r.data(), "OKG", 3)); // each custodian drew only its own S_p
    }
}

void dnl_client::dpd2_prep(uint64_t gen, const digest & seed_a, uint64_t batch, int64_t t_tok, int64_t k, int d,
                           const cipher_params & cp, std::array<std::vector<uint64_t>, 3> & as_mod_q) {
    std::vector<uint8_t> m = {'D', 'P', 'D', '2', DPD2_PREP};
    put_u64(m, gen);
    put_digest(m, seed_a);
    put_u64(m, batch);
    put_i64(m, t_tok);
    put_i64(m, k);
    put_u64(m, (uint64_t) d);
    put_u32(m, (uint32_t) cp.n_planes);
    put_u64(m, cp.q);
    for (int p = 0; p < 3; ++p) {
        links[(size_t) p]->send(m);
        const auto r = links[(size_t) p]->recv_frame();
        GGML_ASSERT(r.size() == 11 + 8 * (size_t) t_tok * (size_t) k && !memcmp(r.data(), "OKP", 3));
        as_mod_q[(size_t) p].resize((size_t) (t_tok * k));
        memcpy(as_mod_q[(size_t) p].data(), r.data() + 11, 8 * (size_t) (t_tok * k));
    }
}

void dnl_client::dpd2_weight(uint64_t gen, const digest & w_digest, const tern_weight & w) {
    const size_t blocks_bytes = (size_t) (w.n * (w.k / R)) * PTQ1_BLOCK_BYTES;
    const size_t q_bytes = w.q.size();
    size_t off = 0;
    do {
        const size_t len = std::min(DPD2_CHUNK, blocks_bytes - off);
        std::vector<uint8_t> m = {'D', 'P', 'D', '2', DPD2_WGT};
        put_u64(m, gen);
        put_digest(m, w_digest);
        put_i64(m, w.k);
        put_i64(m, w.n);
        put_u64(m, (uint64_t) blocks_bytes);
        put_u64(m, (uint64_t) off);
        put_u64(m, (uint64_t) len); // block bytes in this frame (the rest of the payload is q + row_scale)
        put_u64(m, (uint64_t) q_bytes);
        m.insert(m.end(), (const uint8_t *) w.blocks + off, (const uint8_t *) w.blocks + off + len);
        if (off == 0 && q_bytes) {
            m.insert(m.end(), (const uint8_t *) w.q.data(), (const uint8_t *) w.q.data() + q_bytes);
            m.insert(m.end(), (const uint8_t *) w.row_scale.data(), (const uint8_t *) w.row_scale.data() + w.row_scale.size() * sizeof(float));
        }
        for (int p = 0; p < 3; ++p) links[(size_t) p]->send(m);
        for (int p = 0; p < 3; ++p) {
            const auto r = links[(size_t) p]->recv_frame();
            GGML_ASSERT(r.size() == 3 && !memcmp(r.data(), "OKW", 3));
        }
        off += len;
    } while (off < blocks_bytes);
}

bool dnl_client::dpd2_decrypt(uint64_t gen, const digest & w_digest, const digest & seed_a, uint64_t batch, int64_t t_tok,
                              int64_t k, int64_t n, const cipher_params & cp, uint64_t m_bias, const digest & a_digest,
                              const std::vector<uint64_t> & b_q, const std::vector<int64_t> & y_c, const digest & nonce,
                              bool sealed, uint64_t out_id, std::vector<int64_t> * z_client) {
    const size_t len = (size_t) t_tok * (size_t) n;
    GGML_ASSERT(b_q.size() == (size_t) t_tok * (size_t) k && y_c.size() == len);
    uint32_t db = 0;
    while ((1ULL << db) < cp.delta) ++db;
    std::vector<uint8_t> m = {'D', 'P', 'D', '2', DPD2_DEC};
    put_u64(m, gen);
    put_digest(m, w_digest);
    put_digest(m, seed_a);
    put_u64(m, batch);
    put_i64(m, t_tok);
    put_i64(m, k);
    put_i64(m, n);
    put_u64(m, cp.q);
    put_u32(m, db);
    put_u64(m, m_bias);
    put_digest(m, a_digest);
    put_digest(m, nonce);
    m.push_back(sealed ? 1 : 0);
    put_u64(m, out_id);
    m.insert(m.end(), (const uint8_t *) b_q.data(), (const uint8_t *) b_q.data() + b_q.size() * 8);
    for (int64_t v : y_c) put_i64(m, v);
    for (int p = 0; p < 3; ++p) links[(size_t) p]->send(m);
    // round 1: each custodian's masked partial z_p (uniform: the pads come from its mesh-keyed streams)
    std::array<std::vector<uint64_t>, 3> z;
    for (int p = 0; p < 3; ++p) {
        const auto r = links[(size_t) p]->recv_frame();
        GGML_ASSERT(r.size() == 8 * len + 11 && !memcmp(r.data(), "OKZ", 3));
        z[(size_t) p].resize(len);
        memcpy(z[(size_t) p].data(), r.data() + 11, 8 * len);
    }
    // relay the other two z values to each custodian; it answers with its F_p61 output share (or a sealed ack)
    std::array<std::vector<uint64_t>, 3> share;
    std::array<bool, 3> got_ack = {};
    for (int p = 0; p < 3; ++p) {
        std::vector<uint8_t> r = {'D', 'P', 'D', '2', DPD2_ZRL};
        put_u64(r, out_id);
        for (int o = 0; o < 3; ++o) {
            if (o == p) continue;
            r.insert(r.end(), (const uint8_t *) z[(size_t) o].data(), (const uint8_t *) z[(size_t) o].data() + 8 * len);
        }
        links[(size_t) p]->send(r);
    }
    for (int p = 0; p < 3; ++p) {
        const auto r = links[(size_t) p]->recv_frame();
        if (sealed) {
            GGML_ASSERT(r.size() == 3 && !memcmp(r.data(), "OKS", 3)); // the share stays at custodian p
            got_ack[(size_t) p] = true;
            continue;
        }
        GGML_ASSERT(r.size() == 8 * len + 11 && !memcmp(r.data(), "OKF", 3));
        share[(size_t) p].resize(len);
        memcpy(share[(size_t) p].data(), r.data() + 11, 8 * len);
    }
    if (sealed) {
        return got_ack[0] && got_ack[1] && got_ack[2];
    }
    // sum the shares as they are read back, one at a time: this process never holds the triple
    GGML_ASSERT(z_client != nullptr);
    z_client->assign(len, 0);
    bool in_window = true;
    for (int p = 0; p < 3; ++p) {
        for (size_t i = 0; i < len; ++i) {
            (*z_client)[i] = padd((*z_client)[i], share[(size_t) p][i]);
        }
        share[(size_t) p].clear(); // drop each party's share right after folding it in
        share[(size_t) p].shrink_to_fit();
    }
    for (size_t i = 0; i < len; ++i) {
        const uint64_t s = (*z_client)[i];
        const int64_t v = s > P61_PRIME / 2 ? (int64_t) s - (int64_t) P61_PRIME : (int64_t) s;
        in_window &= v >= -(int64_t) m_bias && v <= (int64_t) m_bias;
        (*z_client)[i] = v;
    }
    share = {};
    return in_window;
}

} // namespace dpw
