#include "dark-custodian-channel.h"
#include "dark-pouw.h"
#include "ggml.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace dpw {

namespace {

constexpr uint8_t DOM_KDF = 0x1b, DOM_ENC = 0x1c, DOM_MAC = 0x1d;
constexpr uint64_t MAX_FRAME = 1ull << 30;

bool write_all(int fd, const void * p, size_t n) {
    const uint8_t * q = (const uint8_t *) p;
    while (n) {
        const ssize_t w = ::write(fd, q, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        q += w; n -= (size_t) w;
    }
    return true;
}
bool read_all(int fd, void * p, size_t n) {
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const ssize_t r = ::read(fd, q, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        q += r; n -= (size_t) r;
    }
    return true;
}
bool ct_equal(const uint8_t * a, const uint8_t * b, size_t n) {
    uint8_t d = 0;
    for (size_t i = 0; i < n; ++i) d |= a[i] ^ b[i];
    return d == 0;
}
void random_bytes(uint8_t * p, size_t n) {
    FILE * f = fopen("/dev/urandom", "rb");
    GGML_ASSERT(f && fread(p, 1, n, f) == n);
    fclose(f);
}
void put_u64(uint8_t * b, uint64_t v) { for (int i = 0; i < 8; ++i) b[i] = (uint8_t) (v >> (8 * i)); }
uint64_t get_u64(const uint8_t * b) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t) b[i] << (8 * i); return v; }

// handshake frame: len:u64 (<= 96) | body
bool hs_send(int fd, const std::vector<uint8_t> & b) {
    uint8_t l[8];
    put_u64(l, b.size());
    return write_all(fd, l, 8) && write_all(fd, b.data(), b.size());
}
bool hs_recv(int fd, std::vector<uint8_t> & b) {
    uint8_t l[8];
    if (!read_all(fd, l, 8)) return false;
    const uint64_t n = get_u64(l);
    if (n > 96) return false; // pre-authentication frames are capped
    b.resize(n);
    return read_all(fd, b.data(), n);
}

struct keys {
    std::array<uint8_t, 32> enc[2], mac[2];
    std::array<uint8_t, 32> confirm[2]; // [0] client proof, [1] server proof
};

keys derive(const chan_key & psk, int party, const uint8_t * cn, const uint8_t * sn) {
    ts h(DOM_KDF);
    h.absorb("dpw/chan/v1", 11).absorb(psk.data(), 32).absorb_u64((uint64_t) party).absorb(cn, 32).absorb(sn, 32);
    field_stream st = h.reader();
    keys k;
    for (int d = 0; d < 2; ++d) {
        for (auto & b : k.enc[d]) b = st.next_byte();
        for (auto & b : k.mac[d]) b = st.next_byte();
    }
    for (int d = 0; d < 2; ++d) for (auto & b : k.confirm[d]) b = st.next_byte();
    return k;
}

} // namespace

chan_key chan_key_from_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) GGML_ABORT("dark-chan: cannot read PSK file %s", path.c_str());
    uint8_t buf[128];
    const size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    chan_key k{};
    auto hexv = [](int c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    if (n >= 64 && [&] { for (int i = 0; i < 64; ++i) if (hexv(buf[i]) < 0) return false; return true; }()) {
        for (int i = 0; i < 32; ++i) k[i] = (uint8_t) (hexv(buf[2 * i]) * 16 + hexv(buf[2 * i + 1]));
    } else if (n == 32) {
        memcpy(k.data(), buf, 32);
    } else {
        GGML_ABORT("dark-chan: PSK file %s must hold 32 raw bytes or 64 hex digits", path.c_str());
    }
    return k;
}

dark_chan * dark_chan::client(int fd, int party, const chan_key & psk) {
    uint8_t cn[32];
    random_bytes(cn, 32);
    std::vector<uint8_t> m = {'D', 'C', 'H', '1', (uint8_t) party};
    m.insert(m.end(), cn, cn + 32);
    if (!hs_send(fd, m)) GGML_ABORT("dark-chan: handshake send failed");
    std::vector<uint8_t> r;
    if (!hs_recv(fd, r) || r.size() != 4 + 32 + 32 || memcmp(r.data(), "DCH1", 4)) GGML_ABORT("dark-chan: custodian %d handshake malformed", party);
    const keys k = derive(psk, party, cn, r.data() + 4);
    if (!ct_equal(r.data() + 36, k.confirm[1].data(), 32)) GGML_ABORT("dark-chan: custodian %d failed key confirmation (wrong PSK?)", party);
    std::vector<uint8_t> c(k.confirm[0].begin(), k.confirm[0].end());
    if (!hs_send(fd, c)) GGML_ABORT("dark-chan: handshake send failed");
    auto * ch = new dark_chan();
    ch->fd = fd;
    ch->enc[0] = k.enc[0]; ch->enc[1] = k.enc[1]; ch->mac[0] = k.mac[0]; ch->mac[1] = k.mac[1];
    ch->dir_out = 0;
    return ch;
}

dark_chan * dark_chan::server(int fd, int expect_party, const chan_key & psk) {
    std::vector<uint8_t> m;
    if (!hs_recv(fd, m) || m.size() != 5 + 32 || memcmp(m.data(), "DCH1", 4) || m[4] != (uint8_t) expect_party) return nullptr;
    uint8_t sn[32];
    random_bytes(sn, 32);
    const keys k = derive(psk, expect_party, m.data() + 5, sn);
    std::vector<uint8_t> r = {'D', 'C', 'H', '1'};
    r.insert(r.end(), sn, sn + 32);
    r.insert(r.end(), k.confirm[1].begin(), k.confirm[1].end());
    if (!hs_send(fd, r)) return nullptr;
    std::vector<uint8_t> c;
    if (!hs_recv(fd, c) || c.size() != 32 || !ct_equal(c.data(), k.confirm[0].data(), 32)) return nullptr;
    auto * ch = new dark_chan();
    ch->fd = fd;
    ch->enc[0] = k.enc[0]; ch->enc[1] = k.enc[1]; ch->mac[0] = k.mac[0]; ch->mac[1] = k.mac[1];
    ch->dir_out = 1;
    return ch;
}

void dark_chan::crypt(int dir, uint64_t seq, uint8_t * p, size_t n) const {
    ts h(DOM_ENC);
    h.absorb(enc[dir].data(), 32).absorb_u64(seq);
    field_stream st = h.reader();
    for (size_t i = 0; i < n; ++i) p[i] ^= st.next_byte();
}

void dark_chan::tag(int dir, uint64_t seq, const uint8_t * ct, size_t n, uint8_t out[16]) const {
    ts h(DOM_MAC);
    h.absorb(mac[dir].data(), 32).absorb_u64((uint64_t) dir).absorb_u64(seq).absorb_u64(n);
    if (n) h.absorb(ct, n);
    const digest d = h.digest_out();
    memcpy(out, d.data(), 16);
}

void dark_chan::send(const std::vector<uint8_t> & payload) {
    GGML_ASSERT(!dead);
    std::vector<uint8_t> f(8 + payload.size() + 16);
    put_u64(f.data(), payload.size());
    if (!payload.empty()) memcpy(f.data() + 8, payload.data(), payload.size());
    crypt(dir_out, seq_out, f.data() + 8, payload.size());
    tag(dir_out, seq_out, f.data() + 8, payload.size(), f.data() + 8 + payload.size());
    ++seq_out;
    if (!write_all(fd, f.data(), f.size())) GGML_ABORT("dark-chan: write failed (%s)", strerror(errno));
    sent += f.size();
}

bool dark_chan::recv(std::vector<uint8_t> & payload) {
    if (dead) return false;
    uint8_t l[8];
    if (!read_all(fd, l, 8)) { dead = true; return false; }
    const uint64_t n = get_u64(l);
    if (n > MAX_FRAME) { dead = true; return false; }
    std::vector<uint8_t> body(n + 16);
    if (!read_all(fd, body.data(), body.size())) { dead = true; return false; }
    const int dir_in = 1 - dir_out;
    uint8_t want[16];
    tag(dir_in, seq_in, body.data(), n, want);
    if (!ct_equal(want, body.data() + n, 16)) { dead = true; return false; }
    crypt(dir_in, seq_in, body.data(), n);
    ++seq_in;
    body.resize(n);
    payload = std::move(body);
    received += 8 + n + 16;
    return true;
}

} // namespace dpw
