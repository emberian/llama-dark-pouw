// GPU engine of the StreamReinsPIRe server (see stream-gpu.h).
#include "stream-gpu.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace dpw {

namespace {

using u128 = unsigned __int128;

struct buf_del {
    void operator()(stream_buf * b) const { stream_buf_free(b); }
};
using buf_ptr = std::unique_ptr<stream_buf, buf_del>;

bool ensure(stream_dev * d, buf_ptr & b, size_t & have, size_t bytes, std::string & err) {
    if (b && have >= bytes) return true;
    b.reset(stream_buf_new(d, bytes, err));
    have = b ? bytes : 0;
    return b != nullptr;
}

uint64_t mulm(uint64_t a, uint64_t b, uint64_t m) { return (uint64_t) ((u128) a * b % m); }
uint64_t powm(uint64_t b, uint64_t e, uint64_t m) {
    uint64_t r = 1;
    for (; e; e >>= 1, b = mulm(b, b, m)) if (e & 1) r = mulm(r, b, m);
    return r;
}

} // namespace

struct stream_gpu::tables {
    int n = 0, bits = 0;
    buf_ptr tab, aspec, s, o;
    size_t aspec_bytes = 0;
};

struct stream_gpu::packed {
    buf_ptr w;
    int64_t k = 0, n = 0;
    bool wide = false;
};

std::unique_ptr<stream_gpu> stream_gpu::open(gpu_ctx * ctx, std::string & err) {
    stream_dev * d = stream_dev_open(ctx, err);
    if (!d) return nullptr;
    std::unique_ptr<stream_gpu> g(new stream_gpu());
    g->dev = d;
    g->runs = std::max(1, stream_dev_block_runs(d));
    if (const char * v = getenv("DPW_STREAM_FAULT_RUNS")) g->fault_runs = atoi(v);
    return g;
}

stream_gpu::~stream_gpu() {
    rings.clear();
    stream_dev_close(dev);
}

stream_gpu::tables * stream_gpu::ring_tables(int n, std::string & err) {
    auto & slot = rings[n];
    if (slot) return slot.get();
    auto t = std::make_unique<tables>();
    t->n = n;
    while ((1 << t->bits) < n) ++t->bits;
    constexpr uint64_t P = ZC_Q_RLWE;
    const auto ntt = zc_ntt::for_degree(n);
    const uint64_t psi = ntt->root();
    std::vector<uint64_t> pows(2 * (size_t) n), tab;
    pows[0] = 1;
    for (int i = 1; i < 2 * n; ++i) pows[i] = mulm(pows[i - 1], psi, P);
    auto pair = [&](uint64_t w) {
        tab.push_back(w);
        tab.push_back((uint64_t) (((u128) w << 64) / P));
    };
    for (int i = 0; i < 2 * n; ++i) pair(pows[i]);
    const uint64_t n_inv = powm((uint64_t) n, P - 2, P);
    for (int i = 0; i < n; ++i) pair(mulm(n_inv, pows[(2 * n - i) % (2 * n)], P));
    int inv5 = 1;
    while (inv5 * 5 % (2 * n) != 1) inv5 += 2;
    for (int k = 0, h = 1; k < n / 2; ++k, h = (int) ((int64_t) h * inv5 % (2 * n))) tab.push_back((uint64_t) h);
    tab.push_back(powm((uint64_t) n, STREAM_Q - 2, STREAM_Q));
    t->tab.reset(stream_buf_new(dev, 8 * tab.size(), err));
    if (!t->tab || !stream_buf_write(t->tab.get(), tab.data(), 8 * tab.size(), err)) return nullptr;
    slot = std::move(t);
    return slot.get();
}

std::shared_ptr<stream_gpu::packed> stream_gpu::device_weight(const stream_weight & w, std::string & err) {
    if (w.dev && *w.dev) return std::static_pointer_cast<packed>(*w.dev);
    auto p = std::make_shared<packed>();
    p->k = w.k;
    p->n = w.n;
    p->wide = w.w16 != nullptr;
    const int per = p->wide ? 2 : 4, bits = 32 / per;
    const size_t kp = (size_t) ((w.k + per - 1) / per);
    std::vector<uint32_t> words(kp * (size_t) w.n, 0);
    parallel_for((int64_t) kp, [&](int64_t r) {
        for (int j = 0; j < per && r * per + j < w.k; ++j) {
            const int64_t kk = r * per + j;
            for (int64_t c = 0; c < w.n; ++c) words[(size_t) r * w.n + c] |= ((uint32_t) w.at(kk, c) & ((1u << bits) - 1)) << (bits * j);
        }
    });
    p->w.reset(stream_buf_new(dev, 4 * words.size(), err));
    if (!p->w || !stream_buf_write(p->w.get(), words.data(), 4 * words.size(), err)) return nullptr;
    if (w.dev) *w.dev = p;
    return p;
}

bool stream_gpu::chain_inputs(int n, const std::vector<uint64_t> & a_specs, const stream_weight & w, int jb, std::vector<uint64_t> out[2],
                              std::string & err) {
    if (!supports(n)) {
        err = "no stream kernel for this ring degree";
        return false;
    }
    tables * t = ring_tables(n, err);
    if (!t) return false;
    // the kernel wants the A spectra in natural slot order
    std::vector<uint64_t> nat(a_specs.size());
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < t->bits; ++b) r |= ((i >> b) & 1) << (t->bits - 1 - b);
        for (size_t base = 0; base < a_specs.size(); base += (size_t) n) nat[base + i] = a_specs[base + r];
    }
    const size_t words = (size_t) n * n;
    if (!ensure(dev, t->aspec, t->aspec_bytes, 8 * nat.size(), err) || !stream_buf_write(t->aspec.get(), nat.data(), 8 * nat.size(), err)) return false;
    if (!t->s) t->s.reset(stream_buf_new(dev, 8 * words, err));
    if (!t->o) t->o.reset(stream_buf_new(dev, 8 * words, err));
    if (!t->s || !t->o) return false;
    const auto pw = device_weight(w, err);
    if (!pw) return false;
    // the device repeats the block until two runs agree (runs); a run that differs from the one before is never returned
    std::vector<uint64_t> flat, previous;
    int attempt;
    for (attempt = 1;; ++attempt) {
        for (uint32_t limb = 0; limb < 2; ++limb) {
            const uint32_t col[4] = {(uint32_t) jb, (uint32_t) w.n, (uint32_t) w.k, limb | (pw->wide ? 2u : 0u)};
            const uint32_t none[4] = {0, 0, 0, 0}, rec[4] = {limb, 0, 0, 0};
            if (!stream_dispatch(dev, SK_COL, n, {t->tab.get(), t->s.get(), pw->w.get(), t->aspec.get()}, col, (uint32_t) n, 1, &kernel_ms, err) ||
                !stream_dispatch(dev, SK_DFT, n, {t->tab.get(), t->s.get()}, none, (uint32_t) n, 1, &kernel_ms, err) ||
                !stream_dispatch(dev, SK_OUT, n, {t->tab.get(), t->s.get(), t->o.get()}, rec, (uint32_t) n, 1, &kernel_ms, err)) {
                return false;
            }
        }
        flat.resize(words);
        if (!stream_buf_read(t->o.get(), flat.data(), 8 * words, err)) return false;
        if (attempt <= fault_runs) flat[(size_t) attempt * 4099 % words] ^= 1; // each wrong run in another word
        if (attempt >= runs && (runs == 1 || flat == previous)) break;
        if (attempt == 8) {
            err = "the device returned different results for 8 runs of one block";
            return false;
        }
        previous.swap(flat);
    }
    if (attempt > runs) ++recomputed;
    out[0].assign(flat.begin(), flat.begin() + words / 2);
    out[1].assign(flat.begin() + words / 2, flat.end());
    return true;
}

bool stream_gpu::scan(const stream_weight & w, const int64_t * b, size_t rows, std::vector<uint64_t> & out, std::string & err) {
    constexpr int MAX_PLANES = 7;
    constexpr size_t ROWS_PER_SUBMIT = 32;
    if (!w.w8 || (uint64_t) w.k * 128 * 127 >= (1ull << 31) || rows == 0) {
        err = "stream scan: unsupported weight";
        return false;
    }
    const size_t total = rows * (size_t) w.k, k4 = (size_t) ((w.k + 3) / 4);
    std::vector<int64_t> rem(b, b + total);
    int planes = 1;
    {
        uint64_t mag = 0;
        for (int64_t v : rem) mag = std::max<uint64_t>(mag, (uint64_t) std::llabs(v));
        if (mag > STREAM_Q / 2) {
            err = "stream scan: entry outside [-q/2, q/2]";
            return false;
        }
        while (planes < MAX_PLANES && mag >= (127ull << (8 * (planes - 1)))) ++planes;
    }
    std::vector<uint32_t> bp((size_t) planes * rows * k4, 0);
    for (int u = 0; u < planes; ++u) {
        for (size_t r = 0; r < rows; ++r) {
            for (int64_t kk = 0; kk < w.k; ++kk) {
                int64_t & x = rem[r * w.k + kk];
                const int64_t d = ((x + 128) & 255) - 128;
                bp[((size_t) u * rows + r) * k4 + kk / 4] |= ((uint32_t) d & 255u) << (8 * (kk % 4));
                x = (x - d) >> 8;
            }
        }
    }
    for (int64_t v : rem) GGML_ASSERT(v == 0);
    const auto pw = device_weight(w, err);
    if (!pw) return false;
    buf_ptr bin(stream_buf_new(dev, 4 * bp.size(), err)), y(stream_buf_new(dev, 8 * rows * (size_t) w.n, err));
    if (!bin || !y || !stream_buf_write(bin.get(), bp.data(), 4 * bp.size(), err)) return false;
    for (size_t r0 = 0; r0 < rows; r0 += ROWS_PER_SUBMIT) {
        const size_t cnt = std::min(ROWS_PER_SUBMIT, rows - r0);
        const uint32_t push[4] = {(uint32_t) rows, (uint32_t) k4, (uint32_t) w.n, (uint32_t) planes | (uint32_t) (r0 << 8)};
        if (!stream_dispatch(dev, SK_SCAN, 0, {pw->w.get(), bin.get(), y.get()}, push, (uint32_t) ((w.n + 63) / 64),
                             (uint32_t) ((cnt + 3) / 4), &kernel_ms, err)) {
            return false;
        }
    }
    out.resize(rows * (size_t) w.n);
    return stream_buf_read(y.get(), out.data(), 8 * out.size(), err);
}

} // namespace dpw
