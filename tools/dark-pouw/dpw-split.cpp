// Split client <-> untrusted miner (see dpw-split.h).
#include "dpw-split.h"
#include "dead-drop.h"
#ifdef DPW_HAVE_GPU
#include "stream-gpu.h"
#endif
#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace dpw {

// ---------------------------------------------------------------- encoding

void wire_out::packed(const uint64_t * v, size_t n, int bits) {
    const size_t base = b.size();
    b.resize(base + packed_bytes(n, bits), 0);
    uint8_t * o = b.data() + base;
    const uint64_t mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
    unsigned __int128 acc = 0;
    int have = 0;
    for (size_t i = 0; i < n; ++i) {
        acc |= (unsigned __int128) (v[i] & mask) << have;
        have += bits;
        while (have >= 8) {
            *o++ = (uint8_t) acc;
            acc >>= 8;
            have -= 8;
        }
    }
    if (have > 0) *o = (uint8_t) acc;
}

bool wire_in::raw(void * out, size_t n) {
    if (!ok || n > left) {
        ok = false;
        return false;
    }
    if (n) memcpy(out, p, n);
    p += n;
    left -= n;
    return true;
}

std::string wire_in::str() {
    const uint32_t n = u32();
    if (!ok || n > left || n > 4096) {
        ok = false;
        return {};
    }
    std::string s((const char *) p, n);
    p += n;
    left -= n;
    return s;
}

bool wire_in::packed(uint64_t * out, size_t n, int bits) {
    const size_t nb = packed_bytes(n, bits);
    if (!ok || nb > left) {
        ok = false;
        return false;
    }
    const uint64_t mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
    const uint8_t * s = p;
    unsigned __int128 acc = 0;
    int have = 0;
    for (size_t i = 0; i < n; ++i) {
        while (have < bits) {
            acc |= (unsigned __int128) *s++ << have;
            have += 8;
        }
        out[i] = (uint64_t) acc & mask;
        acc >>= bits;
        have -= bits;
    }
    p += nb;
    left -= nb;
    return true;
}

void group_desc::write(wire_out & o) const {
    o.u8((uint8_t) scheme);
    o.u64(id);
    o.u32(L);
    o.dig(seed);
    o.u32(n);
    o.u32(d);
    o.u32(z_bits);
    o.u32(ell);
    o.u8(production ? 1 : 0);
    o.u32((uint32_t) layers.size());
    for (uint64_t l : layers) o.u64(l);
    o.u32((uint32_t) members.size());
    for (const auto & m : members) {
        o.str(m.name);
        o.u64((uint64_t) m.k);
        o.u64((uint64_t) m.n);
        o.u32(m.gain);
        for (const auto & dg : m.chunk_digests) o.dig(dg);
    }
}

bool group_desc::read(wire_in & in) {
    scheme = (split_scheme) in.u8();
    id = in.u64();
    L = in.u32();
    seed = in.dig();
    n = in.u32();
    d = in.u32();
    z_bits = in.u32();
    ell = in.u32();
    production = in.u8() != 0;
    const uint32_t nl = in.u32();
    if (!in.ok || nl < 1 || nl > 64) return false;
    layers.resize(nl);
    for (auto & l : layers) l = in.u64();
    const uint32_t nm = in.u32();
    if (!in.ok || nm < 1 || nm > 16) return false;
    members.resize(nm);
    for (auto & m : members) {
        m.name = in.str();
        m.k = (int64_t) in.u64();
        m.n = (int64_t) in.u64();
        m.gain = in.u32();
        m.chunk_digests.resize(nl);
        for (auto & dg : m.chunk_digests) dg = in.dig();
        if (!in.ok || m.k <= 0 || m.n <= 0 || m.k > (1 << 20) || m.n > (1 << 20) || m.k % R || m.gain < 1 || m.gain > 256) return false;
        // stream chunks are PTQ1_0 block ranges; zc chunks may cut a block (the miner then scans them on the CPU)
        if (m.k != members[0].k || m.k % nl || (scheme == split_scheme::stream && (m.k / nl) % R)) return false;
    }
    return in.ok && L >= 1 && L <= 127;
}

// ---------------------------------------------------------------- public weights

void tern_weight_from_ptq1(const uint8_t * blocks, int64_t k, int64_t n, int L, tern_weight & w) {
    w.k = k;
    w.n = n;
    w.blocks = blocks;
    if (L > 1) {
        tern_weight_set_scales(w, L);
        return;
    }
    const int64_t nb = k / R;
    w.q.assign((size_t) n * nb, 1);
    w.row_scale.assign((size_t) n, 0.0f);
    // pure ternary: mean |d| across all groups of the row, keeping sign in q[row, b]
    parallel_for(n, [&](int64_t r) {
        double sum = 0.0;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = ptq1_0_scale(w.blocks + (size_t) (r * nb + b) * PTQ1_BLOCK_BYTES);
            sum += std::fabs((double) d);
            w.q[(size_t) (r * nb + b)] = d < 0.0f ? (int8_t) -1 : (int8_t) 1;
        }
        w.row_scale[(size_t) r] = (float) (sum / (double) nb);
    });
}

std::vector<int8_t> tern_weight_kn(const tern_weight & w) {
    std::vector<int8_t> nt;
    tern_weight_decode_all(w, nt);
    std::vector<int8_t> full((size_t) (w.k * w.n));
    parallel_for(w.n, [&](int64_t c) {
        for (int64_t kk = 0; kk < w.k; ++kk) full[(size_t) kk * w.n + c] = nt[(size_t) c * w.k + kk];
    });
    return full;
}

void split_weight(const std::vector<int8_t> & full, int64_t k, int64_t n, int chunks, int gain, std::vector<zc_weight> & out) {
    const int64_t ck = k / chunks;
    out.assign((size_t) chunks, zc_weight{});
    const double inv = 1.0 / (double) gain;
    for (int c = 0; c < chunks; ++c) {
        zc_weight & z = out[(size_t) c];
        z.k = ck;
        z.n = n;
        z.w.assign(full.begin() + (size_t) c * ck * n, full.begin() + (size_t) (c + 1) * ck * n);
        if (gain > 1) {
            for (int8_t & v : z.w) v = (int8_t) std::lround((double) v * inv);
        }
    }
}

// ---------------------------------------------------------------- GPU scan

chunk_scan::chunk_scan(gpu_ctx * g_, const tern_weight & full, const zc_weight & chunk, int chunk_index, int gain) : g(g_), w(chunk) {
#ifdef DPW_HAVE_GPU
    if (!g || gain != 1 || chunk.k % R) return;
    const int64_t nb = full.k / R, cb = chunk.k / R, first = chunk_index * cb;
    std::vector<uint8_t> blocks((size_t) full.n * cb * PTQ1_BLOCK_BYTES);
    tern_weight part;
    part.k = chunk.k;
    part.n = full.n;
    if (!full.q.empty()) part.q.resize((size_t) full.n * cb);
    parallel_for(full.n, [&](int64_t r) {
        memcpy(blocks.data() + (size_t) r * cb * PTQ1_BLOCK_BYTES, full.blocks + (size_t) (r * nb + first) * PTQ1_BLOCK_BYTES,
               (size_t) cb * PTQ1_BLOCK_BYTES);
        if (!full.q.empty()) memcpy(part.q.data() + (size_t) r * cb, full.q.data() + (size_t) (r * nb + first), (size_t) cb);
    });
    part.blocks = blocks.data();
    gw = gpu_weight_upload(g, part); // copies
#else
    (void) full;
    (void) chunk_index;
    (void) gain;
#endif
}

chunk_scan::~chunk_scan() {
#ifdef DPW_HAVE_GPU
    if (gw) gpu_weight_free(gw);
#endif
}

bool chunk_scan::run(const int64_t * b, size_t rows, std::vector<__int128> & out, std::string & err) {
#ifdef DPW_HAVE_GPU
    if (gw) {
        constexpr int SHIFT = 7;
        constexpr size_t ROWS_PER_SUBMIT = 64;
        const size_t total = rows * (size_t) w.k;
        uint64_t mag = 0;
        for (size_t i = 0; i < total; ++i) mag = std::max<uint64_t>(mag, (uint64_t) std::llabs(b[i]));
        int limbs = 1;
        while (limbs < 9 && mag >= (63ull << (SHIFT * (limbs - 1)))) ++limbs;
        std::vector<int8_t> a((size_t) limbs * total);
        for (size_t i = 0; i < total; ++i) {
            int64_t v = b[i];
            for (int l = 0; l < limbs; ++l) {
                const int64_t d = ((v + 64) & 127) - 64;
                a[(size_t) l * total + i] = (int8_t) d;
                v = (v - d) >> SHIFT;
            }
            GGML_ASSERT(v == 0);
        }
        out.assign(rows * (size_t) w.n, 0);
        const size_t lrows = (size_t) limbs * rows;
        std::vector<int32_t> acc;
        for (size_t r0 = 0; r0 < lrows; r0 += ROWS_PER_SUBMIT) {
            const size_t cnt = std::min(ROWS_PER_SUBMIT, lrows - r0);
            double ms = 0;
            if (!gpu_int8_gemm(g, gw, a.data() + r0 * w.k, (int64_t) cnt, acc, &ms, err)) return false;
            gpu_ms += ms;
            for (size_t r = 0; r < cnt; ++r) {
                const size_t limb = (r0 + r) / rows, row = (r0 + r) % rows;
                for (int64_t c = 0; c < w.n; ++c) out[row * w.n + c] += (__int128) acc[r * w.n + c] * ((__int128) 1 << (SHIFT * limb));
            }
        }
        if (!checked) {
            std::vector<__int128> ref;
            exact_scan_cpu(b, 1, w, ref);
            if (!std::equal(ref.begin(), ref.end(), out.begin())) {
                err = "GPU scan differs from the CPU product";
                return false;
            }
            checked = true;
        }
        return true;
    }
#endif
    (void) err;
    exact_scan_cpu(b, rows, w, out);
    return true;
}

// ---------------------------------------------------------------- miner

namespace {

struct miner_member {
    tern_weight tw;
    std::vector<zc_weight> w;                       // per chunk
    std::vector<std::unique_ptr<chunk_scan>> scan;  // per chunk
    std::deque<std::shared_ptr<void>> dev, scan_dev; // stream: per chunk, the device copies of the two engines
    std::deque<zc_hint> hints;                      // zc: per chunk
#ifdef DPW_HAVE_GPU
    gpu_weight * gw = nullptr;                      // lpn
#endif
};

struct miner_group {
    group_desc desc;
    std::deque<miner_member> members;
};

// H' vec(ksk) of one (session, group); out[member * chunks + chunk]
struct pack_state {
    bool done = false;
    double ms = 0;
    std::vector<stream_pack_job> jobs;
    size_t batched = 0; // sessions packed in the same pass
};

struct miner_session {
    uint64_t sid = 0;
    stream_params p;
    digest seed{};
    size_t rows = 0;
    std::vector<std::vector<uint64_t>> keys;
    std::map<uint64_t, pack_state> packs;
};

} // namespace

struct miner_service::impl {
    gpu_ctx * g = nullptr;
    std::string backend;
    weight_provider provider;
    miner_options opt;
    std::map<uint64_t, std::unique_ptr<miner_group>> groups;
    std::vector<uint64_t> order; // stream groups in first-seen order: the prestage order
    std::deque<std::shared_ptr<miner_session>> sessions;
    int64_t queries = 0;

    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::thread packer;
    bool stop = false;
    std::shared_ptr<miner_session> want_s;
    uint64_t want_g = 0;
    // one engine per thread: the packer and the query path
    std::unique_ptr<stream_block_engine> pack_engine, scan_engine;
    bool engines_tried = false;
    int64_t cached_bytes = 0;

    ~impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (packer.joinable()) packer.join();
        // device copies go before the engines that own their devices
        for (auto & kv : groups) {
            for (auto & m : kv.second->members) {
                m.dev.clear();
                m.scan_dev.clear();
            }
        }
#ifdef DPW_HAVE_GPU
        for (auto & kv : groups) {
            for (auto & m : kv.second->members) {
                if (m.gw) gpu_weight_free(m.gw);
            }
        }
#endif
    }

    // under mu: the next (session, group) to pack, the awaited one first
    bool next_pack(std::shared_ptr<miner_session> & s, uint64_t & gid) {
        if (want_s && !want_s->packs[want_g].done) {
            s = want_s;
            gid = want_g;
            return true;
        }
        if (!opt.prestage) return false;
        for (auto & ss : sessions) {
            for (uint64_t id : order) {
                const miner_group & gr = *groups.at(id);
                if (gr.desc.stream() == ss->p && gr.desc.seed == ss->seed && !ss->packs[id].done) {
                    s = ss;
                    gid = id;
                    return true;
                }
            }
        }
        return false;
    }

    void open_engines() {
        if (engines_tried) return;
        engines_tried = true;
#ifdef DPW_HAVE_GPU
        if (!g || !opt.stream_gpu) return;
        std::string err;
        pack_engine = stream_gpu::open(g, err);
        if (pack_engine) scan_engine = stream_gpu::open(g, err);
        if (!pack_engine || !scan_engine) fprintf(stderr, "dark-pouw miner: stream kernels unavailable, packing on the CPU: %s\n", err.c_str());
#endif
    }

    // the packer's engine when no packer thread runs, else the query path's
    stream_block_engine * pack_engine_idle() { return packer.joinable() ? scan_engine.get() : pack_engine.get(); }

    void pack_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            std::shared_ptr<miner_session> first;
            uint64_t gid = 0;
            cv.wait(lk, [&] { return stop || next_pack(first, gid); });
            if (stop) return;
            miner_group * gr = groups.at(gid).get();
            // every session that waits for this group joins: the block work depends on the public weights alone
            std::vector<std::shared_ptr<miner_session>> batch = {first};
            size_t rows = first->rows;
            for (auto & ss : sessions) {
                if (ss != first && ss->p == first->p && ss->seed == first->seed && !ss->packs[gid].done &&
                    rows + ss->rows <= (size_t) std::max(opt.pack_batch_rows, 0)) {
                    batch.push_back(ss);
                    rows += ss->rows;
                }
            }
            std::vector<stream_pack_job> jobs;
            for (auto & m : gr->members) {
                for (int c = 0; c < gr->desc.chunks(); ++c) {
                    stream_weight w(&m.w[c]);
                    w.dev = m.dev.empty() ? nullptr : &m.dev[c];
                    jobs.push_back({gr->desc.layers[c], w, {}});
                }
            }
            std::vector<const uint64_t *> keys;
            for (const auto & s : batch) {
                for (const auto & k : s->keys) keys.push_back(k.data());
            }
            lk.unlock();
            const double t0 = now_ms();
            stream_pack_stats st;
            stream_pack(first->p, first->seed, keys, jobs, pack_engine.get(), &st);
            const double ms = now_ms() - t0;
            if (opt.verbose) {
                fprintf(stderr, "dark-pouw miner: packed %zu blocks for %zu sessions (%zu rows) in %.0f ms (%zu blocks on the GPU, %.0f ms)\n",
                        st.blocks, batch.size(), rows, ms, st.engine_blocks, st.engine_ms);
            }
            lk.lock();
            size_t r0 = 0;
            for (const auto & s : batch) {
                pack_state & ps = s->packs[gid];
                ps.jobs.clear();
                for (const auto & j : jobs) {
                    const size_t width = (size_t) s->p.blocks(j.w.n) * s->p.n;
                    stream_pack_job part{j.layer, j.w, {}};
                    part.out.assign(j.out.begin() + r0 * width, j.out.begin() + (r0 + s->rows) * width);
                    ps.jobs.push_back(std::move(part));
                }
                ps.ms = ms;
                ps.batched = batch.size();
                ps.done = true;
                r0 += s->rows;
            }
            done_cv.notify_all();
        }
    }

    std::string do_register(wire_in & in) {
        group_desc d;
        if (!d.read(in)) return "malformed registration";
        const char * name = d.scheme == split_scheme::stream ? "stream" : d.scheme == split_scheme::zc ? "zc" : "lpn";
        if (opt.mode != "any" && opt.mode != name) return std::string("this miner runs --mode ") + opt.mode + ", refused " + name;
        if (d.scheme == split_scheme::stream && !d.stream().valid()) return "bad stream parameters";
        if (d.scheme == split_scheme::zc && (d.d < 8 || d.d % 8 || d.d > 8192 || d.n < 16 || d.n > ZC_RING_N_MAX || (d.n & (d.n - 1)))) return "bad zc parameters";
        if (d.scheme == split_scheme::lpn && (d.chunks() != 1 || d.members.size() != 1)) return "bad lpn group";
        {
            std::lock_guard<std::mutex> lk(mu);
            if (groups.count(d.id)) return "group already registered";
        }
        auto gr = std::make_unique<miner_group>();
        gr->desc = d;
        for (const auto & md : d.members) {
            const uint8_t * blocks = provider(md.name, md.k, md.n);
            if (!blocks) return "unknown public weight or shape mismatch: " + md.name;
            miner_member & m = gr->members.emplace_back();
            tern_weight_from_ptq1(blocks, md.k, md.n, (int) d.L, m.tw);
            if (d.scheme == split_scheme::lpn) {
                if (register_weight_ptq1(m.tw).root != md.chunk_digests[0]) return "weight digest mismatch (the miner holds another model): " + md.name;
#ifdef DPW_HAVE_GPU
                if (g) {
                    m.gw = gpu_weight_upload(g, m.tw);
                    if (!m.gw) return "GPU weight upload failed";
                }
#endif
                continue;
            }
            split_weight(tern_weight_kn(m.tw), md.k, md.n, d.chunks(), (int) md.gain, m.w);
            if (d.scheme == split_scheme::stream && cached_bytes + md.k * md.n <= (int64_t) opt.weight_cache_mb << 20) {
                cached_bytes += md.k * md.n;
                m.dev.resize(d.chunks());
                m.scan_dev.resize(d.chunks());
            }
            for (int c = 0; c < d.chunks(); ++c) {
                if (m.w[c].w_digest() != md.chunk_digests[c]) return "weight digest mismatch (the miner holds another model): " + md.name;
                m.scan.push_back(std::make_unique<chunk_scan>(g, m.tw, m.w[c], c, (int) md.gain));
                if (d.scheme == split_scheme::zc) {
                    m.hints.emplace_back();
                    if (!zc_hint_setup(d.zc(), d.seed, d.layers[c], m.w[c], m.hints.back())) return "zc hint setup refused: " + md.name;
                    m.hints.back().set_expand_budget((size_t) opt.zc_expand_mb * 1024ull * 1024ull);
                }
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        groups.emplace(d.id, std::move(gr));
        if (d.scheme == split_scheme::stream) order.push_back(d.id);
        cv.notify_all();
        return {};
    }

    std::string do_session(wire_in & in) {
        auto s = std::make_shared<miner_session>();
        s->sid = in.u64();
        const uint32_t n = in.u32(), z = in.u32(), ell = in.u32();
        const bool prod = in.u8() != 0;
        s->p = {(int) n, (int) z, (int) ell, prod};
        s->seed = in.dig();
        s->rows = in.u32();
        if (!in.ok || !s->p.valid() || s->rows < 1 || s->rows > 4096) return "malformed session";
        s->keys.resize(s->rows);
        for (auto & k : s->keys) {
            k.resize((size_t) ell * n);
            if (!in.packed(k.data(), k.size(), STREAM_Q_BITS)) return "truncated session keys";
            for (uint64_t v : k) {
                if (v >= STREAM_Q) return "session key out of range";
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        open_engines();
        sessions.push_back(std::move(s));
        while (sessions.size() > 32) sessions.pop_front();
        if (!packer.joinable()) packer = std::thread([this] { pack_loop(); });
        cv.notify_all();
        return {};
    }

    bool take_fault() { return ++queries == opt.fault_call; }

    std::string do_stream_query(wire_in & in, wire_out & out) {
        const uint64_t sid = in.u64(), gid = in.u64();
        const size_t rows = in.u32();
        std::shared_ptr<miner_session> s;
        miner_group * gr = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto & ss : sessions) {
                if (ss->sid == sid) s = ss;
            }
            const auto it = groups.find(gid);
            if (it != groups.end()) gr = it->second.get();
        }
        if (!in.ok || !s || !gr || gr->desc.scheme != split_scheme::stream || !(gr->desc.stream() == s->p) || gr->desc.seed != s->seed ||
            rows < 1 || rows > s->rows) return "unknown stream session or group";
        const int chunks = gr->desc.chunks(), n = s->p.n;
        const int64_t ck = gr->desc.members[0].k / chunks;
        std::vector<std::vector<int64_t>> b((size_t) chunks);
        std::vector<uint64_t> tmp(rows * (size_t) ck);
        for (auto & bc : b) {
            if (!in.packed(tmp.data(), tmp.size(), STREAM_Q_BITS)) return "truncated query";
            bc.resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) {
                if (tmp[i] >= STREAM_Q) return "query out of range";
                bc[i] = tmp[i] > STREAM_Q / 2 ? (int64_t) tmp[i] - (int64_t) STREAM_Q : (int64_t) tmp[i];
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            want_s = s;
            want_g = gid;
            cv.notify_all();
        }
        const double t0 = now_ms();
        std::vector<std::vector<__int128>> y(gr->members.size() * (size_t) chunks);
        std::string err;
        for (size_t i = 0; i < gr->members.size(); ++i) {
            for (int c = 0; c < chunks; ++c) {
                chunk_scan & scan = *gr->members[i].scan[c];
#ifdef DPW_HAVE_GPU
                // chunks the PTQ1_0 kernel cannot hold (a gain, or a cut block) go through the int8 stream scan
                if (!scan.on_gpu() && scan_engine) {
                    std::vector<uint64_t> yq;
                    stream_gpu & sg = static_cast<stream_gpu &>(*scan_engine);
                    miner_member & m = gr->members[i];
                    stream_weight w(&m.w[c]);
                    w.dev = m.scan_dev.empty() ? nullptr : &m.scan_dev[c];
                    if (!sg.scan(w, b[c].data(), rows, yq, err)) return err;
                    y[i * chunks + c].assign(yq.begin(), yq.end());
                    continue;
                }
#endif
                if (!scan.run(b[c].data(), rows, y[i * chunks + c], err)) return err;
            }
        }
        const double t1 = now_ms();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return s->packs[gid].done; });
        const double t2 = now_ms();
        want_s.reset();
        pack_state & ps = s->packs[gid];
        if (ps.jobs.empty()) return "a (session, group) pair is queried once";
        const bool fault = take_fault();
        out.f64(t1 - t0);
        out.f64(t2 - t1);
        out.f64(ps.ms);
        for (size_t u = 0; u < ps.jobs.size(); ++u) {
            const stream_weight & w = ps.jobs[u].w;
            const size_t blocks = (size_t) s->p.blocks(w.n);
            std::vector<uint64_t> bs(rows * blocks * n);
            for (size_t t = 0; t < rows; ++t) {
                for (size_t i = 0; i < blocks * n; ++i) {
                    uint64_t v = ps.jobs[u].out[t * blocks * n + i];
                    if (i < (size_t) w.n) {
                        __int128 r = y[u][t * w.n + i] % (__int128) STREAM_Q;
                        if (r < 0) r += STREAM_Q;
                        v = (v + (uint64_t) r) % STREAM_Q;
                    }
                    bs[t * blocks * n + i] = v;
                }
            }
            if (fault && u == 0) {
                bs[0] ^= 1;
                fprintf(stderr, "dark-pouw miner: injected a bit flip into b* of query %lld\n", (long long) queries);
            }
            out.packed(bs.data(), bs.size(), STREAM_Q_BITS);
        }
        // the answer for these rows is spent: a (row, layer) pair is queried once
        std::vector<stream_pack_job>().swap(ps.jobs);
        return {};
    }

    std::string do_zc_query(wire_in & in, wire_out & out) {
        const uint64_t gid = in.u64();
        const size_t rows = in.u32();
        const auto it = groups.find(gid);
        if (!in.ok || it == groups.end() || it->second->desc.scheme != split_scheme::zc || rows < 1 || rows > 4096) return "unknown zc group";
        miner_group & gr = *it->second;
        const zc_params p = gr.desc.zc();
        const int chunks = gr.desc.chunks();
        const int64_t ck = gr.desc.members[0].k / chunks;
        std::vector<zc_query> q((size_t) chunks);
        for (int c = 0; c < chunks; ++c) {
            q[c].layer = gr.desc.layers[c];
            q[c].rows = rows;
            q[c].k = ck;
            if (packed_bytes(rows * ck, 40) > in.left) return "truncated query";
            q[c].b.resize(rows * (size_t) ck);
            if (!in.packed(q[c].b.data(), q[c].b.size(), 40)) return "truncated query";
        }
        const size_t up_len = rows * (size_t) p.ct_per_row() * p.ring_n;
        if (packed_bytes(up_len, 61) > in.left) return "truncated upload";
        std::vector<uint64_t> upload(up_len);
        if (!in.packed(upload.data(), upload.size(), 61)) return "truncated upload";
        const double t0 = now_ms();
        std::vector<zc_response> resp(gr.members.size() * (size_t) chunks);
        for (size_t i = 0; i < gr.members.size(); ++i) {
            for (int c = 0; c < chunks; ++c) {
                miner_member & m = gr.members[i];
                std::string err;
                const exact_scan_fn scan = [&](const int64_t * b, size_t r, std::vector<__int128> & o) { return m.scan[c]->run(b, r, o, err); };
                if (!zc_respond(m.hints[c], m.w[c], q[c], upload.data(), upload.size(), resp[i * chunks + c], &scan)) {
                    return "zc response refused " + err;
                }
            }
        }
        if (take_fault()) {
            resp[0].b_star[0] ^= 1;
            fprintf(stderr, "dark-pouw miner: injected a bit flip into b* of query %lld\n", (long long) queries);
        }
        out.f64(now_ms() - t0);
        for (const auto & r : resp) {
            std::vector<uint64_t> y(r.y5.begin(), r.y5.end()), z(r.z.size());
            for (size_t i = 0; i < z.size(); ++i) z[i] = (uint32_t) r.z[i];
            out.packed(y.data(), y.size(), 40);
            out.packed(z.data(), z.size(), 32);
            out.packed(r.b_star.data(), r.b_star.size(), 61);
        }
        return {};
    }

    std::string do_lpn_query(wire_in & in, wire_out & out) {
        const uint64_t gid = in.u64();
        header h;
        h.sigma = in.dig();
        h.eta = in.u64();
        h.root = in.dig();
        const int64_t rows = (int64_t) in.u64(), mrows = (int64_t) in.u64();
        const uint64_t target = in.u64();
        const auto it = groups.find(gid);
        if (!in.ok || it == groups.end() || it->second->desc.scheme != split_scheme::lpn) return "unknown lpn weight";
        miner_member & m = it->second->members[0];
        if (rows < 1 || mrows < rows || mrows > 8192 || !lpn_shape(mrows, m.tw.k, m.tw.n)) return "bad lpn shape";
        lpn_job job{mrows, m.tw.k, m.tw.n, {}, {}};
        if ((size_t) (mrows * m.tw.k) * 4 != in.left) return "bad lpn operand length";
        job.a.resize((size_t) (mrows * m.tw.k));
        in.raw(job.a.data(), job.a.size() * 4);
        for (uint32_t v : job.a) {
            if (v >= M31) return "lpn operand out of range";
        }
        gpu_weight * gw = nullptr;
#ifdef DPW_HAVE_GPU
        gw = m.gw;
#endif
        const double t0 = now_ms();
        lpn_result res;
        try {
            const lpn_operands op = lpn_prepare(job, h, gw ? g : nullptr);
            res = lpn_solve(job, h, m.tw, op, rows, target, gw ? g : nullptr, gw);
        } catch (const std::exception & e) {
            return std::string("lpn solve failed: ") + e.what();
        }
        if (take_fault()) {
            res.y[0] ^= 1;
            fprintf(stderr, "dark-pouw miner: injected a bit flip into Y of query %lld\n", (long long) queries);
        }
        out.f64(now_ms() - t0);
        out.f64(res.kernel_ms);
        out.f64(res.denoise_ms);
        out.u64(res.stats.subtiles);
        out.u64(res.stats.best);
        out.u64(res.stats.winners);
        const uint32_t at[5] = {res.stats.bi, res.stats.bl, res.stats.bj, res.stats.su, res.stats.sv};
        out.raw(at, sizeof(at));
        out.u64(res.y.size());
        out.raw(res.y.data(), res.y.size() * 4);
        return {};
    }
};

miner_service::miner_service(gpu_ctx * g, const std::string & backend, weight_provider provider, const miner_options & opt) : m(new impl()) {
    m->g = g;
    m->backend = backend;
    m->provider = std::move(provider);
    m->opt = opt;
}

miner_service::~miner_service() = default;

bool miner_service::handle(uint32_t type, const bytes & payload, uint32_t & reply_type, bytes & reply) {
    wire_in in(payload);
    wire_out out;
    std::string err;
    switch (type) {
        case MSG_HELLO:
            if (in.u32() != WIRE_VERSION) err = "wire version mismatch";
            out.str(m->backend);
            break;
        case MSG_REGISTER: {
            const double t0 = now_ms();
            err = m->do_register(in);
            out.f64(now_ms() - t0);
            if (m->opt.verbose && err.empty()) fprintf(stderr, "dark-pouw miner: registered a group in %.0f ms\n", now_ms() - t0);
            break;
        }
        case MSG_SESSION:
            err = m->do_session(in);
            if (err.empty()) return false;
            // a refused session has no reply of its own: its first query reports it
            fprintf(stderr, "dark-pouw miner: %s\n", err.c_str());
            return false;
        case MSG_STREAM_QUERY: err = m->do_stream_query(in, out); break;
        case MSG_ZC_QUERY: err = m->do_zc_query(in, out); break;
        case MSG_LPN_QUERY: err = m->do_lpn_query(in, out); break;
        case MSG_DROP_OPEN:
        case MSG_DROP_PUT:
        case MSG_DROP_SEAL:
        case MSG_DROP_QUERY:
            if (!m->opt.drop) {
                err = "this miner has no dead-drop board (--dead-drop)";
                break;
            }
            m->open_engines();
            m->opt.drop->handle(type, in, out, err, m->pack_engine_idle(), type == MSG_DROP_QUERY && m->take_fault());
            break;
        default: err = "unknown message"; break;
    }
    if (!err.empty()) {
        wire_out e;
        e.str(err);
        reply_type = MSG_ERROR;
        reply = std::move(e.b);
        return true;
    }
    reply_type = MSG_OK;
    reply = std::move(out.b);
    return true;
}

// ---------------------------------------------------------------- transport

namespace {

constexpr size_t FRAME_HEAD = 16;

bool write_all(int fd, const void * p, size_t n) {
    const uint8_t * q = (const uint8_t *) p;
    while (n) {
#ifdef MSG_NOSIGNAL
        const ssize_t w = ::send(fd, q, n, MSG_NOSIGNAL);
#else
        const ssize_t w = ::send(fd, q, n, 0);
#endif
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        q += w;
        n -= (size_t) w;
    }
    return true;
}
bool read_all(int fd, void * p, size_t n) {
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const ssize_t r = ::recv(fd, q, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        q += r;
        n -= (size_t) r;
    }
    return true;
}

[[noreturn]] void refuse(const bytes & reply) {
    wire_in in(reply);
    const std::string msg = in.str();
    GGML_ABORT("dark-pouw: the miner refused: %s", msg.c_str());
}

class local_link : public miner_link {
  public:
    explicit local_link(std::unique_ptr<miner_service> s) : svc(std::move(s)) {}
    void post(uint32_t type, const bytes & payload) override {
        uint32_t rt = 0;
        bytes r;
        sent += FRAME_HEAD + payload.size();
        svc->handle(type, payload, rt, r);
    }
    bytes call(uint32_t type, const bytes & payload) override {
        uint32_t rt = 0;
        bytes r;
        sent += FRAME_HEAD + payload.size();
        GGML_ASSERT(svc->handle(type, payload, rt, r));
        received += FRAME_HEAD + r.size();
        if (rt != MSG_OK) refuse(r);
        return r;
    }

  private:
    std::unique_ptr<miner_service> svc;
};

class tcp_link : public miner_link {
  public:
    explicit tcp_link(int fd_) : fd(fd_) {}
    ~tcp_link() override { ::close(fd); }
    void post(uint32_t type, const bytes & payload) override {
        if (!wire_send(fd, type, payload)) GGML_ABORT("dark-pouw: lost the connection to the worker (send)");
        sent += FRAME_HEAD + payload.size();
    }
    bytes call(uint32_t type, const bytes & payload) override {
        post(type, payload);
        uint32_t rt = 0;
        bytes r;
        if (!wire_recv(fd, rt, r)) GGML_ABORT("dark-pouw: lost the connection to the worker (receive)");
        received += FRAME_HEAD + r.size();
        if (rt != MSG_OK) refuse(r);
        return r;
    }

  private:
    int fd;
};

} // namespace

bool wire_send(int fd, uint32_t type, const bytes & payload) {
    uint8_t h[FRAME_HEAD];
    const uint64_t n = payload.size();
    memcpy(h, &WIRE_MAGIC, 4);
    memcpy(h + 4, &type, 4);
    memcpy(h + 8, &n, 8);
    if (n <= 1 << 16) {
        // small frames leave in one segment
        bytes f(h, h + FRAME_HEAD);
        f.insert(f.end(), payload.begin(), payload.end());
        return write_all(fd, f.data(), f.size());
    }
    return write_all(fd, h, FRAME_HEAD) && write_all(fd, payload.data(), payload.size());
}

bool wire_recv(int fd, uint32_t & type, bytes & payload) {
    uint8_t h[FRAME_HEAD];
    if (!read_all(fd, h, FRAME_HEAD)) return false;
    uint32_t magic = 0;
    uint64_t n = 0;
    memcpy(&magic, h, 4);
    memcpy(&type, h + 4, 4);
    memcpy(&n, h + 8, 8);
    if (magic != WIRE_MAGIC || n > WIRE_MAX_FRAME) return false;
    payload.clear();
    // grow with the data so that a forged length alone allocates little
    while (payload.size() < n) {
        const size_t at = payload.size(), step = (size_t) std::min<uint64_t>(n - at, 1ull << 24);
        payload.resize(at + step);
        if (!read_all(fd, payload.data() + at, step)) return false;
    }
    return true;
}

void wire_tune_socket(int fd) {
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

std::unique_ptr<miner_link> make_local_link(std::unique_ptr<miner_service> service) {
    return std::make_unique<local_link>(std::move(service));
}

std::unique_ptr<miner_link> make_tcp_link(const std::string & host_port) {
    const size_t colon = host_port.rfind(':');
    if (colon == std::string::npos) GGML_ABORT("dark-pouw: DPW_WORKER_ENDPOINT=%s must be host:port", host_port.c_str());
    const std::string host = host_port.substr(0, colon), port = host_port.substr(colon + 1);
    addrinfo hints{}, * res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) GGML_ABORT("dark-pouw: cannot resolve %s", host_port.c_str());
    int fd = -1;
    for (addrinfo * a = res; a && fd < 0; a = a->ai_next) {
        fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd >= 0 && ::connect(fd, a->ai_addr, a->ai_addrlen) != 0) {
            ::close(fd);
            fd = -1;
        }
    }
    freeaddrinfo(res);
    if (fd < 0) GGML_ABORT("dark-pouw: cannot connect to the worker at %s (%s)", host_port.c_str(), strerror(errno));
    wire_tune_socket(fd);
    return std::make_unique<tcp_link>(fd);
}

} // namespace dpw
