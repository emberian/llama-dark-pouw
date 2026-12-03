// Dead-drop board and pickup (see dead-drop.h).
#include "dead-drop.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace dpw {

namespace {

constexpr uint64_t DD_LAYER = 1;
constexpr size_t DD_MAX_EPOCHS = 4;

void record_streams(const dd_epoch_desc & d, uint32_t slot, const dd_key & key, const uint8_t * nonce, const uint8_t * ct, size_t ct_len,
                    bytes & keystream, uint8_t tag[DD_TAG]) {
    auto base = [&](uint8_t domain, const char * label) {
        ts h(domain);
        h.absorb(key.data(), key.size()).absorb(label, strlen(label));
        h.absorb_u64(d.epoch).absorb_u32(d.record_bytes).absorb_u32(slot).absorb(nonce, DD_NONCE);
        return h;
    };
    field_stream st = base(ds::NOISE, "dark-pouw/drop/enc/v1").reader();
    keystream.resize(ct_len);
    for (auto & b : keystream) b = st.next_byte();
    if (ct) {
        ts h = base(ds::SEED, "dark-pouw/drop/mac/v1");
        h.absorb(ct, ct_len);
        const digest t = h.digest_out();
        memcpy(tag, t.data(), DD_TAG);
    }
}

} // namespace

bool dd_epoch_desc::valid() const {
    stream_layer lp;
    return slots >= 1 && slots <= DD_MAX_SLOTS && (record_bytes == 4096 || record_bytes == 16384) && params.valid() && layer(lp);
}

digest dd_epoch_desc::seed() const {
    ts h(ds::SEED);
    h.absorb("dark-pouw/drop/epoch/v1", 23).absorb_u64(epoch).absorb_u32(slots).absorb_u32(record_bytes);
    return h.digest_out();
}

bool dd_epoch_desc::layer(stream_layer & out) const {
    return stream_derive_one_hot(params, seed(), DD_LAYER, slots, cols(), DD_CHUNK_OFFSET, out);
}

void dd_epoch_desc::write(wire_out & o) const {
    o.u64(epoch);
    o.u32(slots);
    o.u32(record_bytes);
    o.u32((uint32_t) params.n);
    o.u32((uint32_t) params.z_bits);
    o.u32((uint32_t) params.ell);
    o.u8(params.production ? 1 : 0);
}

bool dd_epoch_desc::read(wire_in & in) {
    epoch = in.u64();
    slots = in.u32();
    record_bytes = in.u32();
    params.n = (int) in.u32();
    params.z_bits = (int) in.u32();
    params.ell = (int) in.u32();
    params.production = in.u8() != 0;
    return in.ok && valid();
}

bool dd_seal_record(const dd_epoch_desc & d, uint32_t slot, const dd_key & key, const bytes & payload, bytes & record) {
    if (payload.size() > d.payload_max()) return false;
    record.assign(d.record_bytes, 0);
    // the nonce is a hash of the content, so a key that seals two payloads for one slot still gets two keystreams
    ts h(ds::SEED);
    h.absorb(key.data(), key.size()).absorb("dark-pouw/drop/nonce/v1", 23).absorb_u64(d.epoch).absorb_u32(slot).absorb(payload.data(), payload.size());
    const digest nd = h.digest_out();
    memcpy(record.data(), nd.data(), DD_NONCE);
    bytes plain(d.record_bytes - DD_NONCE - DD_TAG, 0);
    const uint32_t len = (uint32_t) payload.size();
    memcpy(plain.data(), &len, 4);
    if (len) memcpy(plain.data() + 4, payload.data(), len);
    bytes ks;
    uint8_t tag[DD_TAG];
    record_streams(d, slot, key, record.data(), nullptr, plain.size(), ks, tag);
    uint8_t * ct = record.data() + DD_NONCE;
    for (size_t i = 0; i < plain.size(); ++i) ct[i] = plain[i] ^ ks[i];
    record_streams(d, slot, key, record.data(), ct, plain.size(), ks, tag);
    memcpy(record.data() + d.record_bytes - DD_TAG, tag, DD_TAG);
    return true;
}

bool dd_open_record(const dd_epoch_desc & d, uint32_t slot, const dd_key & key, const bytes & record, bytes & payload) {
    if (record.size() != d.record_bytes) return false;
    const uint8_t * ct = record.data() + DD_NONCE;
    const size_t n = d.record_bytes - DD_NONCE - DD_TAG;
    bytes ks;
    uint8_t tag[DD_TAG];
    record_streams(d, slot, key, record.data(), ct, n, ks, tag);
    uint8_t diff = 0;
    for (size_t i = 0; i < DD_TAG; ++i) diff |= tag[i] ^ record[d.record_bytes - DD_TAG + i];
    if (diff) return false;
    uint32_t len = 0;
    uint8_t * l = (uint8_t *) &len;
    for (size_t i = 0; i < 4; ++i) l[i] = ct[i] ^ ks[i];
    if (len > d.payload_max()) return false;
    payload.resize(len);
    for (size_t i = 0; i < len; ++i) payload[i] = ct[4 + i] ^ ks[4 + i];
    return true;
}

void dd_board_entries(const dd_epoch_desc & d, const bytes & raw, std::vector<int16_t> & out) {
    GGML_ASSERT(raw.size() == (size_t) d.slots * d.record_bytes);
    out.resize(raw.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (int16_t) ((int) (raw[2 * i] | (raw[2 * i + 1] << 8)) - DD_CHUNK_OFFSET);
}

void dd_scan(const int16_t * board, int64_t k, int64_t n, const int64_t * b, std::vector<uint64_t> & y) {
    constexpr int64_t SPAN = 256;
    y.assign((size_t) n, 0);
    parallel_for((n + SPAN - 1) / SPAN, [&](int64_t s) {
        const int64_t c0 = s * SPAN, cn = std::min(SPAN, n - c0);
        // two limbs of b: |lo| <= 2^26, |hi| <= 2^26, so K <= 2^14 products of either with an int16 stay below 2^56
        int64_t lo[SPAN] = {}, hi[SPAN] = {};
        for (int64_t kk = 0; kk < k; ++kk) {
            const int64_t bl = ((b[kk] + (1ll << 26)) & ((1ll << 27) - 1)) - (1ll << 26), bh = (b[kk] - bl) >> 27;
            const int16_t * row = board + kk * n + c0;
            for (int64_t c = 0; c < cn; ++c) {
                lo[c] += bl * row[c];
                hi[c] += bh * row[c];
            }
        }
        for (int64_t c = 0; c < cn; ++c) {
            __int128 v = ((__int128) hi[c] * (1 << 27) + lo[c]) % (__int128) STREAM_Q;
            if (v < 0) v += STREAM_Q;
            y[(size_t) (c0 + c)] = (uint64_t) v;
        }
    });
}

// ---------------------------------------------------------------- board holder

bool dead_drop_store::handle(uint32_t type, wire_in & in, wire_out & out, std::string & err, stream_block_engine * engine, bool fault) {
    if (type == MSG_DROP_OPEN) {
        dd_epoch_desc d;
        if (!d.read(in)) {
            err = "malformed dead-drop epoch";
        } else if (epochs.count(d.epoch)) {
            err = "dead-drop epoch exists";
        } else {
            while (epochs.size() >= DD_MAX_EPOCHS) epochs.erase(epochs.begin());
            auto e = std::make_unique<epoch>();
            e->desc = d;
            e->raw.assign((size_t) d.slots * d.record_bytes, 0);
            e->written.assign(d.slots, false);
            epochs.emplace(d.epoch, std::move(e));
        }
        return true;
    }
    if (type != MSG_DROP_PUT && type != MSG_DROP_SEAL && type != MSG_DROP_QUERY) return false;
    const auto it = epochs.find(in.u64());
    if (!in.ok || it == epochs.end()) {
        err = "unknown dead-drop epoch";
        return true;
    }
    epoch & e = *it->second;
    const dd_epoch_desc & d = e.desc;
    if (type == MSG_DROP_PUT) {
        const uint32_t slot = in.u32();
        if (!in.ok || slot >= d.slots || in.left != d.record_bytes) {
            err = "bad dead-drop record";
        } else if (e.sealed || e.written[slot]) {
            err = "dead-drop slot is taken or the epoch is sealed";
        } else {
            in.raw(e.raw.data() + (size_t) slot * d.record_bytes, d.record_bytes);
            e.written[slot] = true;
        }
        return true;
    }
    if (type == MSG_DROP_SEAL) {
        const double t0 = now_ms();
        if (!e.sealed) {
            dd_board_entries(d, e.raw, e.entries);
            stream_pack_stats st;
            stream_prepare(d.params, d.seed(), DD_LAYER, stream_weight(d.slots, d.cols(), e.entries.data()), e.prep, engine, &st);
            ts h(ds::LEAF);
            h.absorb("dark-pouw/drop/board/v1", 23).absorb_u64(d.epoch).absorb(e.raw.data(), e.raw.size());
            e.board_digest = h.digest_out();
            e.sealed = true;
            if (verbose) {
                fprintf(stderr, "dark-pouw drop: sealed epoch %llu (%u x %u B) in %.0f ms, %zu/%zu blocks on the GPU, query state %.0f MiB\n",
                        (unsigned long long) d.epoch, d.slots, d.record_bytes, now_ms() - t0, st.engine_blocks, st.blocks,
                        (double) e.prep.state_bytes() / 1048576.0);
            }
        }
        out.dig(e.board_digest);
        out.f64(now_ms() - t0);
        return true;
    }
    // query: one key, one encrypted unit vector
    const stream_params & p = d.params;
    std::vector<uint64_t> ksk((size_t) p.ell * p.n), b(d.slots);
    if (!e.sealed) {
        err = "dead-drop epoch is not sealed";
        return true;
    }
    if (!in.packed(ksk.data(), ksk.size(), STREAM_Q_BITS) || !in.packed(b.data(), b.size(), STREAM_Q_BITS) || in.left != 0) {
        err = "bad dead-drop query length";
        return true;
    }
    for (const auto * v : {&ksk, &b}) {
        for (uint64_t x : *v) {
            if (x >= STREAM_Q) {
                err = "dead-drop query out of range";
                return true;
            }
        }
    }
    std::vector<int64_t> bc(b.size());
    for (size_t i = 0; i < b.size(); ++i) bc[i] = b[i] > STREAM_Q / 2 ? (int64_t) b[i] - (int64_t) STREAM_Q : (int64_t) b[i];
    const double t0 = now_ms();
    std::vector<uint64_t> y, ans;
    dd_scan(e.entries.data(), d.slots, d.cols(), bc.data(), y);
    const double t1 = now_ms();
    stream_pack_prepared(e.prep, {ksk.data()}, ans);
    for (size_t c = 0; c < y.size(); ++c) ans[c] = (ans[c] + y[c]) % STREAM_Q;
    const double t2 = now_ms();
    if (fault) {
        ans[0] ^= 1;
        fprintf(stderr, "dark-pouw drop: injected a bit flip into b*\n");
    }
    if (verbose) fprintf(stderr, "dark-pouw drop: pickup answered in %.2f ms (scan %.2f, pack %.2f)\n", t2 - t0, t1 - t0, t2 - t1);
    out.f64(t1 - t0);
    out.f64(t2 - t1);
    out.packed(ans.data(), ans.size(), STREAM_Q_BITS);
    out.packed(e.prep.a1.data(), e.prep.a1.size(), STREAM_Q_BITS);
    out.packed(e.prep.a2.data(), e.prep.a2.size(), STREAM_Q_BITS);
    return true;
}

// ---------------------------------------------------------------- client

void dd_open(miner_link & link, const dd_epoch_desc & d) {
    wire_out o;
    d.write(o);
    link.call(MSG_DROP_OPEN, o.b);
}

void dd_put(miner_link & link, const dd_epoch_desc & d, uint32_t slot, const bytes & record) {
    wire_out o;
    o.u64(d.epoch);
    o.u32(slot);
    o.raw(record.data(), record.size());
    link.call(MSG_DROP_PUT, o.b);
}

digest dd_close(miner_link & link, const dd_epoch_desc & d, double * setup_ms) {
    wire_out o;
    o.u64(d.epoch);
    const bytes r = link.call(MSG_DROP_SEAL, o.b);
    wire_in in(r);
    const digest g = in.dig();
    const double ms = in.f64();
    GGML_ASSERT(in.ok && "dark-pouw drop: short seal reply");
    if (setup_ms) *setup_ms = ms;
    return g;
}

dd_pickup_report dd_pickup(const std::vector<miner_link *> & mirrors, const dd_epoch_desc & d, uint32_t slot, const dd_key & key,
                           const digest & entropy, const bytes * board, bytes & payload) {
    dd_pickup_report rep;
    stream_layer lp;
    if (!d.valid() || !d.layer(lp) || slot >= d.slots || mirrors.empty() || (!board && mirrors.size() < 2)) {
        rep.why = "a pickup without the board needs two mirrors";
        return rep;
    }
    const stream_params & p = d.params;
    const size_t width = (size_t) lp.blocks() * p.n;

    stream_sketch sk;
    std::vector<int16_t> entries;
    if (board) {
        dd_board_entries(d, *board, entries);
        sk.lp = lp;
        sk.lp.w_digest = stream_weight(d.slots, d.cols(), entries.data()).w_digest();
        std::vector<stream_sketch_job> jobs = {{stream_weight(d.slots, d.cols(), entries.data()), &sk}};
        // the probe key must be fresh and hidden from every mirror
        ts h(ds::SEED);
        h.absorb(entropy.data(), entropy.size()).absorb("dark-pouw/drop/probe/v1", 23);
        stream_sketch_build(h.digest_out(), jobs);
    }

    double t0 = now_ms();
    stream_session sess(p, lp.seed, 1, entropy);
    std::vector<int8_t> x(d.slots, 0);
    x[slot] = 1;
    std::vector<uint64_t> b;
    GGML_ASSERT(sess.encrypt(lp, x.data(), 1, b));
    wire_out q;
    q.u64(d.epoch);
    q.packed(sess.upload(0).data(), sess.upload(0).size(), STREAM_Q_BITS);
    q.packed(b.data(), b.size(), STREAM_Q_BITS);
    rep.query_bytes = q.b.size();
    rep.encrypt_ms = now_ms() - t0;

    t0 = now_ms();
    const size_t used = board ? 1 : mirrors.size();
    std::vector<std::vector<uint64_t>> answers(used);
    for (size_t i = 0; i < used; ++i) {
        const bytes r = mirrors[i]->call(MSG_DROP_QUERY, q.b);
        wire_in in(r);
        const double scan = in.f64(), pack = in.f64();
        if (i == 0) {
            rep.scan_ms = scan;
            rep.pack_ms = pack;
        }
        answers[i].resize(3 * width);
        for (int part = 0; part < 3; ++part) {
            if (!in.packed(answers[i].data() + part * width, width, STREAM_Q_BITS)) {
                rep.why = "truncated dead-drop answer";
                return rep;
            }
        }
        rep.answer_bytes = packed_bytes(width, STREAM_Q_BITS);
        rep.mask_bytes = 2 * packed_bytes(width, STREAM_Q_BITS);
    }
    rep.roundtrip_ms = now_ms() - t0;

    t0 = now_ms();
    stream_settled st;
    stream_sketch masks;
    const bool ok = board ? sess.verify(sk, b, 1, std::vector<uint64_t>(answers[0].begin(), answers[0].begin() + width), st)
                          : sess.agree(lp, answers, 1, masks, st);
    rep.check_ms = now_ms() - t0;
    rep.sk_reads = sess.sk_reads();
    if (!ok) {
        rep.why = board ? "the answer failed the board sketch" : "the mirrors disagree";
        return rep;
    }
    rep.accepted = true;

    t0 = now_ms();
    std::vector<int64_t> chunks;
    sess.decrypt(st, chunks);
    rep.sk_reads = sess.sk_reads();
    bytes record(d.record_bytes);
    for (size_t c = 0; c < chunks.size(); ++c) {
        const int64_t v = chunks[c] + DD_CHUNK_OFFSET;
        if (v < 0 || v > 0xffff) {
            rep.why = "the decrypted record is out of range";
            return rep;
        }
        record[2 * c] = (uint8_t) v;
        record[2 * c + 1] = (uint8_t) (v >> 8);
    }
    rep.opened = dd_open_record(d, slot, key, record, payload);
    if (!rep.opened) rep.why = "the record does not open under this key";
    rep.decrypt_ms = now_ms() - t0;
    return rep;
}

} // namespace dpw
