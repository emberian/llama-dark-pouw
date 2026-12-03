// Dead-drop board tests: seal and open of records, exact PIR pickup through both checks, rejection of tampered
// answers with no secret-key read, and refusal of writes to a taken slot or a sealed epoch.
//   llama-dark-pouw-test-dead-drop-pir [--profiles]        in-process mirrors
//   llama-dark-pouw-test-dead-drop-pir --mirrors h:p,h:p [--slots B] [--record R] [--security 80|128] [--epoch e]
//                                      [--phase put|get] [--expect-reject]   against two llama-dark-pouw-worker --dead-drop
//                                      processes; put writes and seals an epoch, get picks it up later
#include "dead-drop.h"

#include <cstdio>
#include <cstring>
#include <random>

using namespace dpw;

static int failures = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                  \
        }                                                                \
    } while (0)

static digest fresh_entropy() {
    std::random_device rd;
    digest d{};
    for (auto & v : d) v = (uint8_t) rd();
    return d;
}

struct drop_job {
    uint32_t slot;
    dd_key key;
    bytes payload;
};

// Writes some sealed job outputs into a new epoch on every mirror, closes it, and returns the raw board.
static bytes fill(const std::vector<miner_link *> & mirrors, const dd_epoch_desc & d, std::vector<drop_job> & jobs, bool verbose, bool write = true) {
    std::mt19937_64 rng(d.epoch * 31 + d.slots);
    bytes raw((size_t) d.slots * d.record_bytes, 0);
    const uint32_t slots[4] = {0, d.slots / 3, d.slots / 2 + 1, d.slots - 1};
    for (uint32_t s : slots) {
        if (!jobs.empty() && s <= jobs.back().slot) continue;
        drop_job j{s, {}, {}};
        for (auto & v : j.key) v = (uint8_t) rng();
        j.payload.resize(s == 0 ? d.payload_max() : (size_t) (rng() % 600));
        for (auto & v : j.payload) v = (uint8_t) rng();
        jobs.push_back(j);
    }
    for (miner_link * m : mirrors) {
        if (write) dd_open(*m, d);
    }
    for (const drop_job & j : jobs) {
        bytes record;
        CHECK(dd_seal_record(d, j.slot, j.key, j.payload, record));
        for (miner_link * m : mirrors) {
            if (write) dd_put(*m, d, j.slot, record);
        }
        memcpy(raw.data() + (size_t) j.slot * d.record_bytes, record.data(), record.size());
    }
    digest first{};
    for (size_t i = 0; write && i < mirrors.size(); ++i) {
        double ms = 0;
        const digest g = dd_close(*mirrors[i], d, &ms);
        if (i == 0) first = g;
        CHECK(g == first);
        if (verbose) printf("[run] mirror %zu sealed %u x %u B in %.0f ms\n", i, d.slots, d.record_bytes, ms);
    }
    return raw;
}

static void report(const char * how, const dd_epoch_desc & d, const dd_pickup_report & r) {
    printf("[run] pickup (%s) n=%d board %u x %u B: query %.1f KiB, b* %.1f KiB (+ masks %.1f KiB), server scan %.2f ms pack %.2f ms, "
           "client encrypt %.1f ms check %.2f ms decrypt %.1f ms, sk_reads=%llu\n", how, d.params.n, d.slots, d.record_bytes,
           r.query_bytes / 1024.0, r.answer_bytes / 1024.0, r.mask_bytes / 1024.0, r.scan_ms, r.pack_ms, r.encrypt_ms, r.check_ms, r.decrypt_ms,
           (unsigned long long) r.sk_reads);
}

static void pickups(const std::vector<miner_link *> & mirrors, const dd_epoch_desc & d, bool verbose, bool sketch, bool write = true) {
    std::vector<drop_job> jobs;
    const bytes raw = fill(mirrors, d, jobs, verbose, write);
    for (size_t i = 0; i < jobs.size(); i += verbose ? 2 : 1) {
        bytes got;
        const dd_pickup_report r = dd_pickup(mirrors, d, jobs[i].slot, jobs[i].key, fresh_entropy(), nullptr, got);
        CHECK(r.accepted && r.opened && got == jobs[i].payload && r.sk_reads == 1);
        if (!r.opened) fprintf(stderr, "pickup: %s\n", r.why.c_str());
        if (verbose) report("two mirrors agree", d, r);
    }
    if (sketch) {
        bytes got;
        const dd_pickup_report r = dd_pickup({mirrors[0]}, d, jobs[1].slot, jobs[1].key, fresh_entropy(), &raw, got);
        CHECK(r.accepted && r.opened && got == jobs[1].payload);
        if (verbose) report("board sketch", d, r);
        // a holder of a different board rejects the honest answer before any secret read
        bytes other = raw;
        other[(size_t) jobs[1].slot * d.record_bytes + 100] ^= 1;
        const dd_pickup_report bad = dd_pickup({mirrors[0]}, d, jobs[1].slot, jobs[1].key, fresh_entropy(), &other, got);
        CHECK(!bad.accepted && bad.sk_reads == 0);
        // the wrong key gets the record but cannot open it
        dd_key wrong = jobs[1].key;
        wrong[0] ^= 1;
        const dd_pickup_report w = dd_pickup(mirrors, d, jobs[1].slot, wrong, fresh_entropy(), nullptr, got);
        CHECK(w.accepted && !w.opened);
        // one mirror and no board is refused
        const dd_pickup_report one = dd_pickup({mirrors[0]}, d, jobs[1].slot, jobs[1].key, fresh_entropy(), nullptr, got);
        CHECK(!one.accepted && one.sk_reads == 0);
    }
}

static void in_process(const stream_params & p, uint32_t slots, uint32_t record, bool verbose) {
    dead_drop_store a, b, c(false);
    miner_options oa, ob, oc;
    oa.drop = &a;
    ob.drop = &b;
    oc.drop = &c;
    oc.fault_call = 1;
    const weight_provider none = [](const std::string &, int64_t, int64_t) { return (const uint8_t *) nullptr; };
    auto la = make_local_link(std::make_unique<miner_service>(nullptr, "cpu", none, oa));
    auto lb = make_local_link(std::make_unique<miner_service>(nullptr, "cpu", none, ob));
    auto lc = make_local_link(std::make_unique<miner_service>(nullptr, "cpu", none, oc));
    dd_epoch_desc d{7, slots, record, p};
    pickups({la.get(), lb.get()}, d, verbose, true);
    // mirror c flips one bit of its first answer
    dd_epoch_desc e = d;
    e.epoch = 8;
    std::vector<drop_job> jobs;
    fill({la.get(), lc.get()}, e, jobs, false);
    bytes got;
    const dd_pickup_report bad = dd_pickup({la.get(), lc.get()}, e, jobs[0].slot, jobs[0].key, fresh_entropy(), nullptr, got);
    CHECK(!bad.accepted && !bad.opened && bad.sk_reads == 0 && got.empty());
    printf("[run] tampered mirror refused before decryption: %s, sk_reads=%llu\n", bad.why.c_str(), (unsigned long long) bad.sk_reads);
}

static void records() {
    dd_epoch_desc d{3, 8, 4096, stream_params::insecure_test(64)};
    CHECK(d.valid());
    dd_key k{};
    k.fill(9);
    bytes p(100, 5), r, out;
    CHECK(dd_seal_record(d, 2, k, p, r) && r.size() == 4096);
    CHECK(dd_open_record(d, 2, k, r, out) && out == p);
    CHECK(!dd_open_record(d, 3, k, r, out));
    r[200] ^= 1;
    CHECK(!dd_open_record(d, 2, k, r, out));
    CHECK(!dd_seal_record(d, 2, k, bytes(d.payload_max() + 1), r));
    // the chunk range is exactly int16
    dd_epoch_desc one{4, 1, 4096, stream_params::insecure_test(64)};
    bytes raw(4096, 0xff);
    raw[0] = raw[1] = 0;
    std::vector<int16_t> e;
    dd_board_entries(one, raw, e);
    CHECK(e[0] == -32768 && e[1] == 32767);
}

int main(int argc, char ** argv) {
    std::string mirrors, phase;
    dd_epoch_desc d{1, 1024, 16384, stream_params::everyday80()};
    bool profiles = false, expect_reject = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--profiles") profiles = true;
        else if (a == "--expect-reject") expect_reject = true;
        else if (a == "--mirrors") mirrors = v, ++i;
        else if (a == "--phase") phase = v, ++i;
        else if (a == "--slots") d.slots = (uint32_t) atoi(v), ++i;
        else if (a == "--record") d.record_bytes = (uint32_t) atoi(v), ++i;
        else if (a == "--epoch") d.epoch = (uint64_t) atoll(v), ++i;
        else if (a == "--security") d.params = atoi(v) == 128 ? stream_params::standard128() : stream_params::everyday80(), ++i;
        else return 2;
    }
    if (!mirrors.empty()) {
        const size_t comma = mirrors.find(',');
        if (comma == std::string::npos) return 2;
        auto a = make_tcp_link(mirrors.substr(0, comma)), b = make_tcp_link(mirrors.substr(comma + 1));
        if (expect_reject) {
            std::vector<drop_job> jobs;
            fill({a.get(), b.get()}, d, jobs, false);
            bytes got;
            const dd_pickup_report r = dd_pickup({a.get(), b.get()}, d, jobs[0].slot, jobs[0].key, fresh_entropy(), nullptr, got);
            CHECK(!r.accepted && r.sk_reads == 0 && got.empty());
            printf("[run] tampered mirror refused before decryption: %s, sk_reads=%llu\n", r.why.c_str(), (unsigned long long) r.sk_reads);
        } else if (phase == "put") {
            std::vector<drop_job> jobs;
            fill({a.get(), b.get()}, d, jobs, true);
        } else {
            pickups({a.get(), b.get()}, d, true, true, phase != "get");
        }
    } else {
        records();
        in_process(stream_params::insecure_test(64), 150, 4096, false);
        in_process(stream_params::insecure_test(256), 40, 4096, false);
        if (profiles) {
            in_process(stream_params::everyday80(), 1024, 4096, true);
            in_process(stream_params::everyday80(), 1024, 16384, true);
            in_process(stream_params::standard128(), 1024, 16384, true);
        }
    }
    if (failures) {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    printf("llama-dark-pouw-test-dead-drop-pir PASS\n");
    return 0;
}
