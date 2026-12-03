// Dead-drop board: finished jobs leave their sealed output in one of B fixed-size slots of an epoch, and a client
// fetches its slot later with one StreamReinsPIRe query, so the board holder does not learn which slot it was.
//
// A sealed epoch is a public B x R/2 int16 matrix (16-bit chunk - 32768). A query is the
// unit vector e_r* encrypted under a one-time secret, with its Galois key; the answer is b* mod q and the public masks
// A1, A2 of the epoch. Before the client reads its secret it accepts the answer in one of two ways:
//   agree:  the same query goes to two or more mirrors of the epoch and every answer is byte for byte equal. Sound
//           when one of them is honest. The client needs no copy of the board.
//   sketch: a client that holds the board checks b* with its own secret probes (stream_sketch). Sound against every
//           mirror; it costs one pass over the board.
// A single mirror and a client without the board cannot be checked by this code.
//
// The record is sealed under a 32 byte key that only the job owner and the job's writer know: TurboSHAKE256 keystream,
// then a TurboSHAKE256 tag over epoch, slot, nonce and ciphertext (encrypt-then-MAC; no external review).
#pragma once

#include "dpw-split.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace dpw {

using dd_key = std::array<uint8_t, 32>;

constexpr int DD_CHUNK_OFFSET = 32768;
constexpr int DD_MAX_SLOTS = 16384;
constexpr size_t DD_NONCE = 16, DD_TAG = 32, DD_OVERHEAD = DD_NONCE + DD_TAG + 4;

struct dd_epoch_desc {
    uint64_t epoch = 0;
    uint32_t slots = 1024, record_bytes = 16384; // record: 4096 or 16384
    stream_params params = stream_params::everyday80();
    int64_t cols() const { return record_bytes / 2; }
    size_t payload_max() const { return record_bytes - DD_OVERHEAD; }
    bool valid() const;
    digest seed() const;
    bool layer(stream_layer & out) const; // Delta and bounds; independent of the board content
    void write(wire_out & o) const;
    bool read(wire_in & in);
};

// record_bytes of sealed output; false when the payload does not fit
bool dd_seal_record(const dd_epoch_desc & d, uint32_t slot, const dd_key & key, const bytes & payload, bytes & record);
bool dd_open_record(const dd_epoch_desc & d, uint32_t slot, const dd_key & key, const bytes & record, bytes & payload);
// slots * record_bytes raw bytes (unwritten slots zero) as board entries
void dd_board_entries(const dd_epoch_desc & d, const bytes & raw, std::vector<int16_t> & out);
// y = b D mod q for one query row, |b| <= q / 2
void dd_scan(const int16_t * board, int64_t k, int64_t n, const int64_t * b, std::vector<uint64_t> & y);

// ---------------------------------------------------------------- board holder

// Epochs live as long as this object. Not thread safe.
class dead_drop_store {
  public:
    explicit dead_drop_store(bool verbose = false) : verbose(verbose) {}
    // false when the message type is not a dead-drop message; otherwise err is set on refusal
    bool handle(uint32_t type, wire_in & in, wire_out & out, std::string & err, stream_block_engine * engine, bool fault);

  private:
    struct epoch {
        dd_epoch_desc desc;
        bytes raw;
        std::vector<bool> written;
        bool sealed = false;
        std::vector<int16_t> entries;
        stream_prepared prep;
        digest board_digest{};
    };
    std::map<uint64_t, std::unique_ptr<epoch>> epochs;
    bool verbose;
};

// ---------------------------------------------------------------- client

void dd_open(miner_link & link, const dd_epoch_desc & d);
void dd_put(miner_link & link, const dd_epoch_desc & d, uint32_t slot, const bytes & record);
// Closes the epoch for writes and builds the public query state. Returns the board digest.
digest dd_close(miner_link & link, const dd_epoch_desc & d, double * setup_ms);

struct dd_pickup_report {
    bool accepted = false; // the answer passed the check that precedes decryption
    bool opened = false;   // the record authenticated under the key
    std::string why;
    uint64_t sk_reads = 0;
    size_t query_bytes = 0, answer_bytes = 0, mask_bytes = 0; // per mirror
    double encrypt_ms = 0, roundtrip_ms = 0, check_ms = 0, decrypt_ms = 0, scan_ms = 0, pack_ms = 0;
};

// Fetch slot `slot`. With `board` (the raw epoch bytes) the first mirror is checked by a secret sketch; without it at
// least two mirrors must agree. payload is set only when the report says opened.
dd_pickup_report dd_pickup(const std::vector<miner_link *> & mirrors, const dd_epoch_desc & d, uint32_t slot, const dd_key & key,
                           const digest & entropy, const bytes * board, bytes & payload);

} // namespace dpw
