// Authenticated, encrypted frame channel between the llama.cpp client and one remote custodian over TCP, keyed by a
// pre-shared 32-byte key (DPW_CUSTODIAN_PSK_FILE). Built on the TurboSHAKE256 sponge the rest of the tree already uses:
//   keys  = ts(psk, party, client nonce, server nonce) -> {enc, mac} x {client->server, server->client}
//   frame = len:u64 | ciphertext | tag:16, ciphertext = payload XOR keystream(enc_dir, seq),
//           tag = ts(mac_dir, dir, seq, len, ciphertext)[0..16]  (encrypt-then-MAC; per-direction sequence numbers
//           make replay, reordering and reflection fail the tag)
// The handshake is two cleartext frames of at most 96 bytes and a mutual key-confirmation tag, so a peer without the
// PSK is refused before any payload is read or allocated. This construction is assembled here and has no external
// review; it is a stand-in for the X25519/Ed25519/AES-256-GCM-SIV session of the Rust threshold service.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dpw {

using chan_key = std::array<uint8_t, 32>;

// Reads a 32-byte key from a file of 32 raw bytes or 64 hex digits. Aborts when unreadable.
chan_key chan_key_from_file(const std::string & path);

class dark_chan {
  public:
    // Handshake over a connected stream socket (the channel does not own it). Both abort on any failure.
    static dark_chan * client(int fd, int party, const chan_key & psk);
    // Returns nullptr (and leaves the socket to the caller) when the peer fails authentication.
    static dark_chan * server(int fd, int expect_party, const chan_key & psk);

    void send(const std::vector<uint8_t> & payload);
    // false on EOF / authentication failure / oversize frame (the channel is then dead)
    bool recv(std::vector<uint8_t> & payload);
    uint64_t sent = 0, received = 0; // wire bytes

  private:
    int fd = -1;
    std::array<uint8_t, 32> enc[2], mac[2]; // [0] client->server, [1] server->client
    int dir_out = 0;
    uint64_t seq_out = 0, seq_in = 0;
    bool dead = false;
    void crypt(int dir, uint64_t seq, uint8_t * p, size_t n) const;
    void tag(int dir, uint64_t seq, const uint8_t * ct, size_t n, uint8_t out[16]) const;
};

} // namespace dpw
