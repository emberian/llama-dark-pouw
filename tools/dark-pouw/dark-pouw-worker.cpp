// llama-dark-pouw-worker: the untrusted miner as its own process. It holds the public PTQ1_0 weights of a GGUF file
// (on the GPU when one is compiled in) and answers the split protocol (dpw-split.h) over one persistent TCP
// connection at a time. It never receives a secret key or a plaintext activation.
//
//   llama-dark-pouw-worker --model m.gguf [--host 127.0.0.1] [--port 0] [--port-file path] [--mode any|stream|zc|lpn]
//                          [--no-prestage] [--no-gpu] [--gpu-pack|--cpu-pack] [--pack-batch-rows n] [--weight-cache-mb n] [--threads n]
//                          [--inject-fault-call n] [--once] [--verbose] [--dead-drop]
//
// --gpu-pack computes the stream packing blocks on the GPU (default with Metal, opt-in with Vulkan).
//
// --dead-drop adds the dead-drop board (dead-drop.h): epochs outlive connections, several clients may stay connected,
// and --model is optional. With --once the worker exits when its last client has left.
//
// Clients are not authenticated: listen on a loopback or private address only.
#include "dead-drop.h"
#include "dpw-split.h"
#include "ggml.h"
#include "gguf.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

using namespace dpw;

namespace {

struct model_file {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    const uint8_t * base = nullptr;
    size_t size = 0;

    bool open(const char * path) {
        gguf_init_params ip{true, &meta};
        g = gguf_init_from_file(path, ip);
        if (!g) return false;
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) return false;
        size = (size_t) st.st_size;
        void * m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        base = (const uint8_t *) m;
        return true;
    }

    const uint8_t * ptq1(const std::string & name, int64_t k, int64_t n) const {
        if (!g) return nullptr;
        const int64_t idx = gguf_find_tensor(g, name.c_str());
        const ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (idx < 0 || !t || t->type != GGML_TYPE_PTQ1_0 || t->ne[0] != k || t->ne[1] != n) return nullptr;
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, idx);
        if (off + ggml_nbytes(t) > size) return nullptr;
        return base + off;
    }
};

[[noreturn]] void usage() {
    fprintf(stderr, "usage: llama-dark-pouw-worker --model m.gguf [--host h] [--port p] [--port-file f] [--mode any|stream|zc|lpn]\n"
                    "       [--no-prestage] [--no-gpu] [--gpu-pack|--cpu-pack] [--pack-batch-rows n] [--weight-cache-mb n] [--threads n]\n"
                    "       [--inject-fault-call n] [--once] [--verbose] [--dead-drop]\n");
    exit(2);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model, host = "127.0.0.1", port = "0", port_file;
    miner_options opt;
    bool use_gpu = true, once = false, drop = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (a == "--model") model = value();
        else if (a == "--host") host = value();
        else if (a == "--port") port = value();
        else if (a == "--port-file") port_file = value();
        else if (a == "--mode") opt.mode = value();
        else if (a == "--no-prestage") opt.prestage = false;
        else if (a == "--no-gpu") use_gpu = false;
        else if (a == "--cpu-pack") opt.stream_gpu = false;
        else if (a == "--gpu-pack") opt.stream_gpu = true;
        else if (a == "--pack-batch-rows") opt.pack_batch_rows = atoi(value().c_str());
        else if (a == "--weight-cache-mb") opt.weight_cache_mb = atoi(value().c_str());
        else if (a == "--threads") set_threads(atoi(value().c_str()));
        else if (a == "--inject-fault-call") opt.fault_call = atoll(value().c_str());
        else if (a == "--zc-expand-mb") opt.zc_expand_mb = atoi(value().c_str());
        else if (a == "--once") once = true;
        else if (a == "--dead-drop") drop = true;
        else if (a == "--verbose") opt.verbose = true;
        else usage();
    }
    if ((model.empty() && !drop) || (opt.mode != "any" && opt.mode != "stream" && opt.mode != "zc" && opt.mode != "lpn")) usage();
    signal(SIGPIPE, SIG_IGN);

    model_file mf;
    if (!model.empty() && !mf.open(model.c_str())) {
        fprintf(stderr, "dark-pouw worker: cannot read %s\n", model.c_str());
        return 1;
    }
    gpu_ctx * g = nullptr;
    std::string backend = "cpu";
#ifdef DPW_HAVE_GPU
    if (use_gpu) {
        std::string err;
        g = gpu_init(err);
        if (!g) {
            fprintf(stderr, "dark-pouw worker: GPU unavailable: %s (--no-gpu runs on the CPU)\n", err.c_str());
            return 1;
        }
        backend = gpu_desc(g);
    }
#else
    (void) use_gpu;
#endif

    addrinfo hints{}, * res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        fprintf(stderr, "dark-pouw worker: cannot resolve %s:%s\n", host.c_str(), port.c_str());
        return 1;
    }
    const int ls = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    const int one = 1;
    if (ls < 0 || setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0 || ::bind(ls, res->ai_addr, res->ai_addrlen) != 0 ||
        ::listen(ls, 4) != 0) {
        fprintf(stderr, "dark-pouw worker: cannot listen on %s:%s (%s)\n", host.c_str(), port.c_str(), strerror(errno));
        return 1;
    }
    freeaddrinfo(res);
    sockaddr_storage ss{};
    socklen_t sl = sizeof(ss);
    getsockname(ls, (sockaddr *) &ss, &sl);
    char svc[16] = {};
    getnameinfo((sockaddr *) &ss, sl, nullptr, 0, svc, sizeof(svc), NI_NUMERICSERV);
    fprintf(stderr, "dark-pouw worker: %s, mode %s, prestage %d, stream packing on the %s, listening on %s:%s\n", backend.c_str(), opt.mode.c_str(),
            opt.prestage ? 1 : 0, g && opt.stream_gpu ? "GPU" : "CPU", host.c_str(), svc);
    if (!port_file.empty()) {
        const std::string tmp = port_file + ".tmp";
        FILE * f = fopen(tmp.c_str(), "w");
        if (!f) return 1;
        fprintf(f, "%s\n", svc);
        fclose(f);
        rename(tmp.c_str(), port_file.c_str());
    }

    dead_drop_store store(opt.verbose);
    if (drop) opt.drop = &store;
    // registrations and sessions live as long as their connection
    struct client {
        int fd;
        std::unique_ptr<miner_service> service;
        uint64_t frames = 0, in_bytes = 0, out_bytes = 0;
    };
    std::vector<client> clients;
    bool served = false;
    for (;;) {
        // without a board the worker takes one connection at a time
        const bool listening = drop || clients.empty();
        std::vector<pollfd> fds;
        for (const client & c : clients) fds.push_back({c.fd, POLLIN, 0});
        if (listening) fds.push_back({ls, POLLIN, 0});
        if (::poll(fds.data(), (nfds_t) fds.size(), -1) < 0) {
            if (errno == EINTR) continue;
            return 1;
        }
        for (size_t i = clients.size(); i-- > 0;) {
            if (!fds[i].revents) continue;
            client & c = clients[i];
            uint32_t type = 0, rt = 0;
            bytes payload, reply;
            bool open = wire_recv(c.fd, type, payload);
            if (open) {
                ++c.frames;
                c.in_bytes += payload.size();
                if (c.service->handle(type, payload, rt, reply)) {
                    c.out_bytes += reply.size();
                    open = wire_send(c.fd, rt, reply);
                }
            }
            if (!open) {
                ::close(c.fd);
                fprintf(stderr, "dark-pouw worker: connection closed after %llu frames, %llu bytes in, %llu bytes out\n",
                        (unsigned long long) c.frames, (unsigned long long) c.in_bytes, (unsigned long long) c.out_bytes);
                clients.erase(clients.begin() + i);
            }
        }
        if (listening && fds.back().revents) {
            const int fd = ::accept(ls, nullptr, nullptr);
            if (fd < 0) {
                if (errno == EINTR || errno == ECONNABORTED) continue;
                return 1;
            }
            wire_tune_socket(fd);
            if (drop) {
                // one stalled sender must not hold the others for ever
                const timeval limit{60, 0};
                setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
            }
            served = true;
            clients.push_back({fd, std::make_unique<miner_service>(g, backend, [&](const std::string & name, int64_t k, int64_t n) { return mf.ptq1(name, k, n); }, opt)});
        }
        if (once && served && clients.empty()) break;
    }
    return 0;
}
