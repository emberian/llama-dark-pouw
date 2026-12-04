// GPU engine of the StreamReinsPIRe server (Metal or Vulkan, through the stream_dev calls of dark-pouw-gpu.h): the
// chain inputs of the packing and the scan Y = B W mod q. Both are element for element the CPU results. On a device that
// needs more than one run per block (stream_dev_block_runs), a block is computed again until two runs agree.
#pragma once

#include "dark-pouw-gpu.h"
#include "stream-reinspire.h"

#include <map>
#include <memory>

namespace dpw {

class stream_gpu : public stream_block_engine {
  public:
    // nullptr when the device context cannot be made; err says why
    static std::unique_ptr<stream_gpu> open(gpu_ctx * ctx, std::string & err);
    ~stream_gpu() override;

    bool supports(int ring_n) const override { return ring_n == 256 || ring_n == 2048 || ring_n == 4096; }
    bool chain_inputs(int ring_n, const std::vector<uint64_t> & a_specs, const stream_weight & w, int jb, std::vector<uint64_t> out[2],
                      std::string & err) override;
    // out = B W mod q (rows x N) for an int8 weight; |b| <= q / 2
    bool scan(const stream_weight & w, const int64_t * b, size_t rows, std::vector<uint64_t> & out, std::string & err);

    int block_runs() const { return runs; }
    double kernel_ms = 0;
    size_t recomputed = 0; // blocks whose first runs differed and were computed again

  private:
    struct tables;
    struct packed;
    stream_gpu() = default;
    int runs = 1;
    int fault_runs = 0; // DPW_STREAM_FAULT_RUNS (testing): the first so many runs of every block come back wrong
    tables * ring_tables(int ring_n, std::string & err);
    // The device copy of w, taken from or left in the slot of w when it has one.
    std::shared_ptr<packed> device_weight(const stream_weight & w, std::string & err);

    stream_dev * dev = nullptr;
    std::map<int, std::unique_ptr<tables>> rings;
};

} // namespace dpw
