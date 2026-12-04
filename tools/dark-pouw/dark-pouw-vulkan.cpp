// Vulkan host driver for the dpw_mine kernel (dpw_mine.comp, compiled to SPIR-V at build time).
//
// The kernel is the one in the dark-pouw reference crate (crates/dark-pouw/shaders/dpw_mine.comp). One workgroup of
// 256 invocations owns a 128 x 128 output tile (i, j) of one plane; bindings 0..7 are A', P, the PTQ1_0 blocks, the
// int8 group scales, F_R, the header midstate (+ NH key, unused in full-ticket mode), C' and the per-tile bests.
// Weights stay resident in device memory; per-plane operands go through a host-visible staging buffer and are copied
// to device-local buffers in the same command buffer as the dispatch and the read-back. Two slots, each with its own
// buffers, descriptor set, command buffer, fence and timestamps, let the host prepare plane t + 1 while plane t mines
// (gpu_mine_plane_begin / gpu_mine_plane_end).
#include "dark-pouw-gpu.h"

#include <map>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dpw {

namespace {

// Row-tile variants TM = 16, 32, 64, 128 (dpw_mine.comp -DTM=...), each as an int8-dot4 and a scalar build.
const uint32_t SPV_16_DOT4[] = {
#include "dpw_mine_tm16_dot4.spv.inc"
};
const uint32_t SPV_16_SCALAR[] = {
#include "dpw_mine_tm16_scalar.spv.inc"
};
const uint32_t SPV_32_DOT4[] = {
#include "dpw_mine_tm32_dot4.spv.inc"
};
const uint32_t SPV_32_SCALAR[] = {
#include "dpw_mine_tm32_scalar.spv.inc"
};
const uint32_t SPV_64_DOT4[] = {
#include "dpw_mine_tm64_dot4.spv.inc"
};
const uint32_t SPV_64_SCALAR[] = {
#include "dpw_mine_tm64_scalar.spv.inc"
};
const uint32_t SPV_128_DOT4[] = {
#include "dpw_mine_tm128_dot4.spv.inc"
};
const uint32_t SPV_128_SCALAR[] = {
#include "dpw_mine_tm128_scalar.spv.inc"
};
const uint32_t LPN_SPV_16_DOT4[] = {
#include "lpn_pouw_tm16_dot4.spv.inc"
};
const uint32_t LPN_SPV_16_SCALAR[] = {
#include "lpn_pouw_tm16_scalar.spv.inc"
};
const uint32_t LPN_SPV_32_DOT4[] = {
#include "lpn_pouw_tm32_dot4.spv.inc"
};
const uint32_t LPN_SPV_32_SCALAR[] = {
#include "lpn_pouw_tm32_scalar.spv.inc"
};
const uint32_t LPN_SPV_64_DOT4[] = {
#include "lpn_pouw_tm64_dot4.spv.inc"
};
const uint32_t LPN_SPV_64_SCALAR[] = {
#include "lpn_pouw_tm64_scalar.spv.inc"
};
const uint32_t SPV_LIFT_DOT4[] = {
#include "dpw_lift_dot4.spv.inc"
};
const uint32_t SPV_LIFT_SCALAR[] = {
#include "dpw_lift_scalar.spv.inc"
};
const uint32_t SPV_SETTLE_PROBE[] = {
#include "dpw_settle_probe.spv.inc"
};
const uint32_t SPV_LPN_GEMM_DOT4[] = {
#include "lpn_m31_gemm_dot4.spv.inc"
};
const uint32_t SPV_LPN_GEMM_SCALAR[] = {
#include "lpn_m31_gemm_scalar.spv.inc"
};
const uint32_t SPV_LPN_SLAB_DOT4[] = {
#include "lpn_slab_gemm_dot4.spv.inc"
};
const uint32_t SPV_LPN_SLAB_SCALAR[] = {
#include "lpn_slab_gemm_scalar.spv.inc"
};
const uint32_t SPV_LPN_SPARSE_ADD[] = {
#include "lpn_sparse_add.spv.inc"
};
const uint32_t SPV_LPN_PROBE_DOTS[] = {
#include "lpn_probe_dots.spv.inc"
};
const uint32_t SPV_LPN_SPARSE_CORR[] = {
#include "lpn_sparse_corr.spv.inc"
};
const uint32_t SPV_LPN_DENOISE_OPS[] = {
#include "lpn_denoise_ops.spv.inc"
};
const uint32_t SPV_STREAM_COL_256[] = {
#include "stream_aux_col_n256.spv.inc"
};
const uint32_t SPV_STREAM_COL_2048[] = {
#include "stream_aux_col_n2048.spv.inc"
};
const uint32_t SPV_STREAM_COL_4096[] = {
#include "stream_aux_col_n4096.spv.inc"
};
const uint32_t SPV_STREAM_DFT_256[] = {
#include "stream_aux_dft_n256.spv.inc"
};
const uint32_t SPV_STREAM_DFT_2048[] = {
#include "stream_aux_dft_n2048.spv.inc"
};
const uint32_t SPV_STREAM_DFT_4096[] = {
#include "stream_aux_dft_n4096.spv.inc"
};
const uint32_t SPV_STREAM_OUT_256[] = {
#include "stream_aux_out_n256.spv.inc"
};
const uint32_t SPV_STREAM_OUT_2048[] = {
#include "stream_aux_out_n2048.spv.inc"
};
const uint32_t SPV_STREAM_OUT_4096[] = {
#include "stream_aux_out_n4096.spv.inc"
};
const uint32_t SPV_STREAM_SCAN_SCALAR[] = {
#include "stream_scan_scalar.spv.inc"
};
const uint32_t SPV_STREAM_SCAN_DOT4[] = {
#include "stream_scan_dot4.spv.inc"
};
struct spv_ref {
    const uint32_t * code;
    size_t bytes;
};
constexpr int N_TM = 4;
constexpr int N_LPN_TM = 3;
constexpr int LPN_TN = R;
constexpr int MAX_BATCH_PLANES = 9;
constexpr int TM_ROWS[N_TM] = {16, 32, 64, 128};
const spv_ref SPV[N_TM][2] = {
    {{SPV_16_SCALAR, sizeof(SPV_16_SCALAR)}, {SPV_16_DOT4, sizeof(SPV_16_DOT4)}},
    {{SPV_32_SCALAR, sizeof(SPV_32_SCALAR)}, {SPV_32_DOT4, sizeof(SPV_32_DOT4)}},
    {{SPV_64_SCALAR, sizeof(SPV_64_SCALAR)}, {SPV_64_DOT4, sizeof(SPV_64_DOT4)}},
    {{SPV_128_SCALAR, sizeof(SPV_128_SCALAR)}, {SPV_128_DOT4, sizeof(SPV_128_DOT4)}},
};
const spv_ref LPN_SPV[N_LPN_TM][2] = {
    {{LPN_SPV_16_SCALAR, sizeof(LPN_SPV_16_SCALAR)}, {LPN_SPV_16_DOT4, sizeof(LPN_SPV_16_DOT4)}},
    {{LPN_SPV_32_SCALAR, sizeof(LPN_SPV_32_SCALAR)}, {LPN_SPV_32_DOT4, sizeof(LPN_SPV_32_DOT4)}},
    {{LPN_SPV_64_SCALAR, sizeof(LPN_SPV_64_SCALAR)}, {LPN_SPV_64_DOT4, sizeof(LPN_SPV_64_DOT4)}},
};
const spv_ref SPV_LIFT[2] = {
    {SPV_LIFT_SCALAR, sizeof(SPV_LIFT_SCALAR)},
    {SPV_LIFT_DOT4, sizeof(SPV_LIFT_DOT4)},
};
const spv_ref SPV_LPN_GEMM[2] = {
    {SPV_LPN_GEMM_SCALAR, sizeof(SPV_LPN_GEMM_SCALAR)},
    {SPV_LPN_GEMM_DOT4, sizeof(SPV_LPN_GEMM_DOT4)},
};
const spv_ref SPV_LPN_SLAB[2] = {
    {SPV_LPN_SLAB_SCALAR, sizeof(SPV_LPN_SLAB_SCALAR)},
    {SPV_LPN_SLAB_DOT4, sizeof(SPV_LPN_SLAB_DOT4)},
};

constexpr uint32_t N_BIND = 8;
constexpr uint32_t N_BIND_LIFT = 4;
constexpr uint32_t N_BIND_SETTLE = 6;
constexpr uint32_t PUSH_BYTES = 48;
constexpr uint32_t PUSH_BYTES_LIFT = 32;
constexpr uint32_t PUSH_BYTES_SETTLE = 32;
constexpr uint32_t PUSH_BYTES_16 = 16;
constexpr uint32_t PUSH_BYTES_32 = 32;
constexpr uint32_t F_Q = 4, F_WONLY = 16;
constexpr int NH_KEY_WORDS = 64 + 4 * 3;
constexpr uint64_t VK_P61 = (1ULL << 61) - (1ULL << 54) + 1ULL;
constexpr uint64_t VK_M61 = (1ULL << 61) - 1ULL;

std::string vkerr(const char * what, VkResult r) { return std::string(what) + " failed (VkResult " + std::to_string((int) r) + ")"; }

struct buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void * map = nullptr;
};

} // namespace

struct gpu_ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties memp{};
    VkShaderModule shader[4] = {};
    VkShaderModule sh_lift = VK_NULL_HANDLE;
    VkShaderModule sh_settle = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_lift = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_settle = VK_NULL_HANDLE;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VkPipelineLayout playout_lift = VK_NULL_HANDLE;
    VkPipelineLayout playout_settle = VK_NULL_HANDLE;
    VkPipeline lpn_pipe[N_LPN_TM] = {};
    VkPipeline pipe[N_TM] = {}; // per row-tile variant TM_ROWS[v]
    VkPipeline pipe_lift = VK_NULL_HANDLE;
    VkPipeline pipe_settle = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    // weight uploads
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    buf up;
    double ts_period_ns = 1.0;
    VkDeviceSize ssbo_align = 256;
    bool dot4 = false;
    int dev_index = -1;
    struct slot {
        // device-local per-plane buffers: a1, pl, fr, mid, c, best; host-visible staging (up) and read-back (down)
        buf d_a1, d_pl, d_fr, d_mid, d_c, d_best, up, down;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkQueryPool qpool = VK_NULL_HANDLE;
        bool pending = false;
        int64_t mt = 0, nt = 0;
        size_t c_bytes = 0, c_off_best = 0;
        double t0 = 0;
    } sl[2];
    // Multi-plane batch + lift state (single command buffer submission)
    VkDescriptorSet b_mine_dset[MAX_BATCH_PLANES] = {};
    VkDescriptorSet b_den_dset[MAX_BATCH_PLANES] = {};
    VkDescriptorSet b_lift_dset = VK_NULL_HANDLE;
    VkCommandBuffer b_cb = VK_NULL_HANDLE;
    VkFence b_fence = VK_NULL_HANDLE;
    VkQueryPool b_qpool = VK_NULL_HANDLE;
    buf b_up, b_dev_in, b_dev_out, b_down;
    bool b_pending = false;
    int b_np = 0;
    int64_t b_mt = 0, b_nt = 0, b_n = 0, b_lift_rows = 0;
    size_t b_c_bytes = 0, b_o_c[MAX_BATCH_PLANES] = {}, b_o_best[MAX_BATCH_PLANES] = {}, b_o_dw[MAX_BATCH_PLANES] = {};
    bool b_has_dw[MAX_BATCH_PLANES] = {};
    size_t b_o_lift_out = 0, b_lift_out_bytes = 0;
    double b_t0 = 0;
    // Settlement probe state
    VkDescriptorSet s_dset = VK_NULL_HANDLE;
    VkCommandBuffer s_cb = VK_NULL_HANDLE;
    VkFence s_fence = VK_NULL_HANDLE;
    VkQueryPool s_qpool = VK_NULL_HANDLE;
    buf s_up, s_dev_in, s_dev_out, s_down;
    // GPU-resident M31 LPN pipelines & state
    VkShaderModule sh_lpn_gemm = VK_NULL_HANDLE, sh_lpn_slab = VK_NULL_HANDLE, sh_lpn_sadd = VK_NULL_HANDLE;
    VkShaderModule sh_lpn_dots = VK_NULL_HANDLE, sh_lpn_scorr = VK_NULL_HANDLE, sh_lpn_dops = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_lpn_gemm = VK_NULL_HANDLE, dsl_lpn_slab = VK_NULL_HANDLE, dsl_lpn_sadd = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_lpn_dots = VK_NULL_HANDLE, dsl_lpn_scorr = VK_NULL_HANDLE, dsl_lpn_dops = VK_NULL_HANDLE;
    VkPipelineLayout pl_lpn_gemm = VK_NULL_HANDLE, pl_lpn_slab = VK_NULL_HANDLE, pl_lpn_sadd = VK_NULL_HANDLE;
    VkPipelineLayout pl_lpn_dots = VK_NULL_HANDLE, pl_lpn_scorr = VK_NULL_HANDLE, pl_lpn_dops = VK_NULL_HANDLE;
    VkPipeline pipe_lpn_gemm = VK_NULL_HANDLE, pipe_lpn_slab = VK_NULL_HANDLE, pipe_lpn_sadd = VK_NULL_HANDLE;
    VkPipeline pipe_lpn_dots = VK_NULL_HANDLE, pipe_lpn_scorr = VK_NULL_HANDLE, pipe_lpn_dops = VK_NULL_HANDLE;
    VkDescriptorSet l_gemm_dset[2] = {}, l_slab_dset[2] = {}, l_dops_dset[2] = {}, l_mine_dset[2] = {};
    VkDescriptorSet l_sadd_dset = VK_NULL_HANDLE, l_dots_dset = VK_NULL_HANDLE, l_scorr_dset = VK_NULL_HANDLE;
    VkCommandBuffer l_cb = VK_NULL_HANDLE;
    VkFence l_fence = VK_NULL_HANDLE;
    VkQueryPool l_qpool = VK_NULL_HANDLE;
    // one asynchronous LPN solve batch: per-chunk command buffers submitted without a fence (the queue runs them in
    // order), la_qpool holds the mine and denoise spans, l_fence signals when the last submission retires
    bool l_pend = false;
    std::vector<VkCommandBuffer> l_pend_cbs;
    VkQueryPool la_qpool = VK_NULL_HANDLE;
    int64_t l_pend_wg_mt = 0, l_pend_wg_nt = 0, l_pend_tm = 0;
    size_t l_pend_y_off = 0, l_pend_y_bytes = 0, l_pend_best_off = 0;
    buf l_up, l_down, l_dev_in, l_dev_out, l_dev_aux;
    buf dummy;
    std::string desc;
};

struct gpu_m31_buf {
    buf dev;
    size_t count = 0;
    gpu_ctx * ctx = nullptr;
};

struct gpu_weight {
    int64_t n = 0, k = 0;
    buf blocks, q;
    bool has_q = false;
    gpu_ctx * ctx = nullptr;
};

namespace {

int find_mem(const gpu_ctx * c, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < c->memp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (c->memp.memoryTypes[i].propertyFlags & want) == want) {
            return (int) i;
        }
    }
    return -1;
}

void buf_free(gpu_ctx * c, buf & b) {
    if (b.map) vkUnmapMemory(c->dev, b.mem);
    if (b.b) vkDestroyBuffer(c->dev, b.b, nullptr);
    if (b.mem) vkFreeMemory(c->dev, b.mem, nullptr);
    b = buf();
}

// (Re)allocate b with at least `size` bytes; host = host-visible coherent and mapped, else device-local.
bool buf_ensure(gpu_ctx * c, buf & b, VkDeviceSize size, bool host, std::string & err) {
    size = std::max<VkDeviceSize>((size + 15) / 16 * 16, 16);
    if (b.b && b.size >= size) return true;
    buf_free(c, b);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(c->dev, &bi, nullptr, &b.b);
    if (r != VK_SUCCESS) { err = vkerr("vkCreateBuffer", r); return false; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->dev, b.b, &mr);
    const VkMemoryPropertyFlags want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    int mt = -1;
    if (host) mt = find_mem(c, mr.memoryTypeBits, want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) mt = find_mem(c, mr.memoryTypeBits, want);
    if (mt < 0) { err = "no suitable memory type"; return false; }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = (uint32_t) mt;
    r = vkAllocateMemory(c->dev, &ai, nullptr, &b.mem);
    if (r != VK_SUCCESS) { err = vkerr("vkAllocateMemory", r); vkDestroyBuffer(c->dev, b.b, nullptr); b = buf(); return false; }
    vkBindBufferMemory(c->dev, b.b, b.mem, 0);
    b.size = size;
    if (host) {
        r = vkMapMemory(c->dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map);
        if (r != VK_SUCCESS) { err = vkerr("vkMapMemory", r); return false; }
    }
    return true;
}

bool submit(gpu_ctx * c, VkCommandBuffer cb, VkFence f, std::string & err) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (f != VK_NULL_HANDLE) vkResetFences(c->dev, 1, &f);
    VkResult r = vkQueueSubmit(c->queue, 1, &si, f);
    if (r != VK_SUCCESS) { err = vkerr("vkQueueSubmit", r); return false; }
    return true;
}

bool wait_fence(gpu_ctx * c, VkFence f, std::string & err) {
    VkResult r = vkWaitForFences(c->dev, 1, &f, VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) { err = vkerr("vkWaitForFences", r); return false; }
    return true;
}

bool submit_wait(gpu_ctx * c, std::string & err) { return submit(c, c->cb, c->fence, err) && wait_fence(c, c->fence, err); }

void begin_cb(VkCommandBuffer cb) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
}

void barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = sa;
    mb.dstAccessMask = da;
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// Copy host bytes into a device-local buffer through the staging buffer (one submission).
bool upload_now(gpu_ctx * c, buf & dst, const void * data, size_t len, std::string & err) {
    if (!buf_ensure(c, dst, len, false, err)) return false;
    const size_t chunk = 64u << 20;
    if (!buf_ensure(c, c->up, std::min(len, chunk), true, err)) return false;
    for (size_t off = 0; off < len; off += chunk) {
        const size_t n = std::min(chunk, len - off);
        memcpy(c->up.map, (const uint8_t *) data + off, n);
        begin_cb(c->cb);
        VkBufferCopy cp{0, off, (n + 3) / 4 * 4};
        cp.size = std::min<VkDeviceSize>(cp.size, c->up.size);
        vkCmdCopyBuffer(c->cb, c->up.b, dst.b, 1, &cp);
        vkEndCommandBuffer(c->cb);
        if (!submit_wait(c, err)) return false;
    }
    return true;
}

std::string vk_vendor_name(uint32_t vid) {
    switch (vid) {
        case 0x1002: return "AMD";
        case 0x10DE: return "NVIDIA";
        case 0x8086: return "Intel";
        case 0x106B: return "Apple";
        case 0x13B5: return "ARM";
        case 0x5143: return "Qualcomm";
        case 0x10005: return "Mesa/CPU";
        default: {
            char buf[16];
            snprintf(buf, sizeof buf, "0x%04x", vid);
            return buf;
        }
    }
}

std::string vk_type_name(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "DISCRETE";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "VIRTUAL";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU";
        default:                                     return "OTHER";
    }
}

bool vk_is_cpu_or_sw(const VkPhysicalDeviceProperties & p) {
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) return true;
    std::string nm = p.deviceName;
    for (char & ch : nm) ch = (char) tolower((unsigned char) ch);
    return nm.find("llvmpipe") != std::string::npos || nm.find("lavapipe") != std::string::npos ||
           nm.find("swiftshader") != std::string::npos;
}

uint64_t vk_vram_mb(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint64_t total = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total += (uint64_t) mp.memoryHeaps[i].size;
        }
    }
    return total / (1024ULL * 1024ULL);
}

bool vk_has_compute_ts(VkPhysicalDevice phys, uint32_t * out_qfam = nullptr) {
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    for (uint32_t i = 0; i < nq; ++i) {
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0) {
            if (out_qfam) *out_qfam = i;
            return true;
        }
    }
    return false;
}

bool vk_has_inst_ext(const char * name) {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    if (n > 0) vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
    for (const auto & e : exts) {
        if (strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

bool vk_has_dev_ext(VkPhysicalDevice phys, const char * name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    if (n > 0) vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, exts.data());
    for (const auto & e : exts) {
        if (strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

VkResult vk_create_inst(VkInstance * inst) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "dark-pouw";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    std::vector<const char *> exts;
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    if (vk_has_inst_ext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif
    ici.enabledExtensionCount = (uint32_t) exts.size();
    ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    return vkCreateInstance(&ici, nullptr, inst);
}

} // namespace

std::vector<gpu_device_info> gpu_list_devices(std::string & err) {
    std::vector<gpu_device_info> out;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vk_create_inst(&inst);
    if (r != VK_SUCCESS) {
        err = vkerr("vkCreateInstance", r);
        return out;
    }
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd);
    if (nd > 0) vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    for (uint32_t i = 0; i < nd; ++i) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(devs[i], &props);
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        const bool has_vk13 = props.apiVersion >= VK_API_VERSION_1_3;
        const bool has_vk12 = props.apiVersion >= VK_API_VERSION_1_2;
        if (has_vk13) f2.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(devs[i], &f2);
        gpu_device_info info;
        info.index = (int) i;
        info.name = props.deviceName;
        info.vendor = vk_vendor_name(props.vendorID);
        info.type = vk_type_name(props.deviceType);
        info.vram_mb = vk_vram_mb(devs[i]);
        info.shader_int64 = f2.features.shaderInt64 != VK_FALSE;
        info.shader_dot4 = has_vk13 && f13.shaderIntegerDotProduct != VK_FALSE;
        const bool is_sw = vk_is_cpu_or_sw(props);
        const bool has_q = vk_has_compute_ts(devs[i]);
        info.supported = has_vk12 && info.shader_int64 && has_q && !is_sw;
        if (!has_vk12) info.note = "needs Vulkan 1.2+";
        else if (!info.shader_int64) info.note = "no shaderInt64";
        else if (!has_q) info.note = "no compute queue with timestamps";
        else if (is_sw) info.note = "CPU/software (refused unless DPW_VK_DEVICE forces it)";
        else info.note = "Vulkan " + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." +
                         std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." +
                         std::to_string(VK_API_VERSION_PATCH(props.apiVersion));
        out.push_back(std::move(info));
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

gpu_ctx * gpu_init(std::string & err) {
    gpu_ctx * c = new gpu_ctx();
    auto fail = [&](const std::string & e) -> gpu_ctx * {
        err = e;
        gpu_free(c);
        return nullptr;
    };
    VkResult r = vk_create_inst(&c->inst);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateInstance", r));
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(c->inst, &nd, nullptr);
    if (nd == 0) return fail("no Vulkan device");
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(c->inst, &nd, devs.data());

    // DPW_VK_DEVICE=i picks an explicit index (only way to force CPU/llvmpipe).
    // Otherwise pick the first supported DISCRETE GPU, then INTEGRATED, then non-CPU hardware; refuse CPU/llvmpipe.
    const char * env_dev = getenv("DPW_VK_DEVICE");
    int pick = -1;
    if (env_dev && env_dev[0] != '\0') {
        pick = atoi(env_dev);
        if (pick < 0 || pick >= (int) nd) {
            return fail("DPW_VK_DEVICE=" + std::string(env_dev) + " out of range (0.." + std::to_string(nd - 1) + ")");
        }
    } else {
        auto device_ready = [&](VkPhysicalDevice ph, VkPhysicalDeviceProperties & pr) -> bool {
            vkGetPhysicalDeviceProperties(ph, &pr);
            if (vk_is_cpu_or_sw(pr) || pr.apiVersion < VK_API_VERSION_1_2) return false;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            vkGetPhysicalDeviceFeatures2(ph, &f2);
            return f2.features.shaderInt64 && vk_has_compute_ts(ph);
        };
        VkPhysicalDeviceProperties pr{};
        for (uint32_t i = 0; i < nd && pick < 0; ++i) {
            if (device_ready(devs[i], pr) && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) pick = (int) i;
        }
        for (uint32_t i = 0; i < nd && pick < 0; ++i) {
            if (device_ready(devs[i], pr) && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) pick = (int) i;
        }
        for (uint32_t i = 0; i < nd && pick < 0; ++i) {
            if (device_ready(devs[i], pr)) pick = (int) i;
        }
        if (pick < 0) {
            return fail("no supported hardware Vulkan GPU found (CPU/llvmpipe devices are refused unless DPW_VK_DEVICE=<idx> is set)");
        }
    }
    c->dev_index = pick;
    c->phys = devs[(size_t) pick];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c->phys, &props);
    if (props.apiVersion < VK_API_VERSION_1_2) return fail(std::string(props.deviceName) + ": Vulkan 1.2+ required");
    const bool has_vk13 = props.apiVersion >= VK_API_VERSION_1_3;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->memp);
    c->ts_period_ns = props.limits.timestampPeriod;
    c->ssbo_align = std::max<VkDeviceSize>(props.limits.minStorageBufferOffsetAlignment, 256);

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (has_vk13) f2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    if (!f2.features.shaderInt64) return fail(std::string(props.deviceName) + ": shaderInt64 not supported");
#ifdef DPW_NO_DOT4_SPV
    c->dot4 = false; // built with a glslc lacking GL_EXT_integer_dot_product: the dot4 slots hold the scalar SPIR-V
#else
    c->dot4 = has_vk13 && f13.shaderIntegerDotProduct && getenv("DPW_VK_SCALAR") == nullptr;
#endif

    uint32_t qi_u = 0;
    if (!vk_has_compute_ts(c->phys, &qi_u)) return fail("no compute queue with timestamps");
    c->qfam = qi_u;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.shaderIntegerDotProduct = c->dot4 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (has_vk13) e2.pNext = &e13;
    e2.features.shaderInt64 = VK_TRUE;
    std::vector<const char *> dev_exts;
    if (vk_has_dev_ext(c->phys, "VK_KHR_portability_subset")) {
        dev_exts.push_back("VK_KHR_portability_subset");
    }
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t) dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    r = vkCreateDevice(c->phys, &dci, nullptr, &c->dev);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateDevice", r));
    vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);


    VkDescriptorSetLayoutBinding lb[N_BIND];
    for (uint32_t i = 0; i < N_BIND; ++i) {
        lb[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = N_BIND;
    dli.pBindings = lb;
    vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &c->dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    vkCreatePipelineLayout(c->dev, &pli, nullptr, &c->playout);
    for (int v = 0; v < N_TM; ++v) {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = SPV[v][c->dot4].bytes;
        smi.pCode = SPV[v][c->dot4].code;
        r = vkCreateShaderModule(c->dev, &smi, nullptr, &c->shader[v]);
        if (r != VK_SUCCESS) return fail(vkerr("vkCreateShaderModule", r));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = c->shader[v];
        cpi.stage.pName = "main";
        cpi.layout = c->playout;
        r = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &c->pipe[v]);
        if (r != VK_SUCCESS) return fail(vkerr("vkCreateComputePipelines", r));
    }

    auto make_simple_pipe = [&](uint32_t n_bind, uint32_t push_bytes, const spv_ref & spv,
                                VkDescriptorSetLayout & dsl_out, VkPipelineLayout & pl_out,
                                VkShaderModule & sm_out, VkPipeline & pipe_out) -> bool {
        VkDescriptorSetLayoutBinding bnd[8];
        for (uint32_t i = 0; i < n_bind; ++i) {
            bnd[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        di.bindingCount = n_bind;
        di.pBindings = bnd;
        vkCreateDescriptorSetLayout(c->dev, &di, nullptr, &dsl_out);
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pi.setLayoutCount = 1;
        pi.pSetLayouts = &dsl_out;
        pi.pushConstantRangeCount = 1;
        pi.pPushConstantRanges = &pr;
        vkCreatePipelineLayout(c->dev, &pi, nullptr, &pl_out);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = spv.bytes;
        si.pCode = spv.code;
        if (vkCreateShaderModule(c->dev, &si, nullptr, &sm_out) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm_out;
        ci.stage.pName = "main";
        ci.layout = pl_out;
        return vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe_out) == VK_SUCCESS;
    };
    if (!make_simple_pipe(N_BIND_LIFT, PUSH_BYTES_LIFT, SPV_LIFT[c->dot4], c->dsl_lift, c->playout_lift, c->sh_lift, c->pipe_lift)) {
        return fail("failed to build dpw_lift pipeline");
    }
    const spv_ref spv_sp{SPV_SETTLE_PROBE, sizeof(SPV_SETTLE_PROBE)};
    if (!make_simple_pipe(N_BIND_SETTLE, PUSH_BYTES_SETTLE, spv_sp, c->dsl_settle, c->playout_settle, c->sh_settle, c->pipe_settle)) {
        return fail("failed to build dpw_settle_probe pipeline");
    }
    if (!make_simple_pipe(4, PUSH_BYTES_16, SPV_LPN_GEMM[c->dot4], c->dsl_lpn_gemm, c->pl_lpn_gemm, c->sh_lpn_gemm, c->pipe_lpn_gemm)) {
        return fail("failed to build lpn_m31_gemm pipeline");
    }
    if (!make_simple_pipe(4, PUSH_BYTES_16, SPV_LPN_SLAB[c->dot4], c->dsl_lpn_slab, c->pl_lpn_slab, c->sh_lpn_slab, c->pipe_lpn_slab)) {
        return fail("failed to build lpn_slab_gemm pipeline");
    }
    const spv_ref spv_sadd{SPV_LPN_SPARSE_ADD, sizeof(SPV_LPN_SPARSE_ADD)};
    if (!make_simple_pipe(3, PUSH_BYTES_16, spv_sadd, c->dsl_lpn_sadd, c->pl_lpn_sadd, c->sh_lpn_sadd, c->pipe_lpn_sadd)) {
        return fail("failed to build lpn_sparse_add pipeline");
    }
    const spv_ref spv_dots{SPV_LPN_PROBE_DOTS, sizeof(SPV_LPN_PROBE_DOTS)};
    if (!make_simple_pipe(3, PUSH_BYTES_16, spv_dots, c->dsl_lpn_dots, c->pl_lpn_dots, c->sh_lpn_dots, c->pipe_lpn_dots)) {
        return fail("failed to build lpn_probe_dots pipeline");
    }
    const spv_ref spv_scorr{SPV_LPN_SPARSE_CORR, sizeof(SPV_LPN_SPARSE_CORR)};
    if (!make_simple_pipe(5, PUSH_BYTES_32, spv_scorr, c->dsl_lpn_scorr, c->pl_lpn_scorr, c->sh_lpn_scorr, c->pipe_lpn_scorr)) {
        return fail("failed to build lpn_sparse_corr pipeline");
    }
    const spv_ref spv_dops{SPV_LPN_DENOISE_OPS, sizeof(SPV_LPN_DENOISE_OPS)};
    if (!make_simple_pipe(3, PUSH_BYTES_16, spv_dops, c->dsl_lpn_dops, c->pl_lpn_dops, c->sh_lpn_dops, c->pipe_lpn_dops)) {
        return fail("failed to build lpn_denoise_ops pipeline");
    }

    const uint32_t total_sets = 2 + 2 * MAX_BATCH_PLANES + 2 + 11;
    const uint32_t total_desc = (2 + 2 * MAX_BATCH_PLANES) * N_BIND + N_BIND_LIFT + N_BIND_SETTLE + 49;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_desc};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = total_sets;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    vkCreateDescriptorPool(c->dev, &dpi, nullptr, &c->dpool);
    auto alloc_set = [&](VkDescriptorSetLayout lay, VkDescriptorSet & out_set) -> bool {
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = c->dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &lay;
        return vkAllocateDescriptorSets(c->dev, &dai, &out_set) == VK_SUCCESS;
    };
    for (auto & sl : c->sl) {
        if (!alloc_set(c->dsl, sl.dset)) return fail("vkAllocateDescriptorSets failed");
    }
    for (int i = 0; i < MAX_BATCH_PLANES; ++i) {
        if (!alloc_set(c->dsl, c->b_mine_dset[i]) || !alloc_set(c->dsl, c->b_den_dset[i])) return fail("vkAllocateDescriptorSets batch failed");
    }
    if (!alloc_set(c->dsl_lift, c->b_lift_dset) || !alloc_set(c->dsl_settle, c->s_dset)) return fail("vkAllocateDescriptorSets aux failed");
    if (!alloc_set(c->dsl_lpn_gemm, c->l_gemm_dset[0]) || !alloc_set(c->dsl_lpn_gemm, c->l_gemm_dset[1]) ||
        !alloc_set(c->dsl_lpn_slab, c->l_slab_dset[0]) || !alloc_set(c->dsl_lpn_slab, c->l_slab_dset[1]) ||
        !alloc_set(c->dsl_lpn_dops, c->l_dops_dset[0]) || !alloc_set(c->dsl_lpn_dops, c->l_dops_dset[1]) ||
        !alloc_set(c->dsl, c->l_mine_dset[0]) || !alloc_set(c->dsl, c->l_mine_dset[1]) ||
        !alloc_set(c->dsl_lpn_sadd, c->l_sadd_dset) || !alloc_set(c->dsl_lpn_dots, c->l_dots_dset) ||
        !alloc_set(c->dsl_lpn_scorr, c->l_scorr_dset)) {
        return fail("vkAllocateDescriptorSets LPN failed");
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;
    vkCreateCommandPool(c->dev, &cpci, nullptr, &c->cpool);
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = c->cpool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    vkAllocateCommandBuffers(c->dev, &cbi, &c->cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(c->dev, &fci, nullptr, &c->fence);
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    for (auto & sl : c->sl) {
        vkAllocateCommandBuffers(c->dev, &cbi, &sl.cb);
        vkCreateFence(c->dev, &fci, nullptr, &sl.fence);
        vkCreateQueryPool(c->dev, &qpi, nullptr, &sl.qpool);
    }
    vkAllocateCommandBuffers(c->dev, &cbi, &c->b_cb);
    vkCreateFence(c->dev, &fci, nullptr, &c->b_fence);
    vkCreateQueryPool(c->dev, &qpi, nullptr, &c->b_qpool);
    vkAllocateCommandBuffers(c->dev, &cbi, &c->s_cb);
    vkCreateFence(c->dev, &fci, nullptr, &c->s_fence);
    vkCreateQueryPool(c->dev, &qpi, nullptr, &c->s_qpool);
    vkAllocateCommandBuffers(c->dev, &cbi, &c->l_cb);
    vkCreateFence(c->dev, &fci, nullptr, &c->l_fence);
    vkCreateQueryPool(c->dev, &qpi, nullptr, &c->l_qpool);
    qpi.queryCount = 4; // [0,1] mine span, [2,3] denoise span of one asynchronous LPN solve
    vkCreateQueryPool(c->dev, &qpi, nullptr, &c->la_qpool);
    if (!buf_ensure(c, c->dummy, 256, false, err)) return fail(err);

    c->desc = std::string(props.deviceName) + ", Vulkan " + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." +
              std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." + std::to_string(VK_API_VERSION_PATCH(props.apiVersion)) +
              ", dpw_mine 256 invocations/workgroup, row tiles 16/32/64/128, " + (c->dot4 ? "int8 dot4" : "scalar int8");
    return c;
}

void gpu_free(gpu_ctx * c) {
    if (!c) return;
    if (c->dev) {
        vkDeviceWaitIdle(c->dev);
        for (auto & sl : c->sl) {
            for (buf * b : {&sl.d_a1, &sl.d_pl, &sl.d_fr, &sl.d_mid, &sl.d_c, &sl.d_best, &sl.up, &sl.down}) buf_free(c, *b);
            if (sl.qpool) vkDestroyQueryPool(c->dev, sl.qpool, nullptr);
            if (sl.fence) vkDestroyFence(c->dev, sl.fence, nullptr);
        }
        for (buf * b : {&c->up, &c->dummy, &c->b_up, &c->b_dev_in, &c->b_dev_out, &c->b_down,
                        &c->s_up, &c->s_dev_in, &c->s_dev_out, &c->s_down,
                        &c->l_up, &c->l_down, &c->l_dev_in, &c->l_dev_out, &c->l_dev_aux}) {
            buf_free(c, *b);
        }
        if (c->l_qpool) vkDestroyQueryPool(c->dev, c->l_qpool, nullptr);
        if (c->la_qpool) vkDestroyQueryPool(c->dev, c->la_qpool, nullptr);
        if (c->l_fence) vkDestroyFence(c->dev, c->l_fence, nullptr);
        if (c->b_qpool) vkDestroyQueryPool(c->dev, c->b_qpool, nullptr);
        if (c->b_fence) vkDestroyFence(c->dev, c->b_fence, nullptr);
        if (c->s_qpool) vkDestroyQueryPool(c->dev, c->s_qpool, nullptr);
        if (c->s_fence) vkDestroyFence(c->dev, c->s_fence, nullptr);
        if (c->fence) vkDestroyFence(c->dev, c->fence, nullptr);
        if (c->cpool) vkDestroyCommandPool(c->dev, c->cpool, nullptr);
        if (c->dpool) vkDestroyDescriptorPool(c->dev, c->dpool, nullptr);
        for (int v = 0; v < N_LPN_TM; ++v) {
            if (c->lpn_pipe[v]) vkDestroyPipeline(c->dev, c->lpn_pipe[v], nullptr);
        }
        for (int v = 0; v < N_TM; ++v) {
            if (c->pipe[v]) vkDestroyPipeline(c->dev, c->pipe[v], nullptr);
            if (c->shader[v]) vkDestroyShaderModule(c->dev, c->shader[v], nullptr);
        }
        auto destroy_simple = [&](VkPipeline p, VkShaderModule s, VkPipelineLayout pl, VkDescriptorSetLayout dsl) {
            if (p) vkDestroyPipeline(c->dev, p, nullptr);
            if (s) vkDestroyShaderModule(c->dev, s, nullptr);
            if (pl) vkDestroyPipelineLayout(c->dev, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(c->dev, dsl, nullptr);
        };
        destroy_simple(c->pipe_lift, c->sh_lift, c->playout_lift, c->dsl_lift);
        destroy_simple(c->pipe_settle, c->sh_settle, c->playout_settle, c->dsl_settle);
        destroy_simple(c->pipe_lpn_gemm, c->sh_lpn_gemm, c->pl_lpn_gemm, c->dsl_lpn_gemm);
        destroy_simple(c->pipe_lpn_slab, c->sh_lpn_slab, c->pl_lpn_slab, c->dsl_lpn_slab);
        destroy_simple(c->pipe_lpn_sadd, c->sh_lpn_sadd, c->pl_lpn_sadd, c->dsl_lpn_sadd);
        destroy_simple(c->pipe_lpn_dots, c->sh_lpn_dots, c->pl_lpn_dots, c->dsl_lpn_dots);
        destroy_simple(c->pipe_lpn_scorr, c->sh_lpn_scorr, c->pl_lpn_scorr, c->dsl_lpn_scorr);
        destroy_simple(c->pipe_lpn_dops, c->sh_lpn_dops, c->pl_lpn_dops, c->dsl_lpn_dops);
        if (c->playout) vkDestroyPipelineLayout(c->dev, c->playout, nullptr);
        if (c->dsl) vkDestroyDescriptorSetLayout(c->dev, c->dsl, nullptr);
        vkDestroyDevice(c->dev, nullptr);
    }
    if (c->inst) vkDestroyInstance(c->inst, nullptr);
    delete c;
}

std::string gpu_desc(const gpu_ctx * c) { return c ? c->desc : "none"; }

int gpu_device_index(const gpu_ctx * c) { return c ? c->dev_index : -1; }

int gpu_row_multiple(const gpu_ctx *) { return SUB; }

gpu_weight * gpu_weight_upload(gpu_ctx * c, const tern_weight & w) {
    gpu_weight * gw = new gpu_weight();
    gw->ctx = c;
    gw->n = w.n;
    gw->k = w.k;
    const size_t nb = (size_t) w.n * (size_t) (w.k / R);
    std::string err;
    bool ok = upload_now(c, gw->blocks, w.blocks, nb * PTQ1_BLOCK_BYTES, err);
    gw->has_q = !w.q.empty();
    if (ok && gw->has_q) ok = upload_now(c, gw->q, w.q.data(), nb, err);
    if (!ok) {
        fprintf(stderr, "dark-pouw: Vulkan weight upload failed: %s\n", err.c_str());
        gpu_weight_free(gw);
        return nullptr;
    }
    return gw;
}

void gpu_weight_free(gpu_weight * gw) {
    if (!gw) return;
    if (gw->ctx) {
        buf_free(gw->ctx, gw->blocks);
        buf_free(gw->ctx, gw->q);
    }
    delete gw;
}

bool gpu_async(const gpu_ctx *) { return true; }

static bool mine_begin(gpu_ctx * c, int slot_idx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                       const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out, std::string & err) {
    if (slot_idx < 0 || slot_idx > 1 || c->sl[slot_idx].pending) {
        err = "slot busy or out of range";
        return false;
    }
    auto & S = c->sl[slot_idx];
    S.t0 = now_ms();
    if (m <= 0 || m % SUB || k % R || n % R || (gw && (gw->n != n || gw->k != k)) || n_out > m) {
        err = "bad shape";
        return false;
    }
    if (flags & GPU_NOWEIGHT) {
        err = "GPU_NOWEIGHT (stacked-H cheater) has no Vulkan kernel variant";
        return false;
    }
    if (!gw) {
        err = "no weight";
        return false;
    }
    const int64_t mt = row_tiles(m), nt = n / R, kt = k / R;
    if (mt > 65535 || nt > 65535 || kt > 65535) {
        err = "grid exceeds the 16-bit tile indices of the ticket";
        return false;
    }
    // A job of at most 64 rows is one short row tile: run the smallest variant that holds it.
    int var = N_TM - 1;
    if (mt == 1) {
        for (int v = 0; v < N_TM; ++v) {
            if (m <= TM_ROWS[v]) { var = v; break; }
        }
    }
    const size_t mk = (size_t) (m * k), rn = (size_t) R * n;
    const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
    const size_t c_bytes = (size_t) n_out_buf * n, best_bytes = (size_t) (mt * nt) * 24;
    std::vector<uint8_t> mid(200 + 4 * NH_KEY_WORDS, 0);
    uint64_t ms[25];
    h.ticket_midstate(ms);
    memcpy(mid.data(), ms, sizeof(ms));
    auto al = [](size_t x) { return (x + 15) / 16 * 16; };
    // Staging layout: a1 | pl | fr | mid, each 16-byte aligned.
    const size_t o_a1 = 0, o_pl = al(mk), o_fr = o_pl + al(mk), o_mid = o_fr + al(rn), up_bytes = o_mid + al(mid.size());
    if (!buf_ensure(c, S.d_a1, mk, false, err) || !buf_ensure(c, S.d_pl, mk, false, err) || !buf_ensure(c, S.d_fr, rn, false, err) ||
        !buf_ensure(c, S.d_mid, mid.size(), false, err) || !buf_ensure(c, S.d_c, c_bytes, false, err) || !buf_ensure(c, S.d_best, best_bytes, false, err) ||
        !buf_ensure(c, S.up, up_bytes, true, err) || !buf_ensure(c, S.down, al(c_bytes) + best_bytes, true, err)) {
        return false;
    }
    uint8_t * up = (uint8_t *) S.up.map;
    const bool w_only = (flags & GPU_WONLY) != 0;
    memcpy(up + o_a1, a1, mk);
    if (!w_only) {
        memcpy(up + o_pl, pl, mk);
        memcpy(up + o_fr, fr, rn);
    }
    memcpy(up + o_mid, mid.data(), mid.size());

    const buf * bind[N_BIND] = {&S.d_a1, &S.d_pl, &gw->blocks, gw->has_q ? &gw->q : &c->dummy, &S.d_fr, &S.d_mid, &S.d_c, &S.d_best};
    VkDescriptorBufferInfo dbi[N_BIND];
    VkWriteDescriptorSet wr[N_BIND];
    for (uint32_t i = 0; i < N_BIND; ++i) {
        dbi[i] = VkDescriptorBufferInfo{bind[i]->b, 0, VK_WHOLE_SIZE};
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = S.dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, N_BIND, wr, 0, nullptr);
    const uint32_t push[12] = {(uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out, PRIMES[t], (uint32_t) t,
                               (uint32_t) ((flags & (GPU_HASH | GPU_RUNSUM)) | (gw->has_q ? F_Q : 0) | ((flags & GPU_WONLY) ? F_WONLY : 0)),
                               (uint32_t) kt, (uint32_t) target, (uint32_t) (target >> 32), 0, 0};

    VkCommandBuffer cb = S.cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, S.qpool, 0, 2);
    VkBufferCopy cps[4] = {{o_a1, 0, (VkDeviceSize) al(mk)}, {o_pl, 0, (VkDeviceSize) al(mk)}, {o_fr, 0, (VkDeviceSize) al(rn)}, {o_mid, 0, (VkDeviceSize) mid.size()}};
    vkCmdCopyBuffer(cb, S.up.b, S.d_a1.b, 1, &cps[0]);
    if (!w_only) {
        vkCmdCopyBuffer(cb, S.up.b, S.d_pl.b, 1, &cps[1]);
        vkCmdCopyBuffer(cb, S.up.b, S.d_fr.b, 1, &cps[2]);
    }
    vkCmdCopyBuffer(cb, S.up.b, S.d_mid.b, 1, &cps[3]);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe[var]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &S.dset, 0, nullptr);
    vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, S.qpool, 0);
    vkCmdDispatch(cb, (uint32_t) nt, (uint32_t) mt, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, S.qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy dc{0, 0, std::min<VkDeviceSize>((VkDeviceSize) al(c_bytes), S.d_c.size)};
    vkCmdCopyBuffer(cb, S.d_c.b, S.down.b, 1, &dc);
    VkBufferCopy db{0, (VkDeviceSize) al(c_bytes), (VkDeviceSize) best_bytes};
    vkCmdCopyBuffer(cb, S.d_best.b, S.down.b, 1, &db);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);
    if (!submit(c, cb, S.fence, err)) return false;
    S.pending = true;
    S.mt = mt;
    S.nt = nt;
    S.c_bytes = c_bytes;
    S.c_off_best = al(c_bytes);
    return true;
}

bool gpu_mine_plane_begin(gpu_ctx * c, int slot_idx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                          const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out, std::string & err) {
    return mine_begin(c, slot_idx, gw, m, k, n, t, h, a1, pl, fr, target, flags, n_out, err);
}

static bool mine_end(gpu_ctx * c, int slot_idx, std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    if (slot_idx < 0 || slot_idx > 1 || !c->sl[slot_idx].pending) {
        err = "no plane in flight on this slot";
        return false;
    }
    auto & S = c->sl[slot_idx];
    S.pending = false;
    if (!wait_fence(c, S.fence, err)) return false;
    uint64_t tsv[2] = {0, 0};
    if (vkGetQueryPoolResults(c->dev, S.qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        run.gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
    }
    const uint8_t * down = (const uint8_t *) S.down.map;
    c_prime.resize(S.c_bytes);
    memcpy(c_prime.data(), down, S.c_bytes);
    const uint32_t * gb = (const uint32_t *) (down + S.c_off_best);
    const int64_t mt = S.mt, nt = S.nt;
    st = mine_stats();
    if (per_tile) per_tile->assign((size_t) (mt * nt), mine_stats());
    for (int64_t q = 0; q < mt * nt; ++q) {
        const uint32_t * o = gb + 6 * q;
        mine_stats s;
        s.best = (uint64_t) o[0] | ((uint64_t) o[1] << 32);
        s.winners = o[2];
        s.subtiles = o[5];
        s.bi = (uint16_t) (q / nt);
        s.bj = (uint16_t) (q % nt);
        s.bl = (uint16_t) o[3];
        s.su = (uint8_t) (o[4] / 8);
        s.sv = (uint8_t) (o[4] % 8);
        st.merge(s);
        if (per_tile) (*per_tile)[(size_t) q] = s;
    }
    run.wall_ms = now_ms() - S.t0;
    return true;
}

bool gpu_mine_plane_end(gpu_ctx * c, int slot_idx, std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    return mine_end(c, slot_idx, c_prime, st, per_tile, run, err);
}

static bool ensure_lpn_pipe(gpu_ctx * c, int var, std::string & err) {
    if (var < 0 || var >= N_LPN_TM) {
        err = "LPN tile variant out of range";
        return false;
    }
    if (c->lpn_pipe[var]) return true;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(c->phys, &props);
    const uint32_t tm = TM_ROWS[var];
    const uint32_t sa_words = 5u * 4u * 68u;
    const uint32_t sb_words = 4u * 4u * 132u;
    const uint32_t shared = std::max(sa_words + sb_words, tm * (uint32_t) LPN_TN) * 4u;
    if (shared > props.limits.maxComputeSharedMemorySize ||
            256u > std::min(props.limits.maxComputeWorkGroupInvocations, props.limits.maxComputeWorkGroupSize[0])) {
        err = "Vulkan workgroup limits are too small for this LPN tile";
        return false;
    }
    const auto & spv = LPN_SPV[var][c->dot4];
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = spv.bytes;
    sm.pCode = spv.code;
    VkShaderModule shader = VK_NULL_HANDLE;
    auto r = vkCreateShaderModule(c->dev, &sm, nullptr, &shader);
    if (r != VK_SUCCESS) { err = vkerr("LPN shader", r); return false; }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = shader;
    ci.stage.pName = "main";
    ci.layout = c->playout;
    r = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &ci, nullptr, &c->lpn_pipe[var]);
    vkDestroyShaderModule(c->dev, shader, nullptr);
    if (r != VK_SUCCESS) { err = vkerr("LPN pipeline", r); return false; }
    return true;
}

static int pick_lpn_tm_var(int64_t m) {
    if (m <= 16) return 0;
    if (m <= 32) return 1;
    return 2; // TM = 64 multi-tile dispatch for all m > 32
}

static bool dispatch_lpn_chunked(
        gpu_ctx * c, VkPipeline pipe, VkDescriptorSet dset,
        VkCommandBuffer cb, VkFence fence, VkQueryPool qpool,
        int64_t m, int64_t k, int64_t n, int64_t n_out,
        uint32_t flags, uint64_t target, int tm, int tn,
        VkBuffer up_src, VkBuffer up_dst, VkDeviceSize up_bytes,
        double & gpu_ms_accum, std::string & err) {
    const int64_t kt = k / R;
    const int64_t wg_mt = (m + tm - 1) / tm;
    const int64_t wg_nt = n / tn;
    // Cap work per vkQueueSubmit so no single dispatch approaches Linux AMDGPU TDR.
    const bool w_only = (flags & F_WONLY) != 0u;
    const int64_t mac_budget = w_only ? 18000000000LL : 6000000000LL;
    const int64_t tile_macs = std::max<int64_t>(1, (int64_t) tm * tn * k);
    const int64_t max_tiles = std::max<int64_t>(1, (mac_budget + tile_macs - 1) / tile_macs);
    const int64_t step_y = wg_nt <= max_tiles ? std::max<int64_t>(1, max_tiles / wg_nt) : 1;
    const int64_t step_x = wg_nt <= max_tiles ? wg_nt : max_tiles;

    bool did_upload = (up_bytes == 0);
    for (int64_t gy0 = 0; gy0 < wg_mt; gy0 += step_y) {
        const int64_t ny = std::min(step_y, wg_mt - gy0);
        for (int64_t gx0 = 0; gx0 < wg_nt; gx0 += step_x) {
            const int64_t nx = std::min(step_x, wg_nt - gx0);
            const uint32_t push[12] = {
                (uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out,
                M31, 0u, flags, (uint32_t) kt,
                (uint32_t) target, (uint32_t) (target >> 32),
                (uint32_t) gx0, (uint32_t) gy0
            };
            begin_cb(cb);
            vkCmdResetQueryPool(cb, qpool, 0, 2);
            if (!did_upload) {
                VkBufferCopy cp_in{0, 0, up_bytes};
                vkCmdCopyBuffer(cb, up_src, up_dst, 1, &cp_in);
                barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                did_upload = true;
            }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &dset, 0, nullptr);
            vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
            vkCmdDispatch(cb, (uint32_t) nx, (uint32_t) ny, 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            vkEndCommandBuffer(cb);
            if (!submit(c, cb, fence, err) || !wait_fence(c, fence, err)) return false;
            uint64_t tsv[2] = {0, 0};
            if (vkGetQueryPoolResults(c->dev, qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                gpu_ms_accum += (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
            }
        }
    }
    return true;
}

// One command buffer per TDR-sized chunk, submitted without a fence: the queue runs submissions in order, so the
// chunks of an asynchronous LPN solve serialize without the host waiting between them. ts_idx >= 0 writes a span
// timestamp into la_qpool at the top of the first chunk (0 starts the mine span; 1 ends it and starts the denoise).
static bool record_lpn_chunks(gpu_ctx * c, VkPipeline pipe, VkDescriptorSet dset,
                              int64_t m, int64_t k, int64_t n, int64_t n_out, uint32_t flags, uint64_t target, int tm, int tn,
                              VkBuffer up_src, VkBuffer up_dst, VkDeviceSize up_bytes, int ts_idx,
                              std::vector<VkCommandBuffer> & cbs, std::string & err) {
    const int64_t kt = k / R;
    const int64_t wg_mt = (m + tm - 1) / tm;
    const int64_t wg_nt = n / tn;
    const bool w_only = (flags & F_WONLY) != 0u;
    const int64_t mac_budget = w_only ? 18000000000LL : 6000000000LL;
    const int64_t tile_macs = std::max<int64_t>(1, (int64_t) tm * tn * k);
    const int64_t max_tiles = std::max<int64_t>(1, (mac_budget + tile_macs - 1) / tile_macs);
    const int64_t step_y = wg_nt <= max_tiles ? std::max<int64_t>(1, max_tiles / wg_nt) : 1;
    const int64_t step_x = wg_nt <= max_tiles ? wg_nt : max_tiles;

    bool did_upload = (up_bytes == 0);
    for (int64_t gy0 = 0; gy0 < wg_mt; gy0 += step_y) {
        const int64_t ny = std::min(step_y, wg_mt - gy0);
        for (int64_t gx0 = 0; gx0 < wg_nt; gx0 += step_x) {
            const int64_t nx = std::min(step_x, wg_nt - gx0);
            const uint32_t push[12] = {
                (uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out,
                M31, 0u, flags, (uint32_t) kt,
                (uint32_t) target, (uint32_t) (target >> 32),
                (uint32_t) gx0, (uint32_t) gy0
            };
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = c->cpool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer cb;
            if (vkAllocateCommandBuffers(c->dev, &ai, &cb) != VK_SUCCESS) {
                err = "vkAllocateCommandBuffers LPN chunk failed";
                return false;
            }
            cbs.push_back(cb);
            begin_cb(cb);
            if (!did_upload) {
                VkBufferCopy cp_in{0, 0, up_bytes};
                vkCmdCopyBuffer(cb, up_src, up_dst, 1, &cp_in);
                barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                did_upload = true;
            }
            if (ts_idx >= 0) {
                if (ts_idx == 0) vkCmdResetQueryPool(cb, c->la_qpool, 0, 4);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->la_qpool, ts_idx);
                if (ts_idx == 1) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->la_qpool, 2); // denoise span start
                ts_idx = -1;
            }
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &dset, 0, nullptr);
            vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
            vkCmdDispatch(cb, (uint32_t) nx, (uint32_t) ny, 1);
            vkEndCommandBuffer(cb);
            if (!submit(c, cb, VK_NULL_HANDLE, err)) return false;
        }
    }
    return true;
}

static void reduce_lpn_best(const uint32_t * gb, int64_t wg_mt, int64_t wg_nt, int tm, int tn, mine_stats & st) {
    st = mine_stats();
    for (int64_t gy = 0; gy < wg_mt; ++gy) {
        const uint16_t bi = (uint16_t) ((gy * tm) / R);
        for (int64_t gx = 0; gx < wg_nt; ++gx) {
            const uint32_t * o = gb + 6 * (gy * wg_nt + gx);
            mine_stats s;
            s.best = (uint64_t) o[0] | ((uint64_t) o[1] << 32);
            s.winners = o[2];
            s.subtiles = o[5];
            s.bi = bi;
            s.bj = (uint16_t) ((gx * tn) / R);
            s.bl = (uint16_t) o[3];
            s.su = (uint8_t) (o[4] / 8);
            s.sv = (uint8_t) (o[4] % 8);
            st.merge(s);
        }
    }
}

bool gpu_lpn_mine(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                  const uint32_t * a1, const uint32_t * pl, const uint32_t * fr, uint64_t target, int flags, int64_t n_out,
                  std::vector<uint32_t> & out, mine_stats & st, gpu_run & run, std::string & err) {
    const double t0 = now_ms();
    if (!c || !gw || !a1 || !lpn_shape(m, k, n) || gw->k != k || gw->n != n || n_out <= 0 || n_out > m ||
        (flags & ~(GPU_HASH | GPU_WONLY)) || (!(flags & GPU_WONLY) && (!pl || !fr))) {
        err = "invalid LPN operands";
        return false;
    }
    const int var = pick_lpn_tm_var(m);
    if (!ensure_lpn_pipe(c, var, err)) return false;
    const int tm = TM_ROWS[var];
    const int64_t wg_mt = (m + tm - 1) / tm;
    const int64_t wg_nt = n / LPN_TN;
    const bool w_only = (flags & GPU_WONLY) != 0;

    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };
    const size_t b_mk = (size_t) m * (size_t) k * sizeof(uint32_t);
    const size_t b_fr = (size_t) R * (size_t) n * sizeof(uint32_t);
    const size_t b_mid = 200;
    const size_t b_c = (size_t) n_out * (size_t) n * sizeof(uint32_t);
    const size_t b_best = (size_t) (wg_mt * wg_nt) * 24;

    size_t in_off = 0;
    const size_t o_a1 = in_off; in_off += al(b_mk);
    const size_t o_pl = in_off; if (!w_only) in_off += al(b_mk);
    const size_t o_fr = in_off; if (!w_only) in_off += al(b_fr);
    const size_t o_mid = in_off; in_off += al(b_mid);
    const size_t o_c = 0, o_best = al(b_c), out_off = o_best + al(b_best);

    if (!buf_ensure(c, c->l_up, in_off, true, err) || !buf_ensure(c, c->l_dev_in, in_off, false, err) ||
        !buf_ensure(c, c->l_dev_out, out_off, false, err) || !buf_ensure(c, c->l_down, out_off, true, err)) {
        return false;
    }
    uint8_t * up = (uint8_t *) c->l_up.map;
    memcpy(up + o_a1, a1, b_mk);
    if (!w_only) {
        memcpy(up + o_pl, pl, b_mk);
        memcpy(up + o_fr, fr, b_fr);
    }
    uint64_t ms[25];
    lpn_midstate(h, ms);
    memcpy(up + o_mid, ms, sizeof(ms));

    const VkBuffer wq_b = gw->has_q ? gw->q.b : c->dummy.b;
    VkDescriptorBufferInfo dbi[N_BIND] = {
        {c->l_dev_in.b, o_a1, al(b_mk)},
        {w_only ? c->dummy.b : c->l_dev_in.b, w_only ? 0 : o_pl, w_only ? VK_WHOLE_SIZE : al(b_mk)},
        {gw->blocks.b, 0, VK_WHOLE_SIZE},
        {wq_b, 0, VK_WHOLE_SIZE},
        {w_only ? c->dummy.b : c->l_dev_in.b, w_only ? 0 : o_fr, w_only ? VK_WHOLE_SIZE : al(b_fr)},
        {c->l_dev_in.b, o_mid, al(b_mid)},
        {c->l_dev_out.b, o_c, al(b_c)},
        {c->l_dev_out.b, o_best, al(b_best)},
    };
    VkWriteDescriptorSet wr[N_BIND];
    for (uint32_t i = 0; i < N_BIND; ++i) {
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = c->l_mine_dset[0];
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, N_BIND, wr, 0, nullptr);

    const uint32_t kflags = (uint32_t) ((flags & GPU_HASH) | (gw->has_q ? F_Q : 0) | (w_only ? F_WONLY : 0));
    run.gpu_ms = 0;
    if (!dispatch_lpn_chunked(c, c->lpn_pipe[var], c->l_mine_dset[0], c->l_cb, c->l_fence, c->l_qpool,
                              m, k, n, n_out, kflags, target, tm, LPN_TN,
                              c->l_up.b, c->l_dev_in.b, (VkDeviceSize) in_off, run.gpu_ms, err)) {
        return false;
    }

    VkCommandBuffer cb = c->l_cb;
    begin_cb(cb);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_off};
    vkCmdCopyBuffer(cb, c->l_dev_out.b, c->l_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);
    if (!submit(c, cb, c->l_fence, err) || !wait_fence(c, c->l_fence, err)) return false;

    const uint8_t * down = (const uint8_t *) c->l_down.map;
    out.resize((size_t) n_out * (size_t) n);
    memcpy(out.data(), down + o_c, b_c);
    reduce_lpn_best((const uint32_t *) (down + o_best), wg_mt, wg_nt, tm, LPN_TN, st);
    run.wall_ms = now_ms() - t0;
    return true;
}

bool gpu_mine_plane(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    return gpu_mine_plane_begin(c, 0, gw, m, k, n, t, h, a1, pl, fr, target, flags, n_out, err) && gpu_mine_plane_end(c, 0, c_prime, st, per_tile, run, err);
}

bool gpu_mine_batch_begin(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                          const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                          const int8_t * lift_limbs, int64_t lift_rows, std::string & err) {
    if (!c || c->b_pending) {
        err = "batch slot busy";
        return false;
    }
    const double t0 = now_ms();
    const int np = (int) planes.size();
    if (!gw || np <= 0 || np > MAX_BATCH_PLANES || m <= 0 || m % SUB || k % R || n % R || gw->n != n || gw->k != k || n_out > m) {
        err = "bad batch shape";
        return false;
    }
    const int64_t mt = row_tiles(m), nt = n / R, kt = k / R;
    if (mt > 65535 || nt > 65535 || kt > 65535) {
        err = "grid exceeds 16-bit tile indices";
        return false;
    }
    int var = N_TM - 1;
    if (mt == 1) {
        for (int v = 0; v < N_TM; ++v) {
            if (m <= TM_ROWS[v]) { var = v; break; }
        }
    }
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };
    const size_t mk = (size_t) (m * k), rn = (size_t) R * (size_t) n;
    const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
    const size_t c_bytes = (size_t) n_out_buf * (size_t) n, best_bytes = (size_t) (mt * nt) * 24;
    const size_t mid_bytes = (size_t) 200 + 4 * NH_KEY_WORDS;
    const bool do_lift = lift_limbs != nullptr && lift_rows > 0;
    const size_t lift_in_bytes = do_lift ? (size_t) lift_rows * (size_t) k : 0;
    const size_t lift_out_bytes = do_lift ? (size_t) lift_rows * (size_t) n * sizeof(int32_t) : 0;

    size_t in_off = 0;
    const size_t o_mid = in_off; in_off += al(mid_bytes);
    size_t o_a1[MAX_BATCH_PLANES], o_pl[MAX_BATCH_PLANES], o_fr[MAX_BATCH_PLANES], o_d[MAX_BATCH_PLANES];
    for (int pi = 0; pi < np; ++pi) {
        o_a1[pi] = in_off; in_off += al(mk);
        o_pl[pi] = in_off; in_off += al(mk);
        o_fr[pi] = in_off; in_off += al(rn);
        if (planes[(size_t) pi].d_rows) {
            o_d[pi] = in_off; in_off += al(mk);
        } else {
            o_d[pi] = 0;
        }
    }
    const size_t o_lift_in = in_off;
    if (do_lift) in_off += al(lift_in_bytes);

    size_t out_off = 0;
    size_t o_c[MAX_BATCH_PLANES], o_best[MAX_BATCH_PLANES], o_dw[MAX_BATCH_PLANES], o_dbest[MAX_BATCH_PLANES];
    for (int pi = 0; pi < np; ++pi) {
        o_c[pi] = out_off; out_off += al(c_bytes);
        o_best[pi] = out_off; out_off += al(best_bytes);
        if (planes[(size_t) pi].d_rows) {
            o_dw[pi] = out_off; out_off += al(c_bytes);
            o_dbest[pi] = out_off; out_off += al(best_bytes);
        } else {
            o_dw[pi] = 0;
            o_dbest[pi] = 0;
        }
    }
    const size_t o_lift_out = out_off;
    if (do_lift) out_off += al(lift_out_bytes);

    if (!buf_ensure(c, c->b_up, in_off, true, err) || !buf_ensure(c, c->b_dev_in, in_off, false, err) ||
        !buf_ensure(c, c->b_dev_out, out_off, false, err) || !buf_ensure(c, c->b_down, out_off, true, err)) {
        return false;
    }

    uint8_t * up = (uint8_t *) c->b_up.map;
    uint64_t ms[25];
    h.ticket_midstate(ms);
    memset(up + o_mid, 0, mid_bytes);
    memcpy(up + o_mid, ms, sizeof(ms));
    for (int pi = 0; pi < np; ++pi) {
        const auto & bp = planes[(size_t) pi];
        memcpy(up + o_a1[pi], bp.a1, mk);
        memcpy(up + o_pl[pi], bp.pl, mk);
        memcpy(up + o_fr[pi], bp.fr, rn);
        if (bp.d_rows) memcpy(up + o_d[pi], bp.d_rows, mk);
    }
    if (do_lift) {
        memcpy(up + o_lift_in, lift_limbs, lift_in_bytes);
    }

    std::vector<VkDescriptorBufferInfo> dbis;
    std::vector<VkWriteDescriptorSet> wrs;
    dbis.reserve((size_t) (2 * np * N_BIND + N_BIND_LIFT));
    wrs.reserve((size_t) (2 * np * N_BIND + N_BIND_LIFT));
    auto bind_one = [&](VkDescriptorSet dset, uint32_t binding, VkBuffer b, VkDeviceSize off, VkDeviceSize rng) {
        dbis.push_back(VkDescriptorBufferInfo{b, off, rng});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dset;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wrs.push_back(w);
    };
    const VkBuffer wq_buf = gw->has_q ? gw->q.b : c->dummy.b;
    for (int pi = 0; pi < np; ++pi) {
        bind_one(c->b_mine_dset[pi], 0, c->b_dev_in.b, o_a1[pi], al(mk));
        bind_one(c->b_mine_dset[pi], 1, c->b_dev_in.b, o_pl[pi], al(mk));
        bind_one(c->b_mine_dset[pi], 2, gw->blocks.b, 0, VK_WHOLE_SIZE);
        bind_one(c->b_mine_dset[pi], 3, wq_buf, 0, VK_WHOLE_SIZE);
        bind_one(c->b_mine_dset[pi], 4, c->b_dev_in.b, o_fr[pi], al(rn));
        bind_one(c->b_mine_dset[pi], 5, c->b_dev_in.b, o_mid, al(mid_bytes));
        bind_one(c->b_mine_dset[pi], 6, c->b_dev_out.b, o_c[pi], al(c_bytes));
        bind_one(c->b_mine_dset[pi], 7, c->b_dev_out.b, o_best[pi], al(best_bytes));
        if (planes[(size_t) pi].d_rows) {
            bind_one(c->b_den_dset[pi], 0, c->b_dev_in.b, o_d[pi], al(mk));
            bind_one(c->b_den_dset[pi], 1, c->b_dev_in.b, o_pl[pi], al(mk));
            bind_one(c->b_den_dset[pi], 2, gw->blocks.b, 0, VK_WHOLE_SIZE);
            bind_one(c->b_den_dset[pi], 3, wq_buf, 0, VK_WHOLE_SIZE);
            bind_one(c->b_den_dset[pi], 4, c->b_dev_in.b, o_fr[pi], al(rn));
            bind_one(c->b_den_dset[pi], 5, c->b_dev_in.b, o_mid, al(mid_bytes));
            bind_one(c->b_den_dset[pi], 6, c->b_dev_out.b, o_dw[pi], al(c_bytes));
            bind_one(c->b_den_dset[pi], 7, c->b_dev_out.b, o_dbest[pi], al(best_bytes));
        }
    }
    if (do_lift) {
        bind_one(c->b_lift_dset, 0, c->b_dev_in.b, o_lift_in, al(lift_in_bytes));
        bind_one(c->b_lift_dset, 1, gw->blocks.b, 0, VK_WHOLE_SIZE);
        bind_one(c->b_lift_dset, 2, wq_buf, 0, VK_WHOLE_SIZE);
        bind_one(c->b_lift_dset, 3, c->b_dev_out.b, o_lift_out, al(lift_out_bytes));
    }
    for (size_t i = 0; i < wrs.size(); ++i) wrs[i].pBufferInfo = &dbis[i];
    vkUpdateDescriptorSets(c->dev, (uint32_t) wrs.size(), wrs.data(), 0, nullptr);

    VkCommandBuffer cb = c->b_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->b_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) in_off};
    vkCmdCopyBuffer(cb, c->b_up.b, c->b_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->b_qpool, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe[var]);
    for (int pi = 0; pi < np; ++pi) {
        const int t = planes[(size_t) pi].t;
        const uint32_t push[12] = {(uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out, PRIMES[t], (uint32_t) t,
                                   (uint32_t) ((flags & (GPU_HASH | GPU_RUNSUM)) | (gw->has_q ? F_Q : 0)),
                                   (uint32_t) kt, (uint32_t) target, (uint32_t) (target >> 32), 0, 0};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &c->b_mine_dset[pi], 0, nullptr);
        vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
        vkCmdDispatch(cb, (uint32_t) nt, (uint32_t) mt, 1);
    }
    for (int pi = 0; pi < np; ++pi) {
        if (!planes[(size_t) pi].d_rows) continue;
        const int t = planes[(size_t) pi].t;
        const uint32_t push[12] = {(uint32_t) m, (uint32_t) k, (uint32_t) n, (uint32_t) n_out, PRIMES[t], (uint32_t) t,
                                   (uint32_t) (gw->has_q ? F_Q : 0),
                                   (uint32_t) kt, 0, 0, 0, 0};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout, 0, 1, &c->b_den_dset[pi], 0, nullptr);
        vkCmdPushConstants(cb, c->playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES, push);
        vkCmdDispatch(cb, (uint32_t) nt, (uint32_t) mt, 1);
    }
    if (do_lift) {
        const uint32_t push_l[8] = {(uint32_t) lift_rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lift);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout_lift, 0, 1, &c->b_lift_dset, 0, nullptr);
        vkCmdPushConstants(cb, c->playout_lift, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_LIFT, push_l);
        vkCmdDispatch(cb, (uint32_t) ((n + R - 1) / R), (uint32_t) ((lift_rows + 15) / 16), 1);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->b_qpool, 1);

    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_off};
    vkCmdCopyBuffer(cb, c->b_dev_out.b, c->b_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->b_fence, err)) return false;
    c->b_pending = true;
    c->b_np = np;
    c->b_mt = mt;
    c->b_nt = nt;
    c->b_n = n;
    c->b_c_bytes = c_bytes;
    c->b_lift_rows = do_lift ? lift_rows : 0;
    c->b_o_lift_out = o_lift_out;
    c->b_lift_out_bytes = lift_out_bytes;
    c->b_t0 = t0;
    for (int pi = 0; pi < np; ++pi) {
        c->b_o_c[pi] = o_c[pi];
        c->b_o_best[pi] = o_best[pi];
        c->b_o_dw[pi] = o_dw[pi];
        c->b_has_dw[pi] = planes[(size_t) pi].d_rows != nullptr;
    }
    return true;
}

bool gpu_mine_batch_end(gpu_ctx * c, gpu_batch_out & out, std::string & err) {
    if (!c || !c->b_pending) {
        err = "no batch in flight";
        return false;
    }
    c->b_pending = false;
    if (!wait_fence(c, c->b_fence, err)) return false;

    uint64_t tsv[2] = {0, 0};
    if (vkGetQueryPoolResults(c->dev, c->b_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        out.gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
    }
    const int np = c->b_np;
    const int64_t mt = c->b_mt, nt = c->b_nt;
    const uint8_t * down = (const uint8_t *) c->b_down.map;
    out.c_primes.resize((size_t) np);
    out.dw.resize((size_t) np);
    out.stats.assign((size_t) np, mine_stats());
    out.per_tile.assign((size_t) np, std::vector<mine_stats>((size_t) (mt * nt)));
    for (int pi = 0; pi < np; ++pi) {
        out.c_primes[(size_t) pi].assign(down + c->b_o_c[pi], down + c->b_o_c[pi] + c->b_c_bytes);
        if (c->b_has_dw[pi]) {
            out.dw[(size_t) pi].assign(down + c->b_o_dw[pi], down + c->b_o_dw[pi] + c->b_c_bytes);
        } else {
            out.dw[(size_t) pi].clear();
        }
        const uint32_t * gb = (const uint32_t *) (down + c->b_o_best[pi]);
        for (int64_t q = 0; q < mt * nt; ++q) {
            const uint32_t * o = gb + 6 * q;
            mine_stats s;
            s.best = (uint64_t) o[0] | ((uint64_t) o[1] << 32);
            s.winners = o[2];
            s.subtiles = o[5];
            s.bi = (uint16_t) (q / nt);
            s.bj = (uint16_t) (q % nt);
            s.bl = (uint16_t) o[3];
            s.su = (uint8_t) (o[4] / 8);
            s.sv = (uint8_t) (o[4] % 8);
            out.stats[(size_t) pi].merge(s);
            out.per_tile[(size_t) pi][(size_t) q] = s;
        }
    }
    if (c->b_lift_rows > 0) {
        out.lift_acc.resize((size_t) c->b_lift_rows * (size_t) c->b_n);
        memcpy(out.lift_acc.data(), down + c->b_o_lift_out, c->b_lift_out_bytes);
    } else {
        out.lift_acc.clear();
    }
    out.wall_ms = now_ms() - c->b_t0;
    return true;
}

bool gpu_mine_batch(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                    const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                    const int8_t * lift_limbs, int64_t lift_rows, gpu_batch_out & out, std::string & err) {
    return gpu_mine_batch_begin(c, gw, m, k, n, h, planes, target, flags, n_out, lift_limbs, lift_rows, err) &&
           gpu_mine_batch_end(c, out, err);
}

bool gpu_weight_probe_products(gpu_ctx * c, gpu_weight * gw, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m,
                               double * gpu_ms, std::string & err) {
    if (!c || !gw || nprobe < 1 || nprobe > 3 || !vp) {
        err = "bad settle probe args";
        return false;
    }
    const int64_t k = gw->k, n = gw->n, kt = k / R;
    const bool do_m61 = vm != nullptr;
    const int64_t n_chunks = std::min<int64_t>(8, std::max<int64_t>(1, (n + 511) / 512));
    const int64_t chunk_rows = (n + n_chunks - 1) / n_chunks;
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };

    const size_t v_bytes = (size_t) n * 4 * sizeof(uint64_t);
    const size_t o_bytes = (size_t) n_chunks * (size_t) k * 4 * sizeof(uint64_t);
    const size_t in_total = al(v_bytes) + (do_m61 ? al(v_bytes) : 0);
    const size_t out_total = al(o_bytes) + (do_m61 ? al(o_bytes) : 0);

    if (!buf_ensure(c, c->s_up, in_total, true, err) || !buf_ensure(c, c->s_dev_in, in_total, false, err) ||
        !buf_ensure(c, c->s_dev_out, out_total, false, err) || !buf_ensure(c, c->s_down, out_total, true, err)) {
        return false;
    }

    uint64_t * up_p = (uint64_t *) c->s_up.map;
    for (int64_t r = 0; r < n; ++r) {
        for (int s = 0; s < nprobe; ++s) up_p[r * 4 + s] = vp[(size_t) r * (size_t) nprobe + (size_t) s];
    }
    if (do_m61) {
        uint64_t * up_m = (uint64_t *) ((uint8_t *) c->s_up.map + al(v_bytes));
        for (int64_t r = 0; r < n; ++r) {
            for (int s = 0; s < nprobe; ++s) up_m[r * 4 + s] = vm[(size_t) r * (size_t) nprobe + (size_t) s];
        }
    }

    VkDescriptorBufferInfo dbi[N_BIND_SETTLE];
    dbi[0] = VkDescriptorBufferInfo{gw->blocks.b, 0, VK_WHOLE_SIZE};
    dbi[1] = VkDescriptorBufferInfo{gw->has_q ? gw->q.b : c->dummy.b, 0, VK_WHOLE_SIZE};
    dbi[2] = VkDescriptorBufferInfo{c->s_dev_in.b, 0, al(v_bytes)};
    dbi[3] = VkDescriptorBufferInfo{do_m61 ? c->s_dev_in.b : c->dummy.b, do_m61 ? al(v_bytes) : 0, do_m61 ? al(v_bytes) : VK_WHOLE_SIZE};
    dbi[4] = VkDescriptorBufferInfo{c->s_dev_out.b, 0, al(o_bytes)};
    dbi[5] = VkDescriptorBufferInfo{do_m61 ? c->s_dev_out.b : c->dummy.b, do_m61 ? al(o_bytes) : 0, do_m61 ? al(o_bytes) : VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[N_BIND_SETTLE];
    for (uint32_t i = 0; i < N_BIND_SETTLE; ++i) {
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = c->s_dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, N_BIND_SETTLE, wr, 0, nullptr);

    const uint32_t push[8] = {(uint32_t) k, (uint32_t) n, (uint32_t) kt, (uint32_t) nprobe,
                              gw->has_q ? 1u : 0u, do_m61 ? 1u : 0u, (uint32_t) chunk_rows, (uint32_t) n_chunks};
    VkCommandBuffer cb = c->s_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->s_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) in_total};
    vkCmdCopyBuffer(cb, c->s_up.b, c->s_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_settle);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout_settle, 0, 1, &c->s_dset, 0, nullptr);
    vkCmdPushConstants(cb, c->playout_settle, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_SETTLE, push);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->s_qpool, 0);
    vkCmdDispatch(cb, (uint32_t) kt, (uint32_t) n_chunks, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->s_qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_total};
    vkCmdCopyBuffer(cb, c->s_dev_out.b, c->s_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->s_fence, err) || !wait_fence(c, c->s_fence, err)) return false;
    if (gpu_ms) {
        uint64_t tsv[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->s_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        }
    }

    const uint64_t * op = (const uint64_t *) c->s_down.map;
    const uint64_t * om = do_m61 ? (const uint64_t *) ((const uint8_t *) c->s_down.map + al(o_bytes)) : nullptr;
    wv_p.assign((size_t) k * (size_t) nprobe, 0);
    wv_m.assign(do_m61 ? (size_t) k * (size_t) nprobe : 0, 0);
    for (int64_t ch = 0; ch < n_chunks; ++ch) {
        const uint64_t * cp = op + ch * k * 4;
        for (int64_t e = 0; e < k; ++e) {
            for (int s = 0; s < nprobe; ++s) {
                uint64_t sum = wv_p[(size_t) e * (size_t) nprobe + (size_t) s] + cp[e * 4 + s];
                wv_p[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= VK_P61 ? sum - VK_P61 : sum;
            }
        }
        if (do_m61) {
            const uint64_t * cm = om + ch * k * 4;
            for (int64_t e = 0; e < k; ++e) {
                for (int s = 0; s < nprobe; ++s) {
                    uint64_t sum = wv_m[(size_t) e * (size_t) nprobe + (size_t) s] + cm[e * 4 + s];
                    wv_m[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= VK_M61 ? sum - VK_M61 : sum;
                }
            }
        }
    }
    return true;
}

bool gpu_int8_gemm(gpu_ctx * c, gpu_weight * gw, const int8_t * a, int64_t rows,
                   std::vector<int32_t> & out, double * gpu_ms, std::string & err) {
    if (!c || !gw || !a || rows <= 0) {
        err = "bad Vulkan int8 gemm args";
        return false;
    }
    if (c->b_pending) {
        err = "batch command buffer busy";
        return false;
    }
    const int64_t k = gw->k, n = gw->n, kt = k / R;
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };
    const size_t in_bytes = (size_t) rows * (size_t) k;
    const size_t out_bytes = (size_t) rows * (size_t) n * sizeof(int32_t);
    if (!buf_ensure(c, c->b_up, al(in_bytes), true, err) ||
        !buf_ensure(c, c->b_dev_in, al(in_bytes), false, err) ||
        !buf_ensure(c, c->b_dev_out, al(out_bytes), false, err) ||
        !buf_ensure(c, c->b_down, al(out_bytes), true, err)) {
        return false;
    }
    memcpy(c->b_up.map, a, in_bytes);

    VkDescriptorBufferInfo dbi[N_BIND_LIFT];
    dbi[0] = VkDescriptorBufferInfo{c->b_dev_in.b, 0, al(in_bytes)};
    dbi[1] = VkDescriptorBufferInfo{gw->blocks.b, 0, VK_WHOLE_SIZE};
    dbi[2] = VkDescriptorBufferInfo{gw->has_q ? gw->q.b : c->dummy.b, 0, VK_WHOLE_SIZE};
    dbi[3] = VkDescriptorBufferInfo{c->b_dev_out.b, 0, al(out_bytes)};
    VkWriteDescriptorSet wr[N_BIND_LIFT];
    for (uint32_t i = 0; i < N_BIND_LIFT; ++i) {
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = c->b_lift_dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, N_BIND_LIFT, wr, 0, nullptr);

    const uint32_t push[8] = {(uint32_t) rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};
    VkCommandBuffer cb = c->b_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->b_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) al(in_bytes)};
    vkCmdCopyBuffer(cb, c->b_up.b, c->b_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lift);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->playout_lift, 0, 1, &c->b_lift_dset, 0, nullptr);
    vkCmdPushConstants(cb, c->playout_lift, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_LIFT, push);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->b_qpool, 0);
    vkCmdDispatch(cb, (uint32_t) ((n + R - 1) / R), (uint32_t) ((rows + 15) / 16), 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->b_qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) al(out_bytes)};
    vkCmdCopyBuffer(cb, c->b_dev_out.b, c->b_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->b_fence, err) || !wait_fence(c, c->b_fence, err)) return false;
    if (gpu_ms) {
        uint64_t tsv[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->b_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        }
    }
    out.resize((size_t) rows * (size_t) n);
    memcpy(out.data(), c->b_down.map, out_bytes);
    return true;
}

gpu_m31_buf * gpu_m31_upload(gpu_ctx * c, const uint32_t * data, size_t count, std::string & err) {
    if (!c || !data || count == 0) {
        err = "bad Vulkan M31 upload args";
        return nullptr;
    }
    gpu_m31_buf * mb = new gpu_m31_buf();
    mb->ctx = c;
    mb->count = count;
    if (!upload_now(c, mb->dev, data, count * sizeof(uint32_t), err)) {
        delete mb;
        return nullptr;
    }
    return mb;
}

void gpu_m31_free(gpu_m31_buf * mb) {
    if (!mb) return;
    if (mb->ctx) buf_free(mb->ctx, mb->dev);
    delete mb;
}

bool gpu_m31_gemm(gpu_ctx * c, int64_t m, int64_t k, int64_t n,
                  const uint32_t * a, const uint32_t * b, std::vector<uint32_t> & out,
                  double * gpu_ms, std::string & err) {
    if (!c || m <= 0 || k <= 0 || n <= 0 || !a || !b) {
        err = "bad Vulkan M31 GEMM args";
        return false;
    }
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };
    const size_t a_bytes = (size_t) m * (size_t) k * sizeof(uint32_t);
    const size_t b_bytes = (size_t) k * (size_t) n * sizeof(uint32_t);
    const size_t c_bytes = (size_t) m * (size_t) n * sizeof(uint32_t);
    const size_t o_a = 0, o_b = al(a_bytes), in_total = o_b + al(b_bytes);
    if (!buf_ensure(c, c->l_up, in_total, true, err) || !buf_ensure(c, c->l_dev_in, in_total, false, err) ||
        !buf_ensure(c, c->l_dev_out, al(c_bytes), false, err) || !buf_ensure(c, c->l_down, al(c_bytes), true, err)) {
        return false;
    }
    memcpy((uint8_t *) c->l_up.map + o_a, a, a_bytes);
    memcpy((uint8_t *) c->l_up.map + o_b, b, b_bytes);

    VkDescriptorBufferInfo dbi[4] = {
        {c->l_dev_in.b, o_a, al(a_bytes)},
        {c->l_dev_in.b, o_b, al(b_bytes)},
        {c->dummy.b, 0, VK_WHOLE_SIZE},
        {c->l_dev_out.b, 0, al(c_bytes)},
    };
    VkWriteDescriptorSet wr[4];
    for (uint32_t i = 0; i < 4; ++i) {
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = c->l_gemm_dset[0];
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, 4, wr, 0, nullptr);

    const uint32_t push[4] = {(uint32_t) m, (uint32_t) k, (uint32_t) n, 0u};
    VkCommandBuffer cb = c->l_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->l_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) in_total};
    vkCmdCopyBuffer(cb, c->l_up.b, c->l_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->l_qpool, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_gemm);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_gemm, 0, 1, &c->l_gemm_dset[0], 0, nullptr);
    vkCmdPushConstants(cb, c->pl_lpn_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, push);
    vkCmdDispatch(cb, (uint32_t) ((n + 63) / 64), (uint32_t) ((m + 63) / 64), 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->l_qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) al(c_bytes)};
    vkCmdCopyBuffer(cb, c->l_dev_out.b, c->l_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->l_fence, err) || !wait_fence(c, c->l_fence, err)) return false;
    if (gpu_ms) {
        uint64_t tsv[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->l_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        }
    }
    out.resize((size_t) m * (size_t) n);
    memcpy(out.data(), c->l_down.map, c_bytes);
    return true;
}

bool gpu_lpn_mask_and_correct(gpu_ctx * c, gpu_weight * gw,
                              const gpu_m31_buf * lt_buf, const gpu_m31_buf * ltw_buf, const gpu_m31_buf * wprobe_buf,
                              const gpu_lpn_mask_in & in, gpu_lpn_mask_out & out, std::string & err) {
    const double t0 = now_ms();
    if (!c || !gw || !lt_buf || !ltw_buf || !wprobe_buf || in.rows <= 0 || in.k <= 0 || in.n <= 0 ||
        in.t_errors <= 0 || !in.x || !in.h_all || !in.err_pos || !in.err_val || gw->k != in.k || gw->n != in.n) {
        err = "bad Vulkan LPN mask args";
        return false;
    }
    const int64_t rows = in.rows, k = in.k, n = in.n, te = in.t_errors;
    const int64_t total_rows = 3 * rows;
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };

    const size_t hsum_elems = (size_t) rows * LPN_DIM;
    const size_t hall_elems = (size_t) total_rows * LPN_DIM;
    const size_t x_elems    = (size_t) rows * (size_t) k;
    const size_t err_elems  = (size_t) total_rows * (size_t) te;
    const size_t corr_elems = (size_t) total_rows * (size_t) n;
    const size_t dots_elems = (size_t) total_rows * 4;

    const size_t b_hsum = hsum_elems * sizeof(uint32_t);
    const size_t b_hall = hall_elems * sizeof(uint32_t);
    const size_t b_x    = x_elems * sizeof(int32_t);
    const size_t b_epos = err_elems * sizeof(uint32_t);
    const size_t b_eval = err_elems * sizeof(uint32_t);
    const size_t b_mask = x_elems * sizeof(uint32_t);
    const size_t b_dots = dots_elems * sizeof(uint32_t);
    const size_t b_corr = corr_elems * sizeof(uint32_t);

    size_t in_off = 0;
    const size_t o_hsum = in_off; in_off += al(b_hsum);
    const size_t o_hall = in_off; in_off += al(b_hall);
    const size_t o_x    = in_off; in_off += al(b_x);
    const size_t o_epos = in_off; in_off += al(b_epos);
    const size_t o_eval = in_off; in_off += al(b_eval);

    size_t out_off = 0;
    const size_t o_mask = out_off; out_off += al(b_mask);
    const size_t o_dots = out_off; out_off += al(b_dots);
    const size_t o_corr = out_off; out_off += al(b_corr);

    if (!buf_ensure(c, c->l_up, in_off, true, err) || !buf_ensure(c, c->l_dev_in, in_off, false, err) ||
        !buf_ensure(c, c->l_dev_out, out_off, false, err) || !buf_ensure(c, c->l_down, out_off, true, err)) {
        return false;
    }

    uint8_t * up = (uint8_t *) c->l_up.map;
    {
        uint32_t * hs = (uint32_t *) (up + o_hsum);
        const uint32_t * h0 = in.h_all;
        const uint32_t * h1 = in.h_all + hsum_elems;
        const uint32_t * h2 = in.h_all + 2 * hsum_elems;
        for (size_t i = 0; i < hsum_elems; ++i) {
            uint64_t s = (uint64_t) h0[i] + h1[i] + h2[i];
            s = (s & M31) + (s >> 31);
            uint32_t r = (uint32_t) s;
            hs[i] = r >= M31 ? r - M31 : r;
        }
    }
    memcpy(up + o_hall, in.h_all, b_hall);
    memcpy(up + o_x, in.x, b_x);
    memcpy(up + o_epos, in.err_pos, b_epos);
    memcpy(up + o_eval, in.err_val, b_eval);

    std::vector<VkDescriptorBufferInfo> dbis;
    std::vector<VkWriteDescriptorSet> wrs;
    dbis.reserve(19);
    wrs.reserve(19);
    auto bind_one = [&](VkDescriptorSet dset, uint32_t binding, VkBuffer b, VkDeviceSize off, VkDeviceSize rng) {
        dbis.push_back(VkDescriptorBufferInfo{b, off, rng});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dset;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wrs.push_back(w);
    };
    // gemm[0]: masked = H_sum * L^T + signed31(X)
    bind_one(c->l_gemm_dset[0], 0, c->l_dev_in.b, o_hsum, al(b_hsum));
    bind_one(c->l_gemm_dset[0], 1, lt_buf->dev.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_gemm_dset[0], 2, c->l_dev_in.b, o_x, al(b_x));
    bind_one(c->l_gemm_dset[0], 3, c->l_dev_out.b, o_mask, al(b_mask));
    // sparse_add: masked += S_c
    bind_one(c->l_sadd_dset, 0, c->l_dev_in.b, o_epos, al(b_epos));
    bind_one(c->l_sadd_dset, 1, c->l_dev_in.b, o_eval, al(b_eval));
    bind_one(c->l_sadd_dset, 2, c->l_dev_out.b, o_mask, al(b_mask));
    // probe_dots: dots = masked * Wprobe^T
    bind_one(c->l_dots_dset, 0, c->l_dev_out.b, o_mask, al(b_mask));
    bind_one(c->l_dots_dset, 1, wprobe_buf->dev.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_dots_dset, 2, c->l_dev_out.b, o_dots, al(b_dots));
    // gemm[1]: corr = H_all * LTW
    bind_one(c->l_gemm_dset[1], 0, c->l_dev_in.b, o_hall, al(b_hall));
    bind_one(c->l_gemm_dset[1], 1, ltw_buf->dev.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_gemm_dset[1], 2, c->dummy.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_gemm_dset[1], 3, c->l_dev_out.b, o_corr, al(b_corr));
    // sparse_corr: corr += S_all * W
    bind_one(c->l_scorr_dset, 0, gw->blocks.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_scorr_dset, 1, gw->has_q ? gw->q.b : c->dummy.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_scorr_dset, 2, c->l_dev_in.b, o_epos, al(b_epos));
    bind_one(c->l_scorr_dset, 3, c->l_dev_in.b, o_eval, al(b_eval));
    bind_one(c->l_scorr_dset, 4, c->l_dev_out.b, o_corr, al(b_corr));
    for (size_t i = 0; i < wrs.size(); ++i) wrs[i].pBufferInfo = &dbis[i];
    vkUpdateDescriptorSets(c->dev, (uint32_t) wrs.size(), wrs.data(), 0, nullptr);

    VkCommandBuffer cb = c->l_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->l_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) in_off};
    vkCmdCopyBuffer(cb, c->l_up.b, c->l_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->l_qpool, 0);

    // 1. masked = H_sum * L^T + signed31(X)
    {
        const uint32_t p[4] = {(uint32_t) rows, (uint32_t) LPN_DIM, (uint32_t) k, 1u};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_gemm);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_gemm, 0, 1, &c->l_gemm_dset[0], 0, nullptr);
        vkCmdPushConstants(cb, c->pl_lpn_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
        vkCmdDispatch(cb, (uint32_t) ((k + 63) / 64), (uint32_t) ((rows + 63) / 64), 1);
    }
    // 2. masked += S_c for c = 0, 1, 2
    {
        const uint32_t n_tg = (uint32_t) ((rows * te + 255) / 256);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_sadd);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_sadd, 0, 1, &c->l_sadd_dset, 0, nullptr);
        for (uint32_t cust = 0; cust < 3; ++cust) {
            barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            const uint32_t p[4] = {(uint32_t) rows, (uint32_t) k, (uint32_t) te, cust};
            vkCmdPushConstants(cb, c->pl_lpn_sadd, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
            vkCmdDispatch(cb, n_tg, 1, 1);
        }
    }
    // 3. dots = masked * Wprobe^T
    {
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        const uint32_t p[4] = {(uint32_t) rows, (uint32_t) k, 12u, 0u};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_dots);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_dots, 0, 1, &c->l_dots_dset, 0, nullptr);
        vkCmdPushConstants(cb, c->pl_lpn_dots, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
        vkCmdDispatch(cb, 12u, (uint32_t) rows, 1);
    }
    // 4. corr = H_all * LTW
    {
        const uint32_t p[4] = {(uint32_t) total_rows, (uint32_t) LPN_DIM, (uint32_t) n, 0u};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_gemm);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_gemm, 0, 1, &c->l_gemm_dset[1], 0, nullptr);
        vkCmdPushConstants(cb, c->pl_lpn_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
        vkCmdDispatch(cb, (uint32_t) ((n + 63) / 64), (uint32_t) ((total_rows + 63) / 64), 1);
    }
    // 5. corr += S_all * W
    {
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const uint32_t r_blk = total_rows <= 128 ? 64u : 256u;
        const uint32_t p[8] = {
            (uint32_t) total_rows, (uint32_t) k, (uint32_t) n, (uint32_t) (k / R),
            (uint32_t) te, gw->has_q ? 1u : 0u, r_blk, 0u
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_scorr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_scorr, 0, 1, &c->l_scorr_dset, 0, nullptr);
        vkCmdPushConstants(cb, c->pl_lpn_scorr, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_32, p);
        vkCmdDispatch(cb, (uint32_t) (n / 4), (uint32_t) ((total_rows + r_blk - 1) / r_blk), 1);
    }

    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->l_qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_off};
    vkCmdCopyBuffer(cb, c->l_dev_out.b, c->l_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->l_fence, err) || !wait_fence(c, c->l_fence, err)) return false;
    uint64_t tsv[2] = {0, 0};
    if (vkGetQueryPoolResults(c->dev, c->l_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        out.gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
    }

    const uint8_t * down = (const uint8_t *) c->l_down.map;
    const uint32_t * mask_ptr = (const uint32_t *) (down + o_mask);
    const uint32_t * dots_ptr = (const uint32_t *) (down + o_dots);
    const uint32_t * corr_ptr = (const uint32_t *) (down + o_corr);
    out.masked.assign(mask_ptr, mask_ptr + x_elems);
    const size_t one_corr = (size_t) rows * (size_t) n;
    const size_t one_dots = (size_t) rows * 4;
    for (int cust = 0; cust < 3; ++cust) {
        out.correction[cust].assign(corr_ptr + (size_t) cust * one_corr, corr_ptr + (size_t) (cust + 1) * one_corr);
        out.dots[cust].assign(dots_ptr + (size_t) cust * one_dots, dots_ptr + (size_t) (cust + 1) * one_dots);
    }
    out.wall_ms = now_ms() - t0;
    return true;
}

bool gpu_lpn_prepare_slabs(gpu_ctx * c, int64_t m, int64_t k,
                           const uint32_t * a, const uint32_t * el, const uint32_t * er_blocks, const uint32_t * fl_blocks,
                           std::vector<uint32_t> & a1, std::vector<uint32_t> & pl,
                           double * gpu_ms, std::string & err) {
    if (!c || m <= 0 || k <= 0 || k % R || !a || !el || !er_blocks || !fl_blocks) {
        err = "bad Vulkan LPN prepare args";
        return false;
    }
    const int64_t kt = k / R;
    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };
    const size_t b_mk = (size_t) m * (size_t) k * sizeof(uint32_t);
    const size_t b_el = (size_t) m * R * sizeof(uint32_t);
    const size_t b_rb = (size_t) kt * R * R * sizeof(uint32_t);

    size_t in_off = 0;
    const size_t o_a  = in_off; in_off += al(b_mk);
    const size_t o_el = in_off; in_off += al(b_el);
    const size_t o_er = in_off; in_off += al(b_rb);
    const size_t o_fl = in_off; in_off += al(b_rb);
    const size_t o_a1 = 0, o_pl = al(b_mk), out_off = o_pl + al(b_mk);

    if (!buf_ensure(c, c->l_up, in_off, true, err) || !buf_ensure(c, c->l_dev_in, in_off, false, err) ||
        !buf_ensure(c, c->l_dev_out, out_off, false, err) || !buf_ensure(c, c->l_down, out_off, true, err)) {
        return false;
    }
    uint8_t * up = (uint8_t *) c->l_up.map;
    memcpy(up + o_a, a, b_mk);
    memcpy(up + o_el, el, b_el);
    memcpy(up + o_er, er_blocks, b_rb);
    memcpy(up + o_fl, fl_blocks, b_rb);

    VkDescriptorBufferInfo dbi[8] = {
        {c->l_dev_in.b, o_el, al(b_el)}, {c->l_dev_in.b, o_er, al(b_rb)}, {c->l_dev_in.b, o_a, al(b_mk)}, {c->l_dev_out.b, o_a1, al(b_mk)},
        {c->l_dev_out.b, o_a1, al(b_mk)}, {c->l_dev_in.b, o_fl, al(b_rb)}, {c->l_dev_in.b, o_a, al(b_mk)}, {c->l_dev_out.b, o_pl, al(b_mk)},
    };
    VkWriteDescriptorSet wr[8];
    for (uint32_t i = 0; i < 8; ++i) {
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = c->l_slab_dset[i / 4];
        wr[i].dstBinding = i % 4;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, 8, wr, 0, nullptr);

    const uint32_t p1[4] = {(uint32_t) m, (uint32_t) k, (uint32_t) kt, 1u};
    const uint32_t p2[4] = {(uint32_t) m, (uint32_t) k, (uint32_t) kt, 0u};
    VkCommandBuffer cb = c->l_cb;
    begin_cb(cb);
    vkCmdResetQueryPool(cb, c->l_qpool, 0, 2);
    VkBufferCopy cp_in{0, 0, (VkDeviceSize) in_off};
    vkCmdCopyBuffer(cb, c->l_up.b, c->l_dev_in.b, 1, &cp_in);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->l_qpool, 0);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_slab);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_slab, 0, 1, &c->l_slab_dset[0], 0, nullptr);
    vkCmdPushConstants(cb, c->pl_lpn_slab, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p1);
    vkCmdDispatch(cb, (uint32_t) (kt * 2), (uint32_t) ((m + 63) / 64), 1);

    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_slab, 0, 1, &c->l_slab_dset[1], 0, nullptr);
    vkCmdPushConstants(cb, c->pl_lpn_slab, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p2);
    vkCmdDispatch(cb, (uint32_t) (kt * 2), (uint32_t) ((m + 63) / 64), 1);

    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->l_qpool, 1);
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_off};
    vkCmdCopyBuffer(cb, c->l_dev_out.b, c->l_down.b, 1, &cp_out);
    barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(cb);

    if (!submit(c, cb, c->l_fence, err) || !wait_fence(c, c->l_fence, err)) return false;
    if (gpu_ms) {
        uint64_t tsv[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, c->l_qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        }
    }
    const uint8_t * down = (const uint8_t *) c->l_down.map;
    a1.resize((size_t) m * (size_t) k);
    pl.resize((size_t) m * (size_t) k);
    memcpy(a1.data(), down + o_a1, b_mk);
    memcpy(pl.data(), down + o_pl, b_mk);
    return true;
}

bool gpu_lpn_solve_and_denoise_begin(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int64_t rows,
                                     const header & h, const uint32_t * a, const uint32_t * a1, const uint32_t * pl,
                                     const uint32_t * fr, const uint32_t * el, const uint32_t * er,
                                     uint64_t target, std::string & err) {
    if (!c || c->l_pend || !gw || !lpn_shape(m, k, n) || rows <= 0 || rows > m || !a || !a1 || !pl || !fr) {
        err = "bad Vulkan LPN solve_and_denoise args";
        return false;
    }
    const int64_t kt = k / R;
    const int var_mine = pick_lpn_tm_var(m);
    if (!ensure_lpn_pipe(c, var_mine, err)) return false;
    const int tm_mine = TM_ROWS[var_mine];
    const int64_t wg_mt = (m + tm_mine - 1) / tm_mine;
    const int64_t wg_nt = n / LPN_TN;

    const bool use_rank = (rows > R) && (el != nullptr) && (er != nullptr);
    const int64_t md = use_rank ? R : ((rows + SUB - 1) / SUB * SUB);
    const int var_den = pick_lpn_tm_var(md);
    if (!ensure_lpn_pipe(c, var_den, err)) return false;
    const int tm_den = TM_ROWS[var_den];
    const int64_t wg_mt_den = (md + tm_den - 1) / tm_den;

    const size_t align = (size_t) c->ssbo_align;
    auto al = [&](size_t x) { return (x + align - 1) / align * align; };

    const size_t b_mk   = (size_t) m * (size_t) k * sizeof(uint32_t);
    const size_t b_fr   = (size_t) R * (size_t) n * sizeof(uint32_t);
    const size_t b_mid  = 200;
    const size_t b_d_in = use_rank ? ((size_t) R * (size_t) k * sizeof(uint32_t)) : ((size_t) md * (size_t) k * sizeof(uint32_t));
    const size_t b_el   = use_rank ? ((size_t) rows * R * sizeof(uint32_t)) : 16;

    const size_t b_c    = (size_t) rows * (size_t) n * sizeof(uint32_t);
    const size_t b_best = (size_t) (wg_mt * wg_nt) * 24;

    const size_t b_sp   = (size_t) rows * R * sizeof(uint32_t);
    const size_t b_u    = use_rank ? ((size_t) R * (size_t) n * sizeof(uint32_t)) : b_c;
    const size_t b_dbst = (size_t) (wg_mt_den * wg_nt) * 24;

    size_t in_off = 0;
    const size_t o_a1  = in_off; in_off += al(b_mk);
    const size_t o_pl  = in_off; in_off += al(b_mk);
    const size_t o_fr  = in_off; in_off += al(b_fr);
    const size_t o_mid = in_off; in_off += al(b_mid);
    const size_t o_din = in_off; in_off += al(b_d_in);
    const size_t o_el  = in_off; in_off += al(b_el);

    const size_t o_c = 0, o_best = al(b_c), out_off = o_best + al(b_best);
    size_t aux_off = 0;
    const size_t o_sp   = aux_off; aux_off += al(b_sp);
    const size_t o_u    = aux_off; aux_off += al(b_u);
    const size_t o_dbst = aux_off; aux_off += al(b_dbst);

    if (!buf_ensure(c, c->l_up, in_off, true, err) || !buf_ensure(c, c->l_dev_in, in_off, false, err) ||
        !buf_ensure(c, c->l_dev_out, out_off, false, err) || !buf_ensure(c, c->l_dev_aux, aux_off, false, err) ||
        !buf_ensure(c, c->l_down, out_off, true, err)) {
        return false;
    }

    uint8_t * up = (uint8_t *) c->l_up.map;
    memcpy(up + o_a1, a1, b_mk);
    memcpy(up + o_pl, pl, b_mk);
    memcpy(up + o_fr, fr, b_fr);
    uint64_t ms[25];
    lpn_midstate(h, ms);
    memcpy(up + o_mid, ms, sizeof(ms));
    if (use_rank) {
        memcpy(up + o_din, er, b_d_in);
        memcpy(up + o_el, el, b_el);
    } else {
        uint32_t * dp = (uint32_t *) (up + o_din);
        const size_t rk = (size_t) rows * (size_t) k;
        for (size_t i = 0; i < rk; ++i) {
            dp[i] = a1[i] >= a[i] ? a1[i] - a[i] : M31 - a[i] + a1[i];
        }
        if ((size_t) md * (size_t) k > rk) {
            memset(dp + rk, 0, ((size_t) md * (size_t) k - rk) * sizeof(uint32_t));
        }
    }

    std::vector<VkDescriptorBufferInfo> dbis;
    std::vector<VkWriteDescriptorSet> wrs;
    dbis.reserve(32);
    wrs.reserve(32);
    auto bind_one = [&](VkDescriptorSet dset, uint32_t binding, VkBuffer b, VkDeviceSize off, VkDeviceSize rng) {
        dbis.push_back(VkDescriptorBufferInfo{b, off, rng});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dset;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wrs.push_back(w);
    };
    const VkBuffer wq_b = gw->has_q ? gw->q.b : c->dummy.b;
    // mine_dset[0]: full mine -> d_c, d_best
    bind_one(c->l_mine_dset[0], 0, c->l_dev_in.b, o_a1, al(b_mk));
    bind_one(c->l_mine_dset[0], 1, c->l_dev_in.b, o_pl, al(b_mk));
    bind_one(c->l_mine_dset[0], 2, gw->blocks.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_mine_dset[0], 3, wq_b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_mine_dset[0], 4, c->l_dev_in.b, o_fr, al(b_fr));
    bind_one(c->l_mine_dset[0], 5, c->l_dev_in.b, o_mid, al(b_mid));
    bind_one(c->l_mine_dset[0], 6, c->l_dev_out.b, o_c, al(b_c));
    bind_one(c->l_mine_dset[0], 7, c->l_dev_out.b, o_best, al(b_best));
    // mine_dset[1]: GPU_WONLY (E_R * W or D * W) -> aux o_u
    bind_one(c->l_mine_dset[1], 0, c->l_dev_in.b, o_din, al(b_d_in));
    bind_one(c->l_mine_dset[1], 1, c->l_dev_in.b, o_din, al(b_d_in));
    bind_one(c->l_mine_dset[1], 2, gw->blocks.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_mine_dset[1], 3, wq_b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_mine_dset[1], 4, c->l_dev_in.b, o_fr, al(b_fr));
    bind_one(c->l_mine_dset[1], 5, c->l_dev_in.b, o_mid, al(b_mid));
    bind_one(c->l_mine_dset[1], 6, c->l_dev_aux.b, o_u, al(b_u));
    bind_one(c->l_mine_dset[1], 7, c->l_dev_aux.b, o_dbst, al(b_dbst));
    // dops_dset[0]: sum_slabs(pl -> sp)
    bind_one(c->l_dops_dset[0], 0, c->l_dev_in.b, o_pl, al(b_mk));
    bind_one(c->l_dops_dset[0], 1, c->dummy.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_dops_dset[0], 2, c->l_dev_aux.b, o_sp, al(b_sp));
    // gemm_dset[0]: c -= sp * fr
    bind_one(c->l_gemm_dset[0], 0, c->l_dev_aux.b, o_sp, al(b_sp));
    bind_one(c->l_gemm_dset[0], 1, c->l_dev_in.b, o_fr, al(b_fr));
    bind_one(c->l_gemm_dset[0], 2, c->dummy.b, 0, VK_WHOLE_SIZE);
    bind_one(c->l_gemm_dset[0], 3, c->l_dev_out.b, o_c, al(b_c));
    if (use_rank) {
        // gemm_dset[1]: c -= el * u
        bind_one(c->l_gemm_dset[1], 0, c->l_dev_in.b, o_el, al(b_el));
        bind_one(c->l_gemm_dset[1], 1, c->l_dev_aux.b, o_u, al(b_u));
        bind_one(c->l_gemm_dset[1], 2, c->dummy.b, 0, VK_WHOLE_SIZE);
        bind_one(c->l_gemm_dset[1], 3, c->l_dev_out.b, o_c, al(b_c));
    } else {
        // dops_dset[1]: c = sub31(c, dw)
        bind_one(c->l_dops_dset[1], 0, c->l_dev_out.b, o_c, al(b_c));
        bind_one(c->l_dops_dset[1], 1, c->l_dev_aux.b, o_u, al(b_u));
        bind_one(c->l_dops_dset[1], 2, c->l_dev_out.b, o_c, al(b_c));
    }
    for (size_t i = 0; i < wrs.size(); ++i) wrs[i].pBufferInfo = &dbis[i];
    vkUpdateDescriptorSets(c->dev, (uint32_t) wrs.size(), wrs.data(), 0, nullptr);

    // Phase 1: upload + chunked mine, then phase 2a (GPU_WONLY, E_R * W or D * W -> o_u), both submitted without a
    // fence; the queue runs the submissions in order. la_qpool [0,1] brackets the mine phase.
    if (!record_lpn_chunks(c, c->lpn_pipe[var_mine], c->l_mine_dset[0],
                           m, k, n, rows, (uint32_t) (GPU_HASH | (gw->has_q ? F_Q : 0)), target, tm_mine, LPN_TN,
                           c->l_up.b, c->l_dev_in.b, (VkDeviceSize) in_off, 0, c->l_pend_cbs, err)) {
        return false;
    }
    if (!record_lpn_chunks(c, c->lpn_pipe[var_den], c->l_mine_dset[1],
                           md, k, n, use_rank ? R : rows, (uint32_t) (F_WONLY | (gw->has_q ? F_Q : 0)), 0u, tm_den, LPN_TN,
                           VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 1, c->l_pend_cbs, err)) {
        return false;
    }
    // 2b. sum_slabs, c -= S_p * F_R, c -= E_L * U (or DW), readback; the fence on this last submission retires the batch
    {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = c->cpool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        if (vkAllocateCommandBuffers(c->dev, &ai, &cb) != VK_SUCCESS) {
            err = "vkAllocateCommandBuffers LPN denoise failed";
            return false;
        }
        c->l_pend_cbs.push_back(cb);
        begin_cb(cb);
        // sum_slabs
        {
            const uint32_t p[4] = {(uint32_t) (rows * R), (uint32_t) k, (uint32_t) kt, 0u};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_dops);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_dops, 0, 1, &c->l_dops_dset[0], 0, nullptr);
            vkCmdPushConstants(cb, c->pl_lpn_dops, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
            vkCmdDispatch(cb, (uint32_t) ((rows * R + 255) / 256), 1, 1);
        }
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        // c -= S_p * F_R (mode 2)
        {
            const uint32_t p[4] = {(uint32_t) rows, (uint32_t) R, (uint32_t) n, 2u};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_gemm);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_gemm, 0, 1, &c->l_gemm_dset[0], 0, nullptr);
            vkCmdPushConstants(cb, c->pl_lpn_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
            vkCmdDispatch(cb, (uint32_t) ((n + 63) / 64), (uint32_t) ((rows + 63) / 64), 1);
        }
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        // c -= E_L * U (rank) or c -= DW (rows)
        if (use_rank) {
            const uint32_t p[4] = {(uint32_t) rows, (uint32_t) R, (uint32_t) n, 2u};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_gemm);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_gemm, 0, 1, &c->l_gemm_dset[1], 0, nullptr);
            vkCmdPushConstants(cb, c->pl_lpn_gemm, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
            vkCmdDispatch(cb, (uint32_t) ((n + 63) / 64), (uint32_t) ((rows + 63) / 64), 1);
        } else {
            const uint32_t count = (uint32_t) (rows * n);
            const uint32_t p[4] = {count, 0u, 0u, 1u};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_lpn_dops);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl_lpn_dops, 0, 1, &c->l_dops_dset[1], 0, nullptr);
            vkCmdPushConstants(cb, c->pl_lpn_dops, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, p);
            vkCmdDispatch(cb, (count + 255u) / 256u, 1, 1);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->la_qpool, 3);
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cp_out{0, 0, (VkDeviceSize) out_off};
        vkCmdCopyBuffer(cb, c->l_dev_out.b, c->l_down.b, 1, &cp_out);
        barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        vkEndCommandBuffer(cb);
        if (!submit(c, cb, c->l_fence, err)) return false;
    }

    c->l_pend = true;
    c->l_pend_wg_mt = wg_mt;
    c->l_pend_wg_nt = wg_nt;
    c->l_pend_tm = tm_mine;
    c->l_pend_y_off = o_c;
    c->l_pend_y_bytes = b_c;
    c->l_pend_best_off = o_best;
    return true;
}

bool gpu_lpn_solve_and_denoise_end(gpu_ctx * c, std::vector<uint32_t> & y, mine_stats & st,
                                   double & mine_gpu_ms, double & denoise_gpu_ms, std::string & err) {
    if (!c || !c->l_pend) {
        err = "no Vulkan LPN solve in flight";
        return false;
    }
    c->l_pend = false;
    if (!wait_fence(c, c->l_fence, err)) return false;
    if (!c->l_pend_cbs.empty()) {
        vkFreeCommandBuffers(c->dev, c->cpool, (uint32_t) c->l_pend_cbs.size(), c->l_pend_cbs.data());
        c->l_pend_cbs.clear();
    }
    mine_gpu_ms = denoise_gpu_ms = 0;
    uint64_t tsv[4] = {0, 0, 0, 0};
    if (vkGetQueryPoolResults(c->dev, c->la_qpool, 0, 4, sizeof(tsv), tsv, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
        mine_gpu_ms = (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        denoise_gpu_ms = (double) (tsv[3] - tsv[2]) * c->ts_period_ns * 1e-6;
    }
    const uint8_t * down = (const uint8_t *) c->l_down.map;
    y.resize(c->l_pend_y_bytes / sizeof(uint32_t));
    memcpy(y.data(), down + c->l_pend_y_off, c->l_pend_y_bytes);
    reduce_lpn_best((const uint32_t *) (down + c->l_pend_best_off), c->l_pend_wg_mt, c->l_pend_wg_nt, c->l_pend_tm, LPN_TN, st);
    return true;
}

bool gpu_lpn_solve_and_denoise(gpu_ctx * c, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int64_t rows,
                               const header & h, const uint32_t * a, const uint32_t * a1, const uint32_t * pl,
                               const uint32_t * fr, const uint32_t * el, const uint32_t * er,
                               uint64_t target, std::vector<uint32_t> & y, mine_stats & st,
                               double & mine_gpu_ms, double & denoise_gpu_ms, std::string & err) {
    return gpu_lpn_solve_and_denoise_begin(c, gw, m, k, n, rows, h, a, a1, pl, fr, el, er, target, err) &&
           gpu_lpn_solve_and_denoise_end(c, y, st, mine_gpu_ms, denoise_gpu_ms, err);
}

// ---------------------------------------------------------------- StreamReinsPIRe compute

struct stream_pipe {
    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
};

// A second logical device on the physical device of the miner context. `c` carries the members that the buffer and
// submission helpers use; gpu_free releases it.
struct stream_dev {
    gpu_ctx * c = nullptr;
    std::map<std::pair<int, int>, stream_pipe> pipes; // (kernel, ring degree)
    VkQueryPool qpool = VK_NULL_HANDLE;
    buf down;
};

struct stream_buf {
    stream_dev * d = nullptr;
    buf b;
};

void stream_dev_close(stream_dev * d) {
    if (!d) return;
    gpu_ctx * c = d->c;
    if (c->dev) {
        vkDeviceWaitIdle(c->dev);
        for (auto & kv : d->pipes) {
            stream_pipe & p = kv.second;
            if (p.pipe) vkDestroyPipeline(c->dev, p.pipe, nullptr);
            if (p.sm) vkDestroyShaderModule(c->dev, p.sm, nullptr);
            if (p.pl) vkDestroyPipelineLayout(c->dev, p.pl, nullptr);
            if (p.dsl) vkDestroyDescriptorSetLayout(c->dev, p.dsl, nullptr);
        }
        if (d->qpool) vkDestroyQueryPool(c->dev, d->qpool, nullptr);
        buf_free(c, d->down);
    }
    gpu_free(c);
    delete d;
}

int stream_dev_block_runs(const stream_dev *) {
    // One RADV iGPU (Radeon 890M, Mesa 26.0) returned a wrong block about once in 10000, alone and beside other queues:
    // the first kernel of the block mis-executed in one workgroup (DARK_POUW_ARCHITECTURE.md). Two equal runs are required.
    return 2;
}

stream_dev * stream_dev_open(gpu_ctx * parent, std::string & err) {
    if (!parent) {
        err = "no Vulkan context";
        return nullptr;
    }
    stream_dev * d = new stream_dev();
    gpu_ctx * c = d->c = new gpu_ctx();
    auto fail = [&](const std::string & e) -> stream_dev * {
        err = e;
        stream_dev_close(d);
        return nullptr;
    };
    c->phys = parent->phys;
    c->memp = parent->memp;
    c->qfam = parent->qfam;
    c->ts_period_ns = parent->ts_period_ns;
    c->dot4 = parent->dot4;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (c->dot4) e2.pNext = &e13;
    e2.features.shaderInt64 = VK_TRUE;
    std::vector<const char *> exts;
    if (vk_has_dev_ext(c->phys, "VK_KHR_portability_subset")) exts.push_back("VK_KHR_portability_subset");
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t) exts.size();
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    VkResult r = vkCreateDevice(c->phys, &dci, nullptr, &c->dev);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateDevice (stream)", r));
    vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;
    vkCreateCommandPool(c->dev, &cpci, nullptr, &c->cpool);
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = c->cpool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    vkAllocateCommandBuffers(c->dev, &cbi, &c->cb);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(c->dev, &fci, nullptr, &c->fence);
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    vkCreateQueryPool(c->dev, &qpi, nullptr, &d->qpool);
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 32;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    r = vkCreateDescriptorPool(c->dev, &dpi, nullptr, &c->dpool);
    if (r != VK_SUCCESS) return fail(vkerr("vkCreateDescriptorPool (stream)", r));
    return d;
}

stream_buf * stream_buf_new(stream_dev * d, size_t bytes, std::string & err) {
    stream_buf * s = new stream_buf();
    s->d = d;
    if (!buf_ensure(d->c, s->b, bytes, false, err)) {
        delete s;
        return nullptr;
    }
    return s;
}

void stream_buf_free(stream_buf * s) {
    if (!s) return;
    buf_free(s->d->c, s->b);
    delete s;
}

bool stream_buf_write(stream_buf * s, const void * data, size_t len, std::string & err) {
    return len <= s->b.size && upload_now(s->d->c, s->b, data, len, err);
}

bool stream_buf_read(stream_buf * s, void * data, size_t len, std::string & err) {
    stream_dev * d = s->d;
    gpu_ctx * c = d->c;
    if (len > s->b.size || !buf_ensure(c, d->down, len, true, err)) return false;
    begin_cb(c->cb);
    barrier(c->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp{0, 0, (VkDeviceSize) len};
    vkCmdCopyBuffer(c->cb, s->b.b, d->down.b, 1, &cp);
    barrier(c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    vkEndCommandBuffer(c->cb);
    if (!submit_wait(c, err)) return false;
    memcpy(data, d->down.map, len);
    return true;
}

static stream_pipe * stream_pipeline(stream_dev * d, stream_kernel k, int ring_n, uint32_t n_bind, std::string & err) {
    const auto key = std::make_pair((int) k, ring_n);
    const auto it = d->pipes.find(key);
    if (it != d->pipes.end()) return &it->second;
    gpu_ctx * c = d->c;
    spv_ref spv{nullptr, 0};
#define DPW_STREAM_SPV(name) spv = spv_ref{name, sizeof(name)}
    if (k == SK_SCAN) {
        if (c->dot4) DPW_STREAM_SPV(SPV_STREAM_SCAN_DOT4); else DPW_STREAM_SPV(SPV_STREAM_SCAN_SCALAR);
    } else if (k == SK_COL) {
        if (ring_n == 256) DPW_STREAM_SPV(SPV_STREAM_COL_256);
        if (ring_n == 2048) DPW_STREAM_SPV(SPV_STREAM_COL_2048);
        if (ring_n == 4096) DPW_STREAM_SPV(SPV_STREAM_COL_4096);
    } else if (k == SK_DFT) {
        if (ring_n == 256) DPW_STREAM_SPV(SPV_STREAM_DFT_256);
        if (ring_n == 2048) DPW_STREAM_SPV(SPV_STREAM_DFT_2048);
        if (ring_n == 4096) DPW_STREAM_SPV(SPV_STREAM_DFT_4096);
    } else {
        if (ring_n == 256) DPW_STREAM_SPV(SPV_STREAM_OUT_256);
        if (ring_n == 2048) DPW_STREAM_SPV(SPV_STREAM_OUT_2048);
        if (ring_n == 4096) DPW_STREAM_SPV(SPV_STREAM_OUT_4096);
    }
#undef DPW_STREAM_SPV
    if (!spv.code) {
        err = "no stream kernel for this ring degree";
        return nullptr;
    }
    VkPhysicalDeviceProperties pr{};
    vkGetPhysicalDeviceProperties(c->phys, &pr);
    if (k != SK_SCAN && (size_t) ring_n * 8 > pr.limits.maxComputeSharedMemorySize) {
        err = "this device has too little shared memory for ring degree " + std::to_string(ring_n);
        return nullptr;
    }
    stream_pipe p;
    VkDescriptorSetLayoutBinding lb[8];
    for (uint32_t i = 0; i < n_bind; ++i) lb[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = n_bind;
    dli.pBindings = lb;
    vkCreateDescriptorSetLayout(c->dev, &dli, nullptr, &p.dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    vkCreatePipelineLayout(c->dev, &pli, nullptr, &p.pl);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv.bytes;
    smi.pCode = spv.code;
    VkResult r = vkCreateShaderModule(c->dev, &smi, nullptr, &p.sm);
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = VkPipelineShaderStageCreateInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = p.sm;
    cpi.stage.pName = "main";
    cpi.layout = p.pl;
    if (r == VK_SUCCESS) r = vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p.pipe);
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = c->dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p.dsl;
    if (r == VK_SUCCESS) r = vkAllocateDescriptorSets(c->dev, &dai, &p.dset);
    stream_pipe & kept = d->pipes[key] = p;
    if (r != VK_SUCCESS) {
        err = vkerr("stream pipeline", r);
        return nullptr;
    }
    return &kept;
}

bool stream_dispatch(stream_dev * d, stream_kernel k, int ring_n, const std::vector<stream_buf *> & bufs, const uint32_t push[4],
                     uint32_t gx, uint32_t gy, double * ms, std::string & err) {
    gpu_ctx * c = d->c;
    const uint32_t nb = (uint32_t) bufs.size();
    stream_pipe * p = stream_pipeline(d, k, ring_n, nb, err);
    if (!p || !p->pipe) return false;
    VkDescriptorBufferInfo dbi[8];
    VkWriteDescriptorSet wr[8];
    for (uint32_t i = 0; i < nb; ++i) {
        dbi[i] = VkDescriptorBufferInfo{bufs[i]->b.b, 0, VK_WHOLE_SIZE};
        wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = p->dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c->dev, nb, wr, 0, nullptr);
    begin_cb(c->cb);
    vkCmdResetQueryPool(c->cb, d->qpool, 0, 2);
    barrier(c->cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &p->dset, 0, nullptr);
    vkCmdPushConstants(c->cb, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES_16, push);
    vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d->qpool, 0);
    vkCmdDispatch(c->cb, gx, gy, 1);
    vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d->qpool, 1);
    vkEndCommandBuffer(c->cb);
    if (!submit_wait(c, err)) return false;
    if (ms) {
        uint64_t tsv[2] = {0, 0};
        if (vkGetQueryPoolResults(c->dev, d->qpool, 0, 2, sizeof(tsv), tsv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *ms += (double) (tsv[1] - tsv[0]) * c->ts_period_ns * 1e-6;
        }
    }
    return true;
}

} // namespace dpw
