#pragma once
// vk_gemm.hpp — Zero-dependency C++17 Vulkan Compute Tiled GEMM (64x64, 4x4 reg-blocked)
// C[M, N] = beta * C[M, N] + A_op[M, K] @ B_op[K, N]
// Supports persistent cached weight buffers and multi-GEMM single-fence batch submission.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

#include "gemm_spv.hpp"

namespace bitloop {

class VkGemm {
public:
    static constexpr uint32_t kMaxBatchOps = 16;

    VkGemm() = default;
    ~VkGemm() { shutdown(); }

    VkGemm(const VkGemm&) = delete;
    VkGemm& operator=(const VkGemm&) = delete;

    bool is_ready() const { return ready_; }
    const std::string& device_name() const { return dev_name_; }
    size_t align_bytes(size_t n) const {
        return ((n + ssbo_align_ - 1) / ssbo_align_) * ssbo_align_;
    }

    bool init(std::string* err = nullptr) {
        if (ready_) return true;
        auto fail = [&](const char* msg) {
            if (err) *err = msg;
            shutdown();
            return false;
        };

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "BitLoop-Chess";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS)
            return fail("vkCreateInstance failed");

        uint32_t dev_cnt = 0;
        vkEnumeratePhysicalDevices(instance_, &dev_cnt, nullptr);
        if (dev_cnt == 0) return fail("No Vulkan physical devices found");
        std::vector<VkPhysicalDevice> devs(dev_cnt);
        vkEnumeratePhysicalDevices(instance_, &dev_cnt, devs.data());

        int best_score = -1;
        for (VkPhysicalDevice d : devs) {
            uint32_t qf_cnt = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qf_cnt, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qf_cnt, qfs.data());
            uint32_t qf_idx = UINT32_MAX;
            for (uint32_t i = 0; i < qf_cnt; ++i) {
                if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf_idx = i; break; }
            }
            if (qf_idx == UINT32_MAX) continue;
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);
            int score = 1;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
            if (score > best_score) {
                best_score = score;
                phys_ = d;
                queue_family_ = qf_idx;
                dev_name_ = props.deviceName;
                ssbo_align_ = std::max<size_t>(256, static_cast<size_t>(props.limits.minStorageBufferOffsetAlignment));
            }
        }
        if (phys_ == VK_NULL_HANDLE) return fail("No Vulkan compute queue family found");

        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qprio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys_, &dci, nullptr, &device_) != VK_SUCCESS)
            return fail("vkCreateDevice failed");
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3;
        dslci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &desc_layout_) != VK_SUCCESS)
            return fail("vkCreateDescriptorSetLayout failed");

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &desc_layout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(device_, &plci, nullptr, &pipe_layout_) != VK_SUCCESS)
            return fail("vkCreatePipelineLayout failed");

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(kGemmSpv);
        smci.pCode = kGemmSpv;
        if (vkCreateShaderModule(device_, &smci, nullptr, &shader_) != VK_SUCCESS)
            return fail("vkCreateShaderModule failed");

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = pipe_layout_;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = shader_;
        cpci.stage.pName = "main";
        if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline_) != VK_SUCCESS)
            return fail("vkCreateComputePipelines failed");

        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 3 * kMaxBatchOps;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxBatchOps;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS)
            return fail("vkCreateDescriptorPool failed");

        std::vector<VkDescriptorSetLayout> layouts(kMaxBatchOps, desc_layout_);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = kMaxBatchOps;
        dsai.pSetLayouts = layouts.data();
        desc_sets_.resize(kMaxBatchOps, VK_NULL_HANDLE);
        if (vkAllocateDescriptorSets(device_, &dsai, desc_sets_.data()) != VK_SUCCESS)
            return fail("vkAllocateDescriptorSets failed");

        VkCommandPoolCreateInfo cpci2{};
        cpci2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci2.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci2.queueFamilyIndex = queue_family_;
        if (vkCreateCommandPool(device_, &cpci2, nullptr, &cmd_pool_) != VK_SUCCESS)
            return fail("vkCreateCommandPool failed");

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &cbai, &cmd_buf_) != VK_SUCCESS)
            return fail("vkAllocateCommandBuffers failed");

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS)
            return fail("vkCreateFence failed");

        if (!ensure_capacity(3072ULL * 768ULL * sizeof(float),
                             2240ULL * 768ULL * sizeof(float),
                             3072ULL * 2240ULL * sizeof(float))) {
            return fail("Initial Vulkan buffer allocation failed");
        }
        ready_ = true;
        return true;
    }

    void shutdown() {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            free_buf(buf_a_);
            free_buf(buf_b_);
            free_buf(buf_c_);
            for (auto& wb : weight_bufs_) free_buf(wb);
            weight_bufs_.clear();
            if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
            if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline_, nullptr);
            if (shader_ != VK_NULL_HANDLE) vkDestroyShaderModule(device_, shader_, nullptr);
            if (pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, pipe_layout_, nullptr);
            if (desc_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
        phys_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
        desc_layout_ = VK_NULL_HANDLE;
        pipe_layout_ = VK_NULL_HANDLE;
        shader_ = VK_NULL_HANDLE;
        pipeline_ = VK_NULL_HANDLE;
        desc_pool_ = VK_NULL_HANDLE;
        desc_sets_.clear();
        cmd_pool_ = VK_NULL_HANDLE;
        cmd_buf_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
        ready_ = false;
    }

    // Persistent cached weight buffer (uploaded once per optimizer step, read across fwd + bwd).
    int upload_weight(int slot, const float* data, size_t floats) {
        if (!ready_) return -1;
        size_t bytes = std::max<size_t>(floats * sizeof(float), 16);
        if (slot < 0) {
            slot = static_cast<int>(weight_bufs_.size());
            weight_bufs_.emplace_back();
        }
        if (slot >= static_cast<int>(weight_bufs_.size())) weight_bufs_.resize(slot + 1);
        bool dirty = false;
        if (!ensure_buf(weight_bufs_[slot], bytes, dirty)) return -1;
        std::memcpy(weight_bufs_[slot].mapped, data, floats * sizeof(float));
        return slot;
    }

    bool ensure_capacity(size_t bytes_a, size_t bytes_b, size_t bytes_c) {
        bool dirty = false;
        if (!ensure_buf(buf_a_, std::max<size_t>(bytes_a, 16), dirty)) return false;
        if (!ensure_buf(buf_b_, std::max<size_t>(bytes_b, 16), dirty)) return false;
        if (!ensure_buf(buf_c_, std::max<size_t>(bytes_c, 16), dirty)) return false;
        if (dirty) update_single_desc(0, buf_a_.buf, 0, buf_a_.bytes, buf_b_.buf, 0, buf_b_.bytes, buf_c_.buf, 0, buf_c_.bytes);
        return true;
    }

    float* ptr_a() { return static_cast<float*>(buf_a_.mapped); }
    float* ptr_b() { return static_cast<float*>(buf_b_.mapped); }
    float* ptr_c() { return static_cast<float*>(buf_c_.mapped); }

    bool dispatch_mapped(uint32_t M, uint32_t N, uint32_t K, bool transA, bool transB, float beta) {
        if (!ready_ || M == 0 || N == 0 || K == 0) return false;
        update_single_desc(0, buf_a_.buf, 0, buf_a_.bytes, buf_b_.buf, 0, buf_b_.bytes, buf_c_.buf, 0, buf_c_.bytes);
        vkResetCommandBuffer(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_buf_, &bi) != VK_SUCCESS) return false;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[0], 0, nullptr);
        PushConstants pc{M, N, K, transA ? 1u : 0u, transB ? 1u : 0u, beta};
        vkCmdPushConstants(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_buf_, (N + 63u) / 64u, (M + 63u) / 64u, 1u);
        if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;

        return submit_and_wait_cmd();
    }

    // Multi-GEMM batch API: stage A/B/C slices, enqueue up to kMaxBatchOps independent GEMMs, 1 fence wait.
    struct GemmOp {
        int slot_a;   // -1 => buf_a_, >=0 => weight_bufs_[slot_a]
        size_t off_a;
        size_t len_a;
        int slot_b;   // -2 => buf_b_, -1 => buf_a_, >=0 => weight_bufs_[slot_b]
        size_t off_b;
        size_t len_b;
        size_t off_c;
        size_t len_c;
        uint32_t M, N, K;
        bool transA, transB;
        float beta;
    };

    void begin_batch() { batch_ops_.clear(); }

    void enqueue_gemm(const GemmOp& op) { batch_ops_.push_back(op); }

    bool submit_and_wait() {
        if (!ready_) return false;
        if (batch_ops_.empty()) return true;
        if (batch_ops_.size() > kMaxBatchOps) return false;

        vkResetCommandBuffer(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_buf_, &bi) != VK_SUCCESS) return false;

        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        for (size_t i = 0; i < batch_ops_.size(); ++i) {
            const auto& op = batch_ops_[i];
            VkBuffer ba = (op.slot_a >= 0) ? weight_bufs_[op.slot_a].buf : buf_a_.buf;
            VkBuffer bb = (op.slot_b >= 0) ? weight_bufs_[op.slot_b].buf : ((op.slot_b == -1) ? buf_a_.buf : buf_b_.buf);
            update_single_desc(static_cast<uint32_t>(i),
                               ba, op.off_a, std::max<size_t>(op.len_a, 16),
                               bb, op.off_b, std::max<size_t>(op.len_b, 16),
                               buf_c_.buf, op.off_c, std::max<size_t>(op.len_c, 16));
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[i], 0, nullptr);
            PushConstants pc{op.M, op.N, op.K, op.transA ? 1u : 0u, op.transB ? 1u : 0u, op.beta};
            vkCmdPushConstants(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd_buf_, (op.N + 63u) / 64u, (op.M + 63u) / 64u, 1u);
        }
        batch_ops_.clear();
        if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) return false;
        return submit_and_wait_cmd();
    }

    // Convenience: run 1 GEMM using a cached weight slot for B (zero W_eff memcpy!)
    bool gemm_cached_b(uint32_t M, uint32_t N, uint32_t K,
                       const float* A, bool transA, int w_slot_b, bool transB,
                       float* C, float beta) {
        if (!ready_ || w_slot_b < 0 || w_slot_b >= static_cast<int>(weight_bufs_.size())) return false;
        size_t bytes_a = static_cast<size_t>(M) * K * sizeof(float);
        size_t bytes_b = static_cast<size_t>(K) * N * sizeof(float);
        size_t bytes_c = static_cast<size_t>(M) * N * sizeof(float);
        if (!ensure_capacity(bytes_a, 16, bytes_c)) return false;
        std::memcpy(buf_a_.mapped, A, bytes_a);
        if (beta != 0.0f) std::memcpy(buf_c_.mapped, C, bytes_c);
        begin_batch();
        enqueue_gemm({-1, 0, bytes_a, w_slot_b, 0, bytes_b, 0, bytes_c, M, N, K, transA, transB, beta});
        if (!submit_and_wait()) return false;
        std::memcpy(C, buf_c_.mapped, bytes_c);
        return true;
    }

    // End-to-end host GEMM: C[M, N] = beta * C[M, N] + A_op[M, K] @ B_op[K, N]
    bool gemm(uint32_t M, uint32_t N, uint32_t K,
              const float* A, bool transA, const float* B, bool transB,
              float* C, float beta) {
        if (!ready_) return false;
        if (M == 0 || N == 0 || K == 0) return true;
        size_t bytes_a = static_cast<size_t>(M) * K * sizeof(float);
        size_t bytes_b = static_cast<size_t>(K) * N * sizeof(float);
        size_t bytes_c = static_cast<size_t>(M) * N * sizeof(float);
        if (!ensure_capacity(bytes_a, bytes_b, bytes_c)) return false;

        std::memcpy(buf_a_.mapped, A, bytes_a);
        std::memcpy(buf_b_.mapped, B, bytes_b);
        if (beta != 0.0f) std::memcpy(buf_c_.mapped, C, bytes_c);
        if (!dispatch_mapped(M, N, K, transA, transB, beta)) return false;
        std::memcpy(C, buf_c_.mapped, bytes_c);
        return true;
    }

private:
    struct PushConstants {
        uint32_t M, N, K, transA, transB;
        float beta;
    };
    struct MappedBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void* mapped = nullptr;
        size_t bytes = 0;
    };

    bool submit_and_wait_cmd() {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) return false;
        if (vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
        vkResetFences(device_, 1, &fence_);
        return true;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        return UINT32_MAX;
    }

    void free_buf(MappedBuf& b) {
        if (device_ == VK_NULL_HANDLE) return;
        if (b.mapped) { vkUnmapMemory(device_, b.mem); b.mapped = nullptr; }
        if (b.buf != VK_NULL_HANDLE) { vkDestroyBuffer(device_, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem != VK_NULL_HANDLE) { vkFreeMemory(device_, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.bytes = 0;
    }

    bool ensure_buf(MappedBuf& b, size_t need, bool& dirty) {
        if (b.bytes >= need && b.buf != VK_NULL_HANDLE) return true;
        free_buf(b);
        size_t alloc_sz = std::max(need, b.bytes * 2);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = alloc_sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device_, b.buf, &mr);
        uint32_t mt = find_mem_type(mr.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) { free_buf(b); return false; }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(device_, &mai, nullptr, &b.mem) != VK_SUCCESS) { free_buf(b); return false; }
        if (vkBindBufferMemory(device_, b.buf, b.mem, 0) != VK_SUCCESS) { free_buf(b); return false; }
        if (vkMapMemory(device_, b.mem, 0, alloc_sz, 0, &b.mapped) != VK_SUCCESS) { free_buf(b); return false; }
        b.bytes = alloc_sz;
        dirty = true;
        return true;
    }

    void update_single_desc(uint32_t set_idx,
                            VkBuffer ba, size_t oa, size_t la,
                            VkBuffer bb, size_t ob, size_t lb,
                            VkBuffer bc, size_t oc, size_t lc) {
        VkDescriptorBufferInfo info[3] = {
            {ba, oa, la},
            {bb, ob, lb},
            {bc, oc, lc},
        };
        VkWriteDescriptorSet w[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = desc_sets_[set_idx];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(device_, 3, w, 0, nullptr);
    }

    bool ready_ = false;
    std::string dev_name_;
    size_t ssbo_align_ = 256;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint32_t queue_family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkShaderModule shader_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> desc_sets_;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    MappedBuf buf_a_, buf_b_, buf_c_;
    std::vector<MappedBuf> weight_bufs_;
    std::vector<GemmOp> batch_ops_;
};

} // namespace bitloop
