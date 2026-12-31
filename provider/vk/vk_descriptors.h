// SPDX-License-Identifier: MIT
// Per-role Vulkan descriptor set layouts, 6-slot ringed descriptor pools with
// transient VkImageView retirement, and a stack-only descriptor write builder.
//
// Binding numbers follow the shared SPIR-V register-shift map produced by
// provider/scripts/build_412_lite_dll.py spirv_extra_args():
//   -fvk-t-shift 0 0, -fvk-u-shift 32 0, -fvk-b-shift 64 0, -fvk-s-shift 80 0.
#ifndef FSR411_VK_DESCRIPTORS_H
#define FSR411_VK_DESCRIPTORS_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

#include "vk_loader.h"

namespace fsr411::vk {

// Register-shift binding map: tN -> N, uN -> 32+N, bN -> 64+N, sN -> 80+N.
inline constexpr uint32_t kBindT(uint32_t reg) { return reg; }
inline constexpr uint32_t kBindU(uint32_t reg) { return 32u + reg; }
inline constexpr uint32_t kBindB(uint32_t reg) { return 64u + reg; }
inline constexpr uint32_t kBindS(uint32_t reg) { return 80u + reg; }

// One descriptor set layout per shader role. Every layout is bound as set 0.
enum class RoleLayout : uint32_t
{
    Pre = 0,
    Middle = 1,
    Post = 2,
    PostAGrid = 3,
    PostBGrid = 4,
    Ae = 5,
    Cas = 6,
    Reuse = 7,
    CheckerGuard = 8,
    Count = 9,
};

// Stack-allocated descriptor write accumulator (max 16 writes, no heap use).
// Each call appends one VkWriteDescriptorSet targeting the set passed to
// Commit(); Commit() uploads all accumulated writes and resets the writer.
class DescWriter
{
public:
    static constexpr uint32_t kMaxWrites = 16;

    void SampledImage(uint32_t binding, VkImageView view,
                      VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    void StorageImage(uint32_t binding, VkImageView view,
                      VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL);
    void StorageBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset = 0,
                       VkDeviceSize range = VK_WHOLE_SIZE);
    void UniformBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset, VkDeviceSize range);
    void Sampler(uint32_t binding, VkSampler sampler);
    void Commit(const VkFuncs& vk, VkDescriptorSet set);

private:
    void AddImage(uint32_t binding, VkImageView view, VkImageLayout layout, VkDescriptorType type);
    void AddBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset, VkDeviceSize range,
                   VkDescriptorType type);

    VkWriteDescriptorSet writes_[kMaxWrites] = {};
    VkDescriptorImageInfo imageInfos_[kMaxWrites] = {};
    VkDescriptorBufferInfo bufferInfos_[kMaxWrites] = {};
    uint32_t count_ = 0;
};

// Ringed frame-in-flight descriptor pool set with transient view retirement.
// Slot lifecycle: BeginSlot(slot) -> AllocSet(...) / CreateTransientView(...)
// -> DescWriter::Commit(...). Wrapping a slot destroys the views and images
// queued kRingSlots frames earlier, then resets that slot's pool.
class DescriptorRing
{
public:
    static constexpr uint32_t kRingSlots = 6;

    bool Init(const VkFuncs& vk, std::string* err);
    void Destroy(const VkFuncs& vk);

    VkDescriptorSetLayout SetLayout(RoleLayout role) const;
    VkPipelineLayout PipeLayout(RoleLayout role) const;

    bool BeginSlot(const VkFuncs& vk, uint32_t slot, std::string* err);
    VkDescriptorSet AllocSet(const VkFuncs& vk, uint32_t slot, RoleLayout role, std::string* err);
    VkImageView CreateTransientView(const VkFuncs& vk, uint32_t slot, VkImage img, VkFormat fmt,
                                    VkImageAspectFlags aspect, std::string* err);
    void RetireImage(uint32_t slot, const VkImg& img);

private:
    VkDescriptorSetLayout setLayouts_[static_cast<uint32_t>(RoleLayout::Count)] = {};
    VkPipelineLayout pipeLayouts_[static_cast<uint32_t>(RoleLayout::Count)] = {};
    VkDescriptorPool pools_[kRingSlots] = {};
    std::vector<VkImageView> transientViews_[kRingSlots];
    std::vector<VkImg> retiredImages_[kRingSlots];
};

}  // namespace fsr411::vk

#endif  // FSR411_VK_DESCRIPTORS_H
