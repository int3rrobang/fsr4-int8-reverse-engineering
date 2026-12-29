// SPDX-License-Identifier: MIT
// Per-role Vulkan descriptor set layouts, 6-slot ringed descriptor pools with
// transient VkImageView retirement, and a stack-only descriptor write builder.
#include "vk_descriptors.h"

#include <cstdint>

namespace fsr411::vk {
namespace {

constexpr uint32_t kRoleCount = static_cast<uint32_t>(RoleLayout::Count);

void SetErr(std::string* err, const char* msg)
{
    if (err)
        *err = msg;
}

std::string ResultErr(const char* what, VkResult res)
{
    return std::string("vk_descriptors: ") + what + " failed (" +
           std::to_string(static_cast<int>(res)) + ")";
}

struct BindingSpec
{
    uint32_t binding;
    VkDescriptorType type;
};

struct RoleSpec
{
    const BindingSpec* bindings;
    uint32_t count;
};

// Binding tables match the SPIR-V register-shift map (kBindT/kBindU/kBindB/kBindS).
constexpr BindingSpec kPreBindings[] = {
    {kBindT(0), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(1), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(2), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(3), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(4), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(6), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(17), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(18), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindU(3), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(11), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
    {kBindS(0), VK_DESCRIPTOR_TYPE_SAMPLER},
};

constexpr BindingSpec kMiddleBindings[] = {
    {kBindT(18), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindU(11), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindB(0), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kPostBindings[] = {
    {kBindT(3), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(9), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(17), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(18), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindU(1), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(2), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(6), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(11), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kPostAGridBindings[] = {
    {kBindT(18), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindU(4), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(5), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(11), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kPostBGridBindings[] = {
    {kBindT(0), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(1), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(2), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(3), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(10), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(17), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindU(1), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(2), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
    {kBindS(0), VK_DESCRIPTOR_TYPE_SAMPLER},
};

constexpr BindingSpec kAeBindings[] = {
    {kBindT(0), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindU(0), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(1), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(2), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindB(0), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kCasBindings[] = {
    {kBindT(6), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(17), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(18), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindU(11), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindB(0), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kReuseBindings[] = {
    {kBindT(0), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(1), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(2), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(3), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(4), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindT(17), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindU(0), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(1), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindU(6), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

constexpr BindingSpec kCheckerGuardBindings[] = {
    {kBindT(1), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
    {kBindU(0), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
    {kBindB(1), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
};

RoleSpec RoleSpecFor(RoleLayout role)
{
    switch (role)
    {
    case RoleLayout::Pre:
        return {kPreBindings, static_cast<uint32_t>(sizeof(kPreBindings) / sizeof(kPreBindings[0]))};
    case RoleLayout::Middle:
        return {kMiddleBindings, static_cast<uint32_t>(sizeof(kMiddleBindings) / sizeof(kMiddleBindings[0]))};
    case RoleLayout::Post:
        return {kPostBindings, static_cast<uint32_t>(sizeof(kPostBindings) / sizeof(kPostBindings[0]))};
    case RoleLayout::PostAGrid:
        return {kPostAGridBindings, static_cast<uint32_t>(sizeof(kPostAGridBindings) / sizeof(kPostAGridBindings[0]))};
    case RoleLayout::PostBGrid:
        return {kPostBGridBindings, static_cast<uint32_t>(sizeof(kPostBGridBindings) / sizeof(kPostBGridBindings[0]))};
    case RoleLayout::Ae:
        return {kAeBindings, static_cast<uint32_t>(sizeof(kAeBindings) / sizeof(kAeBindings[0]))};
    case RoleLayout::Cas:
        return {kCasBindings, static_cast<uint32_t>(sizeof(kCasBindings) / sizeof(kCasBindings[0]))};
    case RoleLayout::Reuse:
        return {kReuseBindings, static_cast<uint32_t>(sizeof(kReuseBindings) / sizeof(kReuseBindings[0]))};
    case RoleLayout::CheckerGuard:
        return {kCheckerGuardBindings, static_cast<uint32_t>(sizeof(kCheckerGuardBindings) / sizeof(kCheckerGuardBindings[0]))};
    default:
        return {nullptr, 0};
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// DescWriter
// ---------------------------------------------------------------------------

void DescWriter::AddImage(uint32_t binding, VkImageView view, VkImageLayout layout,
                          VkDescriptorType type)
{
    if (count_ >= kMaxWrites)
        return;
    const uint32_t i = count_++;
    VkDescriptorImageInfo& info = imageInfos_[i];
    info.sampler = VK_NULL_HANDLE;
    info.imageView = view;
    info.imageLayout = layout;

    VkWriteDescriptorSet& w = writes_[i];
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = &info;
    w.pBufferInfo = nullptr;
    w.pTexelBufferView = nullptr;
}

void DescWriter::AddBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset,
                           VkDeviceSize range, VkDescriptorType type)
{
    if (count_ >= kMaxWrites)
        return;
    const uint32_t i = count_++;
    VkDescriptorBufferInfo& info = bufferInfos_[i];
    info.buffer = buf;
    info.offset = offset;
    info.range = range;

    VkWriteDescriptorSet& w = writes_[i];
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pImageInfo = nullptr;
    w.pBufferInfo = &info;
    w.pTexelBufferView = nullptr;
}

void DescWriter::SampledImage(uint32_t binding, VkImageView view, VkImageLayout layout)
{
    AddImage(binding, view, layout, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
}

void DescWriter::StorageImage(uint32_t binding, VkImageView view, VkImageLayout layout)
{
    AddImage(binding, view, layout, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
}

void DescWriter::StorageBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset, VkDeviceSize range)
{
    AddBuffer(binding, buf, offset, range, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
}

void DescWriter::UniformBuffer(uint32_t binding, VkBuffer buf, VkDeviceSize offset, VkDeviceSize range)
{
    AddBuffer(binding, buf, offset, range, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
}

void DescWriter::Sampler(uint32_t binding, VkSampler sampler)
{
    if (count_ >= kMaxWrites)
        return;
    const uint32_t i = count_++;
    VkDescriptorImageInfo& info = imageInfos_[i];
    info.sampler = sampler;
    info.imageView = VK_NULL_HANDLE;
    info.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkWriteDescriptorSet& w = writes_[i];
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w.pImageInfo = &info;
    w.pBufferInfo = nullptr;
    w.pTexelBufferView = nullptr;
}

void DescWriter::Commit(const VkFuncs& vk, VkDescriptorSet set)
{
    if (count_ == 0)
        return;
    for (uint32_t i = 0; i < count_; ++i)
        writes_[i].dstSet = set;
    vk.UpdateDescriptorSets(vk.device, count_, writes_, 0, nullptr);
    count_ = 0;
}

// ---------------------------------------------------------------------------
// DescriptorRing
// ---------------------------------------------------------------------------

bool DescriptorRing::Init(const VkFuncs& vk, std::string* err)
{
    Destroy(vk);

    for (uint32_t r = 0; r < kRoleCount; ++r)
    {
        const RoleSpec spec = RoleSpecFor(static_cast<RoleLayout>(r));
        VkDescriptorSetLayoutBinding bindings[16] = {};
        for (uint32_t i = 0; i < spec.count; ++i)
        {
            bindings[i].binding = spec.bindings[i].binding;
            bindings[i].descriptorType = spec.bindings[i].type;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].pImmutableSamplers = nullptr;
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo = {};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = spec.count;
        layoutInfo.pBindings = bindings;

        VkResult res = vk.CreateDescriptorSetLayout(vk.device, &layoutInfo, nullptr, &setLayouts_[r]);
        if (res != VK_SUCCESS)
        {
            setLayouts_[r] = VK_NULL_HANDLE;
            if (err)
                *err = ResultErr("CreateDescriptorSetLayout", res);
            Destroy(vk);
            return false;
        }

        VkPipelineLayoutCreateInfo pipeInfo = {};
        pipeInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeInfo.setLayoutCount = 1;
        pipeInfo.pSetLayouts = &setLayouts_[r];

        res = vk.CreatePipelineLayout(vk.device, &pipeInfo, nullptr, &pipeLayouts_[r]);
        if (res != VK_SUCCESS)
        {
            pipeLayouts_[r] = VK_NULL_HANDLE;
            if (err)
                *err = ResultErr("CreatePipelineLayout", res);
            Destroy(vk);
            return false;
        }
    }

    const VkDescriptorPoolSize poolSizes[5] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 128},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 16},
    };

    for (uint32_t s = 0; s < kRingSlots; ++s)
    {
        VkDescriptorPoolCreateInfo poolInfo = {};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 32;
        poolInfo.poolSizeCount = 5;
        poolInfo.pPoolSizes = poolSizes;

        const VkResult res = vk.CreateDescriptorPool(vk.device, &poolInfo, nullptr, &pools_[s]);
        if (res != VK_SUCCESS)
        {
            pools_[s] = VK_NULL_HANDLE;
            if (err)
                *err = ResultErr("CreateDescriptorPool", res);
            Destroy(vk);
            return false;
        }

        transientViews_[s].reserve(32);
        retiredImages_[s].reserve(8);
    }

    return true;
}

void DescriptorRing::Destroy(const VkFuncs& vk)
{
    const bool hasDevice = vk.device != VK_NULL_HANDLE;

    for (uint32_t s = 0; s < kRingSlots; ++s)
    {
        if (hasDevice && vk.DestroyImageView)
        {
            for (VkImageView view : transientViews_[s])
            {
                if (view != VK_NULL_HANDLE)
                    vk.DestroyImageView(vk.device, view, nullptr);
            }
        }
        transientViews_[s].clear();

        for (VkImg& img : retiredImages_[s])
            DestroyImage2D(vk, &img);
        retiredImages_[s].clear();

        if (pools_[s] != VK_NULL_HANDLE)
        {
            if (hasDevice && vk.DestroyDescriptorPool)
                vk.DestroyDescriptorPool(vk.device, pools_[s], nullptr);
            pools_[s] = VK_NULL_HANDLE;
        }
    }

    for (uint32_t r = 0; r < kRoleCount; ++r)
    {
        if (pipeLayouts_[r] != VK_NULL_HANDLE)
        {
            if (hasDevice && vk.DestroyPipelineLayout)
                vk.DestroyPipelineLayout(vk.device, pipeLayouts_[r], nullptr);
            pipeLayouts_[r] = VK_NULL_HANDLE;
        }
        if (setLayouts_[r] != VK_NULL_HANDLE)
        {
            if (hasDevice && vk.DestroyDescriptorSetLayout)
                vk.DestroyDescriptorSetLayout(vk.device, setLayouts_[r], nullptr);
            setLayouts_[r] = VK_NULL_HANDLE;
        }
    }
}

VkDescriptorSetLayout DescriptorRing::SetLayout(RoleLayout role) const
{
    const uint32_t idx = static_cast<uint32_t>(role);
    return idx < kRoleCount ? setLayouts_[idx] : VK_NULL_HANDLE;
}

VkPipelineLayout DescriptorRing::PipeLayout(RoleLayout role) const
{
    const uint32_t idx = static_cast<uint32_t>(role);
    return idx < kRoleCount ? pipeLayouts_[idx] : VK_NULL_HANDLE;
}

bool DescriptorRing::BeginSlot(const VkFuncs& vk, uint32_t slot, std::string* err)
{
    if (slot >= kRingSlots)
    {
        SetErr(err, "vk_descriptors: BeginSlot slot out of range");
        return false;
    }

    if (vk.device != VK_NULL_HANDLE && vk.DestroyImageView)
    {
        for (VkImageView view : transientViews_[slot])
        {
            if (view != VK_NULL_HANDLE)
                vk.DestroyImageView(vk.device, view, nullptr);
        }
    }
    transientViews_[slot].clear();

    for (VkImg& img : retiredImages_[slot])
        DestroyImage2D(vk, &img);
    retiredImages_[slot].clear();

    const VkResult res = vk.ResetDescriptorPool(vk.device, pools_[slot], 0);
    if (res != VK_SUCCESS)
    {
        if (err)
            *err = ResultErr("ResetDescriptorPool", res);
        return false;
    }
    return true;
}

VkDescriptorSet DescriptorRing::AllocSet(const VkFuncs& vk, uint32_t slot, RoleLayout role,
                                         std::string* err)
{
    if (slot >= kRingSlots)
    {
        SetErr(err, "vk_descriptors: AllocSet slot out of range");
        return VK_NULL_HANDLE;
    }
    const uint32_t roleIdx = static_cast<uint32_t>(role);
    if (roleIdx >= kRoleCount)
    {
        SetErr(err, "vk_descriptors: AllocSet role out of range");
        return VK_NULL_HANDLE;
    }

    VkDescriptorSetLayout layout = setLayouts_[roleIdx];
    VkDescriptorSetAllocateInfo allocInfo = {};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = pools_[slot];
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    const VkResult res = vk.AllocateDescriptorSets(vk.device, &allocInfo, &set);
    if (res != VK_SUCCESS)
    {
        if (err)
            *err = ResultErr("AllocateDescriptorSets", res);
        return VK_NULL_HANDLE;
    }
    return set;
}

VkImageView DescriptorRing::CreateTransientView(const VkFuncs& vk, uint32_t slot, VkImage img,
                                                VkFormat fmt, VkImageAspectFlags aspect,
                                                std::string* err)
{
    if (slot >= kRingSlots)
    {
        SetErr(err, "vk_descriptors: CreateTransientView slot out of range");
        return VK_NULL_HANDLE;
    }
    if (img == VK_NULL_HANDLE)
    {
        SetErr(err, "vk_descriptors: CreateTransientView null image");
        return VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo viewInfo = {};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = img;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = fmt;
    viewInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    viewInfo.subresourceRange.aspectMask = aspect;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    VkImageView view = VK_NULL_HANDLE;
    const VkResult res = vk.CreateImageView(vk.device, &viewInfo, nullptr, &view);
    if (res != VK_SUCCESS)
    {
        if (err)
            *err = ResultErr("CreateImageView", res);
        return VK_NULL_HANDLE;
    }

    transientViews_[slot].push_back(view);
    return view;
}

void DescriptorRing::RetireImage(uint32_t slot, const VkImg& img)
{
    if (slot >= kRingSlots)
        return;
    retiredImages_[slot].push_back(img);
}

}  // namespace fsr411::vk
