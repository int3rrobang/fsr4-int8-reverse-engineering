// SPDX-License-Identifier: MIT
// Self-contained Vulkan compute shader statistics dumper using
// VK_KHR_pipeline_executable_properties.
//
// Zero Vulkan SDK required at build or runtime: dynamically loads vulkan-1.dll
// (Windows) or libvulkan.so.1 (Linux), reflects descriptor bindings directly
// from the SPIR-V binary, compiles a compute pipeline on the live GPU driver,
// and prints JSON with all driver-reported statistics (VGPR/SGPR/registers,
// scratch/local memory spills, shared memory, binary size, subgroup size, etc.)
// plus optional internal representations (ISA / SASS / LLVM IR).

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define VKAPI_CALL __stdcall
#else
#include <dlfcn.h>
#define VKAPI_CALL
#endif

// ---- Minimal Vulkan C ABI (verified against Khronos vulkan_core.h) ----

using VkBool32 = uint32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;
using VkStructureType = int32_t;
using VkDescriptorType = int32_t;
using VkShaderStageFlags = VkFlags;
using VkPipelineCreateFlags = VkFlags;
using VkQueueFlags = VkFlags;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkPipelineCache = uint64_t;
using VkSampler = uint64_t;

static constexpr uint32_t VK_MAX_PHYSICAL_DEVICE_NAME_SIZE = 256;
static constexpr uint32_t VK_MAX_EXTENSION_NAME_SIZE = 256;
static constexpr uint32_t VK_MAX_DESCRIPTION_SIZE = 256;
static constexpr uint32_t VK_UUID_SIZE = 16;

static constexpr VkResult VK_SUCCESS = 0;

static constexpr VkStructureType VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
static constexpr VkStructureType VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
static constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
static constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
static constexpr VkStructureType VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
static constexpr VkStructureType VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
static constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES = 1000177000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES = 1000225002;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR = 1000269000;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR = 1000269001;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR = 1000269002;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR = 1000269003;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR = 1000269004;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR = 1000269005;
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES = 1000280000;

static constexpr VkPipelineCreateFlags VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR = 0x00000040;
static constexpr VkPipelineCreateFlags VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR = 0x00000080;
static constexpr VkShaderStageFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020;
static constexpr VkQueueFlags VK_QUEUE_COMPUTE_BIT = 0x00000002;

static constexpr VkDescriptorType VK_DESCRIPTOR_TYPE_SAMPLER = 0;
static constexpr VkDescriptorType VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 2;
static constexpr VkDescriptorType VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3;
static constexpr VkDescriptorType VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6;
static constexpr VkDescriptorType VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;

static inline uint32_t vk_make_api_version(uint32_t major, uint32_t minor, uint32_t patch) {
    return (major << 22) | (minor << 12) | patch;
}

struct VkApplicationInfo {
    VkStructureType sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    int32_t deviceType;
    char deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t pipelineCacheUUID[VK_UUID_SIZE];
    uint8_t limitsAndSparsePadding[1024];
};

struct VkExtensionProperties {
    char extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
};

struct VkExtent3D {
    uint32_t width, height, depth;
};

struct VkQueueFamilyProperties {
    VkQueueFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkPhysicalDeviceFeatures {
    VkBool32 features[55];
};

struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceFeatures features;
};

struct VkPhysicalDeviceSubgroupProperties {
    VkStructureType sType;
    void* pNext;
    uint32_t subgroupSize;
    VkShaderStageFlags supportedStages;
    uint32_t supportedOperations;
    VkBool32 quadOperationsInAllStages;
};

struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void* pNext;
    VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 pipelineExecutableInfo;
};

struct VkPhysicalDeviceShaderFloat16Int8Features {
    VkStructureType sType;
    void* pNext;
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
};

struct VkPhysicalDevice16BitStorageFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 storageBuffer16BitAccess;
    VkBool32 uniformAndStorageBuffer16BitAccess;
    VkBool32 storagePushConstant16;
    VkBool32 storageInputOutput16;
};

struct VkPhysicalDevice8BitStorageFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 storageBuffer8BitAccess;
    VkBool32 uniformAndStorageBuffer8BitAccess;
    VkBool32 storagePushConstant8;
};

struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 shaderIntegerDotProduct;
};

struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    VkStructureType sType;
    void* pNext;
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
};

struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    VkDescriptorType descriptorType;
    uint32_t descriptorCount;
    VkShaderStageFlags stageFlags;
    const VkSampler* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkShaderStageFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkFlags flags;
    VkShaderStageFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType sType;
    const void* pNext;
    VkPipelineCreateFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkPipelineInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkPipeline pipeline;
};

struct VkPipelineExecutablePropertiesKHR {
    VkStructureType sType;
    void* pNext;
    VkShaderStageFlags stages;
    char name[VK_MAX_DESCRIPTION_SIZE];
    char description[VK_MAX_DESCRIPTION_SIZE];
    uint32_t subgroupSize;
};

struct VkPipelineExecutableInfoKHR {
    VkStructureType sType;
    const void* pNext;
    VkPipeline pipeline;
    uint32_t executableIndex;
};

enum VkPipelineExecutableStatisticFormatKHR : int32_t {
    VK_STAT_BOOL32 = 0,
    VK_STAT_INT64 = 1,
    VK_STAT_UINT64 = 2,
    VK_STAT_FLOAT64 = 3,
};

union VkPipelineExecutableStatisticValueKHR {
    VkBool32 b32;
    int64_t i64;
    uint64_t u64;
    double f64;
};

struct VkPipelineExecutableStatisticKHR {
    VkStructureType sType;
    void* pNext;
    char name[VK_MAX_DESCRIPTION_SIZE];
    char description[VK_MAX_DESCRIPTION_SIZE];
    VkPipelineExecutableStatisticFormatKHR format;
    VkPipelineExecutableStatisticValueKHR value;
};

struct VkPipelineExecutableInternalRepresentationKHR {
    VkStructureType sType;
    void* pNext;
    char name[VK_MAX_DESCRIPTION_SIZE];
    char description[VK_MAX_DESCRIPTION_SIZE];
    VkBool32 isText;
    size_t dataSize;
    void* pData;
};

using PFN_vkVoidFunction = void(VKAPI_CALL*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction(VKAPI_CALL*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction(VKAPI_CALL*)(VkDevice, const char*);
using PFN_vkEnumerateInstanceVersion = VkResult(VKAPI_CALL*)(uint32_t*);
using PFN_vkCreateInstance = VkResult(VKAPI_CALL*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void(VKAPI_CALL*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult(VKAPI_CALL*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void(VKAPI_CALL*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceProperties2 = void(VKAPI_CALL*)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
using PFN_vkGetPhysicalDeviceFeatures2 = void(VKAPI_CALL*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkEnumerateDeviceExtensionProperties = VkResult(VKAPI_CALL*)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void(VKAPI_CALL*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice = VkResult(VKAPI_CALL*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void(VKAPI_CALL*)(VkDevice, const void*);
using PFN_vkCreateShaderModule = VkResult(VKAPI_CALL*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void(VKAPI_CALL*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult(VKAPI_CALL*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void(VKAPI_CALL*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult(VKAPI_CALL*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void(VKAPI_CALL*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult(VKAPI_CALL*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void(VKAPI_CALL*)(VkDevice, VkPipeline, const void*);
using PFN_vkGetPipelineExecutablePropertiesKHR = VkResult(VKAPI_CALL*)(VkDevice, const VkPipelineInfoKHR*, uint32_t*, VkPipelineExecutablePropertiesKHR*);
using PFN_vkGetPipelineExecutableStatisticsKHR = VkResult(VKAPI_CALL*)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableStatisticKHR*);
using PFN_vkGetPipelineExecutableInternalRepresentationsKHR = VkResult(VKAPI_CALL*)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableInternalRepresentationKHR*);

// ---- Minimal SPIR-V descriptor reflector ----

struct SpvBinding {
    uint32_t set = 0;
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    uint32_t count = 1;
};

static bool reflect_spirv_bindings(const std::vector<uint32_t>& words,
                                   std::vector<SpvBinding>& out_bindings,
                                   bool& has_push_constants,
                                   std::string& detected_entry) {
    if (words.size() < 5 || words[0] != 0x07230203u) return false;

    // SPIR-V opcodes & constants
    constexpr uint16_t OpEntryPoint = 15;
    constexpr uint16_t OpTypeImage = 25;
    constexpr uint16_t OpTypeSampler = 26;
    constexpr uint16_t OpTypeSampledImage = 27;
    constexpr uint16_t OpTypeArray = 28;
    constexpr uint16_t OpTypeRuntimeArray = 29;
    constexpr uint16_t OpTypePointer = 32;
    constexpr uint16_t OpConstant = 43;
    constexpr uint16_t OpVariable = 59;
    constexpr uint16_t OpDecorate = 71;

    constexpr uint32_t DecBlock = 2;
    constexpr uint32_t DecBufferBlock = 3;
    constexpr uint32_t DecBinding = 33;
    constexpr uint32_t DecDescriptorSet = 34;

    constexpr uint32_t SC_UniformConstant = 0;
    constexpr uint32_t SC_Uniform = 2;
    constexpr uint32_t SC_PushConstant = 9;
    constexpr uint32_t SC_StorageBuffer = 12;

    std::unordered_map<uint32_t, uint32_t> dec_set, dec_binding;
    std::set<uint32_t> block_structs, buffer_block_structs;
    std::unordered_map<uint32_t, uint32_t> ptr_target;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> array_elem_len;
    std::unordered_map<uint32_t, uint32_t> runtime_array_elem;
    std::unordered_map<uint32_t, uint32_t> const_u32;
    std::unordered_map<uint32_t, uint32_t> image_sampled; // type_id -> Sampled operand (1=sampled, 2=storage)
    std::set<uint32_t> sampler_types, sampled_image_types;

    struct VarInfo { uint32_t id, type_id, storage_class; };
    std::vector<VarInfo> vars;
    has_push_constants = false;

    size_t i = 5;
    while (i < words.size()) {
        uint32_t header = words[i];
        uint16_t wc = static_cast<uint16_t>(header >> 16);
        uint16_t op = static_cast<uint16_t>(header & 0xFFFFu);
        if (wc == 0 || i + wc > words.size()) break;

        if (op == OpEntryPoint && wc >= 4 && detected_entry.empty()) {
            const char* name = reinterpret_cast<const char*>(&words[i + 3]);
            detected_entry = name;
        } else if (op == OpDecorate && wc >= 3) {
            uint32_t target = words[i + 1], dec = words[i + 2];
            if (dec == DecDescriptorSet && wc >= 4) dec_set[target] = words[i + 3];
            else if (dec == DecBinding && wc >= 4) dec_binding[target] = words[i + 3];
            else if (dec == DecBlock) block_structs.insert(target);
            else if (dec == DecBufferBlock) buffer_block_structs.insert(target);
        } else if (op == OpTypePointer && wc >= 4) {
            ptr_target[words[i + 1]] = words[i + 3];
        } else if (op == OpTypeImage && wc >= 8) {
            image_sampled[words[i + 1]] = words[i + 7];
        } else if (op == OpTypeSampler && wc >= 2) {
            sampler_types.insert(words[i + 1]);
        } else if (op == OpTypeSampledImage && wc >= 3) {
            sampled_image_types.insert(words[i + 1]);
        } else if (op == OpTypeArray && wc >= 4) {
            array_elem_len[words[i + 1]] = {words[i + 2], words[i + 3]};
        } else if (op == OpTypeRuntimeArray && wc >= 3) {
            runtime_array_elem[words[i + 1]] = words[i + 2];
        } else if (op == OpConstant && wc >= 4) {
            const_u32[words[i + 2]] = words[i + 3];
        } else if (op == OpVariable && wc >= 4) {
            vars.push_back({words[i + 2], words[i + 1], words[i + 3]});
        }
        i += wc;
    }

    for (const auto& v : vars) {
        if (v.storage_class == SC_PushConstant) {
            has_push_constants = true;
            continue;
        }
        if (dec_binding.find(v.id) == dec_binding.end()) continue;
        SpvBinding b;
        b.set = dec_set.count(v.id) ? dec_set[v.id] : 0;
        b.binding = dec_binding[v.id];

        uint32_t t = ptr_target.count(v.type_id) ? ptr_target[v.type_id] : 0;
        if (array_elem_len.count(t)) {
            auto [elem, len_id] = array_elem_len[t];
            if (const_u32.count(len_id)) b.count = const_u32[len_id];
            t = elem;
        } else if (runtime_array_elem.count(t)) {
            b.count = 1;
            t = runtime_array_elem[t];
        }

        if (v.storage_class == SC_StorageBuffer) {
            b.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (v.storage_class == SC_Uniform) {
            b.type = buffer_block_structs.count(t)
                         ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                         : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (v.storage_class == SC_UniformConstant) {
            if (sampler_types.count(t)) {
                b.type = VK_DESCRIPTOR_TYPE_SAMPLER;
            } else if (image_sampled.count(t)) {
                b.type = (image_sampled[t] == 2)
                             ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                             : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            } else if (sampled_image_types.count(t)) {
                b.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            } else {
                b.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            }
        }
        out_bindings.push_back(b);
    }
    return true;
}

static std::string json_escape(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\b': o << "\\b"; break;
            case '\f': o << "\\f"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o << buf;
                } else {
                    o << static_cast<char>(c);
                }
        }
    }
    o << '"';
    return o.str();
}

static std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int main(int argc, char** argv) {
    std::string spv_path, entry, adapter_filter, dump_ir_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--spv" && i + 1 < argc) spv_path = argv[++i];
        else if (a == "--entry" && i + 1 < argc) entry = argv[++i];
        else if (a == "--adapter" && i + 1 < argc) adapter_filter = argv[++i];
        else if (a == "--dump-ir" && i + 1 < argc) dump_ir_dir = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::cerr << "Usage: vk_shader_stats --spv <file.spv> [--entry <name>] [--adapter <substr>] [--dump-ir <dir>]\n";
            return 0;
        }
    }
    if (spv_path.empty()) {
        std::cerr << "error: --spv is required\n";
        return 2;
    }

    std::ifstream fin(spv_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::cerr << "error: failed to open " << spv_path << "\n";
        return 2;
    }
    std::streamsize sz = fin.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        std::cerr << "error: invalid SPIR-V file size\n";
        return 2;
    }
    fin.seekg(0);
    std::vector<uint32_t> spv(static_cast<size_t>(sz) / 4);
    fin.read(reinterpret_cast<char*>(spv.data()), sz);

    std::vector<SpvBinding> reflected;
    bool has_push_constants = false;
    std::string detected_entry;
    if (!reflect_spirv_bindings(spv, reflected, has_push_constants, detected_entry)) {
        std::cerr << "error: not a valid SPIR-V binary\n";
        return 2;
    }
    if (entry.empty()) entry = detected_entry.empty() ? "main" : detected_entry;

#ifdef _WIN32
    HMODULE vk_lib = LoadLibraryA("vulkan-1.dll");
    if (!vk_lib) {
        std::cerr << "error: failed to load vulkan-1.dll\n";
        return 1;
    }
    auto vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        GetProcAddress(vk_lib, "vkGetInstanceProcAddr"));
#else
    void* vk_lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib) vk_lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib) {
        std::cerr << "error: failed to load libvulkan.so.1\n";
        return 1;
    }
    auto vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(vk_lib, "vkGetInstanceProcAddr"));
#endif
    if (!vkGetInstanceProcAddr) {
        std::cerr << "error: vkGetInstanceProcAddr missing\n";
        return 1;
    }

    auto load_inst = [&](VkInstance inst, const char* name) {
        return vkGetInstanceProcAddr(inst, name);
    };
    auto vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(load_inst(nullptr, "vkEnumerateInstanceVersion"));
    auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(load_inst(nullptr, "vkCreateInstance"));

    uint32_t inst_ver = vk_make_api_version(1, 0, 0);
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&inst_ver);
    uint32_t req_ver = std::min(inst_ver, vk_make_api_version(1, 3, 0));

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vk_shader_stats";
    app.apiVersion = req_ver;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance instance = nullptr;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::cerr << "error: vkCreateInstance failed\n";
        return 1;
    }

    auto vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(load_inst(instance, "vkDestroyInstance"));
    auto vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_inst(instance, "vkEnumeratePhysicalDevices"));
    auto vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(load_inst(instance, "vkGetPhysicalDeviceProperties"));
    auto vkGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(load_inst(instance, "vkGetPhysicalDeviceProperties2"));
    if (!vkGetPhysicalDeviceProperties2) {
        vkGetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            load_inst(instance, "vkGetPhysicalDeviceProperties2KHR"));
    }
    auto vkGetPhysicalDeviceFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(load_inst(instance, "vkGetPhysicalDeviceFeatures2"));
    auto vkEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(load_inst(instance, "vkEnumerateDeviceExtensionProperties"));
    auto vkGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(load_inst(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto vkCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(load_inst(instance, "vkCreateDevice"));
    auto vkGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load_inst(instance, "vkGetDeviceProcAddr"));

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
    if (dev_count == 0) {
        std::cerr << "error: no Vulkan physical devices found\n";
        vkDestroyInstance(instance, nullptr);
        return 1;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

    VkPhysicalDevice chosen = nullptr;
    VkPhysicalDeviceProperties chosen_props{};
    std::string filt = to_lower(adapter_filter);
    for (auto pd : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(pd, &p);
        if (!filt.empty()) {
            if (to_lower(p.deviceName).find(filt) != std::string::npos) {
                chosen = pd;
                chosen_props = p;
                break;
            }
        } else if (!chosen) {
            chosen = pd;
            chosen_props = p;
        }
    }
    if (!chosen) {
        std::cerr << "error: no Vulkan device matching --adapter " << adapter_filter << "\n";
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    // Device-level subgroup size (VK_KHR_pipeline_executable_properties'
    // per-executable subgroupSize mirrors the workgroup size on some Windows
    // AMD drivers, so report the hardware value separately).
    uint32_t device_subgroup_size = 0;
    if (vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupProperties sub_props{};
        sub_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &sub_props;
        vkGetPhysicalDeviceProperties2(chosen, &props2);
        device_subgroup_size = sub_props.subgroupSize;
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &ext_count, exts.data());
    std::set<std::string> avail_exts;
    for (const auto& e : exts) avail_exts.insert(e.extensionName);

    if (!avail_exts.count("VK_KHR_pipeline_executable_properties")) {
        std::cerr << "error: VK_KHR_pipeline_executable_properties not supported on " << chosen_props.deviceName << "\n";
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    std::vector<const char*> enable_exts = {"VK_KHR_pipeline_executable_properties"};
    auto maybe_ext = [&](const char* name) {
        if (avail_exts.count(name)) enable_exts.push_back(name);
    };
    maybe_ext("VK_KHR_shader_float16_int8");
    maybe_ext("VK_KHR_16bit_storage");
    maybe_ext("VK_KHR_8bit_storage");
    maybe_ext("VK_KHR_shader_integer_dot_product");
    maybe_ext("VK_EXT_subgroup_size_control");

    // Query supported features so we enable everything supported without tripping unsupported bits
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat{};
    pep_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8_feat{};
    f16i8_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16_feat{};
    s16_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8_feat{};
    s8_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot4_feat{};
    dot4_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    VkPhysicalDeviceSubgroupSizeControlFeatures sg_feat{};
    sg_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void* tail = &pep_feat;
    auto chain = [&](void* node, void** pnext_slot, bool cond) {
        if (cond) {
            *pnext_slot = tail;
            tail = node;
        }
    };
    chain(&f16i8_feat, &f16i8_feat.pNext, avail_exts.count("VK_KHR_shader_float16_int8") || chosen_props.apiVersion >= vk_make_api_version(1, 2, 0));
    chain(&s16_feat, &s16_feat.pNext, avail_exts.count("VK_KHR_16bit_storage") || chosen_props.apiVersion >= vk_make_api_version(1, 1, 0));
    chain(&s8_feat, &s8_feat.pNext, avail_exts.count("VK_KHR_8bit_storage") || chosen_props.apiVersion >= vk_make_api_version(1, 2, 0));
    chain(&dot4_feat, &dot4_feat.pNext, avail_exts.count("VK_KHR_shader_integer_dot_product") || chosen_props.apiVersion >= vk_make_api_version(1, 3, 0));
    chain(&sg_feat, &sg_feat.pNext, avail_exts.count("VK_EXT_subgroup_size_control") || chosen_props.apiVersion >= vk_make_api_version(1, 3, 0));
    feats2.pNext = tail;

    if (vkGetPhysicalDeviceFeatures2) {
        vkGetPhysicalDeviceFeatures2(chosen, &feats2);
    }
    pep_feat.pipelineExecutableInfo = 1;

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qf_count, qfs.data());
    uint32_t compute_qf = 0;
    for (uint32_t q = 0; q < qf_count; ++q) {
        if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf = q;
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feats2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enable_exts.size());
    dci.ppEnabledExtensionNames = enable_exts.data();

    VkDevice device = nullptr;
    if (vkCreateDevice(chosen, &dci, nullptr, &device) != VK_SUCCESS) {
        std::cerr << "error: vkCreateDevice failed\n";
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    auto load_dev = [&](const char* name) { return vkGetDeviceProcAddr(device, name); };
    auto vkDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(load_dev("vkDestroyDevice"));
    auto vkCreateShaderModule = reinterpret_cast<PFN_vkCreateShaderModule>(load_dev("vkCreateShaderModule"));
    auto vkDestroyShaderModule = reinterpret_cast<PFN_vkDestroyShaderModule>(load_dev("vkDestroyShaderModule"));
    auto vkCreateDescriptorSetLayout = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(load_dev("vkCreateDescriptorSetLayout"));
    auto vkDestroyDescriptorSetLayout = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(load_dev("vkDestroyDescriptorSetLayout"));
    auto vkCreatePipelineLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(load_dev("vkCreatePipelineLayout"));
    auto vkDestroyPipelineLayout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(load_dev("vkDestroyPipelineLayout"));
    auto vkCreateComputePipelines = reinterpret_cast<PFN_vkCreateComputePipelines>(load_dev("vkCreateComputePipelines"));
    auto vkDestroyPipeline = reinterpret_cast<PFN_vkDestroyPipeline>(load_dev("vkDestroyPipeline"));
    auto vkGetPipelineExecutablePropertiesKHR = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(load_dev("vkGetPipelineExecutablePropertiesKHR"));
    auto vkGetPipelineExecutableStatisticsKHR = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(load_dev("vkGetPipelineExecutableStatisticsKHR"));
    auto vkGetPipelineExecutableInternalRepresentationsKHR = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(load_dev("vkGetPipelineExecutableInternalRepresentationsKHR"));

    // Build descriptor set layouts from reflected SPIR-V bindings
    uint32_t max_set = 0;
    std::map<uint32_t, std::vector<VkDescriptorSetLayoutBinding>> by_set;
    for (const auto& b : reflected) {
        max_set = std::max(max_set, b.set);
        VkDescriptorSetLayoutBinding d{};
        d.binding = b.binding;
        d.descriptorType = b.type;
        d.descriptorCount = std::max(1u, b.count);
        d.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        by_set[b.set].push_back(d);
    }

    std::vector<VkDescriptorSetLayout> set_layouts;
    if (!reflected.empty()) {
        for (uint32_t s = 0; s <= max_set; ++s) {
            VkDescriptorSetLayoutCreateInfo dlci{};
            dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            auto it = by_set.find(s);
            if (it != by_set.end()) {
                dlci.bindingCount = static_cast<uint32_t>(it->second.size());
                dlci.pBindings = it->second.data();
            }
            VkDescriptorSetLayout dsl = 0;
            if (vkCreateDescriptorSetLayout(device, &dlci, nullptr, &dsl) != VK_SUCCESS) {
                std::cerr << "error: vkCreateDescriptorSetLayout failed\n";
                return 1;
            }
            set_layouts.push_back(dsl);
        }
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
    plci.pSetLayouts = set_layouts.empty() ? nullptr : set_layouts.data();
    if (has_push_constants) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout pipe_layout = 0;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
        std::cerr << "error: vkCreatePipelineLayout failed\n";
        return 1;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule mod = 0;
    if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) {
        std::cerr << "error: vkCreateShaderModule failed\n";
        return 1;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    if (!dump_ir_dir.empty()) {
        cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    }
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = entry.c_str();
    cpci.layout = pipe_layout;

    VkPipeline pipe = 0;
    VkResult res = vkCreateComputePipelines(device, 0, 1, &cpci, nullptr, &pipe);
    if (res != VK_SUCCESS) {
        std::cerr << "error: vkCreateComputePipelines failed (VkResult=" << res << ")\n";
        return 1;
    }

    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t exec_count = 0;
    vkGetPipelineExecutablePropertiesKHR(device, &pinfo, &exec_count, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> execs(exec_count);
    for (auto& e : execs) e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    vkGetPipelineExecutablePropertiesKHR(device, &pinfo, &exec_count, execs.data());

    std::cout << "{\n";
    std::cout << "  \"schema\": \"vk_shader_stats_v1\",\n";
    std::cout << "  \"device\": " << json_escape(chosen_props.deviceName) << ",\n";
    std::cout << "  \"vendor_id\": " << chosen_props.vendorID << ",\n";
    std::cout << "  \"device_id\": " << chosen_props.deviceID << ",\n";
    std::cout << "  \"entry\": " << json_escape(entry) << ",\n";
    std::cout << "  \"device_subgroup_size\": ";
    if (device_subgroup_size) std::cout << device_subgroup_size;
    else std::cout << "null";
    std::cout << ",\n";
    std::cout << "  \"reflected_bindings\": " << reflected.size() << ",\n";
    std::cout << "  \"executables\": [\n";

    for (uint32_t ei = 0; ei < exec_count; ++ei) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, ei};
        uint32_t sc = 0;
        vkGetPipelineExecutableStatisticsKHR(device, &einfo, &sc, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> stats(sc);
        for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        vkGetPipelineExecutableStatisticsKHR(device, &einfo, &sc, stats.data());

        std::cout << "    {\n";
        std::cout << "      \"name\": " << json_escape(execs[ei].name) << ",\n";
        std::cout << "      \"subgroup_size\": " << execs[ei].subgroupSize << ",\n";
        std::cout << "      \"statistics\": {\n";
        for (uint32_t si = 0; si < sc; ++si) {
            std::cout << "        " << json_escape(stats[si].name) << ": ";
            switch (stats[si].format) {
                case VK_STAT_BOOL32: std::cout << (stats[si].value.b32 ? "true" : "false"); break;
                case VK_STAT_INT64:  std::cout << stats[si].value.i64; break;
                case VK_STAT_UINT64: std::cout << stats[si].value.u64; break;
                case VK_STAT_FLOAT64: std::cout << stats[si].value.f64; break;
                default: std::cout << "null"; break;
            }
            std::cout << (si + 1 < sc ? ",\n" : "\n");
        }
        std::cout << "      }";

        if (!dump_ir_dir.empty() && vkGetPipelineExecutableInternalRepresentationsKHR) {
            std::error_code ec;
            std::filesystem::create_directories(dump_ir_dir, ec);
            uint32_t irc = 0;
            vkGetPipelineExecutableInternalRepresentationsKHR(device, &einfo, &irc, nullptr);
            std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(irc);
            for (auto& ir : irs) ir.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            vkGetPipelineExecutableInternalRepresentationsKHR(device, &einfo, &irc, irs.data());
            std::vector<std::vector<uint8_t>> bufs(irc);
            for (uint32_t k = 0; k < irc; ++k) {
                bufs[k].resize(irs[k].dataSize);
                irs[k].pData = bufs[k].data();
            }
            vkGetPipelineExecutableInternalRepresentationsKHR(device, &einfo, &irc, irs.data());
            std::cout << ",\n      \"internal_representations\": [";
            for (uint32_t k = 0; k < irc; ++k) {
                std::string safe = irs[k].name;
                for (char& ch : safe) {
                    if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
                }
                std::string out_file = dump_ir_dir + "/exec" + std::to_string(ei) + "_" + safe + (irs[k].isText ? ".txt" : ".bin");
                std::ofstream fout(out_file, std::ios::binary);
                fout.write(reinterpret_cast<const char*>(bufs[k].data()), static_cast<std::streamsize>(bufs[k].size()));
                std::cout << (k ? ", " : "") << json_escape(out_file);
            }
            std::cout << "]\n";
        } else {
            std::cout << "\n";
        }
        std::cout << "    }" << (ei + 1 < exec_count ? ",\n" : "\n");
    }
    std::cout << "  ]\n}\n";

    vkDestroyPipeline(device, pipe, nullptr);
    vkDestroyShaderModule(device, mod, nullptr);
    vkDestroyPipelineLayout(device, pipe_layout, nullptr);
    for (auto dsl : set_layouts) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
