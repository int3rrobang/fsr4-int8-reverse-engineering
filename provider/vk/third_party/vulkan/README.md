# Vendored Khronos Vulkan Headers

`vk_platform.h`, `vulkan_core.h`, and `vulkan.h` are copied verbatim from
[KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
tag `v1.3.296`, licensed under the Apache License, Version 2.0.

They are vendored here so the Vulkan provider DLL (`amd_fidelityfx_upscaler_vk.dll`)
builds cleanly with MSVC or MinGW without requiring a separate Vulkan SDK
installation. All Vulkan entry points are loaded dynamically from `vulkan-1.dll`
(instance/physical-device core 1.0/1.1 queries) and the caller-supplied
`PFN_vkGetDeviceProcAddr` (all device commands).
