cmake_minimum_required(VERSION 3.20)
project(fsr411_provider_vk CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FSR411_BUILD_PROVIDER "Build the FFX Vulkan provider DLL (needs FSR411_GEN_DIR + FFX_SDK_ROOT)" ON)

# MinGW-w64 builds must not depend on libgcc_s / libstdc++ / libwinpthread DLLs.
if(MINGW)
  set(FSR411_MINGW_LINK_OPTIONS -static -static-libgcc -static-libstdc++)
endif()

if(FSR411_BUILD_PROVIDER)
  # Bring-your-own inputs (never vendored in this repo):
  #   FFX_SDK_ROOT : your FidelityFX-SDK checkout
  #                  (needs api/include + upscalers/include)
  #   FSR411_GEN_DIR : codegen output of provider/scripts/build_412_lite_dll.py
  #                  (compiled SPIR-V blobs + RCAS/colorspace variants + pass
  #                  tables + synthesized constant buffers + the carved t18)
  if(NOT DEFINED FFX_SDK_ROOT)
    if(DEFINED ENV{FFX_SDK_ROOT})
      set(FFX_SDK_ROOT "$ENV{FFX_SDK_ROOT}")
    else()
      message(FATAL_ERROR "FFX_SDK_ROOT not set (cmake -DFFX_SDK_ROOT=<your SDK checkout>).")
    endif()
  endif()
  if(NOT DEFINED FSR411_GEN_DIR)
    message(FATAL_ERROR "FSR411_GEN_DIR not set (run provider/scripts/build_412_lite_dll.py first).")
  endif()

  set(FFX_API_INCLUDE "${FFX_SDK_ROOT}/Kits/FidelityFX/api/include")
  set(FFX_UPSCALE_INCLUDE "${FFX_SDK_ROOT}/Kits/FidelityFX/upscalers/include")

  option(FSR411_LITE_1080 "Build FSR 4.1.2 Lite lanes" OFF)
  option(FSR411_VEGA_OPT "Build Vega/GCN5 FP32-matmul optimized Lite target (294912 B t18)" OFF)
  option(FSR411_VEGA_FAST "Build Vega/GCN5 packed-FP16 approximate Lite target (12-pass, 131072 B t18)" OFF)
  option(FSR411_NEURAL_GRID "Build opt-in 0.5x strided neural grid (fast_grid) blobs for this target" OFF)
  option(FSR411_CHECKER "Build opt-in checkerboard (mode 3) blobs for this target" OFF)
  option(FSR411_FULL_412 "Stamp provider as FSR 4.1.2 Full" OFF)

  # FFX-compatible Vulkan provider DLL. Lite builds also export OptiPluginInit
  # @6 (ffx411_vk.def); Full 4.1.1 keeps the historical 5 exports @1..@5 only
  # (ffx411_vk_full.def). The .def files carry no LIBRARY line so copying the
  # DLL to amd_fidelityfx_vk.dll keeps clean metadata.
  #
  # Zero link dependency on vulkan-1.lib / d3d12.lib / dxgi.lib: Vulkan entry
  # points are resolved dynamically via vulkan-1.dll (VK_NO_PROTOTYPES).
  set(FSR411_VK_SOURCES
      ffx_api_vk_impl.cpp
      vk_loader.cpp
      vk_formats.cpp
      vk_descriptors.cpp
      vk_provider.cpp
      vk_frame.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../common/frame_policy.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../common/runtime_config.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../host/pass_table_impl.cpp
      "${FSR411_GEN_DIR}/shader_blobs.cpp"
      "${FSR411_GEN_DIR}/cas_variants.cpp"
      "${FSR411_GEN_DIR}/prepost_colorspace_blobs.cpp"
  )
  if(FSR411_LITE_1080)
      # V4 temporal-reuse blobs (FSR411_REUSE_MODE=1) are emitted for every
      # Lite target; opt-in checkerboard (mode 3) blobs are emitted for
      # targets with checker support and selected via -DFSR411_CHECKER=ON.
      list(APPEND FSR411_VK_SOURCES "${FSR411_GEN_DIR}/reuse_blobs.cpp")
      # OptiScaler plugin tab (exports OptiPluginInit @6, see ffx411_vk.def).
      list(APPEND FSR411_VK_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../common/optiscaler_plugin.cpp")
      if(FSR411_CHECKER)
          list(APPEND FSR411_VK_SOURCES "${FSR411_GEN_DIR}/checker_blobs.cpp")
      endif()
      if(FSR411_NEURAL_GRID)
          # Opt-in 0.5x strided neural grid (fast_grid / FSR411_NEURAL_GRID=1)
          # blobs, emitted for generic and vega-fast by build_412_lite_dll.py.
          list(APPEND FSR411_VK_SOURCES "${FSR411_GEN_DIR}/grid_blobs.cpp")
      endif()
      set(FSR411_VK_DEF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/ffx411_vk.def")
  else()
      # Full 4.1.1: FFX exports @1..@5 only, no OptiPluginInit.
      set(FSR411_VK_DEF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/ffx411_vk_full.def")
  endif()

  add_library(fsr411_ffx_vk SHARED ${FSR411_VK_SOURCES})
  target_include_directories(fsr411_ffx_vk PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party
      ${CMAKE_CURRENT_SOURCE_DIR}/../common
      ${CMAKE_CURRENT_SOURCE_DIR}/../host
      ${FSR411_GEN_DIR}
      ${FFX_API_INCLUDE}
      ${FFX_UPSCALE_INCLUDE}
  )
  target_compile_definitions(fsr411_ffx_vk PRIVATE NOMINMAX)
  if(FSR411_LITE_1080)
      target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_LITE_1080=1 FSR411_WITH_UP=1 FSR411_WITH_DRS=1 FSR411_WITH_COLOR_VARIANTS=1)
      if(FSR411_VEGA_OPT)
          target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_VEGA_OPT=1)
      endif()
      if(FSR411_VEGA_FAST)
          target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_VEGA_FAST=1)
      endif()
      if(FSR411_NEURAL_GRID)
          target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_NEURAL_GRID=1)
      endif()
      if(FSR411_CHECKER)
          target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_CHECKER=1)
      endif()
  else()
      target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_WITH_UP=1 FSR411_WITH_DRS=1 FSR411_WITH_COLOR_VARIANTS=1)
      if(FSR411_FULL_412)
          target_compile_definitions(fsr411_ffx_vk PRIVATE FSR411_FULL_412=1)
      endif()
  endif()
  set_target_properties(fsr411_ffx_vk PROPERTIES OUTPUT_NAME amd_fidelityfx_upscaler_vk)
  set_target_properties(fsr411_ffx_vk PROPERTIES PREFIX "")
  if(MSVC)
      set_target_properties(fsr411_ffx_vk PROPERTIES LINK_FLAGS "/DEF:${FSR411_VK_DEF_FILE}")
  elseif(MINGW)
      # GNU ld consumes the .def directly; keeps the FFX ordinals identical
      # (Lite adds OptiPluginInit @6, Full stays @1..@5).
      target_sources(fsr411_ffx_vk PRIVATE "${FSR411_VK_DEF_FILE}")
      target_link_options(fsr411_ffx_vk PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
  endif()

  # Convenience copy for legacy direct-load games expecting amd_fidelityfx_vk.dll.
  add_custom_command(TARGET fsr411_ffx_vk POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "$<TARGET_FILE:fsr411_ffx_vk>"
              "$<TARGET_FILE_DIR:fsr411_ffx_vk>/amd_fidelityfx_vk.dll"
      COMMENT "Copying Vulkan provider DLL to amd_fidelityfx_vk.dll"
  )

  # CPU-only smoke test: LoadLibrary + 5 exports + query paths (no GPU needed,
  # zero vulkan-1.lib link).
  add_executable(ffx_vk_smoke vk_smoke.cpp)
  target_include_directories(ffx_vk_smoke PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party
      ${CMAKE_CURRENT_SOURCE_DIR}/../common
      ${FFX_API_INCLUDE}
      ${FFX_UPSCALE_INCLUDE}
  )
  target_compile_definitions(ffx_vk_smoke PRIVATE NOMINMAX)
  if(MINGW)
      target_link_options(ffx_vk_smoke PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
  endif()

  # Synthetic GPU end-to-end verifier: exercises create/dispatch/readback/hash
  # (zero vulkan-1.lib link; Vulkan entry points loaded dynamically).
  # vk_formats.cpp provides the out-of-line format/state/barrier helpers the
  # oracle calls directly (no vulkan-1.lib dependency).
  add_executable(ffx_vk_oracle vk_oracle.cpp vk_formats.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../common/oracle_common.cpp)
  target_include_directories(ffx_vk_oracle PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party
      ${CMAKE_CURRENT_SOURCE_DIR}/../common
      ${FFX_API_INCLUDE}
      ${FFX_UPSCALE_INCLUDE}
  )
  target_compile_definitions(ffx_vk_oracle PRIVATE NOMINMAX)
  if(MINGW)
      target_link_options(ffx_vk_oracle PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
  endif()
endif()
