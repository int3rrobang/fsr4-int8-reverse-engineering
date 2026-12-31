cmake_minimum_required(VERSION 3.20)
project(fsr411_provider CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FSR411_BUILD_PROVIDER "Build the FFX provider DLL (needs FSR411_GEN_DIR + FFX_SDK_ROOT)" ON)

# MinGW-w64 builds must not depend on libgcc_s / libstdc++ / libwinpthread DLLs.
if(MINGW)
  set(FSR411_MINGW_LINK_OPTIONS -static -static-libgcc -static-libstdc++)
endif()

if(FSR411_BUILD_PROVIDER)
  # Bring-your-own inputs (never vendored in this repo):
  #   FFX_SDK_ROOT : your FidelityFX-SDK checkout
  #                  (needs api/include + upscalers/include)
  #   FSR411_GEN_DIR : codegen output of provider/scripts/build_411_dll.py
  #                  (compiled kernels + RCAS variants + pass tables + synthesized
  #                  constant buffers + the carved t18; lives under build/)
  if(NOT DEFINED FFX_SDK_ROOT)
    if(DEFINED ENV{FFX_SDK_ROOT})
      set(FFX_SDK_ROOT "$ENV{FFX_SDK_ROOT}")
    else()
      message(FATAL_ERROR "FFX_SDK_ROOT not set (cmake -DFFX_SDK_ROOT=<your SDK checkout>).")
    endif()
  endif()
  if(NOT DEFINED FSR411_GEN_DIR)
    message(FATAL_ERROR "FSR411_GEN_DIR not set (run provider/scripts/build_411_dll.py first).")
  endif()

  set(FFX_API_INCLUDE "${FFX_SDK_ROOT}/Kits/FidelityFX/api/include")
  set(FFX_UPSCALE_INCLUDE "${FFX_SDK_ROOT}/Kits/FidelityFX/upscalers/include")
  set(FFX_INTERNAL_INCLUDE "${FFX_SDK_ROOT}/Kits/FidelityFX/api")

  option(FSR411_LITE_1080 "Build FSR 4.1.2 Lite lanes" OFF)
  option(FSR411_VEGA_OPT "Build Vega/GCN5 FP32-matmul optimized Lite target (294912 B t18)" OFF)
  option(FSR411_VEGA_FAST "Build Vega/GCN5 packed-FP16 approximate Lite target (12-pass, 131072 B t18)" OFF)
  option(FSR411_NEURAL_GRID "Build opt-in 0.5x strided neural grid (fast_grid) blobs for this target" OFF)
  option(FSR411_CHECKER "Build opt-in checkerboard (mode 3) blobs for this target" OFF)
  option(FSR411_FULL_412 "Stamp provider as FSR 4.1.2 Full" OFF)

  # FFX-compatible provider DLL. Lite builds also export OptiPluginInit @6
  # (ffx411.def); Full 4.1.1 keeps the historical 5 exports @1..@5 only
  # (ffx411_full.def) so its ABI/link stays unchanged.
  # NOTE: the output name must stay amd_fidelityfx_upscaler_dx12: game
  # backends locate the provider by filename. The built DLL is local-only
  # (*.dll is gitignored); never commit it.
  set(FSR411_PROVIDER_SOURCES
      ffx_api_impl.cpp
      provider.cpp
      chain.cpp
      frame.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../common/runtime_config.cpp
      pass_table_impl.cpp
      "${FSR411_GEN_DIR}/shader_blobs.cpp"
      "${FSR411_GEN_DIR}/cas_variants.cpp"
      "${FSR411_GEN_DIR}/prepost_colorspace_blobs.cpp"
  )
  if(FSR411_LITE_1080)
      # V4 temporal-reuse blobs (FSR411_REUSE_MODE=1) are emitted for every
      # Lite target; opt-in checkerboard (mode 3) blobs are emitted for
      # targets with checker support (generic, fp32-exact, vega-fast) and
      # selected by build_412_lite_dll.py via -DFSR411_CHECKER=ON.
      list(APPEND FSR411_PROVIDER_SOURCES "${FSR411_GEN_DIR}/reuse_blobs.cpp")
      # OptiScaler plugin tab (exports OptiPluginInit @6, see ffx411.def).
      list(APPEND FSR411_PROVIDER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../common/optiscaler_plugin.cpp)
      if(FSR411_CHECKER)
          list(APPEND FSR411_PROVIDER_SOURCES "${FSR411_GEN_DIR}/checker_blobs.cpp")
      endif()
      if(FSR411_NEURAL_GRID)
          # Opt-in 0.5x strided neural grid (fast_grid / FSR411_NEURAL_GRID=1)
          # blobs, emitted for generic, fp32-exact and vega-fast by
          # build_412_lite_dll.py.
          list(APPEND FSR411_PROVIDER_SOURCES "${FSR411_GEN_DIR}/grid_blobs.cpp")
      endif()
      set(FSR411_DEF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/ffx411.def")
  else()
      # Full 4.1.1: FFX exports @1..@5 only, no OptiPluginInit.
      set(FSR411_DEF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/ffx411_full.def")
  endif()
  add_library(fsr411_ffx SHARED ${FSR411_PROVIDER_SOURCES})
  target_include_directories(fsr411_ffx PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../common
      ${FSR411_GEN_DIR}
      ${FFX_API_INCLUDE}
      ${FFX_UPSCALE_INCLUDE}
      ${FFX_INTERNAL_INCLUDE}
  )
  target_compile_definitions(fsr411_ffx PRIVATE NOMINMAX)
  target_link_libraries(fsr411_ffx PRIVATE d3d12 dxgi)
  if(FSR411_LITE_1080)
      target_compile_definitions(fsr411_ffx PRIVATE FSR411_LITE_1080=1 FSR411_WITH_UP=1 FSR411_WITH_DRS=1 FSR411_WITH_COLOR_VARIANTS=1)
      if(FSR411_VEGA_OPT)
          target_compile_definitions(fsr411_ffx PRIVATE FSR411_VEGA_OPT=1)
      endif()
      if(FSR411_VEGA_FAST)
          target_compile_definitions(fsr411_ffx PRIVATE FSR411_VEGA_FAST=1)
      endif()
      if(FSR411_NEURAL_GRID)
          target_compile_definitions(fsr411_ffx PRIVATE FSR411_NEURAL_GRID=1)
      endif()
      if(FSR411_CHECKER)
          target_compile_definitions(fsr411_ffx PRIVATE FSR411_CHECKER=1)
      endif()
  else()
      target_compile_definitions(fsr411_ffx PRIVATE FSR411_WITH_UP=1 FSR411_WITH_DRS=1 FSR411_WITH_COLOR_VARIANTS=1)
      if(FSR411_FULL_412)
          target_compile_definitions(fsr411_ffx PRIVATE FSR411_FULL_412=1)
      endif()
  endif()
  set_target_properties(fsr411_ffx PROPERTIES OUTPUT_NAME amd_fidelityfx_upscaler_dx12)
  set_target_properties(fsr411_ffx PROPERTIES PREFIX "")
  if(MSVC)
      set_target_properties(fsr411_ffx PROPERTIES LINK_FLAGS "/DEF:${FSR411_DEF_FILE}")
  elseif(MINGW)
      # GNU ld consumes the .def directly; keeps the FFX ordinals identical
      # (Lite adds OptiPluginInit @6, Full stays @1..@5).
      target_sources(fsr411_ffx PRIVATE "${FSR411_DEF_FILE}")
      target_link_options(fsr411_ffx PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
  endif()
endif()

# OptiScaler ASI loader: loads the provider DLL next to the .asi (or in
# <asi_dir>/fsr4_reimpl/), registers it as an FFX provider via
# OptiProvider_Ffx and forwards OptiPluginInit to the DLL's plugin tab.
# Independent of the FFX SDK and the provider build; exports only
# OptiPluginInit (the OptiScaler sample's only required export).
add_library(fsr4_reimpl SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../common/asi_loader.cpp)
target_include_directories(fsr4_reimpl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_compile_definitions(fsr4_reimpl PRIVATE NOMINMAX)
set_target_properties(fsr4_reimpl PROPERTIES PREFIX "" OUTPUT_NAME "fsr4_reimpl" SUFFIX ".asi")
if(MSVC)
  # Static CRT for the .asi (no VC runtime DLL dependency).
  set_property(TARGET fsr4_reimpl PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
elseif(MINGW)
  target_link_options(fsr4_reimpl PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
endif()

# CPU-only smoke test: LoadLibrary + 5 exports + query paths (no GPU needed).
add_executable(ffx411_smoke smoke.cpp)
target_compile_definitions(ffx411_smoke PRIVATE NOMINMAX)
target_link_libraries(ffx411_smoke PRIVATE d3d12 dxgi)
if(MINGW)
  target_link_options(ffx411_smoke PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
endif()

# Synthetic GPU end-to-end verifier: exercises create/dispatch/readback/hash/timestamps.
add_executable(ffx_oracle oracle.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../common/oracle_common.cpp)
target_include_directories(ffx_oracle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_compile_definitions(ffx_oracle PRIVATE NOMINMAX)
target_link_libraries(ffx_oracle PRIVATE d3d12 dxgi advapi32)
if(MINGW)
  target_link_options(ffx_oracle PRIVATE ${FSR411_MINGW_LINK_OPTIONS})
endif()
