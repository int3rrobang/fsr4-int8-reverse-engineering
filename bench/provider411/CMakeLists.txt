cmake_minimum_required(VERSION 3.20)
project(fsr411_provider CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Bring-your-own inputs (never vendored in this repo):
#   FFX_SDK_ROOT : your FidelityFX-SDK checkout
#                  (needs api/include + upscalers/include)
#   FSR411_GEN_DIR : codegen output of bench/tools/build_411_dll.py
#                  (extracted containers + compiled kernels + synthesized
#                  constant buffers; lives outside the repo or under build/)
if(NOT DEFINED FFX_SDK_ROOT)
  if(DEFINED ENV{FFX_SDK_ROOT})
    set(FFX_SDK_ROOT "$ENV{FFX_SDK_ROOT}")
  else()
    message(FATAL_ERROR "FFX_SDK_ROOT not set (cmake -DFFX_SDK_ROOT=<your SDK checkout>).")
  endif()
endif()
if(NOT DEFINED FSR411_GEN_DIR)
  message(FATAL_ERROR "FSR411_GEN_DIR not set (run bench/tools/build_411_dll.py first).")
endif()

set(FFX_API_INCLUDE "${FFX_SDK_ROOT}/api/include")
set(FFX_UPSCALE_INCLUDE "${FFX_SDK_ROOT}/upscalers/include")

# FFX-compatible provider DLL (5 exports at ordinals 1-5, see ffx411.def).
# NOTE: the output name must stay amd_fidelityfx_upscaler_dx12: game
# backends locate the provider by filename. The built DLL is local-only
# (*.dll is gitignored); never commit it.
add_library(fsr411_ffx SHARED
    ffx_api_impl.cpp
    provider.cpp
    chain.cpp
    frame.cpp
    pass_table_impl.cpp
    "${FSR411_GEN_DIR}/shader_blobs.cpp"
)
target_include_directories(fsr411_ffx PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${FSR411_GEN_DIR}
    ${FFX_API_INCLUDE}
    ${FFX_UPSCALE_INCLUDE}
)
target_link_libraries(fsr411_ffx PRIVATE d3d12 dxgi)
set_target_properties(fsr411_ffx PROPERTIES OUTPUT_NAME amd_fidelityfx_upscaler_dx12)
set_target_properties(fsr411_ffx PROPERTIES PREFIX "")
if(MSVC)
    set_target_properties(fsr411_ffx PROPERTIES LINK_FLAGS "/DEF:${CMAKE_CURRENT_SOURCE_DIR}/ffx411.def")
endif()

# CPU-only smoke test: LoadLibrary + 5 exports + query paths (no GPU needed).
add_executable(ffx411_smoke smoke.cpp)
target_link_libraries(ffx411_smoke PRIVATE d3d12 dxgi)
