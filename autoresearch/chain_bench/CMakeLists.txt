# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(fsr4_chain_bench CXX)

add_executable(chain_bench chain_bench.cpp)
target_compile_features(chain_bench PRIVATE cxx_std_17)
target_compile_definitions(chain_bench PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_link_libraries(chain_bench PRIVATE d3d12 dxgi)
if(MSVC)
  target_compile_options(chain_bench PRIVATE /W4 /permissive- /EHsc)
elseif(MINGW)
  target_link_options(chain_bench PRIVATE -static -static-libgcc -static-libstdc++)
endif()
