# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(fsr4_post_bench CXX)

add_executable(post_bench post_bench.cpp)
target_compile_features(post_bench PRIVATE cxx_std_17)
target_compile_definitions(post_bench PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_link_libraries(post_bench PRIVATE d3d12 dxgi)
if(MSVC)
  target_compile_options(post_bench PRIVATE /W4 /permissive- /EHsc)
elseif(MINGW)
  target_link_options(post_bench PRIVATE -static -static-libgcc -static-libstdc++)
endif()
