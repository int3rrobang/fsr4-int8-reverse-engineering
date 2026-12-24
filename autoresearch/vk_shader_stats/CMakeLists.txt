cmake_minimum_required(VERSION 3.20)
project(vk_shader_stats LANGUAGES CXX)

add_executable(vk_shader_stats vk_shader_stats.cpp)
target_compile_features(vk_shader_stats PRIVATE cxx_std_17)

if(UNIX AND NOT APPLE)
  target_link_libraries(vk_shader_stats PRIVATE dl)
endif()
if(MINGW)
  target_link_options(vk_shader_stats PRIVATE -static -static-libgcc -static-libstdc++)
endif()
