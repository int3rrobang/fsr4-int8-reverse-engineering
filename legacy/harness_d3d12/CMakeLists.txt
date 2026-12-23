cmake_minimum_required(VERSION 3.20)
project(fsr4bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

add_executable(fsr4bench
    src/main.cpp
    src/d3d12_context.cpp
    src/benchmark.cpp
)

target_include_directories(fsr4bench PRIVATE src)

target_link_libraries(fsr4bench
    d3d12
    dxgi
    dxguid
    d3dcompiler
)

if(MSVC)
    target_compile_options(fsr4bench PRIVATE /W4 /EHsc /bigobj)
    target_compile_definitions(fsr4bench PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Copy shaders/data next to exe for convenience
add_custom_command(TARGET fsr4bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:fsr4bench>/shaders
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:fsr4bench>/data
)

set_target_properties(fsr4bench PROPERTIES
    OUTPUT_NAME fsr4bench
)
