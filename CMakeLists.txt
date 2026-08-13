cmake_minimum_required(VERSION 3.18)
project(CudaCrossArchRefactor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Support multiple architectures
set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)

include_directories(include)

add_executable(cuda_refactor
    src/main.cpp
    src/arch_detect.cu
    src/memory_manager.cu
)

add_executable(test_arch_dispatch
    tests/test_arch_dispatch.cu
    src/arch_detect.cu
    src/memory_manager.cu
)
