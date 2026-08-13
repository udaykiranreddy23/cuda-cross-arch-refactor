#include "memory_manager.cuh"
#include <iostream>

void* MemoryManager::allocate(size_t size, const ArchConfig& config) {
    void* ptr = nullptr;
    if (config.arch == GpuArchitecture::AMPERE || config.arch == GpuArchitecture::HOPPER) {
        // Prefer async allocation for newer archs
        cudaMallocAsync(&ptr, size, 0); // using stream 0 for simplicity
    } else {
        cudaMalloc(&ptr, size);
    }
    return ptr;
}

void MemoryManager::free(void* ptr, const ArchConfig& config) {
    if (config.arch == GpuArchitecture::AMPERE || config.arch == GpuArchitecture::HOPPER) {
        cudaFreeAsync(ptr, 0);
    } else {
        cudaFree(ptr);
    }
}
