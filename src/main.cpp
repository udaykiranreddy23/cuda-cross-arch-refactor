#include <iostream>
#include <vector>
#include "arch_config.h"
#include "../src/kernel_dispatcher.cuh"
#include "../src/memory_manager.cuh"

extern ArchConfig detect_gpu_architecture(int device_id);
extern void print_arch_info(const ArchConfig& config);

int main() {
    std::cout << "--- Cross-Architecture CUDA Codebase Refactoring Tool ---\n";
    
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "No CUDA devices found." << std::endl;
        return 1;
    }

    ArchConfig config = detect_gpu_architecture(0);
    print_arch_info(config);

    int N = 1000000;
    size_t size = N * sizeof(float);

    float* h_A = new float[N];
    float* h_B = new float[N];
    for (int i = 0; i < N; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    float *d_A, *d_B, *d_C;
    d_A = (float*)MemoryManager::allocate(size, config);
    d_B = (float*)MemoryManager::allocate(size, config);
    d_C = (float*)MemoryManager::allocate(size, config);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    std::cout << "\nDispatching kernel...\n";
    dispatch_vector_add(d_A, d_B, d_C, N, config);
    cudaDeviceSynchronize();
    
    std::cout << "Kernel execution completed successfully.\n";

    MemoryManager::free(d_A, config);
    MemoryManager::free(d_B, config);
    MemoryManager::free(d_C, config);
    delete[] h_A;
    delete[] h_B;

    return 0;
}
