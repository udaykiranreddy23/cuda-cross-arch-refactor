#pragma once
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include "../include/arch_config.h"

// ==========================================
// Vector Add Kernels
// ==========================================

__global__ void vector_add_turing(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// Ampere optimized using vectorized loads if possible, simpler here
__global__ void vector_add_ampere(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Just as an example of separate kernel
        C[idx] = A[idx] + B[idx];
    }
}

// ==========================================
// Dispatchers
// ==========================================

void dispatch_vector_add(const float* d_A, const float* d_B, float* d_C, int N, const ArchConfig& config) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    if (config.arch == GpuArchitecture::AMPERE || config.arch == GpuArchitecture::ADA || config.arch == GpuArchitecture::HOPPER) {
        vector_add_ampere<<<blocks, threads>>>(d_A, d_B, d_C, N);
    } else {
        vector_add_turing<<<blocks, threads>>>(d_A, d_B, d_C, N);
    }
}
