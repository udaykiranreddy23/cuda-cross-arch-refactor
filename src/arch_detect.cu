#include <cuda_runtime.h>
#include <iostream>
#include "../include/arch_config.h"

ArchConfig detect_gpu_architecture(int device_id) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    
    ArchConfig config = {
        GpuArchitecture::UNKNOWN,
        0, // sm_count
        0, // shared_mem_per_block
        0, // l2_cache_size
        0, // compute_capability_major
        0  // compute_capability_minor
    };

    if (err != cudaSuccess) {
        std::cerr << "Error getting device properties: " << cudaGetErrorString(err) << std::endl;
        return config;
    }

    config.compute_capability_major = prop.major;
    config.compute_capability_minor = prop.minor;
    config.sm_count = prop.multiProcessorCount;
    config.shared_mem_per_block = prop.sharedMemPerBlock;
    config.l2_cache_size = prop.l2CacheSize;

    if (prop.major == 7) {
        config.arch = GpuArchitecture::TURING;
    } else if (prop.major == 8) {
        if (prop.minor == 0 || prop.minor == 6) {
            config.arch = GpuArchitecture::AMPERE;
        } else if (prop.minor == 9) {
            config.arch = GpuArchitecture::ADA;
        }
    } else if (prop.major == 9) {
        config.arch = GpuArchitecture::HOPPER;
    }

    return config;
}

void print_arch_info(const ArchConfig& config) {
    std::cout << "Detected Architecture: ";
    switch (config.arch) {
        case GpuArchitecture::TURING: std::cout << "Turing (sm_7x)"; break;
        case GpuArchitecture::AMPERE: std::cout << "Ampere (sm_80/86)"; break;
        case GpuArchitecture::ADA: std::cout << "Ada Lovelace (sm_89)"; break;
        case GpuArchitecture::HOPPER: std::cout << "Hopper (sm_90)"; break;
        default: std::cout << "Unknown"; break;
    }
    std::cout << "\nCompute Capability: " << config.compute_capability_major << "." << config.compute_capability_minor;
    std::cout << "\nSM Count: " << config.sm_count;
    std::cout << "\nShared Mem per Block: " << config.shared_mem_per_block / 1024 << " KB";
    std::cout << "\nL2 Cache Size: " << config.l2_cache_size / (1024 * 1024) << " MB" << std::endl;
}
