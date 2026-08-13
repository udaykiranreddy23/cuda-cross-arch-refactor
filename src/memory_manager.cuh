#pragma once
#include <cuda_runtime.h>
#include "../include/arch_config.h"

class MemoryManager {
public:
    static void* allocate(size_t size, const ArchConfig& config);
    static void free(void* ptr, const ArchConfig& config);
};
