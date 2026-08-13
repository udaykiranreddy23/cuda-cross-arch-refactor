#pragma once

enum class GpuArchitecture {
    UNKNOWN,
    TURING,
    AMPERE,
    ADA,
    HOPPER
};

struct ArchConfig {
    GpuArchitecture arch;
    int sm_count;
    size_t shared_mem_per_block;
    size_t l2_cache_size;
    int compute_capability_major;
    int compute_capability_minor;
};
