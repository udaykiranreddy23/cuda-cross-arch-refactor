#include <iostream>
#include "../include/arch_config.h"

extern ArchConfig detect_gpu_architecture(int device_id);

int main() {
    std::cout << "Testing Architecture Dispatch...\n";
    ArchConfig config = detect_gpu_architecture(0);
    
    if (config.arch != GpuArchitecture::UNKNOWN) {
        std::cout << "Architecture detection passed.\n";
        return 0;
    } else {
        std::cout << "Architecture detection failed or no GPU.\n";
        return 1;
    }
}
