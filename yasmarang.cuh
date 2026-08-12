#pragma once
#include <cstdint>

// Device kernel declaration
__global__ void generate_entropies_kernel(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    const uint32_t* __restrict__ ssr,
    const uint32_t* __restrict__ systick,
    const uint32_t* __restrict__ skip,
    uint8_t* __restrict__ out_entropies,
    int num_candidates);

// Host-side launcher (callable from C++)
void launch_generate_entropies(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    const uint32_t* d_ssr,
    const uint32_t* d_systick,
    const uint32_t* d_skip,
    uint8_t* d_entropies,
    int num_candidates,
    int threads = 256);
