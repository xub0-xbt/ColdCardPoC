// cc_search_kernel.cuh
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Main ColdCard search kernel
__global__ void coldcard_search_kernel(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    const uint32_t* __restrict__ ssr,
    const uint32_t* __restrict__ systick,
    const uint32_t* __restrict__ skip,
    char* __restrict__ out_addresses,
    int num_candidates);

// Test kernel for single address + mnemonic
__global__ void test_single_address_gpu(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    uint32_t ssr_val,
    uint32_t systick_val,
    uint32_t skip_val,
    char* __restrict__ out_address,
    char* __restrict__ out_mnemonic);