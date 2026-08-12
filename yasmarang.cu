#include "yasmarang.cuh"
#include <cstdio>

// One Yasmarang step
__device__ __forceinline__ void yasmarang_step(
    uint32_t& pad, uint32_t& n, uint32_t& d, uint8_t& dat, uint32_t& out)
{
    pad = (pad + dat + d * n);
    pad = (pad << 3) | (pad >> 29);
    n   = pad | 2;
    d  ^= (pad << 31) | (pad >> 1);
    dat ^= (uint8_t)((pad & 0xFF) ^ ((d >> 8) & 0xFF) ^ 1);
    out  = pad ^ (d << 5) ^ (pad >> 18) ^ (dat << 1);
}

__global__ void generate_entropies_kernel(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    const uint32_t* __restrict__ ssr,
    const uint32_t* __restrict__ systick,
    const uint32_t* __restrict__ skip,
    uint8_t* __restrict__ out_entropies,
    int num_candidates)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_candidates) return;

    uint32_t ssr_val     = ssr[idx];
    uint32_t systick_val = systick[idx];
    uint32_t skip_val    = skip[idx];

    // MicroPython RNG
    uint32_t pad = uid_low32 ^ systick_val;
    uint32_t n   = rtc_tr;
    uint32_t d   = ssr_val;
    uint8_t  dat = 0;

    // libngu RNG
    uint32_t ng_pad = 0x0a8ce26f;
    uint32_t ng_n   = 69;
    uint32_t ng_d   = 233;
    uint8_t  ng_dat = 0;

    // Advance by skip
    for (uint32_t i = 0; i < skip_val; ++i) {
        uint32_t dummy;
        yasmarang_step(pad, n, d, dat, dummy);
        yasmarang_step(ng_pad, ng_n, ng_d, ng_dat, dummy);
    }

    // Generate 32 bytes
    uint8_t* out = out_entropies + idx * 32;
    uint32_t last = 0;
    int remaining = 32;
    int pos = 0;

    while (remaining > 0) {
        uint32_t chip;
        yasmarang_step(pad, n, d, dat, chip);

        if (chip == last) {
            chip ^= 0xA5A5A5A5;   // safety
        }
        last = chip;

        uint32_t ng_chip;
        yasmarang_step(ng_pad, ng_n, ng_d, ng_dat, ng_chip);
        chip ^= ng_chip;

        int take = remaining < 4 ? remaining : 4;
        for (int b = 0; b < take; ++b) {
            out[pos++] = (chip >> (8 * b)) & 0xFF;
        }
        remaining -= take;
    }
}

// Host launcher
void launch_generate_entropies(
    uint32_t uid_low32,
    uint32_t rtc_tr,
    const uint32_t* d_ssr,
    const uint32_t* d_systick,
    const uint32_t* d_skip,
    uint8_t* d_entropies,
    int num_candidates,
    int threads)
{
    int blocks = (num_candidates + threads - 1) / threads;
    generate_entropies_kernel<<<blocks, threads>>>(
        uid_low32, rtc_tr, d_ssr, d_systick, d_skip, d_entropies, num_candidates);
}