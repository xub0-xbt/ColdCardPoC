// bignum256.h — generic 256-bit unsigned integer ops, no modulus baked in.
// Limb 0 is least significant. 8 x uint32_t = 256 bits.
#pragma once
#include "cuda_compat.h"

typedef struct { uint32_t d[8]; } u256;

CU_HOSTDEVICE CU_FORCEINLINE void u256_zero(u256 *r) { for (int i=0;i<8;i++) r->d[i]=0; }

CU_HOSTDEVICE CU_FORCEINLINE int u256_is_zero(const u256 *a) {
    uint32_t acc = 0;
    for (int i=0;i<8;i++) acc |= a->d[i];
    return acc == 0;
}

// returns -1,0,1 for a<b, a==b, a>b
CU_HOSTDEVICE CU_FORCEINLINE int u256_cmp(const u256 *a, const u256 *b) {
    for (int i=7;i>=0;i--) {
        if (a->d[i] != b->d[i]) return a->d[i] < b->d[i] ? -1 : 1;
    }
    return 0;
}

// r = a + b, returns carry-out (0 or 1)
CU_HOSTDEVICE CU_FORCEINLINE uint32_t u256_add(u256 *r, const u256 *a, const u256 *b) {
    uint64_t carry = 0;
    for (int i=0;i<8;i++) {
        uint64_t s = (uint64_t)a->d[i] + b->d[i] + carry;
        r->d[i] = (uint32_t)s;
        carry = s >> 32;
    }
    return (uint32_t)carry;
}

// r = a - b, returns borrow (0 or 1)
CU_HOSTDEVICE CU_FORCEINLINE uint32_t u256_sub(u256 *r, const u256 *a, const u256 *b) {
    int64_t borrow = 0;
    for (int i=0;i<8;i++) {
        int64_t s = (int64_t)a->d[i] - b->d[i] - borrow;
        if (s < 0) { s += ((int64_t)1 << 32); borrow = 1; } else borrow = 0;
        r->d[i] = (uint32_t)s;
    }
    return (uint32_t)borrow;
}

// full 256x256 -> 512 bit multiply, out[16], schoolbook with carry propagation
CU_HOSTDEVICE inline void u256_mul_full(const u256 *a, const u256 *b, uint32_t out[16]) {
    for (int i=0;i<16;i++) out[i]=0;
    for (int i=0;i<8;i++) {
        uint64_t carry = 0;
        for (int j=0;j<8;j++) {
            uint64_t val = (uint64_t)a->d[i] * (uint64_t)b->d[j] + out[i+j] + carry;
            out[i+j] = (uint32_t)val;
            carry = val >> 32;
        }
        int k = i + 8;
        while (carry) {
            uint64_t val = (uint64_t)out[k] + carry;
            out[k] = (uint32_t)val;
            carry = val >> 32;
            k++;
        }
    }
}

// out[10] = a(256-bit) * c(64-bit). Implemented via the already-tested full
// 256x256 multiply (c zero-padded into a u256) rather than a bespoke carry
// chain — fewer places for an off-by-one carry bug to hide.
CU_HOSTDEVICE inline void u256_mul_u64(const u256 *a, uint64_t c, uint32_t out[10]) {
    u256 cbig;
    cbig.d[0] = (uint32_t)(c & 0xFFFFFFFFu);
    cbig.d[1] = (uint32_t)(c >> 32);
    for (int i=2;i<8;i++) cbig.d[i] = 0;
    uint32_t full[16];
    u256_mul_full(a, &cbig, full);
    for (int i=0;i<10;i++) out[i] = full[i];
    // full[10..15] are guaranteed zero here since c < 2^64 and a < 2^256,
    // so the product is < 2^320 — nothing meaningful lives past out[9].
}

// big-endian 32-byte serialization helpers (matches how Bitcoin displays keys/hashes)
CU_HOSTDEVICE inline void u256_from_be_bytes(u256 *r, const uint8_t b[32]) {
    for (int i=0;i<8;i++) {
        int off = (7-i)*4;
        r->d[i] = ((uint32_t)b[off]<<24) | ((uint32_t)b[off+1]<<16) | ((uint32_t)b[off+2]<<8) | (uint32_t)b[off+3];
    }
}
CU_HOSTDEVICE inline void u256_to_be_bytes(const u256 *a, uint8_t b[32]) {
    for (int i=0;i<8;i++) {
        int off = (7-i)*4;
        b[off]   = (uint8_t)(a->d[i] >> 24);
        b[off+1] = (uint8_t)(a->d[i] >> 16);
        b[off+2] = (uint8_t)(a->d[i] >> 8);
        b[off+3] = (uint8_t)(a->d[i]);
    }
}
