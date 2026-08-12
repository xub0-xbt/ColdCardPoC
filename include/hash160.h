// hash160.h
#pragma once
#include "cuda_compat.h"
#include "sha256.h"
#include "ripemd160.h"

// CU_NOINLINE for the same reason as sha256()/ripemd160() — called 4x per
// wallet (3x in the derivation loop, once more for the p2sh redeem script).
CU_HOSTDEVICE CU_NOINLINE inline void hash160(const uint8_t *data, size_t len, uint8_t out[20]) {
    uint8_t sha[32];
    sha256(data, len, sha);
    ripemd160(sha, 32, out);
}
