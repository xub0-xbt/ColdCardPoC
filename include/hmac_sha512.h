// hmac_sha512.h — HMAC-SHA512. Used directly by BIP-32 ("Bitcoin seed" key),
// and as the PRF inside PBKDF2 for BIP-39 seed derivation.
#pragma once
#include "cuda_compat.h"
#include "sha512.h"

#define HMAC_SHA512_BLOCK 128

CU_HOSTDEVICE inline void hmac_sha512(const uint8_t *key, size_t keylen,
                                       const uint8_t *msg, size_t msglen,
                                       uint8_t out[64]) {
    uint8_t k0[HMAC_SHA512_BLOCK];
    for (int i = 0; i < HMAC_SHA512_BLOCK; i++) k0[i] = 0;

    if (keylen > HMAC_SHA512_BLOCK) {
        sha512(key, keylen, k0); // reduces to 64 bytes, rest stays zero-padded
    } else {
        for (size_t i = 0; i < keylen; i++) k0[i] = key[i];
    }

    uint8_t ipad[HMAC_SHA512_BLOCK], opad[HMAC_SHA512_BLOCK];
    for (int i = 0; i < HMAC_SHA512_BLOCK; i++) {
        ipad[i] = k0[i] ^ 0x36;
        opad[i] = k0[i] ^ 0x5c;
    }

    // inner = SHA512(ipad || msg)
    SHA512_CTX ctx;
    sha512_init(&ctx);
    sha512_update(&ctx, ipad, HMAC_SHA512_BLOCK);
    sha512_update(&ctx, msg, msglen);
    uint8_t inner[64];
    sha512_final(&ctx, inner);

    // out = SHA512(opad || inner)
    sha512_init(&ctx);
    sha512_update(&ctx, opad, HMAC_SHA512_BLOCK);
    sha512_update(&ctx, inner, 64);
    sha512_final(&ctx, out);
}
