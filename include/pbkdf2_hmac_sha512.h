// pbkdf2_hmac_sha512.h
//
// BIP-39 defines: seed = PBKDF2-HMAC-SHA512(password=mnemonic, salt="mnemonic"+passphrase,
//                                            iterations=2048, dklen=64 bytes)
// dklen is always exactly 64 bytes (one 64-byte SHA-512 block), so this needs only
// a single PBKDF2 "block" (i=1) — no need for the general multi-block PBKDF2 loop.
// This is also the single most GPU-cycle-expensive step per wallet (2048 HMAC calls),
// and it's fully independent per thread — ideal parallel workload.
#pragma once
#include "cuda_compat.h"
#include "hmac_sha512.h"

#define MAX_SALT_LEN 256 // "mnemonic" (8 bytes) + passphrase, generous upper bound

CU_HOSTDEVICE inline void pbkdf2_hmac_sha512_2048(const uint8_t *password, size_t password_len,
                                                    const uint8_t *salt, size_t salt_len,
                                                    uint8_t out[64]) {
    // salt || INT_32_BE(1)
    uint8_t salt_block[MAX_SALT_LEN + 4];
    for (size_t i = 0; i < salt_len; i++) salt_block[i] = salt[i];
    salt_block[salt_len+0] = 0x00;
    salt_block[salt_len+1] = 0x00;
    salt_block[salt_len+2] = 0x00;
    salt_block[salt_len+3] = 0x01;

    uint8_t u[64];
    hmac_sha512(password, password_len, salt_block, salt_len + 4, u); // U1
    uint8_t t[64];
    for (int i = 0; i < 64; i++) t[i] = u[i];

    for (int iter = 1; iter < 2048; iter++) {
        uint8_t unext[64];
        hmac_sha512(password, password_len, u, 64, unext); // U_{i} = HMAC(pw, U_{i-1})
        for (int i = 0; i < 64; i++) { u[i] = unext[i]; t[i] ^= unext[i]; }
    }
    for (int i = 0; i < 64; i++) out[i] = t[i];
}
