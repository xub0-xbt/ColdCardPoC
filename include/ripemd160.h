// ripemd160.h — RIPEMD-160, portable to CPU (testing) and CUDA device.
// Used for hash160 = RIPEMD160(SHA256(pubkey)), the core of every classic
// Bitcoin address type (P2PKH "1...", P2SH "3...", and the witness program
// inside P2WPKH "bc1...").
#pragma once
#include "cuda_compat.h"

struct RIPEMD160_CTX {
    uint32_t state[5];
    uint64_t bitlen;
    uint8_t  buf[64];
    uint32_t buflen;
};

CU_HOSTDEVICE CU_FORCEINLINE uint32_t rmd_rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

CU_HOSTDEVICE CU_FORCEINLINE uint32_t rmd_f(int j, uint32_t x, uint32_t y, uint32_t z) {
    if (j < 16) return x ^ y ^ z;
    if (j < 32) return (x & y) | (~x & z);
    if (j < 48) return (x | ~y) ^ z;
    if (j < 64) return (x & z) | (y & ~z);
    return x ^ (y | ~z);
}

CU_CONSTANT static const uint32_t RMD_KL[5] = {0x00000000u,0x5A827999u,0x6ED9EBA1u,0x8F1BBCDCu,0xA953FD4Eu};
CU_CONSTANT static const uint32_t RMD_KR[5] = {0x50A28BE6u,0x5C4DD124u,0x6D703EF3u,0x7A6D76E9u,0x00000000u};

CU_CONSTANT static const uint8_t RMD_RL[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
    1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13
};
CU_CONSTANT static const uint8_t RMD_RR[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
    6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
    8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11
};
CU_CONSTANT static const uint8_t RMD_SL[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
    7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
    11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6
};
CU_CONSTANT static const uint8_t RMD_SR[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
    9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
    15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11
};

CU_HOSTDEVICE inline void ripemd160_transform(RIPEMD160_CTX *ctx, const uint8_t data[64]) {
    uint32_t x[16];
    for (int i = 0; i < 16; i++)
        x[i] = (uint32_t)data[i*4] | ((uint32_t)data[i*4+1]<<8) | ((uint32_t)data[i*4+2]<<16) | ((uint32_t)data[i*4+3]<<24);

    uint32_t al=ctx->state[0], bl=ctx->state[1], cl=ctx->state[2], dl=ctx->state[3], el=ctx->state[4];
    uint32_t ar=al, br=bl, cr=cl, dr=dl, er=el;

    for (int j = 0; j < 80; j++) {
        int round = j / 16;
        uint32_t t = rmd_rotl(al + rmd_f(j, bl, cl, dl) + x[RMD_RL[j]] + RMD_KL[round], RMD_SL[j]) + el;
        al = el; el = dl; dl = rmd_rotl(cl, 10); cl = bl; bl = t;

        int roundr = j / 16;
        uint32_t tr = rmd_rotl(ar + rmd_f(79-j, br, cr, dr) + x[RMD_RR[j]] + RMD_KR[roundr], RMD_SR[j]) + er;
        ar = er; er = dr; dr = rmd_rotl(cr, 10); cr = br; br = tr;
    }

    uint32_t t = ctx->state[1] + cl + dr;
    ctx->state[1] = ctx->state[2] + dl + er;
    ctx->state[2] = ctx->state[3] + el + ar;
    ctx->state[3] = ctx->state[4] + al + br;
    ctx->state[4] = ctx->state[0] + bl + cr;
    ctx->state[0] = t;
}

CU_HOSTDEVICE inline void ripemd160_init(RIPEMD160_CTX *ctx) {
    ctx->state[0]=0x67452301u; ctx->state[1]=0xEFCDAB89u; ctx->state[2]=0x98BADCFEu;
    ctx->state[3]=0x10325476u; ctx->state[4]=0xC3D2E1F0u;
    ctx->bitlen = 0; ctx->buflen = 0;
}

CU_HOSTDEVICE inline void ripemd160_update(RIPEMD160_CTX *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->buf[ctx->buflen++] = data[i];
        if (ctx->buflen == 64) {
            ripemd160_transform(ctx, ctx->buf);
            ctx->bitlen += 512;
            ctx->buflen = 0;
        }
    }
}

CU_HOSTDEVICE inline void ripemd160_final(RIPEMD160_CTX *ctx, uint8_t out[20]) {
    uint32_t i = ctx->buflen;
    ctx->bitlen += (uint64_t)ctx->buflen * 8;

    ctx->buf[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->buf[i++] = 0;
        ripemd160_transform(ctx, ctx->buf);
        i = 0;
    }
    while (i < 56) ctx->buf[i++] = 0;
    // little-endian 64-bit bit length (RIPEMD-160 uses LE, unlike SHA-2's BE)
    for (int j = 0; j < 8; j++) ctx->buf[i++] = (uint8_t)(ctx->bitlen >> (j*8));
    ripemd160_transform(ctx, ctx->buf);

    for (int j = 0; j < 5; j++) {
        out[j*4]   = (uint8_t)(ctx->state[j]);
        out[j*4+1] = (uint8_t)(ctx->state[j] >> 8);
        out[j*4+2] = (uint8_t)(ctx->state[j] >> 16);
        out[j*4+3] = (uint8_t)(ctx->state[j] >> 24);
    }
}

// CU_NOINLINE for the same reason as sha256() above.
CU_HOSTDEVICE CU_NOINLINE inline void ripemd160(const uint8_t *data, size_t len, uint8_t out[20]) {
    RIPEMD160_CTX ctx;
    ripemd160_init(&ctx);
    ripemd160_update(&ctx, data, len);
    ripemd160_final(&ctx, out);
}

// hash160(data) = RIPEMD160(SHA256(data)) — used directly for address generation.
