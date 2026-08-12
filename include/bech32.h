// bech32.h — BIP-173 bech32 encoding, used for native segwit addresses
// (witness v0, P2WPKH: "bc1q..." wrapping a 20-byte hash160).
//
// Only encoding for a fixed "bc" (mainnet) HRP and witness v0 20-byte
// programs is implemented — that's exactly what's needed for the bc1
// address type here. (Taproot/v1 addresses use a different checksum
// constant — bech32m — noted below if this gets extended later.)
#pragma once
#include "cuda_compat.h"

CU_CONSTANT static const char BECH32_CHARSET[33] = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
CU_CONSTANT static const uint32_t BECH32_GEN[5] = {0x3b6a57b2u,0x26508e6du,0x1ea119fau,0x3d4233ddu,0x2a1462b3u};

CU_HOSTDEVICE inline uint32_t bech32_polymod(const uint8_t *values, int len) {
    uint32_t chk = 1;
    for (int i = 0; i < len; i++) {
        uint32_t b = chk >> 25;
        chk = ((chk & 0x1ffffffu) << 5) ^ values[i];
        for (int j = 0; j < 5; j++)
            if ((b >> j) & 1u) chk ^= BECH32_GEN[j];
    }
    return chk;
}

// convert 20 bytes (8-bit groups) into 5-bit groups; 20 bytes = 160 bits =
// exactly 32 groups of 5 bits, so no padding group is ever needed here.
CU_HOSTDEVICE inline int convert_8_to_5(const uint8_t *in, int in_len, uint8_t *out) {
    uint32_t acc = 0; int bits = 0; int n = 0;
    for (int i = 0; i < in_len; i++) {
        acc = (acc << 8) | in[i];
        bits += 8;
        while (bits >= 5) {
            bits -= 5;
            out[n++] = (uint8_t)((acc >> bits) & 0x1f);
        }
    }
    if (bits > 0) out[n++] = (uint8_t)((acc << (5 - bits)) & 0x1f);
    return n;
}

// witness_version: 0 for P2WPKH/P2WSH. program: raw witness program bytes
// (20 bytes for P2WPKH). out: buffer for the resulting "bc1..." string
// (must hold at least 8 + 2*program_len bytes; 73 is safe for any realistic size).
CU_HOSTDEVICE inline int bech32_encode_bc(int witness_version, const uint8_t *program, int program_len, char *out) {
    uint8_t data[64]; // hrp-independent payload: [version] + 5-bit groups + 6 checksum digits
    int dn = 0;
    data[dn++] = (uint8_t)witness_version;
    uint8_t fivebit[64];
    int fbn = convert_8_to_5(program, program_len, fivebit);
    for (int i = 0; i < fbn; i++) data[dn++] = fivebit[i];

    // checksum input = hrp_expand("bc") + data + 6 zero bytes, polymod ^ 1, split into 6x5-bit
    uint8_t hrp_expand[2*2+1]; // "bc": high nibbles, 0, low nibbles
    hrp_expand[0] = 'b' >> 5; hrp_expand[1] = 'c' >> 5;
    hrp_expand[2] = 0;
    hrp_expand[3] = 'b' & 31; hrp_expand[4] = 'c' & 31;

    uint8_t values[5 + 64 + 6];
    int vn = 0;
    for (int i = 0; i < 5; i++) values[vn++] = hrp_expand[i];
    for (int i = 0; i < dn; i++) values[vn++] = data[i];
    for (int i = 0; i < 6; i++) values[vn++] = 0;

    uint32_t polymod = bech32_polymod(values, vn) ^ 1u; // ^1 = bech32 (not bech32m) constant
    uint8_t checksum[6];
    for (int i = 0; i < 6; i++) checksum[i] = (uint8_t)((polymod >> (5*(5-i))) & 0x1f);

    int out_len = 0;
    out[out_len++] = 'b'; out[out_len++] = 'c'; out[out_len++] = '1';
    for (int i = 0; i < dn; i++) out[out_len++] = BECH32_CHARSET[data[i]];
    for (int i = 0; i < 6; i++) out[out_len++] = BECH32_CHARSET[checksum[i]];
    out[out_len] = 0;
    return out_len;
}
