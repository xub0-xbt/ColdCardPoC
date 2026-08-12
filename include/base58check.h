// base58check.h
//
// Base58Check = base58(payload || checksum), checksum = first 4 bytes of
// SHA256(SHA256(payload)). Used for legacy "1..." addresses (payload =
// 0x00 + hash160), P2SH "3..." addresses (payload = 0x05 + hash160), and
// WIF private keys (payload = 0x80 + privkey [+ 0x01 if compressed]).
//
// The encode is a base conversion (256 -> 58), done here with simple
// repeated "divide the whole byte array by 58" — O(n^2) in payload length,
// but payloads here are at most ~38 bytes so this is trivially fast, and
// it needs no big-integer library, just byte-array long division.
#pragma once
#include "cuda_compat.h"
#include "sha256.h"

CU_CONSTANT static const char BASE58_ALPHABET[59] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

#define BASE58CHECK_MAX_PAYLOAD 38   // generous: version(1) + 33-byte key/hash + room
#define BASE58CHECK_MAX_OUT     64   // output string buffer size (address strings are <= ~55 chars)

// payload_len is version-byte-inclusive length (NOT including the 4-byte checksum).
// out must have room for at least BASE58CHECK_MAX_OUT bytes; result is NUL-terminated.
// Returns the encoded string length (not counting the NUL).
// CU_NOINLINE: called 5 times per wallet (legacy address, p2sh address,
// and all 3 WIF keys) — same defensive reasoning as sha256/ripemd160/hash160.
CU_HOSTDEVICE CU_NOINLINE inline int base58check_encode(const uint8_t *payload, int payload_len, char *out) {
    uint8_t buf[BASE58CHECK_MAX_PAYLOAD + 4];
    for (int i = 0; i < payload_len; i++) buf[i] = payload[i];

    // checksum = SHA256(SHA256(payload)) — computed via a genuine 2-iteration
    // runtime loop (data pointer/length swapped each round) rather than two
    // textually-adjacent sha256(...) calls. Same reasoning as the derive_
    // hdkey_bip44_style loop restructuring in addresses.h: two calls to the
    // same function back-to-back with different arguments is exactly the
    // shape that triggered an nvcc miscompilation elsewhere in this project
    // (see README's "Bugs found" section) — this avoids that shape here too.
    uint8_t hash_stage[32], scratch[32];
    const uint8_t *cur_data = payload;
    int cur_len = payload_len;
#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int round = 0; round < 2; round++) {
        sha256(cur_data, cur_len, hash_stage);
        for (int i = 0; i < 32; i++) scratch[i] = hash_stage[i];
        cur_data = scratch;
        cur_len = 32;
    }
    buf[payload_len+0] = hash_stage[0];
    buf[payload_len+1] = hash_stage[1];
    buf[payload_len+2] = hash_stage[2];
    buf[payload_len+3] = hash_stage[3];
    int total_len = payload_len + 4;

    // count leading zero bytes -> each becomes a leading '1' in the output
    int zeros = 0;
    while (zeros < total_len && buf[zeros] == 0) zeros++;

    // repeated divide-by-58 on the byte array (big-endian), collecting remainders
    char digits[BASE58CHECK_MAX_OUT];
    int digit_count = 0;

    uint8_t work[BASE58CHECK_MAX_PAYLOAD + 4];
    for (int i = 0; i < total_len; i++) work[i] = buf[i];
    int work_len = total_len;

    while (work_len > 0) {
        int new_len = 0;
        int remainder = 0;
        uint8_t tmp[BASE58CHECK_MAX_PAYLOAD + 4];
        for (int i = 0; i < work_len; i++) {
            int acc = remainder * 256 + work[i];
            int q = acc / 58;
            remainder = acc % 58;
            if (new_len > 0 || q != 0) tmp[new_len++] = (uint8_t)q;
        }
        digits[digit_count++] = BASE58_ALPHABET[remainder];
        for (int i = 0; i < new_len; i++) work[i] = tmp[i];
        work_len = new_len;
    }

    int out_len = 0;
    for (int i = 0; i < zeros; i++) out[out_len++] = '1';
    for (int i = digit_count - 1; i >= 0; i--) out[out_len++] = digits[i];
    out[out_len] = 0;
    return out_len;
}
