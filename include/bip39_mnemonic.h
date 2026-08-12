// bip39_mnemonic.h — turn random entropy into a checksummed mnemonic phrase.
// entropy_len must be 16 bytes (128 bits -> 12 words) here, matching what the
// kernel will generate per thread. (BIP-39 also allows 160/192/224/256-bit
// entropy for 15/18/21/24-word mnemonics; 12 words is the common case and
// keeps the bit-packing below simple — same idea extends directly if longer
// mnemonics are wanted later.)
#pragma once
#include "cuda_compat.h"
#include "sha256.h"
#include "bip39_wordlist.h"

#define BIP39_ENTROPY_BYTES 32   // 256 bits → 24 words
#define BIP39_WORD_COUNT 24

CU_HOSTDEVICE inline void bip39_entropy_to_mnemonic(const uint8_t entropy[BIP39_ENTROPY_BYTES], char *out) {
    uint8_t hash[32];
    sha256(entropy, BIP39_ENTROPY_BYTES, hash);
    uint8_t checksum_bits = hash[0]; // need top 8 bits for 24 words

    uint8_t stream[33];
    for (int i = 0; i < 32; i++) stream[i] = entropy[i];
    stream[32] = checksum_bits;

    int out_pos = 0;
    for (int w = 0; w < BIP39_WORD_COUNT; w++) {
        int bit_offset = w * 11;
        int idx = 0;
        for (int b = 0; b < 11; b++) {
            int bitpos = bit_offset + b;
            int byte_i = bitpos / 8;
            int bit_i = 7 - (bitpos % 8);
            int bit = (stream[byte_i] >> bit_i) & 1;
            idx = (idx << 1) | bit;
        }
        const char *word = BIP39_WORDLIST[idx];
        int wi = 0;
        while (word[wi]) out[out_pos++] = word[wi++];
        if (w != BIP39_WORD_COUNT - 1) out[out_pos++] = ' ';
    }
    out[out_pos] = 0;
}
