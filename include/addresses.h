// addresses.h — the three standard Bitcoin HD wallet address types, each from
// its own BIP-44/49/84 derivation path off the same seed:
//   BIP44  m/44'/0'/0'/0/0  -> P2PKH        -> "1..."
//   BIP49  m/49'/0'/0'/0/0  -> P2SH-P2WPKH  -> "3..."
//   BIP84  m/84'/0'/0'/0/0  -> P2WPKH       -> "bc1..."
#pragma once
#include "cuda_compat.h"
#include "bip32.h"
#include "hash160.h"
#include "base58check.h"
#include "bech32.h"

struct WalletAddresses {
    char legacy[40];    // "1..."
    char p2sh[40];      // "3..."
    char segwit[75];    // "bc1..."
    char wif_legacy[53], wif_p2sh[53], wif_segwit[53]; // WIF-encoded private keys, one per address
    u256 priv_legacy, priv_p2sh, priv_segwit; // same keys, raw 32-byte form
};

CU_HOSTDEVICE inline void derive_hdkey_bip44_style(const uint8_t *seed, size_t seed_len, uint32_t purpose, HDKey *out) {
    BIP32PathStep path[5] = {
        {purpose, 1}, // purpose'
        {0, 1},       // coin_type' (0 = Bitcoin mainnet)
        {0, 1},       // account'
        {0, 0},       // change (external)
        {0, 0},       // address_index
    };
    bip32_derive_path(seed, seed_len, path, 5, out);
}

// WIF (Wallet Import Format): base58check(0x80 || privkey || 0x01), the 0x01
// suffix marking "this key corresponds to a compressed public key" — which
// matches every address derived here, since they all use compressed pubkeys.
// CU_NOINLINE: called 3 times per wallet (once per address type), same
// defensive reasoning as the hash functions above.
CU_HOSTDEVICE CU_NOINLINE inline void privkey_to_wif(const u256 *priv, char *out) {
    uint8_t payload[34];
    payload[0] = 0x80;
    u256_to_be_bytes(priv, payload + 1);
    payload[33] = 0x01;
    base58check_encode(payload, 34, out);
}

CU_HOSTDEVICE inline void generate_wallet_addresses(const uint8_t *seed, size_t seed_len, WalletAddresses *w) {
    // Derivation step first, as an actual runtime loop over a purpose array —
    // NOT three unrolled call sites with three different literal constants.
    // This is deliberate: on real hardware, three near-identical calls to
    // derive_hdkey_bip44_style(seed, seed_len, 44/49/84, &k) — same pointer,
    // same length, only a literal integer differing — produced results
    // consistent with the compiler treating some of them as redundant with
    // each other and de-duplicating incorrectly (which call broke changed
    // depending on optimization/inlining flags, while math proven correct
    // on CPU stayed the same either way — a strong signal this was a
    // compiler bug, not a logic bug). Changing the code shape to a genuine
    // runtime-indexed loop removes the exact pattern that seemed to trigger
    // it. #pragma unroll 1 stops nvcc from just unrolling this right back
    // into the same three call sites at -O3.
    uint32_t purposes[3] = {44, 49, 84};
    u256 privkeys[3];
    uint8_t h160s[3][20];

#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int i = 0; i < 3; i++) {
        HDKey k; derive_hdkey_bip44_style(seed, seed_len, purposes[i], &k);
        privkeys[i] = k.privkey;
        ECPoint pub; secp256k1_pubkey(&pub, &k.privkey);
        uint8_t pubc[33]; serialize_compressed_pubkey(&pub, pubc);
        hash160(pubc, 33, h160s[i]);
    }

    w->priv_legacy = privkeys[0];
    w->priv_p2sh = privkeys[1];
    w->priv_segwit = privkeys[2];

    // --- BIP44: legacy P2PKH "1..." ---
    {
        uint8_t payload[21]; payload[0] = 0x00;
        for (int i=0;i<20;i++) payload[i+1] = h160s[0][i];
        base58check_encode(payload, 21, w->legacy);
        privkey_to_wif(&w->priv_legacy, w->wif_legacy);
    }
    // --- BIP49: P2SH-wrapped segwit "3..." ---
    {
        // redeemScript = OP_0 <push 20> <hash160>  =  0x00 0x14 || h160  (22 bytes)
        uint8_t redeem[22]; redeem[0] = 0x00; redeem[1] = 0x14;
        for (int i=0;i<20;i++) redeem[i+2] = h160s[1][i];
        uint8_t redeem_hash[20]; hash160(redeem, 22, redeem_hash);
        uint8_t payload[21]; payload[0] = 0x05;
        for (int i=0;i<20;i++) payload[i+1] = redeem_hash[i];
        base58check_encode(payload, 21, w->p2sh);
        privkey_to_wif(&w->priv_p2sh, w->wif_p2sh);
    }
    // --- BIP84: native segwit P2WPKH "bc1..." ---
    {
        bech32_encode_bc(0, h160s[2], 20, w->segwit);
        privkey_to_wif(&w->priv_segwit, w->wif_segwit);
    }
}
