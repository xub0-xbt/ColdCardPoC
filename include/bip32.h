// bip32.h — BIP-32 HD wallet key derivation.
//
// Master key: HMAC-SHA512(key="Bitcoin seed", data=seed) -> (privkey, chaincode)
// Child key (CKD priv->priv):
//   hardened (index >= 2^31): HMAC-SHA512(chaincode, 0x00 || privkey || ser32(index))
//   normal:                   HMAC-SHA512(chaincode, compressed_pubkey || ser32(index))
//   -> IL,IR = split(I);  child_priv = (IL + parent_priv) mod n;  child_chaincode = IR
#pragma once
#include "cuda_compat.h"
#include "bignum256.h"
#include "secp256k1.h"
#include "hmac_sha512.h"

struct HDKey {
    u256 privkey;
    u256 chaincode; // stored as u256 purely as a convenient 32-byte container
};

#define BIP32_HARDENED 0x80000000u

CU_HOSTDEVICE inline void u256_addmod_n(u256 *r, const u256 *a, const u256 *b) {
    u256 n; secp256k1_get_n(&n);
    u256 s; uint32_t carry = u256_add(&s, a, b);
    while (carry || u256_cmp(&s, &n) >= 0) {
        u256 t; u256_sub(&t, &s, &n);
        s = t; carry = 0;
    }
    *r = s;
}

// serP(pubkey) — SEC1 compressed public key: 0x02/0x03 prefix (y parity) + 32-byte x.
CU_HOSTDEVICE inline void serialize_compressed_pubkey(const ECPoint *pub, uint8_t out[33]) {
    out[0] = (pub->y.d[0] & 1u) ? 0x03 : 0x02;
    u256_to_be_bytes(&pub->x, out + 1);
}

CU_CONSTANT static const uint8_t BIP32_SEED_KEY[] = {'B','i','t','c','o','i','n',' ','s','e','e','d'};

CU_HOSTDEVICE inline void bip32_master_key(const uint8_t *seed, size_t seed_len, HDKey *out) {
    uint8_t I[64];
    hmac_sha512(BIP32_SEED_KEY, sizeof(BIP32_SEED_KEY), seed, seed_len, I);
    u256_from_be_bytes(&out->privkey, I);
    u256_from_be_bytes(&out->chaincode, I + 32);
}

// index: plain child index 0..2^31-1; pass hardened=1 to derive the hardened
// version of that index (BIP32 convention: displayed as index', actual = index+2^31).
CU_HOSTDEVICE inline void bip32_ckd_priv(const HDKey *parent, uint32_t index, int hardened, HDKey *child) {
    uint32_t actual_index = hardened ? (index | BIP32_HARDENED) : index;

    uint8_t data[1 + 33 + 4]; // room for either branch; hardened uses [0]=0x00 + 32-byte key (33 bytes total)
    int data_len;
    if (hardened) {
        data[0] = 0x00;
        u256_to_be_bytes(&parent->privkey, data + 1);
        data_len = 33;
    } else {
        ECPoint pub;
        secp256k1_pubkey(&pub, &parent->privkey);
        serialize_compressed_pubkey(&pub, data);
        data_len = 33;
    }
    data[data_len+0] = (uint8_t)(actual_index >> 24);
    data[data_len+1] = (uint8_t)(actual_index >> 16);
    data[data_len+2] = (uint8_t)(actual_index >> 8);
    data[data_len+3] = (uint8_t)(actual_index);
    data_len += 4;

    uint8_t chaincode_bytes[32];
    u256_to_be_bytes(&parent->chaincode, chaincode_bytes);

    uint8_t I[64];
    hmac_sha512(chaincode_bytes, 32, data, data_len, I);

    u256 IL; u256_from_be_bytes(&IL, I);
    u256_from_be_bytes(&child->chaincode, I + 32);
    u256_addmod_n(&child->privkey, &IL, &parent->privkey);
    // Note: per spec, if parse256(IL) >= n or the resulting child key == 0,
    // this index is invalid and should be skipped (probability ~1 in 2^127,
    // i.e. will essentially never happen — noted here for completeness).
}

// Derive down a path of (index, hardened) pairs from the master key.
struct BIP32PathStep { uint32_t index; int hardened; };

CU_HOSTDEVICE inline void bip32_derive_path(const uint8_t *seed, size_t seed_len,
                                             const BIP32PathStep *path, int path_len,
                                             HDKey *out) {
    HDKey k;
    bip32_master_key(seed, seed_len, &k);
    for (int i = 0; i < path_len; i++) {
        HDKey next;
        bip32_ckd_priv(&k, path[i].index, path[i].hardened, &next);
        k = next;
    }
    *out = k;
}
