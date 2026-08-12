// secp256k1_field.h — arithmetic mod p = 2^256 - 2^32 - 977 (the secp256k1 field prime).
//
// The key trick: since p = 2^256 - c where c = 2^32+977, we have 2^256 ≡ c (mod p).
// So a 512-bit product P = P_hi*2^256 + P_lo reduces to P_lo + P_hi*c (mod p) — turning
// a division into a multiply-by-a-tiny-constant-and-add. Repeat twice (the first pass
// leaves a small overflow beyond 256 bits, the second pass mops that up), then one
// final conditional subtraction of p. This is the same trick libsecp256k1 uses, and
// it's what makes this fast on both a CPU core and a GPU thread (no divisions, ever).
#pragma once
#include "cuda_compat.h"
#include "bignum256.h"

#define SECP256K1_C 0x1000003D1ULL // 2^32 + 977

CU_HOSTDEVICE CU_FORCEINLINE void fe_get_p(u256 *p) {
    // 0xFFFFFFFF FFFFFFFF FFFFFFFF FFFFFFFF FFFFFFFF FFFFFFFF FFFFFFFE FFFFFC2F
    p->d[0]=0xFFFFFC2Fu; p->d[1]=0xFFFFFFFEu; p->d[2]=0xFFFFFFFFu; p->d[3]=0xFFFFFFFFu;
    p->d[4]=0xFFFFFFFFu; p->d[5]=0xFFFFFFFFu; p->d[6]=0xFFFFFFFFu; p->d[7]=0xFFFFFFFFu;
}

// reduce a 512-bit product (16 limbs) mod p, result in r (256-bit)
// CU_NOINLINE: this is the hottest, most-called function in the whole
// codebase (every fe_mul/fe_sqr goes through it) — letting the optimizer
// fully inline it into every single call site is exactly the kind of code
// bloat that got Jacobian coordinates into trouble on the GPU last time.
// Keeping it as a real function call, not an inlined blob, is deliberate.
CU_HOSTDEVICE CU_NOINLINE inline void fe_reduce512(u256 *r, const uint32_t prod[16]) {
    u256 hi, lo;
    for (int i=0;i<8;i++) { lo.d[i] = prod[i]; hi.d[i] = prod[i+8]; }

    uint32_t t[10];
    u256_mul_u64(&hi, SECP256K1_C, t); // t = hi * c, up to ~289 bits (10 limbs, top 2 mostly unused)

    // add lo into t[0..7], propagate carry into t[8], t[9]
    uint64_t carry = 0;
    for (int i=0;i<8;i++) {
        uint64_t v = (uint64_t)t[i] + lo.d[i] + carry;
        t[i] = (uint32_t)v; carry = v >> 32;
    }
    { uint64_t v = (uint64_t)t[8] + carry; t[8] = (uint32_t)v; t[9] += (uint32_t)(v >> 32); }

    // overflow beyond 256 bits is now in t[8],t[9] (should be small, < ~2^40)
    uint64_t ovf = ((uint64_t)t[9] << 32) | t[8];
    u256 rem;
    for (int i=0;i<8;i++) rem.d[i] = t[i];

    // fold any remaining overflow back in (converges in 1-2 iterations since ovf shrinks fast)
    for (int iter = 0; iter < 4 && ovf != 0; iter++) {
        // ovf * c, computed as a 128-bit product via four 32x32->64 partial
        // products (portable — no __int128 / __umul64hi needed on either side).
        uint64_t c = SECP256K1_C;
        uint64_t m_lo = ovf & 0xFFFFFFFFu, m_hi = ovf >> 32;
        uint64_t p0 = m_lo * (c & 0xFFFFFFFFu);
        uint64_t p1 = m_lo * (c >> 32);
        uint64_t p2 = m_hi * (c & 0xFFFFFFFFu);
        uint64_t p3 = m_hi * (c >> 32);
        uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFu) + (p2 & 0xFFFFFFFFu);
        uint64_t add_lo = (p0 & 0xFFFFFFFFu) | (mid << 32);
        uint64_t add_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);

        // ovf*C is a <=128-bit value being added into rem at offset 0 (NOT
        // shifted) — it must land in limbs 0-3, not be pushed straight into
        // the next overflow. Only whatever carries out past limb 7 is real
        // overflow beyond 256 bits.
        uint64_t vcarry = 0;
        uint64_t v0 = (uint64_t)rem.d[0] + (add_lo & 0xFFFFFFFFu); rem.d[0]=(uint32_t)v0; vcarry = v0>>32;
        uint64_t v1 = (uint64_t)rem.d[1] + (add_lo >> 32) + vcarry; rem.d[1]=(uint32_t)v1; vcarry = v1>>32;
        uint64_t v2 = (uint64_t)rem.d[2] + (add_hi & 0xFFFFFFFFu) + vcarry; rem.d[2]=(uint32_t)v2; vcarry = v2>>32;
        uint64_t v3 = (uint64_t)rem.d[3] + (add_hi >> 32) + vcarry; rem.d[3]=(uint32_t)v3; vcarry = v3>>32;
        for (int i=4;i<8;i++) { uint64_t v=(uint64_t)rem.d[i]+vcarry; rem.d[i]=(uint32_t)v; vcarry=v>>32; }
        ovf = vcarry;
    }

    // final conditional subtraction(s) of p
    u256 p; fe_get_p(&p);
    while (u256_cmp(&rem, &p) >= 0) {
        u256 tmp; u256_sub(&tmp, &rem, &p); rem = tmp;
    }
    *r = rem;
}

// CU_NOINLINE for the same reason as fe_reduce512 above — called constantly,
// keeping it a real call site rather than fully inlined everywhere.
CU_HOSTDEVICE CU_NOINLINE inline void fe_mul(u256 *r, const u256 *a, const u256 *b) {
    uint32_t prod[16];
    u256_mul_full(a, b, prod);
    fe_reduce512(r, prod);
}

CU_HOSTDEVICE CU_FORCEINLINE void fe_sqr(u256 *r, const u256 *a) { fe_mul(r, a, a); }

CU_HOSTDEVICE inline void fe_add(u256 *r, const u256 *a, const u256 *b) {
    u256 p; fe_get_p(&p);
    u256 s; uint32_t carry = u256_add(&s, a, b);
    if (carry || u256_cmp(&s, &p) >= 0) { u256 t; u256_sub(&t, &s, &p); s = t; }
    *r = s;
}

CU_HOSTDEVICE inline void fe_sub(u256 *r, const u256 *a, const u256 *b) {
    u256 p; fe_get_p(&p);
    if (u256_cmp(a, b) >= 0) {
        u256_sub(r, a, b);
    } else {
        u256 t; u256_add(&t, a, &p); // a + p - b, since a < b <= p
        u256_sub(r, &t, b);
    }
}

// modular inverse via Fermat's little theorem: a^(p-2) mod p.
// CU_NOINLINE: a 256-iteration loop with 1-2 fe_mul calls each — if this
// got fully inlined into ec_jac_to_affine, which itself gets called from
// ec_scalar_mul, that's a huge amount of code to inline into one function.
CU_HOSTDEVICE CU_NOINLINE inline void fe_inv(u256 *r, const u256 *a) {
    u256 p; fe_get_p(&p);
    u256 exp; u256 two; two.d[0]=2; for(int i=1;i<8;i++) two.d[i]=0;
    u256_sub(&exp, &p, &two); // p - 2

    u256 result; u256_zero(&result); result.d[0] = 1;
    u256 base = *a;
    for (int limb = 7; limb >= 0; limb--) {
        for (int bit = 31; bit >= 0; bit--) {
            u256 sq; fe_sqr(&sq, &result); result = sq;
            if ((exp.d[limb] >> bit) & 1u) {
                u256 m; fe_mul(&m, &result, &base); result = m;
            }
        }
    }
    *r = result;
}
