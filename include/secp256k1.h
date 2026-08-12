// secp256k1.h — point arithmetic on y^2 = x^3 + 7 (mod p).
//
// Scalar multiplication (ec_scalar_mul) works internally in Jacobian
// projective coordinates: a point is represented as (X, Y, Z) standing for
// the affine point (X/Z^2, Y/Z^3). The payoff is that point doubling and
// addition need NO modular inverse at all — only the final conversion back
// to affine (x, y) needs one, once, at the very end of the whole scalar
// multiplication. Compare that to the affine approach (still below, as
// ec_add/ec_double) which pays a full modular inverse — a ~256-step
// exponentiation — on EVERY single add and double. For a 256-bit scalar
// that's roughly 256 inversions avoided per key, for one at the end.
//
// The external interface is unchanged (affine ECPoint in, affine ECPoint
// out), so everything built on top of this (BIP-32, address derivation)
// needed zero changes, and the existing test suite is a valid regression
// check for free — same inputs must produce byte-identical outputs.
#pragma once
#include "cuda_compat.h"
#include "bignum256.h"
#include "secp256k1_field.h"

struct ECPoint {
    u256 x, y;
    int infinity; // 1 = point at infinity (identity element)
};

// Jacobian projective point: affine (x,y) = (X/Z^2, Y/Z^3). Z=0 <=> infinity.
struct ECPointJacobian {
    u256 X, Y, Z;
};

CU_HOSTDEVICE CU_FORCEINLINE void secp256k1_get_n(u256 *n) {
    // curve order: FFFFFFFF FFFFFFFF FFFFFFFF FFFFFFFE BAAEDCE6 AF48A03B BFD25E8C D0364141
    n->d[0]=0xD0364141u; n->d[1]=0xBFD25E8Cu; n->d[2]=0xAF48A03Bu; n->d[3]=0xBAAEDCE6u;
    n->d[4]=0xFFFFFFFEu; n->d[5]=0xFFFFFFFFu; n->d[6]=0xFFFFFFFFu; n->d[7]=0xFFFFFFFFu;
}

CU_HOSTDEVICE inline void secp256k1_get_g(ECPoint *g) {
    u256 gx, gy;
    // Gx: 79BE667E F9DCBBAC 55A06295 CE870B07 029BFCDB 2DCE28D9 59F2815B 16F81798
    gx.d[0]=0x16F81798u; gx.d[1]=0x59F2815Bu; gx.d[2]=0x2DCE28D9u; gx.d[3]=0x029BFCDBu;
    gx.d[4]=0xCE870B07u; gx.d[5]=0x55A06295u; gx.d[6]=0xF9DCBBACu; gx.d[7]=0x79BE667Eu;
    // Gy: 483ADA77 26A3C465 5DA4FBFC 0E1108A8 FD17B448 A6855419 9C47D08F FB10D4B8
    gy.d[0]=0xFB10D4B8u; gy.d[1]=0x9C47D08Fu; gy.d[2]=0xA6855419u; gy.d[3]=0xFD17B448u;
    gy.d[4]=0x0E1108A8u; gy.d[5]=0x5DA4FBFCu; gy.d[6]=0x26A3C465u; gy.d[7]=0x483ADA77u;
    g->x = gx; g->y = gy; g->infinity = 0;
}

// ---- reference affine implementation (kept for clarity / cross-checking) ----
// Not used by ec_scalar_mul anymore, but left in place: it's what the
// Jacobian version below is optimizing, and it's useful as an independent
// sanity check if this code is ever modified again.

CU_HOSTDEVICE inline void ec_double(ECPoint *r, const ECPoint *p) {
    if (p->infinity || u256_is_zero(&p->y)) { r->infinity = 1; return; }
    u256 x2, three_x2, two_y, inv_two_y, s, s2, two_x, x3, x_minus_x3, y3, tmp;
    fe_sqr(&x2, &p->x);
    u256 three; three.d[0]=3; for(int i=1;i<8;i++) three.d[i]=0;
    fe_mul(&three_x2, &x2, &three);
    u256 two; two.d[0]=2; for(int i=1;i<8;i++) two.d[i]=0;
    fe_mul(&two_y, &p->y, &two);
    fe_inv(&inv_two_y, &two_y);
    fe_mul(&s, &three_x2, &inv_two_y);

    fe_sqr(&s2, &s);
    fe_mul(&two_x, &p->x, &two);
    fe_sub(&x3, &s2, &two_x);

    fe_sub(&x_minus_x3, &p->x, &x3);
    fe_mul(&tmp, &s, &x_minus_x3);
    fe_sub(&y3, &tmp, &p->y);

    r->x = x3; r->y = y3; r->infinity = 0;
}

CU_HOSTDEVICE inline void ec_add(ECPoint *r, const ECPoint *p, const ECPoint *q) {
    if (p->infinity) { *r = *q; return; }
    if (q->infinity) { *r = *p; return; }
    if (u256_cmp(&p->x, &q->x) == 0) {
        u256 ysum; fe_add(&ysum, &p->y, &q->y);
        if (u256_is_zero(&ysum)) { r->infinity = 1; return; } // P + (-P) = O
        ec_double(r, p); // P == Q
        return;
    }
    u256 dy, dx, inv_dx, s, s2, x3, x_minus_x3, tmp, y3;
    fe_sub(&dy, &q->y, &p->y);
    fe_sub(&dx, &q->x, &p->x);
    fe_inv(&inv_dx, &dx);
    fe_mul(&s, &dy, &inv_dx);

    fe_sqr(&s2, &s);
    fe_sub(&tmp, &s2, &p->x);
    fe_sub(&x3, &tmp, &q->x);

    fe_sub(&x_minus_x3, &p->x, &x3);
    fe_mul(&tmp, &s, &x_minus_x3);
    fe_sub(&y3, &tmp, &p->y);

    r->x = x3; r->y = y3; r->infinity = 0;
}

// ---- Jacobian implementation ----
//
// JACOBIAN_NOINLINE (define via -DJACOBIAN_NOINLINE): forces these functions
// to be real function calls instead of being inlined into the scalar-mult
// loop. This exists specifically as a debugging/mitigation experiment — see
// the note on ec_scalar_mul below for the full story of why.
#if defined(JACOBIAN_NOINLINE)
    #define JAC_INLINE CU_NOINLINE inline
#else
    #define JAC_INLINE inline
#endif

CU_HOSTDEVICE CU_FORCEINLINE void ec_jac_set_infinity(ECPointJacobian *r) {
    u256_zero(&r->X); u256_zero(&r->Y); u256_zero(&r->Z);
}
CU_HOSTDEVICE CU_FORCEINLINE int ec_jac_is_infinity(const ECPointJacobian *p) {
    return u256_is_zero(&p->Z);
}
CU_HOSTDEVICE CU_FORCEINLINE void ec_jac_from_affine(ECPointJacobian *r, const ECPoint *p) {
    if (p->infinity) { ec_jac_set_infinity(r); return; }
    r->X = p->x; r->Y = p->y;
    u256_zero(&r->Z); r->Z.d[0] = 1; // Z = 1
}

// doubling, a=0 special case (dbl-2009-l formulas)
CU_HOSTDEVICE JAC_INLINE void ec_jac_double(ECPointJacobian *r, const ECPointJacobian *p) {
    if (ec_jac_is_infinity(p) || u256_is_zero(&p->Y)) { ec_jac_set_infinity(r); return; }

    u256 A, B, C, D, E, F, tmp1, tmp2, X3, Y3, Z3;
    fe_sqr(&A, &p->X);                          // A = X1^2
    fe_sqr(&B, &p->Y);                          // B = Y1^2
    fe_sqr(&C, &B);                             // C = B^2

    fe_add(&tmp1, &p->X, &B);                   // (X1+B)
    fe_sqr(&tmp2, &tmp1);                       // (X1+B)^2
    fe_sub(&tmp1, &tmp2, &A);                   // (X1+B)^2 - A
    fe_sub(&tmp2, &tmp1, &C);                   // (X1+B)^2 - A - C
    u256 two; u256_zero(&two); two.d[0] = 2;
    fe_mul(&D, &tmp2, &two);                    // D = 2*((X1+B)^2 - A - C)

    u256 three; u256_zero(&three); three.d[0] = 3;
    fe_mul(&E, &A, &three);                     // E = 3*A
    fe_sqr(&F, &E);                             // F = E^2

    u256 two_d; fe_mul(&two_d, &D, &two);       // 2*D
    fe_sub(&X3, &F, &two_d);                    // X3 = F - 2*D

    fe_sub(&tmp1, &D, &X3);                     // D - X3
    fe_mul(&tmp2, &E, &tmp1);                   // E*(D-X3)
    u256 eight_c, four; u256_zero(&four); four.d[0]=4;
    fe_mul(&tmp1, &C, &four);
    fe_mul(&eight_c, &tmp1, &two);              // 8*C
    fe_sub(&Y3, &tmp2, &eight_c);                // Y3 = E*(D-X3) - 8*C

    fe_mul(&tmp1, &p->Y, &p->Z);
    fe_mul(&Z3, &tmp1, &two);                    // Z3 = 2*Y1*Z1

    r->X = X3; r->Y = Y3; r->Z = Z3;
}

// mixed addition: Jacobian P1 + affine P2 -> Jacobian (madd-2007-bl formulas).
// Falls back to doubling when P1==P2, and to "infinity" when P1==-P2.
CU_HOSTDEVICE JAC_INLINE void ec_jac_madd(ECPointJacobian *r, const ECPointJacobian *p1, const ECPoint *p2) {
    if (ec_jac_is_infinity(p1)) { ec_jac_from_affine(r, p2); return; }
    if (p2->infinity) { *r = *p1; return; }

    u256 Z1Z1, U2, S2, H, HH, I, J, rr, V, tmp1, tmp2, X3, Y3, Z3;
    fe_sqr(&Z1Z1, &p1->Z);                       // Z1Z1 = Z1^2
    fe_mul(&U2, &p2->x, &Z1Z1);                  // U2 = x2*Z1Z1
    fe_mul(&tmp1, &p1->Z, &Z1Z1);
    fe_mul(&S2, &p2->y, &tmp1);                  // S2 = y2*Z1*Z1Z1

    fe_sub(&H, &U2, &p1->X);                     // H = U2 - X1
    u256 two; u256_zero(&two); two.d[0] = 2;
    fe_sub(&rr, &S2, &p1->Y);
    fe_mul(&rr, &rr, &two);                      // r = 2*(S2 - Y1)  [reuse rr]

    if (u256_is_zero(&H)) {
        if (u256_is_zero(&rr)) {
            ec_jac_double(r, p1); // P1 == P2
        } else {
            ec_jac_set_infinity(r); // P1 == -P2
        }
        return;
    }

    fe_sqr(&HH, &H);                             // HH = H^2
    u256 four; u256_zero(&four); four.d[0] = 4;
    fe_mul(&I, &HH, &four);                       // I = 4*HH
    fe_mul(&J, &H, &I);                           // J = H*I

    fe_mul(&V, &p1->X, &I);                       // V = X1*I

    fe_sqr(&tmp1, &rr);                           // r^2
    fe_sub(&tmp2, &tmp1, &J);                     // r^2 - J
    u256 two_v; fe_mul(&two_v, &V, &two);
    fe_sub(&X3, &tmp2, &two_v);                   // X3 = r^2 - J - 2*V

    fe_sub(&tmp1, &V, &X3);                       // V - X3
    fe_mul(&tmp2, &rr, &tmp1);                    // r*(V-X3)
    u256 two_y1_j, tmp3; fe_mul(&tmp3, &p1->Y, &J);
    fe_mul(&two_y1_j, &tmp3, &two);               // 2*Y1*J
    fe_sub(&Y3, &tmp2, &two_y1_j);                // Y3 = r*(V-X3) - 2*Y1*J

    fe_add(&tmp1, &p1->Z, &H);
    fe_sqr(&tmp2, &tmp1);
    fe_sub(&tmp1, &tmp2, &Z1Z1);
    fe_sub(&Z3, &tmp1, &HH);                      // Z3 = (Z1+H)^2 - Z1Z1 - HH

    r->X = X3; r->Y = Y3; r->Z = Z3;
}

CU_HOSTDEVICE JAC_INLINE void ec_jac_to_affine(ECPoint *r, const ECPointJacobian *p) {
    if (ec_jac_is_infinity(p)) { r->infinity = 1; return; }
    u256 zinv, zinv2, zinv3;
    fe_inv(&zinv, &p->Z);        // the ONE inversion for the whole scalar mult
    fe_sqr(&zinv2, &zinv);
    fe_mul(&zinv3, &zinv2, &zinv);
    fe_mul(&r->x, &p->X, &zinv2);
    fe_mul(&r->y, &p->Y, &zinv3);
    r->infinity = 0;
}

// r = k * point, via MSB-to-LSB double-and-add, affine coordinates.
// See ec_scalar_mul_jacobian below and secp256k1_pubkey's selection logic
// for the Jacobian alternative and the story of why both exist.
CU_HOSTDEVICE inline void ec_scalar_mul(ECPoint *r, const u256 *k, const ECPoint *point) {
    ECPoint result; result.infinity = 1;
    for (int limb = 7; limb >= 0; limb--) {
        for (int bit = 31; bit >= 0; bit--) {
            ECPoint doubled; ec_double(&doubled, &result);
            result = doubled;
            if ((k->d[limb] >> bit) & 1u) {
                ECPoint sum; ec_add(&sum, &result, point);
                result = sum;
            }
        }
    }
    *r = result;
}

// Jacobian-based scalar multiplication — much faster in principle (no
// modular inverse except once at the very end), but on real hardware it
// produced wrong results for the 2nd/3rd derivation call within a thread
// while the 1st was fine — same formulas, same code, only the call
// position differed. That pattern argues against the math being wrong
// and toward an nvcc-level issue on this deep a call chain. Selected via
// -DUSE_JACOBIAN_SCALAR_MUL (see Makefile's jacobian-* targets), each
// paired with a different mitigation to test: -O2, -O1, or -DJACOBIAN_NOINLINE
// (forces ec_jac_double/madd/to_affine to be real calls instead of being
// inlined into the hot loop, in case aggressive inlining of this many
// live 256-bit temporaries is what's triggering it).
CU_HOSTDEVICE inline void ec_scalar_mul_jacobian(ECPoint *r, const u256 *k, const ECPoint *point) {
    ECPointJacobian result; ec_jac_set_infinity(&result);
    for (int limb = 7; limb >= 0; limb--) {
        for (int bit = 31; bit >= 0; bit--) {
            ECPointJacobian doubled; ec_jac_double(&doubled, &result);
            result = doubled;
            if ((k->d[limb] >> bit) & 1u) {
                ECPointJacobian sum; ec_jac_madd(&sum, &result, point);
                result = sum;
            }
        }
    }
    ec_jac_to_affine(r, &result);
}

// Fixed-base windowed scalar multiplication by G, using the precomputed
// table in secp256k1_g_table.h (only included when this is enabled, since
// it's ~1.6MB of source and not needed otherwise). secp256k1_pubkey always
// multiplies the same fixed point G — that's what "convert a private key
// to a public key" means — so precomputing G's multiples ahead of time
// turns ~256 point doublings into 32 table lookups + point additions (one
// per 8-bit window of the 256-bit scalar), plus the same single final
// inversion every approach here needs. Selected via -DUSE_WINDOWED_G_MUL.
// Reuses JAC_INLINE (same -DJACOBIAN_NOINLINE toggle as the other Jacobian
// point functions) since this calls ec_jac_madd in a loop just like they do.
#if defined(USE_WINDOWED_G_MUL)
#include "secp256k1_g_table.h"

CU_HOSTDEVICE JAC_INLINE void ec_scalar_mul_windowed_g(ECPoint *r, const u256 *k) {
    ECPointJacobian result; ec_jac_set_infinity(&result);
#if defined(__CUDACC__)
    #pragma unroll 1
#endif
    for (int w = 0; w < WINDOWED_G_WINDOWS; w++) {
        int limb = w / 4;
        int byte_in_limb = w % 4;
        uint32_t digit = (k->d[limb] >> (8*byte_in_limb)) & 0xFFu;
        if (digit != 0) {
            ECPoint entry;
            entry.x = WINDOWED_G_TABLE_X[w][digit-1];
            entry.y = WINDOWED_G_TABLE_Y[w][digit-1];
            entry.infinity = 0;
            ECPointJacobian sum; ec_jac_madd(&sum, &result, &entry);
            result = sum;
        }
    }
    ec_jac_to_affine(r, &result);
}
#endif

// convenience: private key (256-bit) -> public key point, via k*G
CU_HOSTDEVICE inline void secp256k1_pubkey(ECPoint *pub, const u256 *privkey) {
#if defined(USE_WINDOWED_G_MUL)
    ec_scalar_mul_windowed_g(pub, privkey);
#elif defined(USE_JACOBIAN_SCALAR_MUL)
    ECPoint g; secp256k1_get_g(&g);
    ec_scalar_mul_jacobian(pub, privkey, &g);
#else
    ECPoint g; secp256k1_get_g(&g);
    ec_scalar_mul(pub, privkey, &g);
#endif
}
