// cuda_compat.h
//
// Every crypto primitive in this project is written ONCE, tagged with these
// macros, and compiles two ways:
//
//   1) g++  -> ordinary CPU functions. Used to unit-test the math against
//              known BIP-39/BIP-32/secp256k1 test vectors, fast, with gdb/asan.
//   2) nvcc -> real __device__ functions that run on the GPU, one per thread.
//
// This is the standard way to develop CUDA numerical/crypto code without
// needing a GPU on hand for every edit-compile-test cycle: get the algorithm
// right on the CPU first, then compile the *same source* for the device.
#pragma once

#if defined(__CUDACC__)
    #define CU_HOST __host__
    #define CU_DEVICE __device__
    #define CU_HOSTDEVICE __host__ __device__
    #define CU_GLOBAL __global__
    #define CU_FORCEINLINE __forceinline__
    #define CU_NOINLINE __noinline__
    // IMPORTANT: __CUDACC__ is defined for BOTH compilation passes nvcc makes
    // of a __host__ __device__ function (once targeting the host, once
    // targeting the device) — it does not by itself mean "we're compiling
    // device code right now." __CUDA_ARCH__ is the one that's only defined
    // during the device-targeting pass. Lookup tables tagged CU_CONSTANT need
    // to be __constant__ (fast, correct) when the device reads them, but
    // __constant__ memory literally cannot be read from host code — so if
    // this macro mapped to __constant__ unconditionally on __CUDACC__, the
    // *host* compilation pass of any function reading such a table would
    // silently get wrong/empty data. Every dual-compiled function needs its
    // own correct storage class per pass, hence the __CUDA_ARCH__ check here.
    // CU_DEVICE_ARRAY is the same idea but for data too large for __constant__
    // memory's tight 64KB total budget (e.g. the windowed-scalar-mult
    // precomputed point table in secp256k1_g_table.h, ~512KB) — __device__
    // global memory has no such limit, but has the identical
    // unreadable-from-host problem, so it needs the same conditional.
    #if defined(__CUDA_ARCH__)
        #define CU_CONSTANT __constant__
        #define CU_DEVICE_ARRAY __device__
    #else
        #define CU_CONSTANT
        #define CU_DEVICE_ARRAY
    #endif
#else
    #define CU_HOST
    #define CU_DEVICE
    #define CU_HOSTDEVICE
    #define CU_GLOBAL
    #define CU_CONSTANT
    #define CU_DEVICE_ARRAY
    #define CU_FORCEINLINE inline
    #define CU_NOINLINE
#endif

#include <stdint.h>
#include <stddef.h>
