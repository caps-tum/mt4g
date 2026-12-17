#pragma once

#include "benchmarks/base.hpp"
#include "config.hpp"
#include "typedef/vectorTypes.hpp"
#include "utils/util.hpp"

#include <cstdint>
#include <cstddef>

// Read bandwidth kernels issue a batch of N loads per thread and only then wait for them, so N loads are in flight.
// N is a template parameter of the kernels. The sweeps try N = 1, 2, 4, ... up to these limits, more than today's GPUs keep in flight, so the results show the plateau and leave headroom for future GPUs.
static constexpr uint32_t MAX_LOADS_PER_BATCH_SINGLE_BLOCK = 128;   // L1, shared memory, scalar L1, read-only, texture
static constexpr uint32_t MAX_LOADS_PER_BATCH_MULTIPLE_BLOCKS = 16; // L2, L3, main memory

#define CHECK_LOADS_PER_BATCH(N, MAX) \
    static_assert((N) <= (MAX) && ((N) & ((N) - 1)) == 0, "loads per batch must be a power of two up to " #MAX)

// Single block: load k of a batch reads k * 128 bytes after the first one, so the loads hit different cache lines (on AMD this repeats after 32 loads, as the offset field of the load instruction has 12 bits). Arrays get this padding.
static constexpr size_t BATCH_STRIDE_BYTES = 128;
static constexpr size_t BATCH_PADDING_BYTES = MAX_LOADS_PER_BATCH_SINGLE_BLOCK * BATCH_STRIDE_BYTES;

// Shared memory: load k reads k * 128 bytes further on AMD (also repeating after 32 loads) and k * 16 bytes on NVIDIA, without bank conflicts on either
static constexpr uint32_t SHARED_BATCH_PADDING_BYTES = 4096;


#ifdef __HIP_PLATFORM_AMD__
// AMD batches are inline asm: ONE asm statement with the N loads followed by one s_waitcnt.
// All loads write the same registers (the data is not used), and these registers are listed as clobbers.
// As the wait is inside the same asm, the compiler never uses them while a load can still write them.
// The asm text has to be a string literal, so the macros below write the N loads out.

// INSTR is the load instruction up to its offset; it is repeated with the byte offsets 0, 128, 256, ... (single block: one address, the loads differ in the offset)
// e.g. AMD_OFFSETS_2("ds_read_b128 v[20:23], %0 offset:") = "ds_read_b128 v[20:23], %0 offset:0\n\t" "ds_read_b128 v[20:23], %0 offset:128\n\t"
#define AMD_OFFSETS_1(INSTR)   INSTR "0\n\t"
#define AMD_OFFSETS_2(INSTR)   AMD_OFFSETS_1(INSTR) INSTR "128\n\t"
#define AMD_OFFSETS_4(INSTR)   AMD_OFFSETS_2(INSTR) INSTR "256\n\t" INSTR "384\n\t"
#define AMD_OFFSETS_8(INSTR)   AMD_OFFSETS_4(INSTR) INSTR "512\n\t" INSTR "640\n\t" INSTR "768\n\t" INSTR "896\n\t"
#define AMD_OFFSETS_16(INSTR)  AMD_OFFSETS_8(INSTR) INSTR "1024\n\t" INSTR "1152\n\t" INSTR "1280\n\t" INSTR "1408\n\t" INSTR "1536\n\t" INSTR "1664\n\t" INSTR "1792\n\t" INSTR "1920\n\t"
#define AMD_OFFSETS_32(INSTR)  AMD_OFFSETS_16(INSTR) INSTR "2048\n\t" INSTR "2176\n\t" INSTR "2304\n\t" INSTR "2432\n\t" INSTR "2560\n\t" INSTR "2688\n\t" INSTR "2816\n\t" INSTR "2944\n\t" INSTR "3072\n\t" INSTR "3200\n\t" INSTR "3328\n\t" INSTR "3456\n\t" INSTR "3584\n\t" INSTR "3712\n\t" INSTR "3840\n\t" INSTR "3968\n\t"
#define AMD_OFFSETS_64(INSTR)  AMD_OFFSETS_32(INSTR) AMD_OFFSETS_32(INSTR)
#define AMD_OFFSETS_128(INSTR) AMD_OFFSETS_64(INSTR) AMD_OFFSETS_64(INSTR)

// asm with N loads INSTR from address (operand %0), then WAIT; the clobbers are the registers the loads write
#define AMD_SINGLE_BLOCK_BATCH(N, INSTR, WAIT, address, ...) \
    if constexpr ((N) == 1)   { asm volatile (AMD_OFFSETS_1(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 2)   { asm volatile (AMD_OFFSETS_2(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 4)   { asm volatile (AMD_OFFSETS_4(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 8)   { asm volatile (AMD_OFFSETS_8(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 16)  { asm volatile (AMD_OFFSETS_16(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 32)  { asm volatile (AMD_OFFSETS_32(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 64)  { asm volatile (AMD_OFFSETS_64(INSTR) WAIT : : address : "memory", __VA_ARGS__); } \
    if constexpr ((N) == 128) { asm volatile (AMD_OFFSETS_128(INSTR) WAIT : : address : "memory", __VA_ARGS__); }

// Multiple blocks: load k reads from its own address a[k] (operand %k)
#define AMD_GRID_LOAD(k, CACHE) "flat_load_dwordx4 v[20:23], %" #k " " CACHE "\n\t"

#define AMD_GRID_LOADS_1(CACHE)  AMD_GRID_LOAD(0, CACHE)
#define AMD_GRID_LOADS_2(CACHE)  AMD_GRID_LOADS_1(CACHE) AMD_GRID_LOAD(1, CACHE)
#define AMD_GRID_LOADS_4(CACHE)  AMD_GRID_LOADS_2(CACHE) AMD_GRID_LOAD(2, CACHE) AMD_GRID_LOAD(3, CACHE)
#define AMD_GRID_LOADS_8(CACHE)  AMD_GRID_LOADS_4(CACHE) AMD_GRID_LOAD(4, CACHE) AMD_GRID_LOAD(5, CACHE) AMD_GRID_LOAD(6, CACHE) AMD_GRID_LOAD(7, CACHE)
#define AMD_GRID_LOADS_16(CACHE) AMD_GRID_LOADS_8(CACHE) AMD_GRID_LOAD(8, CACHE) AMD_GRID_LOAD(9, CACHE) AMD_GRID_LOAD(10, CACHE) AMD_GRID_LOAD(11, CACHE) AMD_GRID_LOAD(12, CACHE) AMD_GRID_LOAD(13, CACHE) AMD_GRID_LOAD(14, CACHE) AMD_GRID_LOAD(15, CACHE)

#define AMD_GRID_ADDRESSES_1(a)  "v"(a[0])
#define AMD_GRID_ADDRESSES_2(a)  AMD_GRID_ADDRESSES_1(a), "v"(a[1])
#define AMD_GRID_ADDRESSES_4(a)  AMD_GRID_ADDRESSES_2(a), "v"(a[2]), "v"(a[3])
#define AMD_GRID_ADDRESSES_8(a)  AMD_GRID_ADDRESSES_4(a), "v"(a[4]), "v"(a[5]), "v"(a[6]), "v"(a[7])
#define AMD_GRID_ADDRESSES_16(a) AMD_GRID_ADDRESSES_8(a), "v"(a[8]), "v"(a[9]), "v"(a[10]), "v"(a[11]), "v"(a[12]), "v"(a[13]), "v"(a[14]), "v"(a[15])

// asm with N loads from the addresses a[0], a[1], ..., then the wait; CACHE is the cache policy of the loads
#define AMD_GRID_BATCH(N, CACHE, a) \
    if constexpr ((N) == 1)  { asm volatile (AMD_GRID_LOADS_1(CACHE) "s_waitcnt vmcnt(0)\n\t" : : AMD_GRID_ADDRESSES_1(a) : "memory", "v20", "v21", "v22", "v23"); } \
    if constexpr ((N) == 2)  { asm volatile (AMD_GRID_LOADS_2(CACHE) "s_waitcnt vmcnt(0)\n\t" : : AMD_GRID_ADDRESSES_2(a) : "memory", "v20", "v21", "v22", "v23"); } \
    if constexpr ((N) == 4)  { asm volatile (AMD_GRID_LOADS_4(CACHE) "s_waitcnt vmcnt(0)\n\t" : : AMD_GRID_ADDRESSES_4(a) : "memory", "v20", "v21", "v22", "v23"); } \
    if constexpr ((N) == 8)  { asm volatile (AMD_GRID_LOADS_8(CACHE) "s_waitcnt vmcnt(0)\n\t" : : AMD_GRID_ADDRESSES_8(a) : "memory", "v20", "v21", "v22", "v23"); } \
    if constexpr ((N) == 16) { asm volatile (AMD_GRID_LOADS_16(CACHE) "s_waitcnt vmcnt(0)\n\t" : : AMD_GRID_ADDRESSES_16(a) : "memory", "v20", "v21", "v22", "v23"); }
#endif


// Shared memory batch. AMD: address is the byte address in the LDS. NVIDIA: address is in the shared state space (cvta.to.shared); all four words are used and all addresses differ, otherwise the compiler narrows or merges the loads.
#ifdef __HIP_PLATFORM_AMD__
template <uint32_t LoadsPerBatch>
__device__ __forceinline__ void amdSharedLoadBatch(uint32_t address)
{
    AMD_SINGLE_BLOCK_BATCH(LoadsPerBatch, "ds_read_b128 v[20:23], %0 offset:", "s_waitcnt lgkmcnt(0)\n\t", "v"(address), "v20", "v21", "v22", "v23")
}
#endif

#ifdef __HIP_PLATFORM_NVIDIA__
template <uint32_t LoadsPerBatch>
__device__ __forceinline__ uint32_t nvidiaSharedLoadBatch(uint64_t address)
{
    uint32_t dummy = 0;

    // Writes out the N loads one after another, with no loop counter or branch between them (without it, the compiler keeps a loop of 16 loads per iteration for N = 128)
    #pragma unroll
    for (uint32_t k = 0; k < LoadsPerBatch; ++k)
    {
        uint32_t x, y, z, w;
        asm volatile ("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(address + k * 16) : "memory");
        dummy ^= x ^ y ^ z ^ w;
    }

    return dummy;
}
#endif


// Multiple blocks: load k of a batch reads a[k], the k-th next element of this thread (see gridRead).
// (With the single-block layout, neighbouring threads would load the same lines within a batch, from a closer cache.)
// BypassL1 reads past L1 for the L2 benchmark: GLC bit on AMD, ld.global.cg on NVIDIA.
#ifdef __HIP_PLATFORM_AMD__
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ void amdGridLoadBatch(const uint32v4 **a)
{
    if constexpr (BypassL1) { AMD_GRID_BATCH(LoadsPerBatch, GLC, a) }
    else                    { AMD_GRID_BATCH(LoadsPerBatch, "", a) }
}
#endif

#ifdef __HIP_PLATFORM_NVIDIA__
// All four words are used, otherwise the compiler narrows the loads
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ uint32_t nvidiaGridLoadBatch(const uint32v4 **a)
{
    uint32_t dummy = 0;

    // Writes out the N loads one after another, with no loop counter or branch between them (the compiler does this alone up to N = 64, the pragma makes it certain)
    #pragma unroll
    for (uint32_t k = 0; k < LoadsPerBatch; ++k)
    {
        uint32_t x, y, z, w;
        if constexpr (BypassL1)
        {
            asm volatile ("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(a[k]) : "memory");
        }
        else
        {
            asm volatile ("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(a[k]) : "memory");
        }
        dummy ^= x ^ y ^ z ^ w;
    }

    return dummy;
}
#endif

// Reads `accesses` elements with this thread's share of the grid-stride loop: batches of N loads, then single loads for the rest.
// After the end of the array, i continues at its beginning, so batches continue into the next rep instead of ending with each pass.
// On NVIDIA, i goes back to this thread's first element instead, so that no two threads read the same element: NVIDIA merges reads
// of the same sector by different SMs before L2. When i continues at the beginning of the array, warps catch up with each other and
// read the same sectors together; on GH200 up to 31 % of the reads then did not reach L2, and L2 read varied from 9.3k to 11.9k GiB/s.
// AMD does not merge (MI300A: every read reaches L2), and going back to the first element would hurt there (MI300A: L2 read 7 % slower,
// L3 read mostly from L1).
// TODO: one order for both vendors in which warps never read the same sectors together but still go through the whole array,
// e.g. the own step per wave of the L3 benchmarks (see ownStep). Going back to the first element may be a few % slower than what
// L2 can deliver (GH200: 8.6k GiB/s, while L2 served up to 9.0k GiB/s when i continued at the beginning of the array).
// step is the grid stride; in the L3 benchmarks every wave has its own step (see ownStep).
// 32-bit indices: with size_t, the wrap-around made L2 read 12 % slower on MI210
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ uint32_t gridRead(const uint32v4 *src, uint32_t first, uint32_t n, uint32_t step, size_t accesses)
{
    uint32_t dummy = 0;
    uint32_t i = first;
    size_t done = 0;

    for (; done + LoadsPerBatch <= accesses; done += LoadsPerBatch)
    {
        const uint32v4 *a[LoadsPerBatch];

        #pragma unroll
        for (uint32_t k = 0; k < LoadsPerBatch; ++k)
        {
            a[k] = src + i;
            i += step;

            #ifdef __HIP_PLATFORM_AMD__
            if (i >= n) { i -= n; }
            #endif

            #ifdef __HIP_PLATFORM_NVIDIA__
            if (i >= n) { i = first; }
            #endif
        }

        #ifdef __HIP_PLATFORM_AMD__
        amdGridLoadBatch<LoadsPerBatch, BypassL1>(a);
        #endif

        #ifdef __HIP_PLATFORM_NVIDIA__
        dummy ^= nvidiaGridLoadBatch<LoadsPerBatch, BypassL1>(a);
        #endif
    }

    for (; done < accesses; ++done)
    {
        const uint32v4 *a[1] = {src + i};
        i += step;

        #ifdef __HIP_PLATFORM_AMD__
        if (i >= n) { i -= n; }
        #endif

        #ifdef __HIP_PLATFORM_NVIDIA__
        if (i >= n) { i = first; }
        #endif

        #ifdef __HIP_PLATFORM_AMD__
        amdGridLoadBatch<1, BypassL1>(a);
        #endif

        #ifdef __HIP_PLATFORM_NVIDIA__
        dummy ^= nvidiaGridLoadBatch<1, BypassL1>(a);
        #endif
    }

    return dummy;
}

// L3 benchmarks: every wave gets its own step. With the same step for all waves, a wave that reaches the elements of another
// wave follows it for the whole run, and L2 serves its reads (up to 50 % of the reads on MI300A). In lines of one wave (64 elements),
// wave w of N waves reads line (i * (N + 2 * w) + w) % numLines in iteration i. Two waves that meet are 2 * (v - w) lines apart in
// the next iteration, so they never follow each other. The step is odd and numLines a power of two, so a wave reads every line.
__device__ __forceinline__ size_t ownStep(size_t thread, size_t gridStride)
{
    return ((gridStride / 64 + 2 * (thread / 64)) | 1) * 64;
}
