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


// Multiple blocks: the whole grid moves through the array side by side. Each thread starts at its own element and then always moves on by the
// same step, wrapping around at the end of the array. All accesses are one endless sequence, not separate passes, so a batch can continue
// across the end of the array, and the next address costs one addition and one comparison. (A new start address per pass needs a modulo, and
// batches end with the pass. With many CUs and a small L2, a thread has only about one load per pass, so batches would never fill.)
// BypassL1 reads past L1 for the L2 benchmark: GLC bit on AMD, ld.global.cg on NVIDIA.
#ifdef __HIP_PLATFORM_AMD__
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ void amdGridLoadBatch(const uint32v4 *const (&a)[LoadsPerBatch])
{
    if constexpr (BypassL1) { AMD_GRID_BATCH(LoadsPerBatch, GLC, a) }
    else                    { AMD_GRID_BATCH(LoadsPerBatch, "", a) }
}
#endif

#ifdef __HIP_PLATFORM_NVIDIA__
// All four words are used, otherwise the compiler narrows the loads
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ uint32_t nvidiaGridLoadBatch(const uint32v4 *const (&a)[LoadsPerBatch])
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

// Position of a thread in the grid sequence; n (elements in the array) must be at most 2^31 (checkArrayFitsGridPosition)
struct GridPosition
{
    uint32_t i, step, n;

    __device__ __forceinline__ GridPosition(uint32_t thread, uint32_t step, size_t n) : i(thread % static_cast<uint32_t>(n)), step(step % static_cast<uint32_t>(n)), n(static_cast<uint32_t>(n)) {}

    // Returns the current element and moves on by the step
    __device__ __forceinline__ uint32_t next()
    {
        const uint32_t current = i;
        i += step;
        if (i >= n) { i -= n; }
        return current;
    }
};

// Step for the L3 benchmarks: every warp/wave has its own. Counted in lines of 1 KiB (64 threads * 16 bytes), wave w of N waves accesses
//
//     line(w, i) = (i * (N + 2*w) + w) % num_lines        in iteration i
//
// L3 can only be reached through L2, and none of the cache flags tested on MI300A (sc0, sc1, nt) changed that. So the access order has to
// make sure that a line has left L2 before it is accessed again.
//
// Why the common step N of the other benchmarks does not work here, line(w, i) = (i * N + w) % num_lines:
// Some wave v accesses in iteration i + k the line that w accesses in iteration i. As both move on by the same N, this holds for EVERY i:
// v follows w for the whole run. The waves are not synchronized. Once v is about k iterations ahead of w, both access the same lines at about
// the same time, and L2 serves the second access, again and again. Constants (i*N + b + c) or factors (i*N + c*b) only change which wave is
// followed. On MI300A, up to 50 % of the reads hit L2, and the sweep reports the configuration with the most hits as the L3 bandwidth.
//
// Why the own step works:
// - The steps of two waves differ by 2*(v - w) lines. If they access the same line once, their next lines are 2*(v - w) apart: waves meet, but
//   never follow each other, no matter how far they drift apart. A line is in L2 only by chance, with a probability of about
//   L2 size / array size (MI300A: 4 MiB / 64 MiB = 6 %, confirmed with hardware counters for all blocks x threads x loads per batch).
// - "| 1" makes the step odd, and num_lines is a power of two (see powerOfTwoArraySize). They have no common divisor, so a wave accesses
//   every line of the array before it repeats one.
// - In one iteration, neighbouring waves are 2*i + 1 lines apart. This is odd as well, so up to num_lines waves access different lines.
__device__ __forceinline__ uint32_t ownStep(uint32_t thread, uint32_t gridThreads)
{
    constexpr uint32_t LINE = 64; // elements
    return ((gridThreads / LINE + 2 * (thread / LINE)) | 1u) * LINE;
}

// This thread's share of the reads: batches of N loads
template <uint32_t LoadsPerBatch, bool BypassL1>
__device__ __forceinline__ uint32_t gridRead(const uint32v4 *src, GridPosition position, size_t accesses)
{
    uint32_t dummy = 0;

    for (size_t done = 0; done < accesses; done += LoadsPerBatch)
    {
        const uint32v4 *a[LoadsPerBatch];

        #pragma unroll
        for (uint32_t k = 0; k < LoadsPerBatch; ++k) { a[k] = src + position.next(); }

        #ifdef __HIP_PLATFORM_AMD__
        amdGridLoadBatch<LoadsPerBatch, BypassL1>(a);
        #endif

        #ifdef __HIP_PLATFORM_NVIDIA__
        dummy ^= nvidiaGridLoadBatch<LoadsPerBatch, BypassL1>(a);
        #endif
    }

    return dummy;
}

// This thread's share of the writes. WriteThrough only has an effect on NVIDIA (st.global.wt, used for main memory).
template <bool WriteThrough>
__device__ __forceinline__ void gridWrite(uint32v4 *dst, GridPosition position, size_t accesses, const uint32v4 &data)
{
    for (size_t done = 0; done < accesses; ++done)
    {
        uint32v4 *address = dst + position.next();

        #ifdef __HIP_PLATFORM_AMD__
        __asm__ volatile ("flat_store_dwordx4 %0, %1\n\t" : : "v"(address), "v"(data) : "memory");
        #endif

        #ifdef __HIP_PLATFORM_NVIDIA__
        if constexpr (WriteThrough) { __asm__ volatile ("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};\n\t" : : "l"(address), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w) : "memory"); }
        else                        { __asm__ volatile ("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n\t" : : "l"(address), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w) : "memory"); }
        #endif
    }
}
