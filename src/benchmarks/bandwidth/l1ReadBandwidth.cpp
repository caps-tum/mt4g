#include "benchmarks/benchmark.hpp"
#include "benchmarks/bandwidth/common/loadBatch.hpp"
#include "benchmarks/bandwidth/common/bandwidthSweep.hpp"
#include "utils/util.hpp"

#include <vector>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>

static constexpr auto WARMUP_REPS = 128;
static_assert(MIN_REPS % MAX_LOADS_PER_BATCH_SINGLE_BLOCK == 0 && WARMUP_REPS % MAX_LOADS_PER_BATCH_SINGLE_BLOCK == 0, "loads per batch must divide the repetitions");


#ifdef __HIP_PLATFORM_AMD__
// All loads write v20-v23 (the data is not used)
template <uint32_t LoadsPerBatch>
__device__ __forceinline__ void amdL1LoadBatch(const uint32v4 *src)
{
    AMD_SINGLE_BLOCK_BATCH(LoadsPerBatch, "flat_load_dwordx4 v[20:23], %0 offset:", "s_waitcnt vmcnt(0)\n\t", "v"(src), "v20", "v21", "v22", "v23")
}
#endif


#ifdef __HIP_PLATFORM_NVIDIA__
// The loads of a batch do not depend on each other, so they overlap; the hardware waits only when the XOR uses a result.
// All four words are used and all addresses differ, otherwise the compiler narrows or merges the loads.
template <uint32_t LoadsPerBatch>
__device__ __forceinline__ uint32_t nvidiaL1LoadBatch(const uint32v4 *src)
{
    uint32_t dummy = 0;

    // Writes out the N loads one after another, with no loop counter or branch between them (without it, the compiler keeps a loop of 16 loads per iteration for N = 128)
    #pragma unroll
    for (uint32_t k = 0; k < LoadsPerBatch; ++k)
    {
        uint32v4 loaded;
        asm volatile (
            "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z), "=r"(loaded.w)
            : "l"(src + k * (BATCH_STRIDE_BYTES / sizeof(uint32v4)))
            : "memory"
        );
        dummy ^= loaded.x ^ loaded.y ^ loaded.z ^ loaded.w;
    }

    return dummy;
}
#endif


template <uint32_t LoadsPerBatch>
__global__ void l1ReadBandwidthKernel(uint32_t* __restrict__ dst, const uint32v4* __restrict__ src, uint64_t* __restrict__ timingResult, size_t numElements, size_t reps)
{
    CHECK_LOADS_PER_BATCH(LoadsPerBatch, MAX_LOADS_PER_BATCH_SINGLE_BLOCK);
    const uint32_t blockStride = blockDim.x; // read once, on AMD the "memory" clobber of the asm would reload it in every iteration

    uint32_t dummy = 0;
    uint64_t start = 0;

    __syncthreads();
    if (threadIdx.x == 0) { start = __globaltimer(); }
    __syncthreads();

    for (size_t rep = 0; rep < reps; rep += LoadsPerBatch)
    {
        for (size_t i = threadIdx.x; i < numElements; i += blockStride)
        {
            #ifdef __HIP_PLATFORM_AMD__
            amdL1LoadBatch<LoadsPerBatch>(src + i);
            #endif

            #ifdef __HIP_PLATFORM_NVIDIA__
            dummy ^= nvidiaL1LoadBatch<LoadsPerBatch>(src + i);
            #endif
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) { *timingResult = __globaltimer() - start; }

    dst[threadIdx.x] = dummy; // prevent dead code elimination
}


// The kernel instance for a number of loads per batch
static auto l1ReadBandwidthKernelFor(uint32_t loadsPerBatch)
{
    switch (loadsPerBatch)
    {
        case 1:    return l1ReadBandwidthKernel<1>;
        case 2:    return l1ReadBandwidthKernel<2>;
        case 4:    return l1ReadBandwidthKernel<4>;
        case 8:    return l1ReadBandwidthKernel<8>;
        case 16:   return l1ReadBandwidthKernel<16>;
        case 32:   return l1ReadBandwidthKernel<32>;
        case 64:   return l1ReadBandwidthKernel<64>;
        case 128:  return l1ReadBandwidthKernel<128>;
    }
    throw std::invalid_argument("Unsupported number of loads per batch: " + std::to_string(loadsPerBatch));
}


// One block, timed inside the kernel with the constant-rate timer, so the launch overhead is not measured
static std::tuple<double, double> l1ReadBandwidthLauncher(size_t arraySizeBytes, uint32_t numThreads, uint32_t loadsPerBatch, size_t reps, hipStream_t stream)
{
    const size_t numElements = arraySizeBytes / sizeof(uint32v4);

    uint32v4 *d_srcArr = util::allocateGPUMemory<uint32v4>((arraySizeBytes + BATCH_PADDING_BYTES) / sizeof(uint32v4));
    uint32_t *d_dstArr = util::allocateGPUMemory<uint32_t>(numThreads);
    uint64_t *d_timingResult = util::allocateGPUMemory<uint64_t>(1);

    double timeS = 0.0;

    // warm up; a block size that needs more registers than available does not launch
    l1ReadBandwidthKernelFor(loadsPerBatch)<<<1, numThreads, 0, stream>>>(d_dstArr, d_srcArr, d_timingResult, numElements, WARMUP_REPS);
    const hipError_t launchError = hipGetLastError();

    if (launchError != hipErrorLaunchOutOfResources)
    {
        util::hipCheck(launchError);

        l1ReadBandwidthKernelFor(loadsPerBatch)<<<1, numThreads, 0, stream>>>(d_dstArr, d_srcArr, d_timingResult, numElements, reps);
        util::hipCheck(hipGetLastError());
        util::hipCheck(hipStreamSynchronize(stream));
        timeS = globalTimerSeconds(d_timingResult);
    }

    util::hipCheck(hipFree(d_srcArr));
    util::hipCheck(hipFree(d_dstArr));
    util::hipCheck(hipFree(d_timingResult));

    const double dataGiB = (double) arraySizeBytes * reps / (1 * GiB);

    return {timeS, timeS > 0.0 ? dataGiB / timeS : 0.0};
}


namespace benchmark 
{
    CacheBandwidthResult measureL1ReadBandwidthSweep(size_t arraySizeBytes) 
    {
        // A single block, pinned to CU 0 on AMD
        hipStream_t stream = util::createStreamForCU(0);

        uint32_t minNumThreads = util::getWarpSize();
        uint32_t maxNumThreads = util::getMaxThreadsPerBlock();
        size_t minReps = MIN_REPS;
        size_t maxReps = MAX_REPS;

        CacheBandwidthResult result(arraySizeBytes, 1);

        for (uint32_t numThreads = minNumThreads; numThreads <= maxNumThreads; numThreads *= 2)
        {
            std::vector<double> bandwidthResults;

            result.threadsTested.push_back(numThreads);

            for (size_t reps = minReps; reps <= maxReps; reps *= 2)
            {
                if (numThreads == minNumThreads)
                {
                    result.repsTested.push_back(reps);
                }

                double bestBandwidth = 0.0;

                for (uint32_t loadsPerBatch = 1; loadsPerBatch <= MAX_LOADS_PER_BATCH_SINGLE_BLOCK; loadsPerBatch *= 2)
                {
                    auto [timeS, bandwidth] = l1ReadBandwidthLauncher(arraySizeBytes, numThreads, loadsPerBatch, reps, stream);

                    bestBandwidth = std::max(bestBandwidth, bandwidth);

                    if (bandwidth > result.measuredBandwidth)
                    {
                        result.measuredBandwidth = bandwidth;
                        result.time = timeS;
                        result.numThreads = numThreads;
                        result.numReps = reps;
                        result.loadsPerBatch = loadsPerBatch;
                    }
                }

                bandwidthResults.push_back(bestBandwidth);
            }

            result.bandwidthGridGiBs.push_back(bandwidthResults);
        }

        // Run the best configuration again for about FINAL_RUN_SECONDS and report that run
        if (result.time > 0.0)
        {
            result.numReps *= static_cast<size_t>(std::ceil(FINAL_RUN_SECONDS / result.time));
            auto [timeS, bandwidth] = l1ReadBandwidthLauncher(arraySizeBytes, result.numThreads, result.loadsPerBatch, result.numReps, stream);
            result.time = timeS;
            result.measuredBandwidth = bandwidth;
        }

        util::hipCheck(hipStreamDestroy(stream));

        return result;
    }
}
