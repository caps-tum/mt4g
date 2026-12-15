#include "benchmarks/benchmark.hpp"
#include "benchmarks/bandwidth/common/loadBatch.hpp"
#include "benchmarks/bandwidth/common/bandwidthSweep.hpp"
#include "utils/util.hpp"

#include <vector>
#include <map>
#include <numeric>
#include <optional>
#include <iostream>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <cmath>
#include <tuple>

static constexpr auto WARMUP_REPS = 512;


// Reads the array with all blocks, bypassing L1
template <uint32_t LoadsPerBatch>
__global__ void l2ReadBandwidthKernel(uint32_t* __restrict__ dst, const uint32v4* __restrict__ src, size_t n, size_t accesses)
{
    CHECK_LOADS_PER_BATCH(LoadsPerBatch, MAX_LOADS_PER_BATCH_MULTIPLE_BLOCKS);

    const GridPosition position(blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x, n);

    dst[threadIdx.x] = gridRead<LoadsPerBatch, true>(src, position, accesses); // prevent dead code elimination
}


// The kernel instance for a number of loads per batch
static auto l2ReadBandwidthKernelFor(uint32_t loadsPerBatch)
{
    switch (loadsPerBatch)
    {
        case 1:   return l2ReadBandwidthKernel<1>;
        case 2:   return l2ReadBandwidthKernel<2>;
        case 4:   return l2ReadBandwidthKernel<4>;
        case 8:   return l2ReadBandwidthKernel<8>;
        case 16:  return l2ReadBandwidthKernel<16>;
    }
    throw std::invalid_argument("Unsupported number of loads per batch: " + std::to_string(loadsPerBatch));
}


static std::tuple<double, double> l2ReadBandwidthLauncher(size_t arraySizeBytes, uint32_t numBlocks, uint32_t numThreads, uint32_t loadsPerBatch, size_t reps) 
{ 
    const size_t numElements = arraySizeBytes / sizeof(uint32v4);
    checkArrayFitsGridPosition(numElements);
    const size_t warmupAccesses = accessesPerThread(numElements, WARMUP_REPS, numBlocks, numThreads, loadsPerBatch);
    const size_t accesses = accessesPerThread(numElements, reps, numBlocks, numThreads, loadsPerBatch);

    // Initialize device Arrays
    // sizeof(uint32v4) = 16 bytes -> allows us to load 4 integers with one instruction -> probability 
    // of the bandwidth being limited by the memory bandwidth rather than compute is considerably higher
    uint32v4 *d_srcArr = util::allocateGPUMemory<uint32v4>(numElements);
    uint32_t *d_dstArr = util::allocateGPUMemory<uint32_t>(numThreads);

    // warm up L2
    l2ReadBandwidthKernelFor(loadsPerBatch)<<<numBlocks, numThreads>>>(d_dstArr, d_srcArr, numElements, warmupAccesses);
    util::hipCheck(hipGetLastError());
    
    // Use events to measure timings
    auto start = util::createHipEvent();
    auto end = util::createHipEvent();

    util::hipCheck(hipDeviceSynchronize());
    util::hipCheck(hipEventRecord(start));
    l2ReadBandwidthKernelFor(loadsPerBatch)<<<numBlocks, numThreads>>>(d_dstArr, d_srcArr, numElements, accesses);
    util::hipCheck(hipGetLastError());
    util::hipCheck(hipEventRecord(end));
    util::hipCheck(hipDeviceSynchronize());

    const double elapsedMs = util::getElapsedTimeMs(start, end);

    util::hipCheck(hipEventDestroy(start));
    util::hipCheck(hipEventDestroy(end));

    util::hipCheck(hipFree(d_srcArr));
    util::hipCheck(hipFree(d_dstArr));

    const double dataGiB = gridDataGiB(numBlocks, numThreads, accesses);
    double timeS = elapsedMs / MS_PER_SECOND;
    
    return {timeS, dataGiB / timeS};
}

namespace benchmark {
    CacheBandwidthResult measureL2ReadBandwidthSweep(size_t l2SizeBytes) 
    {
        util::hipDeviceReset();

        const size_t arraySizeBytes = alignedArraySize(l2SizeBytes * 0.8); // 80% of one L2, L1 is bypassed

        CacheBandwidthResult result(arraySizeBytes, 0);
        initMultiBlockGrid(result, MIN_REPS, MAX_REPS);

        const size_t numBlockSteps = result.blocksTested.size();
        const size_t numThreadSteps = result.threadsTested.size();
        const size_t numRepSteps = result.repsTested.size();

        // Lowest thread count worth measuring; used as an index into threadsTested.
        // Once a thread sweep terminates, this and lower counts are skipped for lower blocks.
        size_t lowestThreadIndex = 0;

        // Search block counts and thread counts from highest to lowest.
        for (size_t bi = numBlockSteps; bi-- > 0; )
        {
            const uint32_t numBlocks = result.blocksTested[bi];
            double maxBandwidthThisBlock = 0.0;

            for (size_t ti = numThreadSteps; ti-- > lowestThreadIndex; )
            {
                const uint32_t numThreads = result.threadsTested[ti];

                if (!gridFitsArray(numBlocks, numThreads, arraySizeBytes)) { continue; }

                double bestThisThread = 0.0;

                for (size_t ri = 0; ri < numRepSteps; ++ri)
                {
                    const size_t reps = result.repsTested[ri];

                    double bestThisCell = 0.0;

                    for (uint32_t loadsPerBatch = 1; loadsPerBatch <= MAX_LOADS_PER_BATCH_MULTIPLE_BLOCKS; loadsPerBatch *= 2)
                    {
                        if (!batchFits(arraySizeBytes / sizeof(uint32v4), reps, numBlocks, numThreads, loadsPerBatch)) { break; }

                        auto [timeS, bandwidth] = l2ReadBandwidthLauncher(arraySizeBytes, numBlocks, numThreads, loadsPerBatch, reps);

                        bestThisCell = std::max(bestThisCell, bandwidth);

                        if (bandwidth > result.measuredBandwidth)
                        {
                            result.measuredBandwidth = bandwidth;
                            result.time = timeS;
                            result.numThreads = numThreads;
                            result.numBlocks = numBlocks;
                            result.numReps = reps;
                            result.loadsPerBatch = loadsPerBatch;
                        }
                    }

                    result.bandwidth3D[bi][ti][ri] = bestThisCell;
                    bestThisThread = std::max(bestThisThread, bestThisCell);
                }

                // A >=25% drop from the best BW ends this thread sweep
                // and skips this and lower thread counts for remaining blocks.
                if (maxBandwidthThisBlock > 0.0 &&
                    bestThisThread <= BANDWIDTH_EARLY_TERMINATION_FACTOR * maxBandwidthThisBlock)
                {
                    lowestThreadIndex = ti + 1;
                    break;
                }

                maxBandwidthThisBlock = std::max(maxBandwidthThisBlock, bestThisThread);
            }
        }

        // Run the best configuration once more, for about FINAL_RUN_SECONDS, and report this run
        if (result.time > 0.0)
        {
            result.numReps *= static_cast<size_t>(std::ceil(FINAL_RUN_SECONDS / result.time));
            std::tie(result.time, result.measuredBandwidth) = l2ReadBandwidthLauncher(arraySizeBytes, result.numBlocks, result.numThreads, result.loadsPerBatch, result.numReps);
        }

        return result;
    }
}