#include "benchmarks/benchmark.hpp"
#include "benchmarks/bandwidth/common/loadBatch.hpp"
#include "benchmarks/bandwidth/common/bandwidthSweep.hpp"
#include "utils/util.hpp"

#include <vector>
#include <map>
#include <numeric>
#include <optional>
#include <algorithm>
#include <limits>
#include <cmath>
#include <tuple>

static constexpr auto WARMUP_REPS = 512;


// Writes the array with all blocks
__global__ void l2WriteBandwidthKernel(uint32v4* __restrict__ dst, size_t n, size_t accesses)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32v4 data = {tid, tid + 1, tid + 2, tid + 3};

    gridWrite<false>(dst, GridPosition(tid, gridDim.x * blockDim.x, n), accesses, data);
}

static std::tuple<double, double> l2WriteBandwidthLauncher(size_t arraySizeBytes, uint32_t numBlocks, uint32_t numThreads, size_t reps) 
{ 
    const size_t numElements = arraySizeBytes / sizeof(uint32v4);
    checkArrayFitsGridPosition(numElements);
    const size_t warmupAccesses = accessesPerThread(numElements, WARMUP_REPS, numBlocks, numThreads, 1);
    const size_t accesses = accessesPerThread(numElements, reps, numBlocks, numThreads, 1);

    uint32v4 *d_dstArr = util::allocateGPUMemory<uint32v4>(numElements);

    // warm up L2
    l2WriteBandwidthKernel<<<numBlocks, numThreads>>>(d_dstArr, numElements, warmupAccesses);
    util::hipCheck(hipGetLastError());
    
    // Use events to measure timings
    auto start = util::createHipEvent();
    auto end = util::createHipEvent();

    util::hipCheck(hipDeviceSynchronize());
    util::hipCheck(hipEventRecord(start));
    l2WriteBandwidthKernel<<<numBlocks, numThreads>>>(d_dstArr, numElements, accesses);
    util::hipCheck(hipGetLastError());
    util::hipCheck(hipEventRecord(end));
    util::hipCheck(hipDeviceSynchronize());

    const double elapsedMs = util::getElapsedTimeMs(start, end);

    util::hipCheck(hipEventDestroy(start));
    util::hipCheck(hipEventDestroy(end));
    util::hipCheck(hipFree(d_dstArr));
    
    const double dataGiB = gridDataGiB(numBlocks, numThreads, accesses);
    double timeS = elapsedMs / MS_PER_SECOND;
    
    return {timeS, dataGiB / timeS};
}

namespace benchmark {
    CacheBandwidthResult measureL2WriteBandwidthSweep(size_t l2SizeBytes) 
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

                    auto [timeS, bandwidth] = l2WriteBandwidthLauncher(arraySizeBytes, numBlocks, numThreads, reps);

                    result.bandwidth3D[bi][ti][ri] = bandwidth;
                    bestThisThread = std::max(bestThisThread, bandwidth);

                    if (bandwidth > result.measuredBandwidth)
                    {
                        result.measuredBandwidth = bandwidth;
                        result.time = timeS;
                        result.numThreads = numThreads;
                        result.numBlocks = numBlocks;
                        result.numReps = reps;
                    }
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
            std::tie(result.time, result.measuredBandwidth) = l2WriteBandwidthLauncher(arraySizeBytes, result.numBlocks, result.numThreads, result.numReps);
        }

        return result;
    }
}