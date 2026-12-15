#include "benchmarks/benchmark.hpp"
#include "benchmarks/bandwidth/common/loadBatch.hpp"
#include "benchmarks/bandwidth/common/bandwidthSweep.hpp"
#include "utils/util.hpp"

#include <vector>
#include <map>
#include <numeric>
#include <optional>
#include <tuple>
#include <limits>

static constexpr auto SIZE_DOWN = DEFAULT_SIZE_DOWN_FACTOR;// Factor
static constexpr auto WARMUP_REPS = 4;// warmup passes for the sweep (large working set)

// Mirrors the L2 bandwidth sweep: writes a working set that is much larger than
// the last level cache `reps` times so the traffic reaches main memory, while
// varying the block and thread count.
__global__ void mainMemoryWriteBandwidthSweepKernel(uint32v4* __restrict__ dst, size_t n, size_t accesses)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32v4 data = {tid, tid + 1, tid + 2, tid + 3};

    gridWrite<true>(dst, GridPosition(tid, gridDim.x * blockDim.x, n), accesses, data);
}

static std::tuple<double, double> mainMemoryWriteBandwidthSweepLauncher(size_t arraySizeBytes, uint32_t numBlocks, uint32_t numThreads, size_t reps, util::AllocatorType allocType) {
    const size_t numElements = arraySizeBytes / sizeof(uint32v4);
    checkArrayFitsGridPosition(numElements);
    const size_t warmupAccesses = accessesPerThread(numElements, WARMUP_REPS, numBlocks, numThreads, 1);
    const size_t accesses = accessesPerThread(numElements, reps, numBlocks, numThreads, 1);

    uint32v4* d_dstArr = util::allocateMemory<uint32v4>(numElements, allocType);

    mainMemoryWriteBandwidthSweepKernel<<<numBlocks, numThreads>>>(d_dstArr, numElements, warmupAccesses);
    util::hipCheck(hipGetLastError());

    auto start = util::createHipEvent();
    auto end = util::createHipEvent();

    util::hipCheck(hipDeviceSynchronize());
    util::hipCheck(hipEventRecord(start));
    mainMemoryWriteBandwidthSweepKernel<<<numBlocks, numThreads>>>(d_dstArr, numElements, accesses);
    util::hipCheck(hipGetLastError());
    util::hipCheck(hipEventRecord(end));
    util::hipCheck(hipDeviceSynchronize());

    const double elapsedMs = util::getElapsedTimeMs(start, end);

    util::hipCheck(hipEventDestroy(start));
    util::hipCheck(hipEventDestroy(end));
    util::freeMemory(d_dstArr, allocType);

    const double dataGiB = gridDataGiB(numBlocks, numThreads, accesses);
    const double timeS = elapsedMs / MS_PER_SECOND;

    return {timeS, dataGiB / timeS};
}

namespace benchmark {
    CacheBandwidthResult measureMainMemoryWriteBandwidthSweep(size_t mainMemorySizeBytes, util::AllocatorType allocType) {
        util::hipDeviceReset();

        // Main memory bandwidth must be measured with a SINGLE streaming pass over a
        // working set larger than the last level cache. Re-writing a bounded array
        // (the cache-benchmark MIN_REPS/MAX_REPS model) is absorbed by L2 and grossly
        // over-reports bandwidth, so main memory uses one pass over up to 1 GiB.
        size_t arraySizeBytes = util::min(mainMemorySizeBytes / SIZE_DOWN, 1 * GiB);

        CacheBandwidthResult result(arraySizeBytes, 0);
        initMultiBlockGrid(result, 1, 1); // single streaming pass (see note above)

        const size_t numBlockSteps = result.blocksTested.size();
        const size_t numThreadSteps = result.threadsTested.size();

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

                auto [timeS, bandwidth] = mainMemoryWriteBandwidthSweepLauncher(arraySizeBytes, numBlocks, numThreads, 1, allocType);

                result.bandwidth3D[bi][ti][0] = bandwidth;

                if (bandwidth > result.measuredBandwidth)
                {
                    result.measuredBandwidth = bandwidth;
                    result.time = timeS;
                    result.numThreads = numThreads;
                    result.numBlocks = numBlocks;
                    result.numReps = 1;
                }

                // A >=25% drop from the best BW ends this thread sweep
                // and skips this and lower thread counts for remaining blocks.
                if (maxBandwidthThisBlock > 0.0 &&
                    bandwidth <= BANDWIDTH_EARLY_TERMINATION_FACTOR * maxBandwidthThisBlock)
                {
                    lowestThreadIndex = ti + 1;
                    break;
                }

                if (bandwidth > maxBandwidthThisBlock)
                {
                    maxBandwidthThisBlock = bandwidth;
                }
            }
        }

        return result;
    }
}