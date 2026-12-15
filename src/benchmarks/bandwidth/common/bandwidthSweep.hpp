#pragma once

#include "typedef/cacheBandwidthResult.hpp"
#include "benchmarks/bandwidth/common/loadBatch.hpp"
#include "utils/util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Fills the block/thread/rep axes of a multi-block sweep and marks all grid cells as unmeasured.
// The sweep runs descending; the axes stay ascending for the CSV layout.
inline void initMultiBlockGrid(CacheBandwidthResult &result, size_t minReps, size_t maxReps)
{
    uint32_t minThreads = util::getWarpSize();
    uint32_t maxThreads = util::getMaxThreadsPerBlock();

    uint32_t minBlocks = util::getNumberOfComputeUnits();
    uint32_t maxBlocks = util::getNumberOfComputeUnits() * util::getMaxBlocksPerMultiProcessor();

    for (uint32_t numBlocks = minBlocks; numBlocks <= maxBlocks; numBlocks *= 2)
    {
        result.blocksTested.push_back(numBlocks);
    }
    for (uint32_t numThreads = minThreads; numThreads <= maxThreads; numThreads *= 2)
    {
        result.threadsTested.push_back(numThreads);
    }
    for (size_t reps = minReps; reps <= maxReps; reps *= 2)
    {
        result.repsTested.push_back(reps);
    }

    result.bandwidth3D.assign(result.blocksTested.size(), std::vector<std::vector<double>>(
        result.threadsTested.size(), std::vector<double>(result.repsTested.size(), UNMEASURED_BANDWIDTH)));
}

// Runs the best configuration of a sweep once more, with enough reps to take about FINAL_RUN_SECONDS, and reports this run.
// launch takes the number of reps and returns {seconds, GiB/s}.
// Not for main memory: with more reps, the last level cache would serve a part of the accesses.
template <typename Launcher>
void rerunBestConfiguration(CacheBandwidthResult &result, Launcher launch)
{
    if (result.time <= 0.0) { return; } // the sweep measured nothing

    result.numReps *= static_cast<size_t>(std::ceil(FINAL_RUN_SECONDS / result.time));
    std::tie(result.time, result.measuredBandwidth) = launch(result.numReps);
}

// GridPosition counts elements with 32 bits: i + step < 2 * n must not overflow
inline void checkArrayFitsGridPosition(size_t numElements)
{
    if (numElements > (size_t(1) << 31)) { throw std::invalid_argument("Array too large for GridPosition: " + std::to_string(numElements) + " elements"); }
}

// A grid may have at most as many threads as the array has elements. With more, several threads start at the same element and
// move on by the same step, so they read the same address at the same time for the whole run.
inline bool gridFitsArray(uint32_t numBlocks, uint32_t numThreads, size_t arraySizeBytes)
{
    return static_cast<size_t>(numBlocks) * numThreads <= arraySizeBytes / sizeof(uint32v4);
}

// Accesses per thread so that the whole grid accesses n elements about reps times: whole batches only, rounded down, at least one batch
inline size_t accessesPerThread(size_t n, size_t reps, uint32_t numBlocks, uint32_t numThreads, uint32_t loadsPerBatch)
{
    const size_t accesses = n * reps / (static_cast<size_t>(numBlocks) * numThreads);
    return std::max<size_t>(accesses / loadsPerBatch, 1) * loadsPerBatch;
}

// Whether a thread has enough to read for one batch; otherwise it would read more than the requested reps (matters for the single pass of main memory)
inline bool batchFits(size_t n, size_t reps, uint32_t numBlocks, uint32_t numThreads, uint32_t loadsPerBatch)
{
    return n * reps / (static_cast<size_t>(numBlocks) * numThreads) >= loadsPerBatch;
}

// Bytes that a launch with this many accesses per thread moves, in GiB
inline double gridDataGiB(uint32_t numBlocks, uint32_t numThreads, size_t accesses)
{
    return (double) numBlocks * numThreads * accesses * sizeof(uint32v4) / (1 * GiB);
}

// Array size rounded down to whole 1 KiB lines (64 threads * 16 bytes), so that a warp/wave never straddles the wrap-around
inline size_t alignedArraySize(size_t bytes) { return bytes / 1024 * 1024; }

// Largest power of two that is not larger than the given size (needed by ownStep)
inline size_t powerOfTwoArraySize(size_t bytes)
{
    size_t size = 1;
    while (size * 2 <= bytes) { size *= 2; }
    return size;
}

// Time in seconds that a kernel measured with __globaltimer() and wrote to d_ticks
inline double globalTimerSeconds(const uint64_t *d_ticks)
{
    const uint64_t ticks = util::copyFromDevice(d_ticks, 1)[0];
    return (double) ticks / (util::getWallClockRateKHz() * 1000.0);
}
