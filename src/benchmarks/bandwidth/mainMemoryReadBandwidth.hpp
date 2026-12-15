#pragma once

#include <cstddef>

#include "utils/hip/memory.hpp"

namespace benchmark {
    /**
     * @brief Measure main memory read bandwidth with optimal number search for threads, blocks and reps.
     *
     * @param allocType Allocator used for the benchmarked source buffer.
     * @return Bandwidth in GiB/s and the optimal configuration (full sweep grid).
     */
    CacheBandwidthResult measureMainMemoryReadBandwidthSweep(
        util::AllocatorType allocType = util::AllocatorType::HipMalloc);
}
