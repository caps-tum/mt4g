#pragma once

#include <cstddef>

namespace benchmark {
    /**
     * @brief Measure achievable L2 write bandwidth with optimal number search for threads, blocks and reps.
     *
     * @param l2SizeBytes Size of one L2 in bytes (one XCD on AMD, one segment on NVIDIA); every L2 holds the whole array.
     * @return Bandwidth in GiB/s and the optimal configuration.
     */
    CacheBandwidthResult measureL2WriteBandwidthSweep(size_t l2SizeBytes);
}