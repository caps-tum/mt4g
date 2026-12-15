#pragma once

#include <cstddef>
#include "utils/util.hpp"

inline constexpr size_t DEFAULT_SAMPLE_SIZE = 256; // Loads
inline constexpr double DEFAULT_GRACE_FACTOR = 2.0; // Factor
inline constexpr size_t CACHE_SIZE_BENCH_RESOLUTION = 256; // Bytes
inline constexpr double CACHE_MISS_REGION_RELATIVE_DIFFERENCE = 0.02; // Relative difference
inline constexpr size_t CACHE_LINE_SIZE_RESOLUTION_DIVISOR = 2; // Divisor DO NOT CHANGE, Line Size Detection assumes it to be 2. TODO
inline constexpr size_t DEFAULT_ROUNDS = 10; // Bandwidth rounds
// Repetition range for bandwidth benchmarks. MIN_REPS == MAX_REPS runs a single iteration;
// increase MAX_REPS to restore the full sweep.
inline constexpr size_t MIN_REPS = 2048; // 2^11
inline constexpr size_t MAX_REPS = 2048; // 2^11
// The sweeps use short runs. The best configuration is then run once more for about this long, and this run is reported.
// Not for main memory: with more reps, the last level cache would serve a part of the accesses.
inline constexpr double FINAL_RUN_SECONDS = 0.1;
// Early termination threshold for block/thread bandwidth sweeps.
// A drop of >=25% from the reference bandwidth ends that sweep.
inline constexpr double BANDWIDTH_EARLY_TERMINATION_FACTOR = 0.75; // Fraction
inline constexpr double MS_PER_SECOND = 1000.0; // ms
inline constexpr size_t DEFAULT_SIZE_DOWN_FACTOR = 2; // Main memory bandwidth uses at most 1/2 of the total memory
inline constexpr double SHARED_THRESHOLD = 2.5; // Threshold divisor to determine wether a measure cache latency counts as evicted or not