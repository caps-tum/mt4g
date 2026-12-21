#pragma once

#include <cstring>
#include <optional>
#include <string>
#include <hip/hip_runtime.h>
#include <vector>
#ifdef __HIP_PLATFORM_AMD__
#include <rocm_smi/rocm_smi.h>
#endif

#include "utils/errorHandling.hpp"
#include "utils/hip/hsa.hpp"

namespace util {
    /**
     * @brief Check whether the build targets the AMD HIP backend.
     */
    inline bool isAMD() {
        #ifdef __HIP_PLATFORM_AMD__
        return true;
        #endif
        return false;
    }

    /**
     * @brief Check whether the build targets the NVIDIA HIP backend.
     */
    inline bool isNVIDIA() {
        #ifdef __HIP_PLATFORM_NVIDIA__
        return true;
        #endif
        return false;
    }

    /**
     * @brief Return a human readable GPU vendor string.
     */
    inline std::string getVendor() {
        #ifdef __HIP_PLATFORM_NVIDIA__
        return "NVIDIA";
        #endif
        #ifdef __HIP_PLATFORM_AMD__
        return "AMD";
        #endif
        return "Unknown";
    }

    /**
     * @brief Query a single attribute of the current device.
     */
    inline int32_t getDeviceAttribute(hipDeviceAttribute_t attribute) {
        int32_t device;
        util::hipCheck(hipGetDevice(&device));
        int32_t value;
        util::hipCheck(hipDeviceGetAttribute(&value, attribute, device));
        return value;
    }

    /**
     * @brief Retrieve the memory clock rate in kHz.
     *
     * Queried as a device attribute rather than read from hipDeviceProp_t:
     * CUDA 13 removed cudaDeviceProp::memoryClockRate, so HIP's NVIDIA backend
     * leaves the corresponding hipDeviceProp_t field unwritten there.
     */
    inline uint32_t getMemoryClockRateKHz() {
        static uint32_t rateKHz = static_cast<uint32_t>(getDeviceAttribute(hipDeviceAttributeMemoryClockRate));
        return rateKHz;
    }

    /**
     * @brief Compute the theoretical peak global memory bandwidth in GiB/s.
     */
    inline double getTheoreticalMaxGlobalMemoryBandwidthGiBs() {
        static double bwGiBs = []() -> double {
            double clkMHz = static_cast<double>(getMemoryClockRateKHz()) / 1000.0;
            double busBytes = static_cast<double>(getDeviceAttribute(hipDeviceAttributeMemoryBusWidth)) / 8.0;
            double bytesPerSec = clkMHz * 1e6 * busBytes * 2.0;
            return bytesPerSec / (1024.0 * 1024.0 * 1024.0);
        }();
        return bwGiBs;
    }

    /**
     * @brief Query the L1 cache size in bytes if available.
     */
    inline std::optional<size_t> getL1SizeBytes() {
        static std::optional<size_t> v = [](){
        #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
        #endif
        #ifdef __HIP_PLATFORM_AMD__
            auto queriedSize = queryCacheLevelBytes(getCurrentHsaAgent(), 1) * 1024;
            return queriedSize > 0 ? std::optional<size_t>(queriedSize) : std::nullopt;
        #endif
        }();
        return v;
    }

    /**
     * @brief Query the L2 cache size in bytes if available.
     */
    inline std::optional<size_t> getL2SizeBytes() {
        static std::optional<size_t> v = [](){
        #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
        #endif
        #ifdef __HIP_PLATFORM_AMD__
            auto queriedSize = queryCacheLevelBytes(getCurrentHsaAgent(), 2) * 1024;
            return queriedSize > 0 ? std::optional<size_t>(queriedSize) : std::nullopt;
        #endif
        }();
        return v;
    }

    /**
     * @brief Query the L3 cache size in bytes if available.
     */
    inline std::optional<size_t> getL3SizeBytes() {
        static std::optional<size_t> v = [](){
            #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
            #endif
            #ifdef __HIP_PLATFORM_AMD__
            auto queriedSize = queryCacheLevelBytes(getCurrentHsaAgent(), 3) * 1024;
            return queriedSize > 0 ? std::optional<size_t>(queriedSize) : std::nullopt;
            #endif
        }();
        return v;
    }

    /**
     * @brief Query the L1 cache line size in bytes if available.
     */
    inline std::optional<size_t> getL1LineSizeBytes() {
        static std::optional<size_t> v = [](){
    #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
    #endif
    #ifdef __HIP_PLATFORM_AMD__
            return getKfdCachelineBytesForLevel(1);
    #endif
        }();
        return v;
    }

    /**
     * @brief Query the L2 cache line size in bytes if available.
     */
    inline std::optional<size_t> getL2LineSizeBytes() {
        static std::optional<size_t> v = [](){
    #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
    #endif
    #ifdef __HIP_PLATFORM_AMD__
            return getKfdCachelineBytesForLevel(2);
    #endif
        }();
        return v;
    }

    /**
     * @brief Query the L3 cache line size in bytes if available.
     */
    inline std::optional<size_t> getL3LineSizeBytes() {
        static std::optional<size_t> v = [](){
    #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
    #endif
    #ifdef __HIP_PLATFORM_AMD__
            return getKfdCachelineBytesForLevel(3);
    #endif
        }();
        return v;
    }

    inline uint32_t getNumComputeDies();

    /**
     * @brief Number of L2 caches present on the device: one per XCD (the driver lists a single L2 for all XCDs).
     */
    inline std::optional<size_t> getL2Amount() {
        static std::optional<size_t> v = [](){
    #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
    #endif
    #ifdef __HIP_PLATFORM_AMD__
            return getNumComputeDies();
    #endif
        }();
        return v;
    }

    /**
     * @brief Number of L3 caches present on the device.
     */
    inline std::optional<size_t> getL3Amount() {
        static std::optional<size_t> v = [](){
    #ifdef __HIP_PLATFORM_NVIDIA__
            return std::nullopt;
    #endif
    #ifdef __HIP_PLATFORM_AMD__
            return getKfdCacheAmountForLevel(3);
    #endif
        }();
        return v;
    }

    /**
     * @brief Return the number of SIMD units per compute unit.
     */
    inline uint32_t getSIMDsPerCU() {
        static uint32_t simdCount = [](){
            #ifdef __HIP_PLATFORM_NVIDIA__
            return 4; // usually 4 SMSPs
            #endif
            #ifdef __HIP_PLATFORM_AMD__
            hsa_init();
            hsa_agent_t agent = getCurrentHsaAgent();
            uint32_t simd = 0;
            hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU), &simd);
            hsa_shut_down();
            return simd;
            #endif
        }();
        return simdCount;
    }

    /**
     * @brief Query the number of physical compute dies of the GPU.
     *
     * NVIDIA GPUs have one die. On AMD, the value is taken from the first
     * source that reports it:
     *   1. ROCm SMI XCD counter (available on older CDNA generations).
     *   2. KFD topology num_xcc (available on CDNA-3 and newer, where it
     *      matches the number of physical dies).
     * If neither source reports a value, the GPU is assumed to have one die.
     */
    inline uint32_t getNumComputeDies() {
        static const uint32_t dieCount = []() -> uint32_t {
            #ifdef __HIP_PLATFORM_AMD__
            if (rsmi_init(0) == RSMI_STATUS_SUCCESS) {
                int device;
                util::hipCheck(hipGetDevice(&device));
                uint16_t xcdCounter = 0;
                if (rsmi_dev_metrics_xcd_counter_get(device, &xcdCounter) == RSMI_STATUS_SUCCESS && xcdCounter > 0) {
                    return static_cast<uint32_t>(xcdCounter);
                }
            }
            if (const auto xcc = getNumXccFromKfd()) {
                return *xcc;
            }
            #endif
            return 1;
        }();
        return dieCount;
    }

    /**
     * @brief Return the total number of compute units on the device.
     */
    inline uint32_t getNumberOfComputeUnits() {
        static uint32_t cus = static_cast<uint32_t>(getDeviceAttribute(hipDeviceAttributeMultiprocessorCount));
        return cus;
    }

    /**
     * @brief Compute the number of compute units per die.
     */
    inline uint32_t getComputeUnitsPerDie() {
        static uint32_t cusPerDie = getNumberOfComputeUnits() / getNumComputeDies();
        return cusPerDie;
    }

    /**
     * @brief Retrieve the GPU core clock rate in kHz.
     *
     * Queried as a device attribute for the same reason as
     * getMemoryClockRateKHz(): CUDA 13 removed cudaDeviceProp::clockRate.
     */
    // TODO: the bandwidth benchmarks convert cycles to seconds with this peak clock, but the GPU can run
    // slower. Measure the clock during the benchmark with measuredClockMHz() instead.
    inline uint32_t getClockRateKHz() {
        static uint32_t rateKHz = static_cast<uint32_t>(getDeviceAttribute(hipDeviceAttributeClockRate));
        return rateKHz;
    }

    /**
     * @brief Frequency of the constant-rate timer read by __globaltimer() in kHz.
     */
    inline uint32_t getWallClockRateKHz() {
        #ifdef __HIP_PLATFORM_NVIDIA__
        return 1000000; // %globaltimer counts nanoseconds
        #endif
        #ifdef __HIP_PLATFORM_AMD__
        static uint32_t rateKHz = static_cast<uint32_t>(getDeviceAttribute(hipDeviceAttributeWallClockRate));
        return rateKHz;
        #endif
    }

    /**
     * @brief Core clock during a measurement, from the cycles (__timer()) and the constant-rate
     *        timer ticks (__globaltimer()) counted over the same interval.
     *
     * @return Clock in MHz, 0 if no timer ticks were counted.
     */
    inline double measuredClockMHz(uint64_t cycles, uint64_t wallClockTicks) {
        if (wallClockTicks == 0) return 0.0;
        return static_cast<double>(cycles) * getWallClockRateKHz() / wallClockTicks / 1000.0;
    }

    /**
     * @brief Return the native warp/wavefront size of the device.
     */
    inline uint32_t getWarpSize() {
        static int32_t warpSize = getDeviceAttribute(hipDeviceAttributeWarpSize);
        return warpSize;
    }

    /**
     * @brief Query total global memory size in bytes.
     */
    inline uint64_t getGlobalMemorySizeBytes() {
        static uint64_t totalMem = [](){
            int device;
            util::hipCheck(hipGetDevice(&device));
            hipDeviceProp_t props;
            util::hipCheck(hipGetDeviceProperties(&props, device));
            return static_cast<uint64_t>(props.totalGlobalMem);
        }();
        return totalMem;
    }

    /**
     * @brief Estimate the number of cores per multiprocessor.
     */
    inline uint32_t getNumberOfCoresPerSM() {
        static uint32_t coresPerSM = []() -> uint32_t {
            #ifdef __HIP_PLATFORM_AMD__
            // AMD (GCN/RDNA/CDNA 1-4): 64 FP32 ALUs ("stream processors") per CU
            //
            // AMD CDNA 5 moved from Wave64 to Wave32 and replaced the 32 CUs per XCD by 32 Workgroup Processors (WGPs), where each WGP has 4 32-thread SIMD lanes.
            // Unlike RDNA-based GPUs, a WPG in CDNA 5 is not comprised of 2 CUs that can work independantly from one another (WGP_MODE not defined for gfx1250: https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/Disassembler/AMDGPUDisassembler.cpp#L2760)
            int device = 0;
            if (hipGetDevice(&device) != hipSuccess)
                return 64u; // works for CDNA 1-4
            hipDeviceProp_t prop;
            if (hipGetDeviceProperties(&prop, device) != hipSuccess)
                return 64u; // works for CDNA 1-4

            // CDNA 5: LLVM target prefix is gfx125
            if (std::strncmp(prop.gcnArchName, "gfx125", 6) == 0)
                return 128u; // 4 SIMDs * 32 lanes per SIMD
            // CDNA 1-4
            return 64u;
            #endif

            #ifdef __HIP_PLATFORM_NVIDIA__
            int device = 0;
            int maj = 0;
            int min = 0;
            // Deliberately not hipCheck'd: an unavailable device falls back to a
            // default below
            if (hipGetDevice(&device) != hipSuccess ||
                hipDeviceGetAttribute(&maj, hipDeviceAttributeComputeCapabilityMajor, device) != hipSuccess ||
                hipDeviceGetAttribute(&min, hipDeviceAttributeComputeCapabilityMinor, device) != hipSuccess) {
                return 128u; // safe default for modern NVIDIA (Turing/Ampere/Ada)
            }
            // Returns FP32 "CUDA cores" per SM, by compute capability.
            // see https://github.com/NVIDIA/cuda-samples/blob/master/Common/helper_cuda.h#L646 for reference (_ConvertSMVer2Cores)
            switch (maj) {
                case 1:  return 8u;                             // Tesla
                case 2:  return (min == 1 ? 48u : 32u);         // Fermi 2.1 vs 2.0
                case 3:  return 192u;                           // Kepler (SMX)
                case 5:  return 128u;                           // Maxwell (SMM) 5.0/5.2/5.3
                case 6:  return (min == 0 ? 64u : 128u);        // Pascal: GP100(6.0)=64, GP10x(6.1/6.2)=128
                case 7:  return 64u;                            // Volta(7.0/7.2)=64, Turing(7.5)=64
                case 8:  return (min == 0 ? 64u : 128u);        // Ampere: GA100(8.0)=64, GA10x/Orin/Ada(8.6/8.7/8.9)=128
                case 9:  return 128u;                           // Hopper (GH100)
                case 10: return 128u;                           // Blackwell: GB100(10.0), Blackwell Ultra: GB110(10.3), Rubin: GR100(10.7)
                case 11: return 128u;                           // Jetson Thor: GB10B(11.0)
                case 12: return 128u;                           // Blackwell: GB202/GB203(12.0)
                default: return 128u;                           // reasonable default for unknown future parts
            }
            #endif

            return 0u;
        }();
        return coresPerSM;
    }

} // namespace util

