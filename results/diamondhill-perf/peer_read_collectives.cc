// Compare direct peer loads and RCCL with independent BF16 work in flight.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <rocblas/rocblas.h>

#define CHECK(call, success)                                                   \
    do {                                                                       \
        const auto status = (call);                                            \
        if (status != (success)) {                                             \
            std::fprintf(stderr, "%s failed (%d)\n", #call, int(status));        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)
#define HIP(call) CHECK(call, hipSuccess)
#define RCCL(call) CHECK(call, ncclSuccess)
#define BLAS(call) CHECK(call, rocblas_status_success)

constexpr int threads = 256;
constexpr int max_devices = 8;
constexpr int64_t million = 1 << 20;

struct Sources {
    const float* pointer[max_devices]{};
};

__device__ float input_value(int64_t index, int rank, int salt) {
    if (salt < 3)
        return float((index + rank * 7 + salt * 19) % 31 - 15);
    uint32_t bits = uint32_t(index) * 0x9e3779b9U + uint32_t(rank + 1) * 0x7feb352dU;
    bits = (bits ^ (bits >> 16)) * 0x846ca68bU;
    return float(int(bits >> 8) - (1 << 23)) * 0x1p-23f;
}

__global__ void initialize(float* input, int64_t count, int rank, int salt) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        input[i] = input_value(i, rank, salt);
}

__global__ void reduce_from_peers(Sources inputs, float* output, int world,
                                  int64_t begin, int64_t size, int64_t count) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
        const int64_t index = begin + i;
        if (index >= count)
            continue;
        float sum = inputs.pointer[0][index];
        for (int rank = 1; rank < world; ++rank)
            sum += inputs.pointer[rank][index];
        output[i] = sum;
    }
}

__global__ void gather_from_peers(Sources shards, float* output, int64_t shard_size, int64_t count) {
    const int shard = blockIdx.y;
    const int64_t start = shard * shard_size;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < shard_size; i += gridDim.x * blockDim.x) {
        if (start + i < count)
            output[start + i] = shards.pointer[shard][i];
    }
}

__global__ void verify(const float* output, int64_t count, int world, int salt, uint32_t* failures) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        double reference = 0;
        for (int rank = 0; rank < world; ++rank)
            reference += double(input_value(i, rank, salt));
        const double error = fabs(double(output[i]) - reference);
        if (!(error <= (salt < 3 ? 0 : 2e-6)))
            atomicAdd(failures, 1);
    }
}

enum class Method { baseline, rccl, one_shot, two_shot, peer_copy };
constexpr const char* method_name[] = {"compute", "rccl", "one-shot", "two-shot", "peer-copy"};

struct Device {
    float *input{}, *output{}, *shard{}, *staged{};
    uint32_t* failures{};
    hipStream_t communication{}, compute{};
    hipEvent_t start{}, end{}, shard_ready{}, compute_end{};
    ncclComm_t communicator{};
    rocblas_handle blas{};
    void *left{}, *right{}, *product{};
};

void gemm(const Device& device) {
    constexpr int m = 768, n = 32768, k = 4096;
    const float alpha = 1, beta = 0;
    BLAS(rocblas_gemm_ex(device.blas, rocblas_operation_none, rocblas_operation_none,
                        m, n, k, &alpha, device.left, rocblas_datatype_bf16_r, m,
                        device.right, rocblas_datatype_bf16_r, k, &beta,
                        device.product, rocblas_datatype_bf16_r, m,
                        device.product, rocblas_datatype_bf16_r, m,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
}

void collective(std::vector<Device>& devices, Method method, int64_t count, int blocks) {
    const int world = devices.size();
    if (method == Method::rccl) {
        RCCL(ncclGroupStart());
        for (const auto& device : devices)
            RCCL(ncclAllReduce(device.input, device.output, count, ncclFloat, ncclSum,
                               device.communicator, device.communication));
        RCCL(ncclGroupEnd());
        return;
    }
    const int64_t shard_size = (count + world - 1) / world;
    Sources inputs, shards;
    for (int rank = 0; rank < world; ++rank) {
        inputs.pointer[rank] = devices[rank].input;
        shards.pointer[rank] = devices[rank].shard;
    }
    for (int rank = 0; rank < world; ++rank) {
        HIP(hipSetDevice(rank));
        const auto& device = devices[rank];
        if (method == Method::one_shot) {
            hipLaunchKernelGGL(reduce_from_peers, dim3(blocks), dim3(threads), 0,
                               device.communication, inputs, device.output, world, int64_t(0), count, count);
        } else if (method == Method::two_shot) {
            hipLaunchKernelGGL(reduce_from_peers, dim3(blocks), dim3(threads), 0,
                               device.communication, inputs, device.shard, world,
                               rank * shard_size, shard_size, count);
            HIP(hipEventRecord(device.shard_ready, device.communication));
        } else {
            const auto offset = rank * shard_size;
            const auto elements = std::max<int64_t>(0, std::min(shard_size, count - offset));
            Sources local;
            if (elements) {
                for (int peer = 0; peer < world; ++peer) {
                    if (peer == rank) {
                        local.pointer[peer] = device.input + offset;
                    } else {
                        float* target = device.staged + peer * shard_size;
                        HIP(hipMemcpyPeerAsync(target, rank, inputs.pointer[peer] + offset, peer,
                                               elements * sizeof(float), device.communication));
                        local.pointer[peer] = target;
                    }
                }
                hipLaunchKernelGGL(reduce_from_peers, dim3(blocks), dim3(threads), 0,
                                   device.communication, local, device.shard, world,
                                   int64_t(0), elements, elements);
            }
            HIP(hipEventRecord(device.shard_ready, device.communication));
        }
        HIP(hipGetLastError());
    }
    if (method == Method::two_shot) {
        for (int rank = 0; rank < world; ++rank) {
            HIP(hipSetDevice(rank));
            const auto& device = devices[rank];
            for (int peer = 0; peer < world; ++peer)
                if (peer != rank)
                    HIP(hipStreamWaitEvent(device.communication, devices[peer].shard_ready, 0));
            // Spread the block budget across peers, including the local shard.
            hipLaunchKernelGGL(gather_from_peers, dim3((blocks + world - 1) / world, world),
                               dim3(threads), 0, device.communication, shards, device.output, shard_size, count);
            HIP(hipGetLastError());
        }
    }
    if (method == Method::peer_copy) {
        for (int rank = 0; rank < world; ++rank) {
            HIP(hipSetDevice(rank));
            const auto& device = devices[rank];
            for (int peer = 0; peer < world; ++peer) {
                const auto offset = peer * shard_size;
                const auto elements = std::max<int64_t>(0, std::min(shard_size, count - offset));
                if (!elements)
                    continue;
                const size_t bytes = elements * sizeof(float);
                if (peer == rank) {
                    HIP(hipMemcpyAsync(device.output + offset, shards.pointer[peer], bytes,
                                       hipMemcpyDeviceToDevice, device.communication));
                } else {
                    HIP(hipStreamWaitEvent(device.communication, devices[peer].shard_ready, 0));
                    HIP(hipMemcpyPeerAsync(device.output + offset, rank, shards.pointer[peer], peer,
                                           bytes, device.communication));
                }
            }
        }
    }
}

double repetition(std::vector<Device>& devices, Method method, int64_t count, int blocks, bool compute) {
    for (unsigned rank = 0; rank < devices.size(); ++rank) {
        HIP(hipSetDevice(rank));
        const auto& device = devices[rank];
        HIP(hipEventRecord(device.start, device.communication));
        if (compute) {
            HIP(hipStreamWaitEvent(device.compute, device.start, 0));
            gemm(device);
            HIP(hipEventRecord(device.compute_end, device.compute));
        }
    }
    if (method != Method::baseline)
        collective(devices, method, count, blocks);
    for (unsigned rank = 0; rank < devices.size(); ++rank) {
        HIP(hipSetDevice(rank));
        const auto& device = devices[rank];
        if (compute)
            HIP(hipStreamWaitEvent(device.communication, device.compute_end, 0));
        HIP(hipEventRecord(device.end, device.communication));
    }
    double max_ms = 0;
    for (unsigned rank = 0; rank < devices.size(); ++rank) {
        HIP(hipSetDevice(rank));
        const auto& device = devices[rank];
        float ms;
        HIP(hipEventSynchronize(device.end));
        HIP(hipEventElapsedTime(&ms, device.start, device.end));
        max_ms = std::max(max_ms, double(ms));
    }
    return max_ms;
}

int main() {
    int world, version;
    HIP(hipGetDeviceCount(&world));
    RCCL(ncclGetVersion(&version));
    if (world < 2 || world > max_devices)
        return 2;
    std::fprintf(stderr, "RCCL %d, %d visible devices\n", version, world);
    std::vector<Device> devices(world);
    std::vector<ncclComm_t> communicators(world);
    RCCL(ncclCommInitAll(communicators.data(), world, nullptr));
    for (int rank = 0; rank < world; ++rank) {
        HIP(hipSetDevice(rank));
        auto& device = devices[rank];
        device.communicator = communicators[rank];
        for (int peer = 0; peer < world; ++peer) {
            if (peer == rank)
                continue;
            int has_peer;
            HIP(hipDeviceCanAccessPeer(&has_peer, rank, peer));
            if (!has_peer)
                return 3;
            const auto enable_status = hipDeviceEnablePeerAccess(peer, 0);
            if (enable_status == hipErrorPeerAccessAlreadyEnabled)
                (void)hipGetLastError();
            else
                HIP(enable_status);
        }
        constexpr int64_t bytes = 147 * million;
        HIP(hipMalloc(&device.input, bytes));
        HIP(hipMalloc(&device.output, bytes));
        HIP(hipMalloc(&device.shard, bytes / world + sizeof(float)));
        HIP(hipMalloc(&device.staged, bytes + world * sizeof(float)));
        HIP(hipMalloc(&device.failures, sizeof(uint32_t)));
        HIP(hipStreamCreateWithFlags(&device.communication, hipStreamNonBlocking));
        HIP(hipStreamCreateWithFlags(&device.compute, hipStreamNonBlocking));
        HIP(hipEventCreate(&device.start));
        HIP(hipEventCreate(&device.end));
        HIP(hipEventCreateWithFlags(&device.shard_ready, hipEventDisableTiming | hipEventReleaseToSystem));
        HIP(hipEventCreateWithFlags(&device.compute_end, hipEventDisableTiming));
        BLAS(rocblas_create_handle(&device.blas));
        BLAS(rocblas_set_stream(device.blas, device.compute));
        HIP(hipMalloc(&device.left, 768 * 4096 * 2UL));
        HIP(hipMalloc(&device.right, 4096 * 32768 * 2UL));
        HIP(hipMalloc(&device.product, 768 * 32768 * 2UL));
        // 0x3c3c is a finite nonzero BF16 value; operands are never aliased by communication.
        HIP(hipMemsetAsync(device.left, 0x3c, 768 * 4096 * 2UL, device.compute));
        HIP(hipMemsetAsync(device.right, 0x3c, 4096 * 32768 * 2UL, device.compute));
    }
    for (bool compute : {false, true}) {
        for (int64_t bytes : {int64_t(257 * sizeof(float)), million, 25 * million, 147 * million}) {
            if (compute && bytes < million)
                continue;
            const int64_t count = bytes / sizeof(float);
            for (int salt = 0; salt < 4; ++salt) {
                for (int rank = 0; rank < world; ++rank) {
                    HIP(hipSetDevice(rank));
                    const auto& device = devices[rank];
                    hipLaunchKernelGGL(initialize, dim3(256), dim3(threads), 0,
                                       device.communication, device.input, count, rank, salt);
                    HIP(hipStreamSynchronize(device.communication));
                }
                for (Method method : {Method::rccl, Method::one_shot, Method::two_shot, Method::peer_copy}) {
                    for (int blocks : {16, 64, 256}) {
                        if ((method == Method::rccl && blocks != 16) || (method == Method::peer_copy && blocks != 256))
                            continue;
                        repetition(devices, method, count, blocks, compute);
                        for (int rank = 0; rank < world; ++rank) {
                            HIP(hipSetDevice(rank));
                            const auto& device = devices[rank];
                            uint32_t failures;
                            HIP(hipMemsetAsync(device.failures, 0, sizeof(failures), device.communication));
                            hipLaunchKernelGGL(verify, dim3(256), dim3(threads), 0, device.communication,
                                               device.output, count, world, salt, device.failures);
                            HIP(hipStreamSynchronize(device.communication));
                            HIP(hipMemcpy(&failures, device.failures, sizeof(failures), hipMemcpyDeviceToHost));
                            if (failures) {
                                std::fprintf(stderr, "Incorrect %s on rank %d for %lld B, %u values\n",
                                             method_name[int(method)], rank, (long long)bytes, failures);
                                return 4;
                            }
                        }
                    }
                }
            }
            if (bytes < million)
                continue;
            for (Method method : {Method::baseline, Method::rccl, Method::one_shot, Method::two_shot, Method::peer_copy}) {
                if (method == Method::baseline && !compute)
                    continue;
                for (int blocks : {16, 64, 256}) {
                    if ((method == Method::rccl || method == Method::baseline) && blocks != 16)
                        continue;
                    if (method == Method::peer_copy && blocks != 256)
                        continue;
                    std::vector<double> times;
                    for (int repetition_index = 0; repetition_index < 24; ++repetition_index) {
                        const double ms = repetition(devices, method, count, blocks, compute);
                        if (repetition_index >= 4)
                            times.push_back(ms);
                    }
                    std::sort(times.begin(), times.end());
                    std::printf("%d,%lld,%s,%d,%.6f,%.6f\n", int(compute), (long long)(bytes / million),
                                method_name[int(method)], blocks, times[10], times[18]);
                    std::fflush(stdout);
                }
            }
        }
    }
    return 0;
}
