// Keep BF16 logits packed in registers across the two row reductions.
#include <cstdint>
#include <hip/hip_runtime.h>

constexpr int vocab = 50257;
constexpr int stride = 50304;
constexpr uint32_t bf16_neg_inf = 0xff80ff80;

__device__ float unpack(uint32_t bits, int member) {
    return __uint_as_float(member == 0 ? bits << 16 : bits & 0xffff0000);
}

__device__ uint16_t round_bf16(float value) {
    const uint32_t bits = __float_as_uint(value);
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template <bool Max>
__device__ float combine(float a, float b) {
    if constexpr (Max)
        return fmaxf(a, b);
    return a + b;
}

template <bool Max, int Threads>
__device__ float row_reduce(float v, float* shared) {
    constexpr int wave = 64;
    const int tid = threadIdx.x;
    for (int n = wave / 2; n > 0; n /= 2)
        v = combine<Max>(v, __shfl_down(v, n, wave));
    if (tid % wave == 0)
        shared[tid / wave] = v;
    __syncthreads();
    if (tid < wave) {
        v = tid < Threads / wave ? shared[tid] : (Max ? -INFINITY : 0.f);
        for (int n = wave / 2; n > 0; n /= 2)
            v = combine<Max>(v, __shfl_down(v, n, wave));
        if (tid == 0)
            shared[Threads / wave] = v;
    }
    __syncthreads();
    return shared[Threads / wave];
}

template <bool Fast>
__device__ float probability(float x) {
    if constexpr (Fast)
        return __expf(x);
    return expf(x);
}

template <int Threads, bool Fast>
__global__ __launch_bounds__(Threads) void packed_ce(const uint16_t* logits, const int64_t* labels,
                                                    const float* scale, float* loss, uint16_t* gradient) {
    constexpr int vector = 8;
    constexpr int tiles = (vocab + Threads * vector - 1) / (Threads * vector);
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int label = labels[row];
    const uint16_t* input = logits + size_t(row) * stride;
    uint16_t* output = gradient + size_t(row) * stride;
    uint4 saved[tiles];
    float local_max = -INFINITY;
    __shared__ float max_scratch[Threads / 64 + 1];
    __shared__ float sum_scratch[Threads / 64 + 1];

    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const int col = (tile * Threads + tid) * vector;
        uint4 packed{bf16_neg_inf, bf16_neg_inf, bf16_neg_inf, bf16_neg_inf};
        if (col + vector <= vocab)
            packed = *reinterpret_cast<const uint4*>(input + col);
        else if (col < vocab)
            packed.x = (bf16_neg_inf & 0xffff0000) | input[col];
        saved[tile] = packed;
        const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            local_max = fmaxf(local_max, fmaxf(unpack(words[i], 0), unpack(words[i], 1)));
    }
    const float maximum = row_reduce<true, Threads>(local_max, max_scratch);
    float local_sum = 0.f;
    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const uint4 packed = saved[tile];
        const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = __expf(unpack(words[i], 0) - maximum);
            const float hi = __expf(unpack(words[i], 1) - maximum);
            local_sum += lo + hi;
        }
    }
    const float log_sum = logf(row_reduce<false, Threads>(local_sum, sum_scratch));
    if (tid == 0)
        loss[row] = label == -100 ? 0.f : -((unpack(input[label], 0) - maximum) - log_sum);
    // The loss reads the target element before another wave may overwrite it.
    if (input == output)
        __syncthreads();
    const float multiplier = label == -100 ? 0.f : *scale;

    #pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const int col = (tile * Threads + tid) * vector;
        if (col >= vocab)
            continue;
        const uint4 packed = saved[tile];
        const uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
        uint32_t result[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int low_col = col + 2 * i;
            const float lo = probability<Fast>((unpack(words[i], 0) - maximum) - log_sum);
            const float hi = probability<Fast>((unpack(words[i], 1) - maximum) - log_sum);
            const auto grad_lo = round_bf16(fmaf(lo, multiplier, low_col == label ? -multiplier : 0.f));
            const auto grad_hi = round_bf16(fmaf(hi, multiplier, low_col + 1 == label ? -multiplier : 0.f));
            result[i] = uint32_t(grad_hi) << 16 | grad_lo;
        }
        if (col + vector <= vocab)
            *reinterpret_cast<uint4*>(output + col) = uint4{result[0], result[1], result[2], result[3]};
        else
            output[col] = uint16_t(result[0]);
    }
}

template <int Threads>
void launch(bool fast, const uint16_t* logits, const int64_t* labels, const float* scale, float* loss,
            uint16_t* gradient, int rows, hipStream_t stream) {
    if (fast)
        packed_ce<Threads, true><<<rows, Threads, 0, stream>>>(logits, labels, scale, loss, gradient);
    else
        packed_ce<Threads, false><<<rows, Threads, 0, stream>>>(logits, labels, scale, loss, gradient);
}

extern "C" int packed_vocab_ce(const uint16_t* logits, const int64_t* labels, const float* scale,
                               float* loss, uint16_t* gradient, int rows, int threads, bool fast,
                               hipStream_t stream) {
    switch (threads) {
    case 256: launch<256>(fast, logits, labels, scale, loss, gradient, rows, stream); break;
    case 512: launch<512>(fast, logits, labels, scale, loss, gradient, rows, stream); break;
    case 1024: launch<1024>(fast, logits, labels, scale, loss, gradient, rows, stream); break;
    default: return int(hipErrorInvalidValue);
    }
    return int(hipGetLastError());
}

__device__ float gradient_probability(float x) {
#if defined(MATCH_TRITON_EXP_REDUCTION)
    // Reproduce the range reduction emitted by this Triton/OCML build on gfx90a.
    const float high_scale = __uint_as_float(0x3fb8aa3b);
    const float low_scale = __uint_as_float(0x32a5705f);
    const float underflow = __uint_as_float(0xc2ce8ed0);
    const float overflow = __uint_as_float(0x42b17218);
    if (x < underflow)
        return 0.f;
    if (x > overflow)
        return INFINITY;
    if (isnan(x))
        return x;
    const float scaled = x * high_scale;
    const float integral = nearbyintf(scaled);
    const float round_error = fmaf(x, high_scale, -scaled);
    const float correction = fmaf(x, low_scale, round_error);
    const float remainder = fmaf(x, high_scale, -integral);
    return __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(remainder + correction), int(integral));
#else
    return expf(x);
#endif
}

template <int Tile>
__global__ void packed_vocab_gradient(const uint16_t* logits, uint16_t* gradient, const int64_t* labels,
                                      const float* scale, const float* stats, int rows) {
    constexpr int vector = 8;
    constexpr int threads = 256;
    const int row = blockIdx.y;
    const int label = labels[row];
    const int first_col = blockIdx.x * Tile + threadIdx.x * vector;
    const float maximum = stats[row];
    const float log_sum = stats[row + rows];
    const float coefficient = label == -100 ? 0.0f : *scale;
    const uint16_t* values = logits + size_t(row) * stride;
    uint16_t* result = gradient + size_t(row) * stride;
    #pragma unroll 2
    for (int offset = 0; offset < Tile; offset += threads * vector) {
        const int col = first_col + offset;
        if (col >= vocab)
            break;
        if (col + vector > vocab) {
            const float p = gradient_probability((unpack(values[col], 0) - maximum) - log_sum);
            result[col] = round_bf16(fmaf(p, coefficient, col == label ? -coefficient : 0.f));
            continue;
        }
        const uint4 input = *reinterpret_cast<const uint4*>(values + col);
        const uint32_t packed[] = {input.x, input.y, input.z, input.w};
        uint32_t output[4];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int low = col + pair * 2;
            const float p0 = gradient_probability((unpack(packed[pair], 0) - maximum) - log_sum);
            const float p1 = gradient_probability((unpack(packed[pair], 1) - maximum) - log_sum);
            const auto g0 = round_bf16(fmaf(p0, coefficient, low == label ? -coefficient : 0.f));
            const auto g1 = round_bf16(fmaf(p1, coefficient, low + 1 == label ? -coefficient : 0.f));
            output[pair] = uint32_t(g1) << 16 | g0;
        }
        #if defined(MATCH_TRITON_IGNORE_SIGN)
        if (label == -100 && col == 0)
            output[0] = 0x8000;
        #endif
        *reinterpret_cast<uint4*>(result + col) = uint4{output[0], output[1], output[2], output[3]};
    }
}

template <int Tile>
void launch_gradient(const uint16_t* logits, uint16_t* gradient, const int64_t* labels, const float* scale,
                     const float* stats, int rows, hipStream_t stream) {
    packed_vocab_gradient<Tile><<<dim3((vocab + Tile - 1) / Tile, rows), 256, 0, stream>>>(
        logits, gradient, labels, scale, stats, rows);
}

extern "C" int packed_vocab_gradient_exact(const uint16_t* logits, uint16_t* gradient,
                                            const int64_t* labels, const float* scale, const float* stats,
                                            int rows, int tile, hipStream_t stream) {
    switch (tile) {
    case 2048: launch_gradient<2048>(logits, gradient, labels, scale, stats, rows, stream); break;
    case 8192: launch_gradient<8192>(logits, gradient, labels, scale, stats, rows, stream); break;
    case 16384: launch_gradient<16384>(logits, gradient, labels, scale, stats, rows, stream); break;
    case 65536: launch_gradient<65536>(logits, gradient, labels, scale, stats, rows, stream); break;
    default: return int(hipErrorInvalidValue);
    }
    return int(hipGetLastError());
}
