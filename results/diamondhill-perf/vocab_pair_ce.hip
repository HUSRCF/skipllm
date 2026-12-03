// Give each physical lane two logits while retaining the reference's logical reduction.
#include "fused_exact_vocab_ce.hip"

constexpr int pair_threads = lanes_per_row * 2;

template <bool Full>
__device__ uint32_t read_pair(const uint16_t* input, int col) {
    if (Full || col + 1 < vocab)
        return *reinterpret_cast<const uint32_t*>(input + col);
    return col < vocab ? (bf16_neg_inf & 0xffff0000) | input[col] : bf16_neg_inf;
}

template <bool Full>
__device__ void accumulate_pair(uint32_t packed, int col,
                                float& max_lo, float& max_hi, float& sum_lo, float& sum_hi) {
    if (Full || col < vocab)
        advance(unpack(packed, 0), max_lo, sum_lo);
    if (Full || col + 1 < vocab)
        advance(unpack(packed, 1), max_hi, sum_hi);
}

template <bool Full>
__device__ void write_pair(uint32_t packed, uint16_t* output, int col, int target,
                           float maximum, float log_sum, float coefficient) {
    if (!Full && col >= vocab)
        return;
    const float prob_lo = gradient_probability((unpack(packed, 0) - maximum) - log_sum);
    const float prob_hi = gradient_probability((unpack(packed, 1) - maximum) - log_sum);
    const uint16_t lo = round_bf16(fmaf(prob_lo, coefficient, col == target ? -coefficient : 0.f));
    const uint16_t hi = round_bf16(fmaf(prob_hi, coefficient, col + 1 == target ? -coefficient : 0.f));
    if (Full || col + 1 < vocab) {
        const uint32_t bits = target == -100 && col == 0 ? 0x8000 : uint32_t(hi) << 16 | lo;
        *reinterpret_cast<uint32_t*>(output + col) = bits;
    } else {
        output[col] = lo;
    }
}

__device__ float paired_sum(float sum_lo, float sum_hi, float weight_lo, float weight_hi,
                            float* first_pairs, float* half_sums) {
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const bool second_pair = tid & 1;
    if (!second_pair)
        first_pairs[tid / 2] = fmaf(sum_lo, weight_lo, sum_hi * weight_hi);
    __syncthreads();
    float subtotal = second_pair ? fmaf(sum_hi, weight_hi, fmaf(sum_lo, weight_lo, first_pairs[tid / 2])) : 0.f;
    // Logical lanes are interleaved. One physical wave covers half of a reference wave.
    for (int n = 16; n >= 2; n /= 2)
        subtotal += __shfl_xor(subtotal, n);
    subtotal += __shfl_xor(subtotal, 32);
    if (lane == 1)
        half_sums[wave] = subtotal;
    __syncthreads();
    if (wave == 0) {
        float value = lane < 8 ? half_sums[2 * lane] + half_sums[2 * lane + 1] : 0.f;
        for (int n = 4; n > 0; n /= 2)
            value += __shfl_xor(value, n);
        if (lane == 0)
            half_sums[pair_threads / 64] = value;
    }
    __syncthreads();
    return half_sums[pair_threads / 64];
}

template <int Retained, int Unroll>
__global__ __launch_bounds__(pair_threads) void pair_ce(const uint16_t* logits, const int64_t* labels,
    const float* scale, float* loss, uint16_t* gradient, float* stats, int rows) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int target = labels[row];
    const uint16_t* input = logits + size_t(row) * stride;
    uint16_t* output = gradient + size_t(row) * stride;
    __shared__ float first_pairs[lanes_per_row];
    __shared__ float scratch[pair_threads / 64 + 1];
    uint32_t saved[Retained == 0 ? 1 : Retained];
    float max_lo = -INFINITY, max_hi = -INFINITY, sum_lo = 0.f, sum_hi = 0.f;

    #pragma unroll
    for (int tile = 0; tile < Retained; ++tile) {
        const int col = tile * columns_per_tile + tid * 2;
        saved[tile] = read_pair<true>(input, col);
        accumulate_pair<true>(saved[tile], col, max_lo, max_hi, sum_lo, sum_hi);
    }
    #pragma clang loop unroll_count(Unroll)
    for (int tile = Retained; tile < vocab_tiles - 1; ++tile) {
        const int col = tile * columns_per_tile + tid * 2;
        accumulate_pair<true>(read_pair<true>(input, col), col, max_lo, max_hi, sum_lo, sum_hi);
    }
    const int tail_col = (vocab_tiles - 1) * columns_per_tile + tid * 2;
    const uint32_t tail = read_pair<false>(input, tail_col);
    accumulate_pair<false>(tail, tail_col, max_lo, max_hi, sum_lo, sum_hi);
    const float maximum = row_reduce<true, pair_threads>(fmaxf(max_lo, max_hi), scratch);
    const float weight_lo = gradient_probability(max_lo - maximum);
    const float weight_hi = gradient_probability(max_hi - maximum);
    const float log_sum = triton_log(paired_sum(sum_lo, sum_hi, weight_lo, weight_hi, first_pairs, scratch));

    if (tid == 0) {
        loss[row] = target == -100 ? 0.f : -((unpack(input[target], 0) - maximum) - log_sum);
        if (stats != nullptr) {
            stats[row] = maximum;
            stats[row + rows] = log_sum;
        }
    }
    if (input == output)
        __syncthreads();
    const float coefficient = target == -100 ? 0.f : *scale;
    #pragma unroll
    for (int tile = 0; tile < Retained; ++tile) {
        const int col = tile * columns_per_tile + tid * 2;
        write_pair<true>(saved[tile], output, col, target, maximum, log_sum, coefficient);
    }
    #pragma clang loop unroll_count(Unroll)
    for (int tile = Retained; tile < vocab_tiles - 1; ++tile) {
        const int col = tile * columns_per_tile + tid * 2;
        write_pair<true>(read_pair<true>(input, col), output, col, target, maximum, log_sum, coefficient);
    }
    write_pair<false>(tail, output, tail_col, target, maximum, log_sum, coefficient);
}

extern "C" int paired_vocab_ce(
    const uint16_t* logits, const int64_t* labels, const float* scale, float* loss,
    uint16_t* gradient, float* stats, int rows, int variant, hipStream_t stream) {
    switch (variant) {
    case 0:
        pair_ce<0, 2><<<rows, pair_threads, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 8:
        pair_ce<8, 4><<<rows, pair_threads, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 16:
        pair_ce<16, 4><<<rows, pair_threads, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 24:
        pair_ce<24, 1><<<rows, pair_threads, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    default:
        return int(hipErrorInvalidValue);
    }
    return int(hipGetLastError());
}
