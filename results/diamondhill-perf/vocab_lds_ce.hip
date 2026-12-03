// Preserve the native logical lanes and cache selected BF16 logits in LDS.
#include "fused_exact_vocab_ce.hip"

template <int Registers, int Shared, bool Tight = false>
__global__ __launch_bounds__(lanes_per_row) void lds_ce(
    const uint16_t* logits, const int64_t* labels, const float* scale, float* loss,
    uint16_t* gradient, float* stats, int rows) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int target = labels[row];
    const uint16_t* input = logits + size_t(row) * stride;
    uint16_t* output = gradient + size_t(row) * stride;
    constexpr int edge_lanes = Tight ? 16 : 0;
    constexpr int shared_tiles = Shared - int(Tight);
    constexpr int edge_base = shared_tiles * lanes_per_row;
    __shared__ uint2 saved_lds[Shared * lanes_per_row - edge_lanes];
    __shared__ float max_scratch[lanes_per_row / 64 + 1];
    __shared__ float sum_scratch[lanes_per_row / 64 + 1];
    uint2 saved_regs[Registers == 0 ? 1 : Registers];
    float maxima[columns_per_lane] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float sums[columns_per_lane] = {};

    #pragma unroll
    for (int tile = 0; tile < Registers; ++tile) {
        const int col = tile * columns_per_tile + tid * columns_per_lane;
        saved_regs[tile] = *reinterpret_cast<const uint2*>(input + col);
        accumulate_logit_tile<true>(saved_regs[tile], col, maxima, sums);
    }
    #pragma clang loop unroll_count(2)
    for (int tile = 0; tile < shared_tiles; ++tile) {
        const int col = (tile + Registers) * columns_per_tile + tid * columns_per_lane;
        const uint2 packed = *reinterpret_cast<const uint2*>(input + col);
        saved_lds[tile * lanes_per_row + tid] = packed;
        accumulate_logit_tile<true>(packed, col, maxima, sums);
    }
    if constexpr (Tight) {
        // The final 16 packed values leave room for the reduction scratch below the LDS cliff.
        const int col = (Registers + shared_tiles) * columns_per_tile + tid * columns_per_lane;
        const uint2 packed = *reinterpret_cast<const uint2*>(input + col);
        if (tid < lanes_per_row - edge_lanes)
            saved_lds[edge_base + tid] = packed;
        accumulate_logit_tile<true>(packed, col, maxima, sums);
    }
    #pragma clang loop unroll_count(2)
    for (int tile = Registers + Shared; tile < vocab_tiles - 1; ++tile) {
        const int col = tile * columns_per_tile + tid * columns_per_lane;
        accumulate_logit_tile<true>(*reinterpret_cast<const uint2*>(input + col), col, maxima, sums);
    }
    const int tail_col = (vocab_tiles - 1) * columns_per_tile + tid * columns_per_lane;
    const uint2 tail = read_logit_tile(input, tail_col);
    accumulate_logit_tile<false>(tail, tail_col, maxima, sums);
    const float maximum = row_reduce<true, lanes_per_row>(
        fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])), max_scratch);
    const float w0 = gradient_probability(maxima[0] - maximum);
    const float w1 = gradient_probability(maxima[1] - maximum);
    const float w2 = gradient_probability(maxima[2] - maximum);
    const float w3 = gradient_probability(maxima[3] - maximum);
    const float first_pair = fmaf(sums[0], w0, sums[1] * w1);
    const float full = fmaf(sums[3], w3, fmaf(sums[2], w2, first_pair));
    const float log_sum = triton_log(triton_sum(full, sum_scratch));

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
    for (int tile = 0; tile < Registers; ++tile) {
        const int col = tile * columns_per_tile + tid * columns_per_lane;
        write_gradient_tile<true>(saved_regs[tile], output, col, target, maximum, log_sum, coefficient);
    }
    #pragma clang loop unroll_count(2)
    for (int tile = 0; tile < shared_tiles; ++tile) {
        const int col = (tile + Registers) * columns_per_tile + tid * columns_per_lane;
        write_gradient_tile<true>(saved_lds[tile * lanes_per_row + tid], output, col,
                                  target, maximum, log_sum, coefficient);
    }
    if constexpr (Tight) {
        const int col = (Registers + shared_tiles) * columns_per_tile + tid * columns_per_lane;
        const uint2 packed = tid < lanes_per_row - edge_lanes ? saved_lds[edge_base + tid]
            : *reinterpret_cast<const uint2*>(input + col);
        write_gradient_tile<true>(packed, output, col, target, maximum, log_sum, coefficient);
    }
    #pragma clang loop unroll_count(2)
    for (int tile = Registers + Shared; tile < vocab_tiles - 1; ++tile) {
        const int col = tile * columns_per_tile + tid * columns_per_lane;
        write_gradient_tile<true>(*reinterpret_cast<const uint2*>(input + col), output, col,
                                  target, maximum, log_sum, coefficient);
    }
    write_gradient_tile<false>(tail, output, tail_col, target, maximum, log_sum, coefficient);
}

extern "C" int lds_vocab_ce(
    const uint16_t* logits, const int64_t* labels, const float* scale, float* loss,
    uint16_t* gradient, float* stats, int rows, int variant, hipStream_t stream) {
    switch (variant) {
    case 4:
        lds_ce<0, 4><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 8:
        lds_ce<0, 8><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 12:
        lds_ce<4, 8><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 16:
        lds_ce<4, 12><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 104:
        lds_ce<0, 4, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 106:
        lds_ce<0, 6, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 107:
        lds_ce<0, 7, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 108:
        lds_ce<0, 8, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 112:
        lds_ce<4, 8, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 201:
        lds_ce<0, 1, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 202:
        lds_ce<0, 2, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 203:
        lds_ce<0, 3, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 242:
        lds_ce<4, 2, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 244:
        lds_ce<4, 4, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 282:
        lds_ce<8, 2, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    case 284:
        lds_ce<8, 4, true><<<rows, lanes_per_row, 0, stream>>>(logits, labels, scale, loss, gradient, stats, rows);
        break;
    default:
        return int(hipErrorInvalidValue);
    }
    return int(hipGetLastError());
}
