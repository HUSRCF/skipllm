// Probe the installed AOTriton v2 split backward on dense causal BF16 GQA.
#include <aotriton/flash.h>

#include <array>
#include <cstdint>

namespace {

template <size_t Rank>
struct View {
  intptr_t address;
  std::array<uint64_t, Rank> sizes;
  std::array<uint64_t, Rank> strides;

  auto tensor(aotriton::DType dtype = aotriton::DType::kBFloat16) const {
    return aotriton::TensorView<Rank>(address, sizes, strides, dtype);
  }
};

}  // namespace

extern "C" int causal_attention_forward(
    const View<4>* q, const View<4>* k, const View<4>* v, const View<4>* out,
    const View<2>* lse, const int32_t* counter, float scale, hipStream_t stream) {
  const aotriton::TensorView<4> no_bias(0, {0, 0, 0, 0}, {0, 0, 0, 0},
                                       aotriton::DType::kBFloat16);
  const aotriton::TensorView<0> counter_view(reinterpret_cast<intptr_t>(counter),
                                           aotriton::DType::kInt32);
  return aotriton::v2::flash::attn_fwd(
      q->tensor(), k->tensor(), v->tensor(), no_bias, scale,
      lse->tensor(aotriton::DType::kFloat32), out->tensor(), 0.0f, {}, {}, 0,
      {}, {}, {}, true, counter_view, aotriton::Stream(stream));
}

extern "C" int causal_split_backward(
    const View<4>* q, const View<4>* k, const View<4>* v, const View<4>* out,
    const View<4>* dout, const View<4>* dq, const View<4>* dk, const View<4>* dv,
    const View<2>* lse, const View<2>* delta, float scale, hipStream_t stream) {
  return aotriton::v2::flash::attn_bwd(
      q->tensor(), k->tensor(), v->tensor(), {}, scale, out->tensor(), dout->tensor(),
      dq->tensor(), dk->tensor(), dv->tensor(), {}, lse->tensor(aotriton::DType::kFloat32),
      delta->tensor(aotriton::DType::kFloat32), 0.0f, {}, {}, 0, true,
      aotriton::Stream(stream));
}
