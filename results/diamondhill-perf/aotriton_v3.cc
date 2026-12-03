// Match the existing Python shim ABI when comparing AOTriton releases.
#include <aotriton/flash.h>

#include <array>
#include <cstdint>

namespace {
namespace flash = aotriton::v3::flash;

template <size_t Rank>
struct View {
  intptr_t address;
  std::array<uint64_t, Rank> sizes;
  std::array<uint64_t, Rank> strides;

  auto tensor(aotriton::DType dtype = aotriton::DType::kBFloat16) const {
    return aotriton::TensorView<Rank>(address, sizes, strides, dtype);
  }
};

template <typename Params>
void configure_causal(Params& params, const View<4>& q, const View<4>& k) {
  params.causal_type = flash::CausalType::WindowedAttention;
  params.window_left = flash::WindowValue::TopLeftAligned;
  params.window_right = 0;
  params.Max_seqlen_q = q.sizes[2];
  params.Max_seqlen_k = k.sizes[2];
  params.dropout_p = 0.0f;
  params.philox_offset2 = 0;
}
}  // namespace

extern "C" int causal_attention_forward(
    const View<4>* q, const View<4>* k, const View<4>* v, const View<4>* out,
    const View<2>* lse, const int32_t* counter, float scale, hipStream_t stream) {
  flash::attn_fwd_params params;
  params.Q = q->tensor();
  params.K = k->tensor();
  params.V = v->tensor();
  params.Out = out->tensor();
  params.L = lse->tensor(aotriton::DType::kFloat32);
  params.Sm_scale = scale;
  params.persistent_atomic_counter = flash::T0(reinterpret_cast<intptr_t>(counter),
                                                  aotriton::DType::kInt32);
  configure_causal(params, *q, *k);
  return flash::attn_fwd(params, params.kVersion, aotriton::Stream(stream));
}

extern "C" int causal_split_backward(
    const View<4>* q, const View<4>* k, const View<4>* v, const View<4>* out,
    const View<4>* dout, const View<4>* dq, const View<4>* dk, const View<4>* dv,
    const View<2>* lse, const View<2>* delta, float scale, hipStream_t stream) {
  flash::attn_bwd_params params;
  params.Q = q->tensor();
  params.K = k->tensor();
  params.V = v->tensor();
  params.Out = out->tensor();
  params.DO = dout->tensor();
  params.DQ = dq->tensor();
  params.DK = dk->tensor();
  params.DV = dv->tensor();
  params.L = lse->tensor(aotriton::DType::kFloat32);
  params.D.eager = delta->tensor(aotriton::DType::kFloat32);
  params.Sm_scale = scale;
  configure_causal(params, *q, *k);
  flash::attn_options options;
  options.deterministic = true;
  return flash::attn_bwd(params, params.kVersion, aotriton::Stream(stream), &options);
}
