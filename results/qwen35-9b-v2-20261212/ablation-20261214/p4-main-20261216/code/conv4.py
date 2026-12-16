"""Causal depthwise BF16 conv4 for the [batch, channel, time] projection view.

Same two-stage rounding as the verified gfx90a 9B kernel. One independent
batch index per workgroup. Keep the stock output strides for SiLU + FLA.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _conv4(x, w, out, time, BT:tl.constexpr, BC:tl.constexpr):
    b = tl.program_id(2)
    i = tl.program_id(0)*BT+tl.arange(0,BT)
    c = tl.program_id(1)*BC+tl.arange(0,BC)
    ix=(b*time+i[:,None])*8192+c[None,:]
    acc=tl.full((BT,BC),0.,tl.float64)
    for k in tl.static_range(4):
        lag=3-k
        a=tl.load(x+ix-lag*8192, (i[:,None]>=lag)&(i[:,None]<time), other=0.).to(tl.float32).to(tl.float64)
        f=tl.load(w+c*4+k).to(tl.float32).to(tl.float64)
        acc=tl.fma(a,f[None,:],acc)
    bits=acc.to(tl.float32,fp_downcast_rounding="rtne").to(tl.uint32,bitcast=True)
    value=((bits+0x7fff+((bits>>16)&1))>>16).to(tl.uint16).to(tl.bfloat16,bitcast=True)
    dest=(b*8192+c[None,:])*(time+3)+i[:,None]
    tl.store(out+dest,value,i[:,None]<time)

def conv4(x,w):
    b,channels,t=x.shape
    if not (1<=b<=4 and channels==8192 and 1<=t<=4096 and x.transpose(1,2).is_contiguous()
            and x.dtype==w.dtype==torch.bfloat16 and w.is_contiguous() and w.shape==(8192,4)):
        raise ValueError('unexpected conv4 input')
    out=x.new_empty((b,8192,t+3))
    block=32 if t<512 else 64
    _conv4[(triton.cdiv(t,block),128,b)](x,w,out,t,block,64,num_warps=4)
    return out[...,:t]

def enable(model):
    from native_reader_qwen35_pilot import StockForwardFlaBackward
    old=StockForwardFlaBackward.forward
    def forward(ctx,x,w,bias):
        if (model.training and x.is_cuda and x.ndim==3 and x.size(0) in (1,4)
                and x.size(1)==8192 and 64<=x.size(2)<=4096 and x.dtype==w.dtype==torch.bfloat16
                and w.shape==(8192,4) and bias is None and w.is_contiguous() and x.transpose(1,2).is_contiguous()):
            ctx.save_for_backward(x,w,bias)
            return conv4(x,w)
        return old(ctx,x,w,bias)
    StockForwardFlaBackward.forward=staticmethod(forward)
