"""Small real Qwen3.5 layers. CPU exercises the same segmentation without CUDA capture."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys,torch
torch.set_num_threads(1)
from pathlib import Path
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
sys.path.insert(0,str(here.parent/'registered_v3'))
from qwen_v3_external_baselines import HardTruncLM
from qwen_native_skip import NativeSkipLM
from qwen_9b_multiskip_eval import load_module
from segmented import Decoder
mod=load_module('multi_test',root/'results/qwen35-9b-v2-20261212/ops-probes/code-formal/qwen_native_multiskip.py')
def equal(a,b):
    torch.testing.assert_close(a,b,atol=0,rtol=0)
def test(kind,b):
    torch.manual_seed(2137)
    c=Qwen3_5TextConfig(num_hidden_layers=24 if kind in ('dyn15_24','hardtrunc18') else 32, vocab_size=128,hidden_size=64,intermediate_size=112,head_dim=32,num_attention_heads=2,
        num_key_value_heads=1,linear_key_head_dim=16,linear_value_head_dim=16,linear_num_key_heads=2,linear_num_value_heads=4,
        rope_parameters={'rope_type':'default','rope_theta':1000000.,'partial_rotary_factor':.25,'mrope_section':[2,1,1]})
    c._attn_implementation='sdpa'
    tm=Qwen3_5TextModel(c)
    head=torch.nn.Linear(64,128,bias=False)
    m=(mod.NativeMultiSkipLM(tm,lm_head=head) if kind=='four' else
       HardTruncLM(tm,mode=kind,lm_head=head) if kind.startswith('hardtrunc') else
       NativeSkipLM(tm,kind,lm_head=head))
    m.eval().requires_grad_(False)
    thresholds=([0.03,-.04,.01] if kind=='four' else [.02]) if b==1 and m.is_dynamic else None
    r=Decoder(m,torch.ones(b,5,dtype=torch.long),thresholds,capture=False)
    cnt=0
    for n in [13,5,23]:
        x=torch.randint(2,128,(b,n))
        ref=m.make_cache()
        tok=m.prefill_and_first_token(x,ref)[:,-1].argmax(-1,keepdim=True)
        equal(tok,r.reset(x))
        for j,f in enumerate([20,32,24,28,20,24,32,28,None,None]):
            if not m.is_dynamic:f=m.full_depth
            if b>1 and f is None:f=24
            if kind=='four':
                gold,depth,scores=m.decode_step(tok,ref,n+j,thresholds=thresholds,force_depth=f)
            elif kind.startswith('hardtrunc'):
                gold,depth,_=m.decode_step(tok,ref,n+j)
            else:
                if m.is_dynamic and f is not None:f=m.full_depth if f==32 else m.short_depth
                gold,flag,val=m.decode_step(tok,ref,n+j,threshold=thresholds[0] if f is None else None,force_deep=f==m.full_depth if f else None)
                depth=m.full_depth if flag else m.short_depth
                scores=[val]
            val,actual,rs=r.step(f)
            assert actual==depth
            if f is None:assert rs.tolist()==list(scores)
            equal(val,gold)
            tok=gold[:,-1].argmax(-1,keepdim=True)
            equal(tok,r.token)
            for i,layer in enumerate(ref.layers):
                z=r.gdn_cache.layers[i] if i in r.linear else r.cache.layers[i]
                for k in ('recurrent_states','conv_states','keys','values'):
                    if getattr(layer,k,None) is not None:equal(getattr(layer,k),getattr(z,k))
            cnt+=1
    return cnt
with torch.inference_mode():
    report={f'{model}-{b}':test(model,b) for model,b in [('four',1),('four',4),('native32',1),('static24_l1_16_l25_32',1),('dyn20_32',1),('dyn15_24',1),('hardtrunc18',1),('hardtrunc24',1)]}
    print(report)
    assert all(report.values())
    assert not torch.cuda.is_initialized()
