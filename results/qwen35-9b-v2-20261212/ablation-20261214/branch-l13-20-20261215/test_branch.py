"""Test gradient paths with the production model methods and inexpensive CPU layers."""
import os,sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from qwen_native_multiskip import NativeMultiSkipLM
from types import SimpleNamespace
from torch import nn

class Block(nn.Linear):
    def forward(self, x, *args, **kw):
        return x+0.08*super().forward(x).tanh()

class Rotary(nn.Module):
    def forward(self, x, positions):
        return torch.ones_like(x), torch.zeros_like(x)

torch.manual_seed(3417)
torch.set_num_threads(1)
width=16
model=NativeMultiSkipLM(SimpleNamespace(config=SimpleNamespace(hidden_size=width),
    embed_tokens=nn.Embedding(32,width),rotary_emb=Rotary(),norm=nn.LayerNorm(width),
    layers=nn.ModuleList([Block(width,width) for _ in range(32)])),
    lm_head=nn.Linear(width,32,bias=False),long_seq_ckpt_threshold=3).train()
model.freeze_for_seam()
ids=torch.arange(2,18).reshape(1,-1)
assert not model.forward_writer(ids)[0].requires_grad
model.open_branch()
paths=[model.writer[12:],model.middle[:4],model.middle[4:]]
def active(m):
    return any(p.grad is not None and p.grad.abs().max()>0 for p in m.parameters())
for length in [50,3]:
    model.long_seq_ckpt_threshold=length
    for name in ['router','dense20','dense24','dense28','dense32','nested','direct']:
        model.zero_grad(set_to_none=True)
        h,rot,pos,scores=model.forward_writer(ids)
        taps=model.dense_taps(h,rot,pos)
        if name=='router':
            scores.float().square().mean().backward()
            assert active(model.route) and not any(active(p) for p in paths)
            continue
        if name=='nested':
            masks=tuple((ids%4 >= gate) for gate in (1,2,3))
            output=model.nested_middle(h,rot,pos,masks)
        elif name=='direct':
            output=model.full_middle_features(h,rot,pos)
        else:
            output=taps[(int(name[5:])-20)//4]
        model.logits(model.tail_features(output,rot,pos)).square().mean().backward()
        assert [active(p) for p in paths]==[True,name!='dense20',False],name
        assert not active(model.embed_tokens) and not active(model.writer[:12]) and not active(model.lm_head)
        assert active(model.tail) and active(model.norm) and not active(model.route)
print('PASS: no gradient from route to writer, CE paths via 20/24/28/32, direct and nested, both checkpoint modes')
