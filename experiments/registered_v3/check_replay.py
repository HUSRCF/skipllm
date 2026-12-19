"""CPU regression test. Pass the registered-v3 directory for the full bank check."""
import sys, torch, numpy as np, json, hashlib
from pathlib import Path
from qwen_v3_external_baselines import replay_rank_slice, chunked_ce_sum, build_replay_schedule
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for name in (['train-tokenized-9b','qwen35-4b-seam-t1024/stage2'] if len(sys.argv)>1 else []):
    path=Path(sys.argv[1])/name
    m=json.loads((path/'sft-data-manifest.json').read_bytes())
    assert m['context']==1024 and m['train_questions']//64*2==1966
    for f,h in m['sha256'].items():assert sha(path/f)==h,f
    schedule=build_replay_schedule(m,1966,4,3417)
    bank=np.memmap(path/'fineweb-train-1024.u32',dtype='<u4',mode='r',shape=(m['fineweb_train_rows'],1025))
    for step in schedule:
        for i in range(4):
            x0,y0,n=replay_rank_slice(bank,step,i,4,'cpu')
            x1,y1,n1=replay_rank_slice(bank,step,2*i,8,'cpu')
            x2,y2,n2=replay_rank_slice(bank,step,2*i+1,8,'cpu')
            assert n==n1==n2==4096 and torch.equal(x2,x0) and torch.equal(x1,x0[:,:512])
            assert (y2[:,:512]==-100).all() and torch.equal(torch.cat([y1,y2[:,512:]],1),y0)
    print('OK',name,'1966 updates, 7864 full-context rows, file hashes, inputs and labels')
torch.manual_seed(3417)
bank=np.random.default_rng(12).integers(0,43,(4,33))
def grad(w):
    a=emb.clone().requires_grad_()
    losses=[]
    for i in range(w):
        x,y,n=replay_rank_slice(bank,np.arange(4),i,w,'cpu')
        h=a[x].cumsum(1)*0.1
        loss,nvalid=chunked_ce_sum(h,a,y,recompute_vocab=False)
        assert nvalid==128//w
        losses.append(loss/n)
    value=torch.stack(losses).sum()
    value.backward()
    return value.detach(),a.grad
emb=torch.randn(43,7)
for u,v in zip(grad(4),grad(8)):
    torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-5)
    print('replay causal loss/gradient max delta',torch.max(abs(u-v)).item())
