"""Validate and retain branch checkpoints. Publish teacher-forced comparisons separately."""
import datetime, json, math, os, hashlib, sys
from pathlib import Path
D=Path(__file__).resolve().parent
S=D/'seam-l13_20'
A=D/'align-800'
R=D.parents[1]/'registered-optimized'
def require(b,reason):
    if not b: raise ValueError(reason)
def read(f):
    return json.loads(f.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def publish(f,s):
    if f.is_file():
        require(f.read_text()==s,'conflict '+str(f));return
    t=f.with_suffix('.pending')
    with t.open('w') as fp:
        fp.write(s);fp.flush();os.fsync(fp.fileno())
    os.replace(t,f)
    sync(f.parent)
def sync(d):
    fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def json_save(f,d):
    publish(f,json.dumps(d,indent=2,allow_nan=False)+'\n')
def check_curve(out,step,each,total,split):
    rows=[json.loads(v) for v in (out/'curve.jsonl').read_text().splitlines()]
    want=sorted({1,*range(each,step+1,each)} | ({split+1} if split and split<step else set()))
    require([r['step'] for r in rows]==want,'curve step discrepancy')
    for r in rows:
        j=r['step']
        require(r['total_steps']==total and r['fineweb_supervised_tokens']==16384*j,'schedule mismatch')
        require(all(math.isfinite(r[k]) for k in ('math_short_ce','math_inter_ce','math_deep_ce','grad_norm','route_loss','fineweb_4096_ce')),'nonfinite loss')
        require(r['route_ema']['updates']==dict(router=j*16,oracle=j*16),'incorrect EMA update count')
        l=r['group_lrs']
        require(len(l)==(4 if split and j>split else 2) and l[0]==l[1] and all(v==l[0]*.25 for v in l[2:]),'branch LR ratio')
        warm=1 if total==2 else 50 if total==600 else 150
        peak=5e-5 if split else 1.5e-5
        rate=peak*j/warm if j <= warm else peak*(.1+.45*(1+math.cos(math.pi*(j-warm)/(total-warm))))
        require(math.isclose(rate,l[0],rel_tol=1e-10),'unexpected LR restart')
    return rows
def check_resume(out,step,*,protect=False,verify=False):
    r=out/'resume'
    m=read(r/'latest.json')
    p=m['progress']
    require(p['step']==step and p['route_ema']['updates']==dict(router=step*16,oracle=step*16),'resume state')
    require(m['generation']==f'step-{step:06d}' and set(m['sha256'])=={'model.pt',*(f'rank-{i}.pt' for i in range(8))},'shard set')
    base=r/m['generation']
    if protect:
        dest=out/'boundary-400'
        root=dest/m['generation']; root.mkdir(parents=True,exist_ok=True)
    for name,h in m['sha256'].items():
        path=base/name
        require(path.is_file() and path.stat().st_size>0,'absent recovery shard')
        if verify:require(sha(path)==h,'checkpoint hash '+name)
        if protect:
            link=root/name
            if not link.exists():os.link(path,link)
            require(os.path.samefile(path,link),'unexpected recovery link')
    if protect:
        sync(root)
        publish(dest/'latest.json',(r/'latest.json').read_text())
        sync(dest);sync(out)
    return m
def checked_val(out,j):
    v=read(out/f'subval-step-{j}.json')
    require(v['subval_math_tokens']==33123 and all(math.isfinite(v[k]) and v[k]>0 for k in ['subval_inter_ce','subval_deep_ce','fineweb_4096_ce']),'validation')
    require(len(v['subval_fixed_ce'])==4 and all(math.isfinite(t) and t>0 for t in v['subval_fixed_ce'].values()),'fixed exits')
    return v
def scan_tensors(out,f,step):
    import torch
    a=torch.load(out/f,map_location='cpu',weights_only=True,mmap=True)
    require(a['step']==step and a['subval']==checked_val(out,step) and json.loads(json.dumps(a['design']))==read(out/'design.json'),'archive does not match')
    state=a['model']
    require('lm_head.weight' in state and all(p.dtype==torch.bfloat16 for p in state.values()),'bad archive dtype')
    require(sum(p.numel() for p in state.values())==8962200067,'model shape')
    for name,p in state.items():
        for v in p.view(-1).split(4*1024*1024):
            require(torch.isfinite(v).all().item(),name+' has invalid values')
def verify_switch(out,n):
    log=(out/'train.log').read_text(errors='replace')
    for rank in range(8):
        require(f'gradient and step checks passed on rank {rank}' in log,'missing optimizer transition')
    require(f'Resuming at step {n+1}/' in log and log.count('groups 2->4')>=8,'missing transition')
def compare(label,steps,arms):
    report={'type':'Exploratory teacher-forced CE. Warm-up question order and trainable range changed. Not a single variable effect.',
            'inputs':{},'steps':{}}
    for j in steps:
        record=report['steps'][j]={}
        for arm,path in arms.items():
            f=path/f'subval-step-{j}.json'
            v=read(f)
            require(v['subval_math_tokens']==33123,arm+' subval')
            record[arm]=v
            report['inputs'][arm+'/'+f.name]=sha(f)
    json_save(D/(label+'-comparison.json'),report)
def main(stage):
    if stage=='smoke':
        p=D/'smoke'
        check_curve(p,2,1,2,1)
        check_resume(p,1)
        verify_switch(p,1)
        require(read(p/'done.json')['total_steps']==2 and (p/'final.pt').stat().st_size>17_000_000_000,'smoke archive')
        json_save(D/'smoke-pass.json',{n:sha(p/n) for n in ['design.json','curve.jsonl','resume/latest.json','done.json']})
    if stage=='boundary':
        check_curve(S,400,10,600,400)
        checked_val(S,400)
        check_resume(S,400,protect=True)
    if stage=='seam':
        check_curve(S,600,10,600,400); verify_switch(S,400)
        val=checked_val(S,600)
        require(val==read(S/'done.json')['final_subval'],'wrong final subval')
        require(read(S/'boundary-400/latest.json')['progress']['step']==400,'400 not archived')
        scan_tensors(S,'final.pt',600)
        compare('seam',[400,600],{'branch':S,'v2-tail-only':R/'dynamic-seam'})
        paths=[S/'final.pt',S/'design.json',S/'done.json',S/'subval-step-600.json']
        publish(D/'SEAM.SHA256',''.join(f'{sha(f)}  {f.relative_to(D)}\n' for f in paths))
    if stage=='align':
        check_curve(A,800,10,3916,0)
        check_resume(A,800)
        require(read(A/'design.json')['init_checkpoint_sha256']==(D/'SEAM.SHA256').read_text().split()[0],'wrong initialization')
        scan_tensors(A,'step-0800.pt',800)
        compare('align',[400,800],{'branch-dp8':A,'v2-dp8':R/'dynamic','tail1-dp4':D.parent/'train-dp4-tail1','native32-dp4':R/'native32'})
        paths=[A/'step-0800.pt',A/'design.json',A/'resume/latest.json',D/'align-comparison.json',D/'seam-comparison.json',D/'SEAM.SHA256']
        json_save(D/'complete.json',dict(steps=[400,600,800],stage2_horizon=3916,full_training=False,
            sha256={str(p.relative_to(D)):sha(p) for p in paths}))
    print(now(),stage,'verified')
if __name__=='__main__':main(sys.argv[1])
