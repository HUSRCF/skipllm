"""Preserve all logical groups, per-example losses and sequential EMA updates in batched execution."""
import torch
from torch.nn import functional as F

def partitions(indices,micros,pairs,limit,growth,max_rows=4):
    # Adjacent groups only. Keep the same training order and number of EMA updates.
    # All ranks derive these widths from the same CPU schedule.
    shape=[[((r['full_ids'].numel()-2)//16+1)*16 for r in group] for group in micros]
    plan=[]
    for i in indices:
        if not plan or plan[-1][0]<2*pairs or len(plan[-1])>=max_rows:
            plan.append((i,))
            continue
        trial=plan[-1]+(i,)
        padded=[max(shape[j][lane] for j in trial)*len(trial) for lane in range(4)]
        if max(padded)<=limit and sum(padded)<=growth*sum(sum(shape[j]) for j in trial):
            plan[-1]=trial
        else:
            plan.append((i,))
    return plan

def observe(ema,name,scores,ratios):
    # GPU resident masked order statistics. Retain the first (no previous threshold)
    # update and warm-up behavior of the reference algorithm.
    updates=ema.updates.get(name,0)
    if updates<ema.warmup or not updates or not scores.numel():
        return ema.observe(name,scores)
    previous=ema.boundaries[name]
    meet=scores>previous
    eligible=torch.stack((torch.ones_like(meet[:,0]),meet[:,0],meet[:,0]&meet[:,1]),dim=1)
    counts=eligible.sum(dim=0)
    table=scores.masked_fill(~eligible,torch.inf).sort(dim=0).values
    positions=ratios*(counts-1).clamp_min(0).float()
    low=positions.long()
    high=positions.ceil().long()
    lo=table.gather(0,low[None])[0]
    hi=table.gather(0,high[None])[0]
    current=torch.where(counts>0,lo.lerp(hi,positions-low),previous)
    estimate=previous.lerp(current,1.-ema.momentum)
    ema.boundaries[name]=estimate
    ema.updates[name]=updates+1
    return estimate

def bce_targets(deficits,tau):
    tests=deficits>tau
    survive0=tests[:,0]
    survive1=tests[:,1]&survive0
    eligible=torch.stack((torch.ones_like(survive0),survive0,survive1),1)
    raw=(deficits-tau).abs().clamp_min(1e-6)*eligible
    den=raw.sum(0)
    weights=raw/torch.where(den>0,den,torch.ones_like(den))
    return (tests & eligible).float(),weights

def plan_batch(model,world,running,meta,metric,deficits,mask,decoder,collect,targets,project):
    # One gather for a bucket. Reconstruct each logical DP4 cohort in rank order.
    layout,modes,_,_=meta
    group=getattr(model,'training_route_group',None)
    rank=torch.distributed.get_rank(group) if world>1 else 0
    sizes=[sum(col) for col in zip(*layout)]
    lengths=[row[rank] for row in layout]
    per_item=[]
    for x,online in zip(metric.split(lengths),modes,strict=True):
        if online and x.size(0):
            x=x+0.15*x.std(0,correction=0).clamp_min(1e-4)*torch.randn_like(x)
        per_item.append(x)
    joined,_=collect(torch.cat((deficits,torch.cat(per_item)),dim=1),world,sizes,group)
    grids=[part.split(cols) for part,cols in zip(joined.split(sizes),zip(*layout),strict=True)]
    y,w,masks=[],[],[]
    for i,(rows,online,where) in enumerate(zip(layout,modes,decoder.split(lengths),strict=True)):
        window=torch.cat([lane[i] for lane in grids],dim=0)
        start=sum(rows[:rank])
        sl=slice(start,start+rows[rank])
        orc=observe(running,'oracle',window[:,:3],model.route_ratios)
        tau=observe(running,'router',window[:,3:],model.route_ratios)
        label,weight=targets(window[:,:3],orc)
        y.append(label[sl])
        w.append(weight[sl])
        chosen=window[:,3:] if online else window[:,:3]
        masks.append(project(mask[i:i+1],where-i*mask.size(1),chosen,sl,tau if online else orc))
    return (torch.cat(y),torch.cat(w)),tuple(torch.cat(parts) for parts in zip(*masks,strict=True))

def per_item_loss(meta,ce,kl,ces,kls,skipped,weights,deep,inter,short,distill):
    # Exactly the single-question token-cap factor, including the *question's*
    # inter-KL normalizer. No weighting of the original CE diagnostic sums.
    _,_,lengths,eff=meta
    per_tok=(deep*ce[:,3]+inter*torch.cat(ces)+short*((.5*ce[:,:3]+.5*kl)*weights).sum(-1))
    values=per_tok.split(lengths)
    losses=torch.stack([v.sum() for v in values])
    if distill:
        ks=torch.stack([v.sum() for v in torch.cat(kls).split(lengths)])
        denom=torch.stack([v.sum() for v in skipped.split(lengths)]).clamp_min(1)
        losses=losses+distill*ce.new_tensor(lengths)*ks/denom
    return (losses*ce.new_tensor([e/n for e,n in zip(eff,lengths,strict=True)])).sum()
