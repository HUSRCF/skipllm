from base import *
from math import comb
from statistics import mean
import numpy as np
P=index(rows(REG/'test-prompts.jsonl'))
T=read(HERE/'rows.json')
L=read(HERE/'prefill.json')
def exact(b,c):
 n=b+c
 return min(1.,2*sum(comb(n,i) for i in range(min(b,c)+1))/(1<<n))
def ci(n,b,c):
 out=np.random.default_rng(129).multinomial(n,[b/n,c/n,1-(b+c)/n],size=40000)
 return [round(float(v),3) for v in np.quantile((out[:,0]-out[:,1])*100/n,[.025,.975])]
def compare(ids,ref):
 h,t=T['hard'],T[ref]
 wins=sum(h[q]['ok'] and not t[q]['ok'] for q in ids)
 losses=sum(t[q]['ok'] and not h[q]['ok'] for q in ids)
 net=wins-losses
 subsets=collections.defaultdict(list)
 for q in ids:
  key=('both_truncated' if h[q]['trunc'] and t[q]['trunc'] else 'only_hard_truncated' if h[q]['trunc'] else 'only_ref_truncated' if t[q]['trunc'] else 'both_finished')
  subsets[key].append(q)
 counts={k:dict(n=len(s),wins=sum(h[q]['ok'] and not t[q]['ok'] for q in s),losses=sum(t[q]['ok'] and not h[q]['ok'] for q in s)) for k,s in subsets.items()}
 return dict(h=sum(h[q]['ok'] for q in ids),ref=sum(t[q]['ok'] for q in ids),n=len(ids),wins=wins,losses=losses,net=net,delta_pp=round(100*net/len(ids),4),p=exact(wins,losses),ci=ci(len(ids),wins,losses),completion=counts)
def stats(ids,k):
 t=T[k];n=len(ids)
 return dict(n=n,correct=sum(t[q]['ok'] for q in ids),truncated=sum(t[q]['trunc'] for q in ids),mean_output=mean(t[q]['tokens'] for q in ids),
     core=sum(t[q]['tag']=='v2_fixed_core' for q in ids),
     mean_decode_depth=sum(t[q]['depthsum'] for q in ids)/sum(t[q]['tokens']-1 for q in ids),
     decode_layer_tokens=mean(t[q]['depthsum'] for q in ids),
     prefill_layer_tokens=mean(L[q] for q in ids)*(18 if k in ('hard','static') else 24),
     total_layer_tokens=mean(t[q]['depthsum']+L[q]*(18 if k in ('hard','static') else 24) for q in ids))
def main():
 cohorts=collections.defaultdict(list)
 for q,p in P.items():
    ds=p['dataset']
    for k in ('all',ds,ds+'/'+p['category']):
        cohorts[k].append(q)
    if ds=='math':cohorts['math/'+p['level']].append(q)
    if p.get('qwen_reserved_263'):cohorts['reserved'].append(q)
    else:cohorts['without_reserved'].append(q)
    cohorts['prompt_'+('short' if L[q]<=80 else 'medium' if L[q]<=128 else 'long')].append(q)
    if not T['dyn'][q]['trunc'] and not T['hard'][q]['trunc']:cohorts['both_finished'].append(q)
    if T['dyn'][q]['ok']==False and T['hard'][q]['ok']==True:cohorts['hard_only_wins'].append(q)
    if T['dyn'][q]['ok']==True and T['hard'][q]['ok']==False:cohorts['online_only_wins'].append(q)
 out={}
 for name,ids in cohorts.items():
    out[name]=dict(per_arm={k:stats(ids,k) for k in T},paired={k:compare(ids,k) for k in T if k!='hard'})
    s=out[name]['paired']['dyn']
    print(name,s['n'],s['h'],s['ref'],s['net'],round(s['delta_pp'],2),format(s['p'],'.6g'),s['ci'])
 for k,v in out['all']['per_arm'].items():print(k, {name:round(y,3) for name,y in v.items()})
 print('both finished',out['all']['paired']['dyn']['completion'])
 assert all(out['all']['paired'][k]['wins']==read(ARMS['hard']/'summary.json')['paired_vs_v3']['candidate_minus_'+ARMS[k].name]['b_only_wins'] for k in T if k!='hard')
 dump('paired.json',out)
if __name__=='__main__':main()
