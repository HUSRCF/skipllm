from pathlib import Path
import json,statistics as st
a=Path(__file__).resolve().parent
dirs=[a/'registered-optimized'/arm for arm in ('dynamic-seam','dynamic','native32','static24')]+[a/'ablation-20261214'/('train-dp4-'+arm) for arm in ('short','tail1')]+[a.parents[1]/'branch-l13-20-20261215/readings'/arm for arm in ('seam-l13_20','align-800')]+[a/'train']
for d in dirs:
 print(d.name)
 if (d/'done.json').exists(): print('wall',json.load((d/'done.json').open())['wall_seconds'])
 for i in [0,400,600,800,1600,1958,2000,2035,2400,2800,3916]:
  f=d/f'subval-step-{i}.json'
  if f.is_file():
   x=json.load(f.open()); print(i,*x.get('subval_fixed_ce',{}).values(),x.get('subval_deep_ce'),x.get('subval_inter_ce'),x.get('fineweb_4096_ce'))
 if d.name in ['native32','static24']:continue
 rows=[json.loads(l) for l in (d/'curve.jsonl').read_text().splitlines()]
 for l,r in [(1,100),(301,400),(401,500),(501,600),(701,800),(2701,2800)]:
  sub=[x for x in rows if l<=x['step']<=r]
  if not sub:continue
  w=sum(x['math_inter_kl']*x['math_inter_kl_tokens'] for x in sub)/sum(x['math_inter_kl_tokens'] for x in sub)
  print('KL',r,len(sub),round(st.mean(x['math_inter_kl'] for x in sub),5),round(w,5),'grad',round(st.mean(x['grad_norm'] for x in sub),4), 'max',max(x['grad_norm'] for x in sub))
