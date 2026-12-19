from base import *
from pairs import exact

def main():
    x=read(HERE/'rows.json')
    gold={r['id']:str(r['answer']).strip() for r in rows(REG/'test-key.jsonl')}
    pairs=read(HERE/'paired.json')
    offline=pairs['all']['per_arm']
    assert read(ARMS['dyn']/'mode-report.json')['routing']['decode_mean_layers']==round(offline['dyn']['mean_decode_depth'],3)
    for a in ARMS:
        assert read(SFT[a if a!='full' else 'dyn']/'done.json')['math_supervised_tokens']==21119646
    hs=read(ARMS['hard']/'summary.json')
    for a in ('dyn','native','full','static'):
        ar=hs['paired_vs_v3']['candidate_minus_'+ARMS[a].name]
        stats=pairs['all']['paired'][a]
        assert ar['a_only_wins']==stats['losses'] and ar['b_only_wins']==stats['wins'] and abs(ar['mcnemar_exact_p']-stats['p'])<1e-12
    tests={}
    for name,test in [('exact_text',lambda q,t:t['pred']==gold[q]),('core_only',lambda q,t:t['tag']=='v2_fixed_core'),('official',lambda q,t:t['ok'])]:
        flags={k:{q:test(q,t) for q,t in byid.items()} for k,byid in x.items()}
        b=sum(flags['hard'][q] and not flags['dyn'][q] for q in gold)
        c=sum(flags['dyn'][q] and not flags['hard'][q] for q in gold)
        tests[name]={'correct':{k:sum(d.values()) for k,d in flags.items()},'wins':b,'losses':c,'net':b-c,'p':exact(b,c)}
    qset={a:[q for q in gold if x[a][q]['ok'] and not x[('hard' if a=='dyn' else 'dyn')][q]['ok']] for a in ('hard','dyn')}
    for a,idx in qset.items():
        other='dyn' if a=='hard' else 'hard'
        tests['only_'+a]=dict(n=len(idx),other_outcome=collections.Counter(x[other][q]['status'] for q in idx),
            full_also_correct=sum(x['full'][q]['ok'] for q in idx),
            full_and_native_correct=sum(x['full'][q]['ok'] and x['native'][q]['ok'] for q in idx))
    print(tests)
    dump('sensitivity.json',tests)
    # Read the archived per-arm report to avoid hard-coded online depth.
    depth={size:read(REF/size/'dynamic-online/mode-report.json')['routing']['decode_mean_layers'] for size in ['08b','4b']}
    dump('observed-depth.json',depth)
    print('Independent reference layer counts',depth)
    print('Layer-token differences',[(key,100*(offline['hard'][key]/offline['dyn'][key]-1)) for key in ['decode_layer_tokens','total_layer_tokens']])
if __name__=='__main__':main()
