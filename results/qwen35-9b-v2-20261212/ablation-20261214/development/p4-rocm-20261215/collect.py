"""Resume the P4 training-only queue. Check every remote receipt before local acceptance."""
import collections,datetime,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import p4
from p4 import digest,commit,check,read,read_jsonl,seal,rank
F=p4.F
B=HERE/'bundle'
IN=HERE/'returned'
REMOTE='/media/P4501/skipllm-runs/qwen35-9b-v2-20261212/ablation-20261214/p4-rocm-20261215'
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def atomic(f,x):
    t=f.with_suffix('.pending')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
    t.replace(f)
def verify_bundle():
    for line in (B/'BUNDLE.SHA256').read_text().splitlines():
        h,name=line.split('  ')
        check(digest(B/name)==h,'unexpected local bundle change')
    p=p4.inputs()
    assert p['mcq_candidates']==3796 and p['merged'] is False
    prompts=read_jsonl(F/'prompts.jsonl')
    shards=[]
    for i in range(8):
        d=B/f'input-{i}'
        pl=read(d/'plan.json')
        check(pl['base_plan_sha256']==digest(F/'plan.json') and pl['shard']==i and pl['cap']==384 and pl['batch_questions']==64,'source')
        shard=read_jsonl(d/'train-prompts.jsonl')
        check(shard==prompts[i::8] and len(shard)==949,'unregistered shard')
        shards.append([p['id'] for p in shard])
    return shards

def sync():
    command=['rsync','-rt','--timeout=90','--exclude=*.tmp','--exclude=*.part','-e','ssh -T -o BatchMode=yes -o ConnectTimeout=12']
    subprocess.run([*command,'DiamondHill:'+REMOTE+'/output/',str(IN)+'/'],check=True,timeout=135)
    return subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','DiamondHill',
        'cd '+REMOTE+' && (sha256sum bundle/BUNDLE.SHA256; tail -1 controller.log; if tmux has-session -t "=skipllm-p4-1215" 2>/dev/null; then echo live; else echo ended; fi; cat /sys/devices/system/edac/mc/mc*/ue_count)'],timeout=45,text=True).splitlines()

def inventory(shards):
    done={};rows={};batches=[];count=[];errors=[]
    for i,ids in enumerate(shards):
        d=IN/f'shard-{i}';got=[];times=[]
        log=IN/f'worker-{i}.log'
        if log.exists() and 'Traceback (most recent call last)' in log.read_text(errors='replace'):
            errors.append(i)
        for start in range(0,len(ids),64):
            path=d/f'batch-{start:06d}.jsonl'
            meta=path.with_suffix('.meta.json')
            if not (meta.exists() and path.exists()):break
            info=read(meta)
            check(info['raw_sha256']==digest(path),'batch hash mismatch')
            x=read_jsonl(path)
            check([r['id'] for r in x]==ids[start:start+64],'prompt order')
            check(info['samples']==info['questions']==len(x) and info['generated_tokens']==sum(z['completion_tokens'] for z in x),'batch counts')
            for z in x:
                check(z['sample']==0 and z['finish_reason'] in ('stop','length') and 1<=z['completion_tokens']<=384,'completion')
                check(z['finish_reason']!='length' or z['completion_tokens']==384,'invalid limit')
                check(z['id'] not in rows,'duplicate')
                rows[z['id']]=dict(id=z['id'],text=z['text'],reason=z['finish_reason'])
            times.append(info['generation_seconds']);got.extend(x)
        count.append(len(got));batches+=times
        meta=d/'shard-meta.json';raw=d/'raw.jsonl'
        if meta.exists() and raw.exists() and len(got)==len(ids):
            v=read(meta)
            check(v['raw_sha256']==digest(raw) and v['plan_sha256']==digest(B/f'input-{i}'/'plan.json'),'shard hash')
            check(v['device']==i and v['questions']==v['traces']==len(ids) and v['gdn_kernel'].startswith('fla.'),'shard config')
            check(read_jsonl(raw)==got,'inconsistent batch output')
            done[str(i)]=dict(sha256=digest(meta),**v)
    return done,rows,count,batches,errors

def evaluate(bank,rows,tok):
    seen=collections.Counter();passed=[];classes=collections.defaultdict(collections.Counter)
    for item in bank:
        i=item['id']
        if i+'/0' not in rows or i+'/1' not in rows:continue
        group=classes[item['subject']]
        group['paired']+=1;seen['paired']+=1
        x,y=rows[i+'/0'],rows[i+'/1']
        assert item['rotated']!=item['answer']
        if not p4.valid(x,item['answer']):reason='original'
        elif not p4.valid(y,item['rotated']):reason='rotated'
        elif not 18<=len(tok.encode(x['text'].strip(),add_special_tokens=False))+1<=220:reason='compactness'
        else:reason='pass';passed.append(item)
        seen[reason]+=1;group[reason]+=1
    return dict(seen),dict(classes),passed

def finish(shards,done,rows,passed,bank,progress):
    check(len(done)==8 and len(rows)==7592 and progress['counts']['paired']==3796,'incomplete rollout')
    provenance=dict(source_plan_sha256=digest(F/'plan.json'),bundle_sha256=digest(B/'BUNDLE.SHA256'),
        backend='DiamondHill MI250, stock 9B BF16, Transformers SDPA and FLA',shards=done,
        cap=384,enable_thinking=False,sampling=False,order='original within each stride-8 shard',
        manual_review_required=True,merged=False,training_eligible=False)
    seal(F/'rocm-source.json',provenance)
    for i,ids in enumerate(shards):
        parts={}
        for j in range(0,len(ids),96):
            path=F/f'raw-{i}-{j}.jsonl'
            commit(path,[rows[k] for k in ids[j:j+96]])
            parts[path.name]=digest(path)
        seal(F/f'shard-{i}.done.json',dict(plan=digest(F/'plan.json'),hashes=parts,source=digest(F/'rocm-source.json')))
    p4.aggregate()
    selected=read_jsonl(F/'science-mcq.verified.jsonl')
    target=read(F/'plan.json')['targets']['science_mcq']
    order=sorted(passed,key=lambda x:(x['subject']=='ARC-Easy',rank(x['id'])))
    check([x['id'] for x in selected]==[r['id'] for r in order[:target]],'priority')
    check(len(set(x['source_id'] for x in selected))==len(selected),'duplicate source')
    strict=[]
    for x in selected:
        check(x['partition']=='train' and x['dataset']=='science_mcq' and x['completion']==rows[x['id']+'/0']['text'].strip(),'source generation')
        strict.append({**x,'requires_manual_review':True,'training_eligible':False,'merged':False})
    commit(HERE/'science-mcq.review.jsonl',strict)
    receipt=read(F/'completed.json')
    check(receipt['passed']==len(passed) and not receipt['merged'] and receipt['sha256']==digest(F/'science-mcq.verified.jsonl'),'parent')
    result=dict(**receipt,source_sha256=digest(F/'rocm-source.json'),by_subject=progress['by_subject'],
        completed_at=now(),review_sha256=digest(HERE/'science-mcq.review.jsonl'),review_only=True,
        raw_count=len(rows),truncated=progress['truncated'],supervised_tokens=sum(x['completion_tokens'] for x in selected))
    seal(HERE/'done.json',result)
    print(now(),'review ready',len(selected),'shortfall',receipt['shortfall'],flush=True)

def main():
    if (HERE/'done.json').exists():
        check(digest(HERE/'science-mcq.review.jsonl')==read(HERE/'done.json')['review_sha256'],'review changed')
        return
    shards=verify_bundle();tok=p4.load_tokens()
    bank=read_jsonl(F/'questions.jsonl')
    for _ in range(300):
        try:status=sync()
        except subprocess.SubprocessError as ex:
            print(now(),'transfer failure',type(ex).__name__,flush=True);time.sleep(40);continue
        check(status[0].split()[0]==digest(B/'BUNDLE.SHA256'),'remote bundle mismatch')
        done,rows,count,times,errors=inventory(shards)
        counters,subjects,passed=evaluate(bank,rows,tok)
        pr=dict(updated=now(),remote=status[2],received=len(rows),target=7592,finished_shards=len(done),
               per_shard=count,counts=counters,by_subject=subjects,errors=errors,ue=status[3:5],
               truncated=sum(x['reason']=='length' for x in rows.values()),merged=False,training_eligible=False)
        atomic(HERE/'progress.json',pr)
        print(now(),len(rows),count,counters,'errors',errors,flush=True)
        if len(done)==8:
            finish(shards,done,rows,passed,bank,pr);return
        time.sleep(25)
    raise RuntimeError('incomplete after bounded polling')
if __name__=='__main__':
    os.umask(0o077)
    with (F/'controller.lock').open('a') as w:
        fcntl.flock(w,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
