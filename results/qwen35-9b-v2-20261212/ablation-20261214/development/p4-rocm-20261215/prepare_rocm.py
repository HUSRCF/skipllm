from pathlib import Path
import collections,sys,json,shutil,hashlib
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
import p4
from p4 import check,read,read_jsonl,commit,seal,digest
D=p4.D; B=BASE/'bundle'
cfg=p4.inputs()
check(cfg['merged'] is False and cfg['greedy'] and cfg['cap']==384 and cfg['shards']==8,'plan')
original=read(D/'plan.json')
for n,h in original['sha256'].items():check(digest(D/n)==h,n)
extra=read(D/'arc-registry.json')
check(extra['original_manifest']==digest(D/'plan.json') and digest(D/'arc-candidates.jsonl')==extra['pool_sha256'],'arc')
q=read_jsonl(p4.F/'questions.jsonl'); pp=read_jsonl(p4.F/'prompts.jsonl')
dev=read_jsonl(D/'p1-prompts.jsonl')
check(len(q)==cfg['mcq_candidates']==3796 and len(pp)==len(q)*2,'size')
check(len(set(x['origin'] for x in q))==len(q) and not ({x['origin'] for x in q}&{x['origin'] for x in dev}),'overlap')
check(len({x['id'] for x in pp})==len(pp),'IDs')
stem=lambda x:''.join(x.casefold().split())
check(len({stem(x['stem']) for x in q})==len(q),'duplicate stems')
for n,r in enumerate(q):
    check(r['id'].startswith('patch:train:mcq:') and r['domain']=='science_mcq' and len(set(r['options']))==4,'contamination')
    off=1+int(p4.rank(r['id'])[:6],16)%3
    check(r['rotated']=='ABCD'[('ABCD'.index(r['answer'])-off)%4] and r['rotated']!=r['answer'],'rotation')
    for j,shift in enumerate((0,off)):
        x=pp[2*n+j]; options=r['options'][shift:]+r['options'][:shift]
        text=r['stem']+'\n'+'\n'.join(f'{a}) {s}' for a,s in zip('ABCD',options))
        prompt='Solve the problem with a short derivation. End with one line that starts with ####, followed only by the choice letter A through D.\n\nQuestion: '+text+'\nSolution:'
        check(x==dict(id=r['id']+'/'+str(j),partition='train',messages=[dict(role='user',content=prompt)]),'prompt')
tok=p4.load_tokens()
tokens=[tok.apply_chat_template(x['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for x in pp]
check(max(map(len,tokens))+384<=2048,'length')
check(all('<think>\n\n</think>\n\n' in tok.decode(x[-12:]) for x in tokens),'nonthinking')
for n in range(8):
    p=B/f'input-{n}';p.mkdir(exist_ok=True)
    rows=pp[n::8]
    commit(p/'train-prompts.jsonl',rows)
    seal(p/'plan.json',dict(questions=len(rows),model_config_sha256=digest(p4.MODEL/'config.json'),
              sha256={'train-prompts.jsonl':digest(p/'train-prompts.jsonl')},prompt_token_sha256=hashlib.sha256(json.dumps(tokens[n::8]).encode()).hexdigest(),
              base_plan_sha256=digest(p4.F/'plan.json'),shard=n,engine='rocm-transformers-greedy',cap=384,max_model_len=2048,
              batch_questions=64,enable_thinking=False,precision='bf16',merged=False))
print('OK',len(pp),max(map(len,tokens)),collections.Counter(x['subject'] for x in q))
