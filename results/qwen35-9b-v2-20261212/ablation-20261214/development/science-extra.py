"""Screen ARC train with the same protected sources and P1 + P4 exclusions."""
import runpy
globals().update({k:v for k,v in runpy.run_path(str(__import__('pathlib').Path(__file__).resolve().with_name('prepare.py'))).items() if not k.startswith('_')})
manifest=read(S/'sft-split-plan.json')['sha256']
for n in ('train-sft-top2.jsonl','subval-300.jsonl'):check(digest(S/n)==manifest[n],n)
training={r['id']:stem(r) for r in lines(S/'train-sft-top2.jsonl')}
idx=Index([('train',{},list(training.values())),('subval',{},[stem(r) for r in lines(S/'subval-300.jsonl')])])
m,s=load_protected_indexes(PANEL_LOCK)
_,bad,_=quarantine(ROOT,DATA)
src=V/'gsm1k-source/gsm1k.arrow'
check(digest(src)=='bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764','publisher hash')
with pa.memory_map(str(src)) as f:
    tab=pa.ipc.open_stream(f)
    for b in tab:
        for q in b.column(tab.schema.get_field_index('question')).to_pylist():add(idx,q)
for row in lines(C/'evalplus-dedup.jsonl'):add(idx,row['stem'])
for _ in range(200):
    if (D/'plan.json').exists():break
    time.sleep(5)
initial=read(D/'plan.json')
for n,h in initial['sha256'].items():check(digest(D/n)==h,n)
for x in lines(D/'p1-prompts.jsonl'):add(idx,stem(x))
for n in ('mcq-candidates','zh-candidates'):
    for x in lines(D/(n+'.jsonl')):
        for key in ('question','stem','english'):
            if x.get(key):add(idx,x[key])
results=[];hashes={}
exclude=re.compile(r'\b(?:figure|image|illustration|drawing|graph|table|diagram|passage|below|pictured|shown|data set|gun|bullet|rifle|explosive|weapon|bomb|pathogen|toxin|infectious|viral|virus|bacteria|gene|dna|rna|synthesi[sz]|dose|drug|nuclear|munition|attack|malware|password|exploit|injection|antibiotic|laboratory|culture|microbes?|chemical warfare|mutat\w+)\b|https?://|####|\uFFFD',re.I)
for level,expected in [('ARC-Challenge','e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb'),('ARC-Easy','b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5')]:
    f=D/'source'/(level+'.parquet');hashes[level]=digest(f)
    check(hashes[level]==expected,level)
    for r in sorted(pq.read_table(f).to_pylist(),key=lambda x:keyed(x['id'])):
        q=r['question'].strip();labels=r['choices']['label'];opts=[x.strip() for x in r['choices']['text']]
        if len(q)<32 or len(q)>850 or len(opts)!=4 or labels!=list('ABCD') or r['answerKey'] not in labels:continue
        if len(set(o.casefold() for o in opts))!=4 or not all(opts):continue
        text=q+'\n'+'\n'.join(f'{k}) {o}' for k,o in zip(labels,opts))
        if exclude.search(text) or len(text)>1200:continue
        if any(canonical_tokens(a) in bad or any(z.match(a) for z in [idx,m,s]) for a in (q,text)):continue
        add(idx,q);add(idx,text)
        source='arc-train:'+str(r['id'])
        results.append(dict(id='patch:train:mcq:'+keyed(source)[:24],domain='science_mcq',origin=source,subject=level,
                       question=text,answer=r['answerKey'],stem=q,options=opts))
commit(D/'arc-candidates.jsonl',results)
report=dict(original_manifest=digest(D/'plan.json'),source_sha256=hashes,script_sha256=digest(Path(__file__)),
           pool_sha256=digest(D/'arc-candidates.jsonl'),counts=dict(collections.Counter(x['subject'] for x in results)))
seal(D/'arc-registry.json',report)
pr(report)
