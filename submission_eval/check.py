"""Run from E:/MLD with python submission_eval/check.py. Python stdlib only."""
from pathlib import Path
from zipfile import ZipFile
import json, random, math, statistics, csv, sys, hashlib
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'llome'))
from bbo_baseline.oracle import FrozenEhrlich, validate_history
from bbo_baseline.io import edit_prompt

def rows(z,n):
    return [json.loads(x) for x in z.read(n).splitlines() if x.strip()]

def save(name,a):
    with (out/name).open('w',encoding='utf-8',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(a[0]))
        w.writeheader()
        w.writerows(a)
    print(name,len(a))

base=root/'results/pilot/llome_diagonal_comparison_s0.zip'
with ZipFile(base) as z:
    oracle=FrozenEhrlich(json.loads(z.read('outputs/bbo_data/oracle_state.json')))
    initial=rows(z,'outputs/bbo_data/labeled.jsonl')
    validate_history(oracle,initial)
    train,valid=[rows(z,'outputs/bbo_data/'+n+'_pairs.jsonl') for n in ['train','valid']]
    inputs=lambda data:{tuple(r['input_particle']) for r in data}
    assert not inputs(train)&inputs(valid)
    print('train/validation pairs and inputs',len(train),len(valid),len(inputs(train)),len(inputs(valid)))
    initial_hashes={n:hashlib.sha256(z.read('outputs/bbo_data/'+n)).hexdigest() for n in ('labeled.jsonl','train_pairs.jsonl','valid_pairs.jsonl')}
def seqs(r):
    return {tuple(x['particle']) for x in r if x.get('particle') is not None}
known=seqs(initial)
exposed=set(known)
paths=sorted((root/'results/10055').glob('*/*_complete_resume.zip'))
methods=['fixed','diagonal','diagonal_vr']
files={}
for path in paths:
    with ZipFile(path) as z:
        n=next(n for n in z.namelist() if n.endswith('outer_01/round_summary.json'))
        m=n.split('/')[1]
        r=int(path.name.split('_outer')[-1][:2])
        files[m,r]=path
# Freeze audit scope at the submission snapshot to prevent later runs changing the holdout.
audit=[]
raw={}
for m,end in zip(methods,[5,5,3]):
    with ZipFile(files[m,end]) as z:
        assert json.loads(z.read('method/manifest.json'))['input_sha256']==initial_hashes
        prior=seqs(initial)
        for i in range(1,end+1):
            p=f'method/{m}/outer_{i:02}/'
            d=json.loads(z.read(p+'round_summary.json'))
            assert d['oracle_state_id']==oracle.state_id
            history=rows(z,p+'data/labeled.jsonl')
            truth=rows(z,p+'evaluation/final_truth.jsonl')
            new=seqs(truth)
            assert seqs(history)==prior and len(new)==len(truth)==1000 and not prior&new
            after=rows(z,p+'history_after.jsonl')
            assert seqs(after)==prior|new
            validate_history(oracle,after)
            assert all((oracle.score(x['particle']) if x['feasible'] else -math.inf)==(x['true_score'] if x['true_score'] is not None else -math.inf) for x in truth)
            known.update(new)
            prior.update(new)
            a=[x['true_score'] for x in truth if x['feasible']]
            audit.append(dict(method=m,outer=i,known_before=len(history),inner_calls=d['inner_objective_calls'],new_truth=len(new),prior_overlap=len(seqs(history)&new),feasible=len(a),best=max(a),mean_feasible=statistics.mean(a)))
            if i==3:
                raw[m]=rows(z,p+'evaluation/final_candidates.jsonl')
        for n in z.namelist():
            if n.endswith('candidates.jsonl') and '/evaluation/' not in n:
                exposed.update(seqs(rows(z,n)))
# Remove sequences with archived truth labels from the other local experiments, too.
extras=sorted([*(root/'bundles').glob('*.zip'), *(root/'results/pilot').glob('*.zip'), *(root/'results/kl_sweep/checkpoints').glob('*.zip'), *(root/'results/population_sweep/checkpoints').glob('*.zip')])
used=[]
for f in extras:
    with ZipFile(f) as z:
        for n in z.namelist():
            if n.endswith('_truth.jsonl'):
                known.update(seqs(rows(z,n)))
                used.append([str(f.relative_to(root)),n])
save('round_audit.csv',audit)
selected={}
sizes={}
for m in methods:
    seen=set(known)
    keep=[]
    for x in sorted((x for x in raw[m] if x['syntax_valid']),key=lambda x:-x['proxy_score']):
        t=tuple(x['particle'])
        if t not in seen:
            seen.add(t)
            keep.append(x)
    sizes[m]=len(keep)
    assert len(keep)>=500, sizes
    selected[m]=keep[:500]
print('residual counts',sizes)
# No further parameter fitting. Use exactly 500 per arm; report this cost separately.
scores=[]
summary=[]
for m in methods:
    assert not seqs(selected[m]) & known
    vals=[]
    for i,x in enumerate(selected[m],1):
        y=oracle.score(x['particle'])
        ok=math.isfinite(y)
        if ok: vals.append(y)
        scores.append(dict(method=m,rank=i,particle=json.dumps(x['particle']),proxy=x['proxy_score'],feasible=ok,truth=y if ok else ''))
    summary.append(dict(method=m,pool=sizes[m],extra_calls=500,feasible=len(vals),feasible_rate=len(vals)/500,mean_feasible=statistics.mean(vals),best=max(vals),at_least_0_140625=sum(y>=.140625 for y in vals)))
    print(summary[-1])
save('additional_queries.csv',scores)
save('additional_summary.csv',summary)
(out/'audit_manifest.json').write_text(json.dumps(dict(oracle=oracle.state_id,initial_hashes=initial_hashes,archives=[str(files[m,i].relative_to(root)) for m,i in zip(methods,[5,5,3])],other_label_files=used,excluded_labels=len(known),distinct_additional=len({x['particle'] for x in scores})),indent=2),encoding='utf-8')

# Prospective frozen-model diagnostic. No new optimizer updates, no score-based tuning.
# Draw fresh synthetic inputs from the same task; require two feasible one-symbol
# edits at the same index, one improving and one not improving.
rng=random.Random(20261214)
blocked=known|exposed|seqs(selected['fixed']+selected['diagonal']+selected['diagonal_vr'])
probe=[]
calls=0
def draw(p):
    return rng.choices(range(len(p)),weights=p,k=1)[0]
attempts=0
while len(probe)<256:
    attempts+=1
    if attempts>50000: raise RuntimeError('Unexpectedly few eligible examples')
    x=[draw(oracle.initial)]
    for j in range(1,oracle.dim):
        x.append(draw(oracle.transition[x[-1]]))
    if tuple(x) in blocked: continue
    s=oracle.score(x)
    calls+=1
    k=rng.randrange(len(x))
    alternatives=[tuple(x[:k]+[v]+x[k+1:]) for v in range(oracle.num_states) if v!=x[k]]
    rng.shuffle(alternatives)
    pair={}
    for y in alternatives:
        if y in blocked: continue
        t=oracle.score(y)
        calls+=1
        if math.isfinite(t):
            pair.setdefault(t>s,(y,t))
            if len(pair)==2:break
    if len(pair)!=2:continue
    (a,sa),(b,sb)=pair[True],pair[False]
    assert sa>s>=sb
    blocked.update([tuple(x),a,b])
    probe.append(dict(x=x,good=a,other=b,sx=s,sg=sa,so=sb))
print('Probe generation',len(probe),attempts,calls)
p=out/'heldout.json'
p.write_text(json.dumps(dict(seed=20261214,oracle=oracle.state_id,draws=attempts,synthetic_label_calls=calls,items=probe)),encoding='utf-8')
if '--bundle' in sys.argv:
    with ZipFile(out/'frozen_r3.zip','w',compression=8,compresslevel=1) as package:
        package.write(p,p.name)
        for m in ['sft',*methods]:
            with ZipFile(base if m=='sft' else files[m,3]) as z:
                prefix='outputs/sft_s0/' if m=='sft' else f'method/{m}/outer_03/train/attempt_001/'
                for n in ('config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json','model.safetensors'):
                    package.writestr(m+'/'+n,z.read(prefix+n))
