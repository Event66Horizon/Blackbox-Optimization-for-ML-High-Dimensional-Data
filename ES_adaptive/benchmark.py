"""Read-only analysis of completed outer rounds. Supports old and new run ZIPs."""
import csv, json, zipfile, hashlib, math
from pathlib import Path
from statistics import mean
from contextlib import contextmanager
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.io import read_jsonl

BASE = Path(__file__).resolve().parent
DATA = BASE/'outputs'/'bbo_data'
SFT = json.loads((BASE/'basis/delta.json').read_text())['initial_checkpoint']


@contextmanager
def reader(path):
    if path.is_dir():
        yield lambda name:(path/name).read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            manifests = [n for n in z.namelist() if n.split('/')[-1]=='manifest.json']
            if len(manifests)!=1:
                raise ValueError('Expected a single result manifest')
            prefix = manifests[0][:-len('manifest.json')]
            yield lambda name:z.read(prefix+name)


def checked(get):
    manifest = json.loads(get('manifest.json'))
    if (manifest['checkpoint_sha256']!=SFT or manifest['oracle_state_id']!=load_oracle(DATA).state_id
        or any(hashlib.sha256((DATA/n).read_bytes()).hexdigest()!=digest
               for n,digest in manifest['input_sha256'].items())):
        raise ValueError('Incompatible initial data or model')
    p = manifest['parameters']
    expected = dict(input_sequences=100, refinement_rounds=5, samples_per_seed=4,
                    final_repeats=5, seed=0, truth_budget=1000, max_new_tokens=160,
                    train_epochs=1, train_batch_size=8, seed_batch_size=4,
                    directions=20, search_steps=16, prompt_length=8, outer_rounds=5)
    if any(p[k]!=v for k,v in expected.items()) or len(p['methods'])!=1:
        raise ValueError('Expected one standard 10055 run, seed 0')
    method, = p['methods']
    if method=='diagonal_vr' and p.get('vr_kl_limit')!=0:
        raise ValueError('Only the KL-off VR reference is used here')
    if method!='sft_only' and p['dimension']!=(32 if method.startswith('weight_') else 64):
        raise ValueError('Wrong coordinate count')
    return method,manifest


def rows_for(path):
    rows = []
    with reader(path) as get:
        m,manifest=checked(get)
        p=manifest['parameters']
        seen=set()
        cumulative=[]
        calls=0
        for i,row in enumerate(json.loads(get('results.json'))['rounds'],1):
            prefix=f'{m}/outer_{i:02}/'
            scores = [json.loads(x) for x in get(prefix+'evaluation/final_truth.jsonl').splitlines()]
            unique = {tuple(r['particle']) for r in scores}
            if len(unique)!=len(scores) or seen & unique:
                raise ValueError('Duplicate evaluations')
            seen.update(unique)
            vals=[r['true_score'] for r in scores if r['feasible']]
            cumulative.extend(vals)
            calls+=row['inner_objective_calls']
            if not (row['outer_round']==i and row['method']==m and row['candidate_records']==10000
                    and row['new_oracle_calls']==len(scores)<=1000 and row['feasible_count']==len(vals)
                    and row['inner_objective_calls']==(0 if m=='sft_only' else 1600)
                    and row['inner_oracle_calls']==0 and row['cumulative_new_oracle_calls']==len(seen)
                    and max([.0625]+cumulative)==row['best_after_evaluation']):
                raise ValueError('Inconsistent round metrics')
            rows.append(dict(method=m,outer=i,hardware=manifest['hardware'],dim=p['dimension'] if m!='sft_only' else 0,
                 inner_calls=calls,truth_calls=len(seen),best=row['best_after_evaluation'],
                 simple_regret=1-row['best_after_evaluation'],feasible=len(cumulative),
                 feasibility=len(cumulative)/len(seen) if seen else None,
                 mean_feasible=mean(cumulative) if cumulative else None,
                 new_unique_this_round=row['unique_novel_candidates'],queries_this_round=len(scores),
                 reported_seconds=row['cumulative_search_seconds']+row['cumulative_training_seconds']))
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(paths, out):
    # One common input set, checkpoint, generation stream and 400 outputs per arm.
    # No downstream lineages, training, or feedback. Determine K BEFORE scoring.
    groups = {}
    anchor = None
    for path in paths:
        with reader(path) as get:
            m,_=checked(get)
            pre=f'{m}/outer_01/refine_01/'
            pre += json.loads(get(pre+'finished.json'))['attempt']+'/'
            cfg=json.loads(get(pre+'config.json'))
            if cfg['checkpoint_sha256']!=SFT or cfg['arguments']['seed']!=10100000:
                raise ValueError('Mismatched checkpoint or generation stream')
            for arm,label in [('no_prompt','sft_no_prompt'),('initial','soft_prompt_z0'),('final',m)]:
                raw=get(pre+arm+'_candidates.jsonl').splitlines()[:400]
                rows=[json.loads(line) for line in raw]
                keys=[(r['input_index'],r['input_particle']) for r in rows]
                if anchor is None:
                    anchor=keys
                if keys!=anchor or len(keys)!=400 or (label in groups and groups[label]!=rows):
                    raise ValueError('Controls not matched')
                groups[label]=rows
    oracle=load_oracle(DATA)
    history=read_jsonl(DATA/'labeled.jsonl')
    validate_history(oracle,history)
    known={tuple(r['particle']) for r in history}
    pools={}
    for name,rows in groups.items():
        seen=set(known)
        pool=[]
        for r in sorted(rows,key=lambda r:-r['proxy_score']):
            if r['syntax_valid'] and tuple(r['particle']) not in seen:
                pool.append(r['particle'])
                seen.add(tuple(r['particle']))
        pools[name]=pool
    k=min(map(len,pools.values()))
    if not k:
        raise ValueError('Empty matched audit')
    result=[]
    for name,pool in pools.items():
        vals=[v for v in oracle.score_many(pool[:k]) if math.isfinite(v)]
        result.append(dict(arm=name,generated=400,novel=len(pool),offline_evaluations=k,
                           feasible=len(vals),feasibility=len(vals)/k,mean_feasible=mean(vals) if vals else None,
                           best_audited=max(vals,default=None),above_initial_best=sum(v>.0625 for v in vals)))
    write(out/'audit.csv',result)


if __name__=='__main__':
    import sys
    paths=sorted(Path(sys.argv[1]).rglob('*outer05_complete*resume.zip'))
    out=BASE/'references'
    rows=[row for p in paths for row in rows_for(p)]
    if len(rows)!=15 or {r['method'] for r in rows}!={'fixed','diagonal','diagonal_vr'}:
        raise ValueError('Expected exactly three full archived runs')
    write(out/'original.csv',rows)
    audit(paths,out)
