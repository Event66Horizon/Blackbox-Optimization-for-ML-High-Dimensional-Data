"""Offline rank statistics on archived scores. No training, generation or oracle calls."""
from pathlib import Path
import csv, json, math, statistics, sys, zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def ranks(x):
    if not all(map(math.isfinite,x)):
        raise ValueError('non-finite observation')
    order=sorted(range(len(x)),key=x.__getitem__)
    r=[0.0]*len(x)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[i]]==x[order[j]]:
            j+=1
        for k in order[i:j]:
            r[k]=(i+1+j)/2
        i=j
    return r

def rho(x,y):
    if len(x)!=len(y) or len(x)<2:
        raise ValueError('need matched observations')
    rx,ry=ranks(x),ranks(y)
    if min(len(set(rx)),len(set(ry)))<2:
        return None
    return statistics.correlation(rx,ry)

def write(name, rows):
    with (HERE/name).open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def archived():
    methods=['fixed','diagonal','diagonal_vr']
    runs={m:{} for m in methods}
    for path in (ROOT/'results/10055').glob('*/*_complete_resume.zip'):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith('/evaluation/final_truth.jsonl'):
                    _,method,outer,*_=n.split('/')
                    if method in runs and path.name.endswith(outer.replace('_','')+'_complete_resume.zip'):
                        r=int(outer.split('_')[-1])
                        if r in runs[method]:raise ValueError('duplicate run')
                        runs[method][r]=path
    rounds=sorted(set.intersection(*(set(s) for s in runs.values())))
    if not rounds:raise ValueError('no matched rounds')
    result=[]
    states=set()
    for r in rounds:
        for m in methods:
            path=runs[m][r]
            with zipfile.ZipFile(path) as z:
                p=f'method/{m}/outer_{r:02d}/'
                meta=json.loads(z.read('method/study_identity.json'))['parameters']
                assert meta['seed']=='0'
                if m=='diagonal_vr':assert meta['vr_kl_limit']=='0'
                summary=json.loads(z.read(p+'round_summary.json'))
                states.add(summary['oracle_state_id'])
                def read(n):return [json.loads(row) for row in z.read(p+n).splitlines()]
                truth=read('evaluation/final_truth.jsonl')
                history={tuple(row['particle']) for row in read('data/labeled.jsonl')}
                keys={tuple(row['particle']) for row in truth}
                assert not history & keys and len(keys)==len(truth)==summary['new_oracle_calls']==1000
                assert all(t['feasible']==(t['true_score'] is not None) for t in truth)
                valid=[t for t in truth if t['feasible']]
                x=[t['proxy_score'] for t in valid]
                y=[t['true_score'] for t in valid]
                assert len(x)==summary['feasible_count'] and max(y)==summary['best_new_score']
                result.append(dict(method=m,outer=r,selected=len(truth),feasible=len(x),distinct_true=len(set(y)),
                    rho_feasible=rho(x,y),source=path.name))
    assert len(states)==1
    write('project_proxy_truth.csv',result)
    return result

def from_medians(filename):
    # Optional statistical verification on previously published anonymous aggregate scores only.
    with open(filename,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        columns=['config_id','Ehr4','Ehr20','DHFR','TFBind8','TrpB']
        if reader.fieldnames!=columns:raise ValueError('use the template header')
        data=list(reader)
    ids=[row['config_id'].strip() for row in data]
    if len(data)!=64 or len(set(ids))!=64 or not all(ids):
        raise ValueError('expected 64 distinct matched rows')
    values={k:[float(row[k]) for row in data] for k in columns[1:]}
    result=[]
    for x in columns[1:3]:
        for y in columns[3:]:
            v=rho(values[x],values[y])
            if v is None: raise ValueError('undefined for constant scores')
            result.append(dict(synthetic=x,benchmark=y,spearman=v))
    write('recomputed_from_medians.csv',result)

if __name__=='__main__':
    assert ranks([7,9,7,1])==[2.5,4,2.5,1]
    assert math.isclose(rho([0,1,1],[1,2,3]),math.sqrt(3)/2)
    assert math.isclose(rho([1,2,3],[5,3,1]),-1)
    assert rho([1,1],[0,1]) is None
    if len(sys.argv)>1:
        from_medians(sys.argv[1])
    else:
        for row in archived():print(row)
