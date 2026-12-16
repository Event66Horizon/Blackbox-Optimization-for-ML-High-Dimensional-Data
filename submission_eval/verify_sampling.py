"""Replay the synthetic diagnostic from the saved manifest, without touching the test or checkpoints."""
from collections import Counter
import csv
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path
import random
import sys
from zipfile import ZipFile

if not __debug__:
    raise RuntimeError("Run without -O so all checks are active.")
out = Path(__file__).resolve().parent
root = out.parent
manifest = json.loads((out / 'audit_manifest.json').read_bytes())
raw = (out / 'heldout.json').read_bytes()
test = json.loads(raw)
assert test['seed'] == 20261214 and len(test['items']) == 256
with ZipFile(out / 'frozen_r3.zip') as package:
    assert package.read('heldout.json') == raw
    package_crc = {i.filename: i.CRC for i in package.infolist()}

def records(z, name):
    with z.open(name) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def particles(z, name):
    return {tuple(row['particle']) for row in records(z, name) if row.get('particle') is not None}

def check_weights(z, prefix, model):
    for file in ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
        assert z.getinfo(prefix + file).CRC == package_crc[model + '/' + file]

with ZipFile(root / 'results/pilot/llome_diagonal_comparison_s0.zip') as base:
    check_weights(base, 'outputs/sft_s0/', 'sft')
    for name, digest in manifest['initial_hashes'].items():
        assert hashlib.sha256(base.read('outputs/bbo_data/' + name)).hexdigest() == digest
    state = json.loads(base.read('outputs/bbo_data/oracle_state.json'))
    initial = particles(base, 'outputs/bbo_data/labeled.jsonl')
    for split in ('train','valid'):
        for row in records(base, f'outputs/bbo_data/{split}_pairs.jsonl'):
            assert all(tuple(row[key]) in initial for key in ('input_particle','target_particle'))
assert state['state_id'] == test['oracle'] == manifest['oracle']
assert state['task'] == dict(dim=32,num_states=32,num_motifs=4,motif_length=4,quantization=4,noise_std=0.0,random_seed=0)
assert state['initial_dist'] == [1/32]*32
known, candidates = initial.copy(), set()
pool3 = {}
for path in manifest['archives']:
    with ZipFile(root / path.replace(chr(92),'/')) as z:
        for name in z.namelist():
            if name.endswith('evaluation/final_truth.jsonl'):
                known.update(particles(z,name))
            if name.endswith('candidates.jsonl') and '/evaluation/' not in name:
                candidates.update(particles(z,name))
            if name.endswith('outer_03/evaluation/final_candidates.jsonl'):
                m = name.split('/')[1]
                pool3[m] = list(records(z,name))
                assert len(pool3[m]) == 10000
                prefix = f'method/{m}/outer_03/'
                assert json.loads(z.read(prefix+'data/oracle_state.json')) == state
                checkpoint = prefix+'train/attempt_001/'
                if checkpoint+'model.safetensors' not in z.namelist():
                    raise ValueError('Missing checkpoint in cumulative archive')
                check_weights(z,checkpoint,m)
for archive, member in manifest['other_label_files']:
    with ZipFile(root / archive.replace(chr(92),'/')) as z:
        known.update(particles(z,member))
assert len(known) == manifest['excluded_labels']
with (out/'additional_queries.csv').open(encoding='utf-8') as f:
    extra = list(csv.DictReader(f))
extra_set = {tuple(json.loads(r['particle'])) for r in extra}
assert len(extra_set) == manifest['distinct_additional'] and not extra_set & known

# Independent implementation specific to the fixed 4 x 4 task, quantization 4.
pi, trans = state['initial_dist'], state['transition_matrix']
patterns = [(motif, list(accumulate(gaps, initial=0)))
            for motif,gaps in zip(state['motifs'], state['spacings'])]
def score(x):
    if not pi[x[0]] or any(not trans[x[i-1]][x[i]] for i in range(1,32)):
        return None
    counts = [max(sum(x[start+off] == sym for off,sym in zip(offsets,motif))
                  for start in range(32-offsets[-1])) for motif,offsets in patterns]
    return math.prod(counts)/256

assert len(pool3)==3 and len(extra)==1500
for m,pool in pool3.items():
    unique = {}
    for row in sorted(pool,key=lambda r:-r['proxy_score']):
        if row['syntax_valid'] and tuple(row['particle']) not in known:
            unique.setdefault(tuple(row['particle']), row['proxy_score'])
    subset = [r for r in extra if r['method']==m]
    assert len(subset)==500
    for (x,v),r in zip(unique.items(),subset):
        assert tuple(json.loads(r['particle']))==x and float(r['proxy'])==v
        assert score(x)==(float(r['truth']) if r['truth'] else None)

excluded = known | candidates | extra_set
blocked = excluded.copy()
prng = random.Random(test['seed'])
stats = Counter()
detail = []
for draw in range(1,test['draws']+1):
    x = ()
    for _ in range(32):
        weights = pi if not x else trans[x[-1]]
        x += tuple(prng.choices(range(32),weights=weights))
    if x in blocked:
        stats['blocked_input']+=1
        continue
    sx = score(x)
    assert sx is not None
    stats['input_calls']+=1
    j = prng.randrange(32)
    replacements = [i for i in range(32) if i!=x[j]]
    prng.shuffle(replacements)
    pos = neg = None
    for symbol in replacements:
        y = x[:j]+(symbol,)+x[j+1:]
        if y in blocked:
            stats['blocked_edit']+=1
            continue
        stats['edit_calls']+=1
        sy = score(y)
        if sy is None:
            stats['infeasible_edit']+=1
            continue
        if sy>sx and pos is None:
            pos = y
        if sy<=sx and neg is None:
            neg = y
        if pos and neg:
            break
    if not (pos and neg):
        stats['no_pair']+=1
        continue
    record = dict(x=list(x), good=list(pos), other=list(neg), sx=sx, sg=score(pos), so=score(neg))
    assert record==test['items'][len(detail)]
    blocked.update((x,pos,neg))
    detail.append(dict(item=len(detail)+1,draw=draw,position_1based=j+1,original=x[j],
                       improving=pos[j],control=neg[j],sx=sx,sg=record['sg'],so=record['so']))
    stats['equal_control' if record['so']==sx else 'lower_control']+=1
assert len(detail)==256 and len(blocked-excluded)==768 and detail[-1]['draw']==test['draws']
assert stats['input_calls']+stats['edit_calls']==test['synthetic_label_calls']
results = dict(python=sys.version.split()[0],sha256=hashlib.sha256(raw).hexdigest(),
               draws=test['draws'],accepted=len(detail),initial_excluded=len(excluded),
               known=len(known),archived_candidate_sequences=len(candidates),
               distinct_test_sequences=len(blocked-excluded),**stats)
print(json.dumps(results,indent=2))
(out/'sampling_audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
with (out/'sampling_items.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(detail[0]))
    writer.writeheader()
    writer.writerows(detail)
