"""Run a single requested outer round. Backup only after the worker exits."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
from benchmark import checked, reader, rows_for, write, BASE

GROUP = BASE/'runs'
METHODS = ('sft_only','weight_adaptive','weight_svd_orthogonal','weight_pair',
           'weight_adaptive_random','weight_adaptive_iid','weight_svd_pair')


def command(m):
    if m not in METHODS:
        raise ValueError(m)
    return [sys.executable,'-u','-m','bbo_baseline','workflow','--methods',m,
            '--data','outputs/bbo_data','--model','outputs/sft_s0','--output',str(GROUP/m),
            '--dimension','32','--input-sequences','100','--refinement-rounds','5',
            '--outer-rounds','5','--search-steps','16','--directions','20',
            '--seed-batch-size','4','--samples-per-seed','4','--final-repeats','5',
            '--truth-budget','1000','--max-new-tokens','160','--train-epochs','1',
            '--train-batch-size','8','--prompt-length','8','--seed','0','--device','cuda']


def worker(args, env):
    # Colab displays kernel print() calls, but may hide inherited child stdout.
    with subprocess.Popen(args, cwd=BASE, env=dict(env, PYTHONUNBUFFERED='1'),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', bufsize=1) as child:
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, args)
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise


def status(m):
    root = GROUP/m/m
    complete = [i for i in range(1,6) if (root/f'outer_{i:02}/round_summary.json').exists()]
    n = len(list(root.glob('outer_*/*/finished.json')))
    print(f'{m} completed rounds {complete}, saved training and refinement stages {n}/29', flush=True)
    return complete,n


def pack(m):
    root=GROUP/m
    if m not in METHODS or not (root/'results.json').is_file():
        raise ValueError('No completed stages to archive.')
    with reader(root) as get:
        if checked(get)[0]!=m:
            raise ValueError('Method mismatch')
    rounds,n=status(m)
    name=f'es_v1_{m}_round{len(rounds):02}_stage{n:02}_{time.time_ns()}.zip'
    dest=BASE/'snapshots'
    dest.mkdir(exist_ok=True)
    path=dest/name
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file():
                z.write(f,'method/'+f.relative_to(root).as_posix())
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise IOError('ZIP integrity failure')
    print('Local checkpoint',path,flush=True)
    return path


def restore(path):
    path=Path(path)
    with reader(path) as get:
        m,_=checked(get)
    if m not in METHODS:
        raise ValueError('Select a checkpoint from the current experiment.')
    GROUP.mkdir(exist_ok=True)
    target=GROUP/m
    if target.exists():
        raise FileExistsError(f'{target} already exists. Resume in the current runtime without overwriting it.')
    with tempfile.TemporaryDirectory(dir=GROUP) as td, zipfile.ZipFile(path) as z:
        root=Path(td)/'method'
        names=set()
        for entry in z.infolist():
            key=entry.filename
            if (not key.startswith('method/') or '\\' in key or ':' in key or key in names
                or any(p in ('','.','..') for p in key.split('/'))
                or not (Path(td)/key).resolve().is_relative_to(root.resolve())):
                raise ValueError('Invalid archive path')
            names.add(key)
        z.extractall(td)
        rows_for(root)
        root.rename(target)
    status(m)
    return m


def run_round(m, outer, env):
    if m not in METHODS or outer not in range(1,6):
        raise ValueError('Invalid selection')
    complete,_=status(m)
    if outer in complete:
        print('Round complete. Use the separate backup cell to download it again.')
        return
    if complete!=list(range(1,outer)):
        raise ValueError('Restore the cumulative checkpoint for the preceding round.')
    rd=GROUP/m/m/f'outer_{outer:02}'
    stages=[f'refine_{i:02}' for i in range(1,6)]
    if outer>1:
        stages.insert(0,'train')
    remaining=sum(not (rd/name/'finished.json').is_file() for name in stages)
    if not remaining:
        raise RuntimeError('Stages complete but evaluation is missing. Save a checkpoint before proceeding.')
    worker(command(m)+['--max-stages',str(remaining)],env)
    if not (rd/'round_summary.json').is_file():
        raise RuntimeError('Round incomplete. Check the log.')
    return pack(m)


def table():
    with (BASE/'references/original.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for m in METHODS:
        if (GROUP/m/'results.json').exists():
            rows.extend(rows_for(GROUP/m))
    rows.sort(key=lambda r:(int(r['outer']),r['method']))
    write(BASE/'comparison.csv',rows)
    return rows
