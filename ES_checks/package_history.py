from pathlib import Path
import hashlib, zipfile, json, ast, sys
root=Path(__file__).resolve().parents[1]
code=root/'ES_adaptive'
sft=root/'llome/outputs/colab_sft_checkpoint'
archive=root/'bundles/rebuilt/ES_adaptive.zip'
archive.parent.mkdir(parents=True,exist_ok=True)
(root/'notebooks/rebuilt').mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for folder in ('basis','outputs/bbo_data','bbo_baseline','references'):
        for f in sorted((code/folder).glob('*')):
            if f.is_file():
                z.write(f,'ES_adaptive/'+f.relative_to(code).as_posix())
    for f in sorted(code.glob('*')):
        if f.is_file() and f.suffix in ('.py','.txt',''):
            z.write(f,'ES_adaptive/'+f.name)
    for f in sorted(sft.iterdir()):
        if f.suffix in ('.json','.safetensors'):
            z.write(f,'ES_adaptive/outputs/sft_s0/'+f.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print(len(z.namelist()),archive.stat().st_size)
sha=hashlib.sha256(archive.read_bytes()).hexdigest()
cells=[]
def add(text,kind='markdown'):
    c=dict(cell_type=kind,metadata={},source=text.strip().splitlines(keepends=True))
    if kind=='code':
        ast.parse(text.strip())
        c.update(execution_count=None,outputs=[])
    cells.append(c)
def run(text):
    add(text,'code')
add('# Project 2 · Ehrlich')
add('## 1. Experiment bundle')
run("""from pathlib import Path
import sys, os, hashlib, zipfile, io
from google.colab import files
assert (3,10)<=sys.version_info[:2]<=(3,12), 'Python 3.10-3.12 required'
BASE=Path('/content/ES_adaptive')
if not BASE.exists():
    uploaded=files.upload()
    assert len(uploaded)==1
    blob=next(iter(uploaded.values()))
    assert hashlib.sha256(blob).hexdigest()=='@SHA@', 'Select ES_adaptive.zip. Upload the checkpoint in cell 4.'
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall('/content')
    (BASE/'.bundle_id').write_text('@SHA@')
    del blob, uploaded
assert (BASE/'.bundle_id').read_text()=='@SHA@','Version mismatch. Keep the old checkpoint and use a fresh runtime.'
print('Ready. Existing progress is preserved.')""".replace('@SHA@',sha))
add('## 2. Runtime')
run("""from pathlib import Path
import os, sys, subprocess
from google.colab import files
BASE=Path('/content/ES_adaptive')
os.chdir(BASE)
if str(BASE) not in sys.path:
    sys.path.insert(0,str(BASE))
from colab_runner import METHODS, GROUP, status, worker, command, run_round, restore, pack, table
deps=BASE/'local_deps'
ENV=dict(os.environ, PYTHONPATH=str(deps)+os.pathsep+os.environ.get('PYTHONPATH',''),
         PYTHONUTF8='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
gpu_check="import torch; assert torch.cuda.is_available(), 'Select a GPU runtime.'; print(torch.__version__,torch.cuda.get_device_name(0))"
worker([sys.executable,'-c',gpu_check],ENV)
if not (deps/'.ok').exists():
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','--upgrade',
                    '--target',str(deps),'-r','requirements-colab.txt'],check=True)
worker([sys.executable,'-c',gpu_check+"; import numpy, cma; from bbo_baseline.lm import load_model; from bbo_baseline.history_es import basis; from bbo_baseline.provenance import checkpoint_digest; assert numpy.__version__=='1.26.4'; assert checkpoint_digest('outputs/sft_s0')==basis()[1]['initial_checkpoint']; print('SFT checkpoint and SVD verified')"],ENV)
worker([sys.executable,'test_history.py'],ENV)
(deps/'.ok').touch()
print('Initial model verified. No retraining needed.')""")
add('## 3. Method and budget')
run("""METHOD='sft_only'
assert METHOD in METHODS
print('Selected method',METHOD)
worker(command(METHOD)+['--plan-only'],ENV)
status(METHOD)
def go(number):
    path=run_round(METHOD,number,ENV)
    if path:
        files.download(str(path))""")
add('## 4. Optional restore')
run("""from colab_runner import reader, checked
assert not (GROUP/METHOD).exists(), 'Local progress found. Resume directly.'
uploaded=files.upload()
assert len(uploaded)==1
path=BASE/'incoming.zip'
path.write_bytes(next(iter(uploaded.values())))
del uploaded
with reader(path) as get:
    assert checked(get)[0]==METHOD, 'Method mismatch. Check cell 3.'
restore(path)""")
for i in range(1,6):
    add(f'## Outer round {i}/5')
    run(f"go({i})")
add('## Metrics by round')
run("""import pandas as pd
df=pd.DataFrame(table())
display(df[['outer','method','dim','inner_calls','truth_calls','best','simple_regret','feasibility','mean_feasible','hardware']])
print('best is the running maximum. mean_feasible is the cumulative mean oracle score of new feasible candidates. The three reference methods use a 64-dimensional soft prompt.')
print('Results saved to', BASE/'comparison.csv')""")
add('## Summary CSV')
run("files.download(str(BASE/'comparison.csv'))")
add('## Stage checkpoint')
run("files.download(str(pack(METHOD)))")
nb=dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3'),accelerator='GPU',colab=dict(name='colab_adaptive_es.ipynb')),nbformat=4,nbformat_minor=4)
(root/'notebooks/rebuilt/colab_adaptive_es.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
print(sha,len(cells))
