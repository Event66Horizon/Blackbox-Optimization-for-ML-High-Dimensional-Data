import json,ast,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
lm=(p.parent/'llome/bbo_baseline/lm.py').read_text(encoding='utf8')
code=(p/'probe_source.py').read_text(encoding='utf-8-sig')+'\n'+lm[lm.index('def context_limit'):lm.index('class SoftPromptObjective')]+"\nif __name__=='__main__': run(Path('r3_eval'))\n"
ast.parse(code)
(p/'run_probe.py').write_text(code,encoding='utf8')
with (p/'frozen_r3.zip').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
cells=[]
def add(s,md=False):
    c=dict(cell_type='markdown' if md else 'code',metadata={},source=s.splitlines(True))
    if not md:
        ast.parse(s)
        c.update(outputs=[],execution_count=None)
    cells.append(c)
add("""# Frozen model evaluation on the synthetic Ehrlich task
""",True)
add("""import sys, subprocess, os, hashlib, zipfile
from pathlib import Path
os.chdir('/content')
bundle=Path('frozen_r3.zip')
assert bundle.is_file(),'Upload frozen_r3.zip to the Files panel and wait for completion.'
with bundle.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='DIGEST','Verify that the correct archive finished uploading.'
with zipfile.ZipFile(bundle) as z: z.extractall('r3_eval')
print('Archive verified. Four models ready.')
deps=Path('/content/r3_eval/deps')
subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(deps),'--no-deps','--upgrade',
    'transformers==4.41.2','tokenizers==0.19.1','huggingface-hub==0.32.6','safetensors>=0.4.3','regex','tqdm'],check=True)
print('Dependencies ready. No restart required.')""".replace('DIGEST',digest))
add("Path('run_probe.py').write_text("+repr(code)+",encoding='utf8')\n"+"""subprocess.run([sys.executable,'-u','run_probe.py'],check=True,env=dict(os.environ,PYTHONPATH=str(deps),HF_HUB_OFFLINE='1',USE_TF='0',USE_FLAX='0'))""")
add("""from google.colab import files
print(Path('frozen_summary.csv').read_text())
files.download('frozen_results.zip')""")
nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python'}},nbformat=4,nbformat_minor=4)
(p/'colab_test.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
