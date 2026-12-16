"""Colab main experiment: fixed, variance-reduced diagonal, CMA-ES."""
import json
from pathlib import Path
import subprocess
import zipfile


def notebook():
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, id=f'colab-workflow-{len(cells)}', metadata={}, source=source.splitlines(True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    md = lambda source: add('markdown', source)
    code = lambda source: add('code', source)
    md('''# Colab: Three independent methods, 100 x 5 x 5 (v2)
''')
    md('## 1. Experiment code')
    code('''import sys, os, zipfile
from pathlib import Path
print('Python version:', sys.version)
assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Select a Python 3.10-3.12 runtime and rerun this cell.'
from google.colab import files
uploaded = files.upload()  # Select llome_bbo_colab_diagonal_v2.zip
name = next(n for n in uploaded if n.endswith('.zip'))
with zipfile.ZipFile(name) as z:
    assert 'llome/bbo_baseline/adaptive_vr.py' in z.namelist(), 'Select the v2 bundle with variance-reduced diagonal Gaussian.'
    root = Path('/content').resolve()
    for member in z.infolist():
        assert (root / member.filename).resolve().is_relative_to(root), 'Unsafe ZIP path'
    z.extractall(root)
del uploaded
print('Code extracted. Install dependencies in the next cell.')
''')
    md('''## 2. Dependencies
''')
    code('''import os, sys, subprocess
from pathlib import Path
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                '-r', '/content/llome/requirements-bbo.txt'], check=True)
Path('/content/llome/.colab_workflow_install_pid').write_text(str(os.getpid()))
print('Installation complete. Select Runtime > Restart session and continue from cell 3.')
''')
    md('## 3. Environment and model')
    code('''import os, sys, json, zipfile, shutil
from pathlib import Path
from google.colab import files
os.chdir('/content/llome')
if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
marker = Path('.colab_workflow_install_pid')
assert not marker.exists() or marker.read_text().strip() != str(os.getpid()), 'Restart the session after installation and rerun this cell.'
import numpy as np
import numpy.random
import torch, cma
assert np.__version__ == '1.26.4', 'Reinstall requirements-bbo.txt and restart the session.'
assert torch.cuda.is_available(), 'Select a GPU runtime.'
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, 'NumPy:', np.__version__, 'CMA:', cma.__version__)
DATA = Path('outputs/bbo_data').resolve()
MODEL = Path('outputs/sft_s0').resolve()
if not (MODEL / 'bbo_training.json').exists():
    uploaded = files.upload()  # Select the original llome_diagonal_comparison_s0.zip
    name = next(n for n in uploaded if n.endswith('.zip'))
    with zipfile.ZipFile(name) as z:
        assert 'outputs/sft_s0/bbo_training.json' in z.namelist(), 'Select the previous results archive containing the trained model.'
        root = Path.cwd().resolve()
        for member in z.infolist():
            if member.filename.startswith('outputs/sft_s0/') and not member.is_dir():
                target = (root / member.filename).resolve()
                assert target.is_relative_to(root), 'Unsafe ZIP path'
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    del uploaded
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.io import read_jsonl
print('Data check:', validate_history(load_oracle(DATA), read_jsonl(DATA / 'labeled.jsonl')))
print('Model and data ready. No retraining needed.')
''')
    md('''## 4. Shared experimental settings
''')
    code('''from tools.colab_workflow import run_colab_method, restore_method, backup_method
from tools.run_method import collect_results, MAIN_METHODS
GROUP = Path('/content/llome/outputs/colab_100_5_5_diagonal_v2_s0')
GROUP.mkdir(parents=True, exist_ok=True)
COMMON = ['--data', str(DATA), '--model', str(MODEL),
          '--input-sequences', 100, '--refinement-rounds', 5, '--outer-rounds', 5,
          '--search-steps', 20, '--directions', 16, '--seed-batch-size', 4,
          '--samples-per-seed', 4, '--final-repeats', 5, '--truth-budget', 1000,
          '--train-epochs', 1, '--train-batch-size', 8, '--seed', 0, '--device', 'cuda']
print('Output directory:', GROUP)
print('On the first run, skip the restore cell and select one method.')
''')
    md('''## Optional checkpoint restore
''')
    code('''uploaded = files.upload()  # Only when resuming in a new session
for name in uploaded:
    if name.endswith('.zip'):
        print('Restored:', restore_method(name, GROUP))
del uploaded
''')
    for method, label in [('fixed', 'Fixed Gaussian baseline'), ('diagonal_vr', 'Diagonal Gaussian with variance reduction and KL limit'), ('cma', 'CMA-ES')]:
        md(f'''## Method: {label}
''')
        code(f"run_colab_method('{method}', GROUP, COMMON, download=files.download, comparison_methods=MAIN_METHODS)\n")
    md('## Progress and comparison of three methods (no search)')
    code('''progress, rows = collect_results(GROUP, methods=MAIN_METHODS)
print(json.dumps(progress, ensure_ascii=False, indent=2))
if rows:
    import pandas as pd
    display(pd.DataFrame(rows)[['method', 'outer_round', 'best_after_evaluation',
        'improvement_over_initial', 'cumulative_new_oracle_calls', 'cumulative_inner_objective_calls']])
else:
    print('No method has completed all five rounds. Per-round results are saved separately.')
''')
    md('''## Download a method checkpoint again
''')
    code('''METHOD = 'fixed'  # Options: fixed, diagonal_vr, cma
archive = backup_method(GROUP, METHOD)
if archive:
    files.download(str(archive))
else:
    print('No experiment directory available for this method.')
''')
    md('## Export analysis results')
    code('''collect_results(GROUP, methods=MAIN_METHODS)
archive = Path('/content/llome_workflow_analysis.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in GROUP.rglob('*'):
        if p.is_file() and p.suffix not in ('.safetensors', '.bin', '.pt'):
            z.write(p, 'workflow_results/' + p.relative_to(GROUP).as_posix())
    for p in DATA.glob('*.json*'):
        z.write(p, 'initial_data/' + p.name)
files.download(str(archive))
''')
    return dict(cells=cells, metadata=dict(colab=dict(name='colab_bbo_diagonal_v2.ipynb'),
        kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)


def main():
    root = Path(__file__).resolve().parents[1]
    nb = root / 'colab_bbo_diagonal_v2.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', 'ls-files'], cwd=root, text=True).splitlines()
    paths = {root / p for p in tracked}
    for folder, pattern in [('bbo_baseline', '*.py'), ('tests', 'test_bbo*.py'), ('tools', '*.py'), ('outputs/bbo_data', '*.json*')]:
        paths.update((root / folder).glob(pattern))
    paths.update([nb, root / 'requirements-bbo.txt'])
    archive = root.parent / 'bundles' / 'rebuilt' / 'llome_bbo_colab_diagonal_v2.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            if path.is_file():
                z.write(path, 'llome/' + path.relative_to(root).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
