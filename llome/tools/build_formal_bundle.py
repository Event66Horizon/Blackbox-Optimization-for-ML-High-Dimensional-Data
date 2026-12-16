"""Package the four-method experiment without replacing earlier result bundles."""
import json
from pathlib import Path
import subprocess
import zipfile


def notebook():
    cells = []
    def md(s):
        cells.append(dict(cell_type='markdown', id=f'formal-{len(cells)}', metadata={}, source=s.splitlines(True)))
    def code(s):
        cells.append(dict(cell_type='code', id=f'formal-{len(cells)}', metadata={}, execution_count=None,
                          outputs=[], source=s.splitlines(True)))
    md('''# LLOME: Single-round comparison of four methods across ten seeds
''')
    code('''import sys, zipfile
from pathlib import Path
from google.colab import files
assert (3, 10) <= sys.version_info[:2] <= (3, 12), sys.version
uploaded = files.upload()  # Select the current llome_bbo_formal.zip
name = next(n for n in uploaded if n.endswith('.zip'))
with zipfile.ZipFile(name) as z:
    root = Path('/content').resolve()
    for member in z.infolist():
        assert (root / member.filename).resolve().is_relative_to(root), 'Unsafe ZIP path'
    z.extractall(root)
assert Path('/content/llome/bbo_baseline/population.py').exists()
%cd /content/llome
''')
    md('''## Installation
''')
    code('''import sys, subprocess, os
from pathlib import Path
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                '-r', '/content/llome/requirements-bbo.txt'], check=True)
Path('/content/llome/.bbo_install_kernel_pid').write_text(str(os.getpid()))
print('Installation complete. Select Runtime > Restart session, then run the check below. Skip this installation cell.')
''')
    code('''%cd /content/llome
import sys, subprocess, json, zipfile, os
from pathlib import Path
marker = Path('/content/llome/.bbo_install_kernel_pid')
if marker.exists() and marker.read_text().strip() == str(os.getpid()):
    raise RuntimeError('Restart the session after installation and rerun only this cell.')
try:
    import numpy as np
    import numpy.random
    import torch, cma
except (ImportError, ValueError) as exc:
    raise RuntimeError(
        'Dependency import failed: ' + str(exc) + '\\n'
        'Select Runtime > Restart session and rerun this cell. If numpy.dtype size changed persists, '
        'run %pip install --no-cache-dir --force-reinstall --no-deps numpy==1.26.4 in a new cell, '
        'then restart the session and rerun this cell. No retraining needed.'
    ) from None
assert np.__version__ == '1.26.4', f'Expected NumPy 1.26.4, found {np.__version__}. Rerun installation and restart.'
assert torch.cuda.is_available(), 'Select a GPU runtime.'
print(sys.version, 'numpy', np.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0), 'cma', cma.__version__)
subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_bbo_baseline.py',
                'tests/test_bbo_adaptive.py', 'tests/test_bbo_population.py', '-q'], check=True)
def run(*args):
    subprocess.run([sys.executable, '-u', '-m', 'bbo_baseline', *map(str, args)], check=True)
''')
    md('''## Restore model and data
''')
    code('''from google.colab import files
DATA = 'outputs/bbo_data'
MODEL = 'outputs/sft_s0'
if not Path(MODEL, 'bbo_training.json').exists():
    uploaded = files.upload()
    name = next(n for n in uploaded if n.endswith('.zip'))
    with zipfile.ZipFile(name) as z:
        assert 'outputs/sft_s0/bbo_training.json' in z.namelist(), 'Select a results archive containing the trained model.'
        root = Path('/content/llome').resolve()
        for member in z.infolist():
            if member.filename.startswith(('outputs/sft_s0/', 'outputs/bbo_data/')):
                assert (root / member.filename).resolve().is_relative_to(root)
                z.extract(member, root)
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.io import read_jsonl
print(validate_history(load_oracle(DATA), read_jsonl(Path(DATA, 'labeled.jsonl'))))
''')
    md('''## Output directory and budget
''')
    code('''ROOT = '/content/llome/outputs/formal_10seeds_b1600_v1'
SEARCH_SEEDS = list(range(10))
BUDGETS = [1600]
MAX_JOBS = 4  # At most four new runs per batch. Set to 1 to run one job at a time.
COMMON = ['suite', '--data', DATA, '--model', MODEL, '--output', ROOT,
          '--search-seeds', *SEARCH_SEEDS, '--budgets', *BUDGETS,
          '--methods', 'fixed', 'diagonal', 'cem', 'cma', '--directions', 16,
          '--final-repeats', 128, '--truth-budget', 256, '--device', 'cuda']
run(*COMMON, '--max-jobs', MAX_JOBS, '--plan-only')
''')
    md('''## Optional checkpoint restore
''')
    code('''RESTORE_RESULTS = False
if RESTORE_RESULTS:
    destination = Path(ROOT).resolve()
    assert not destination.exists() or not any(destination.iterdir()), 'Existing progress found. Resume without restoring.'
    uploaded = files.upload()  # Select the latest llome_four_methods_results.zip
    name = next(n for n in uploaded if n.endswith('.zip'))
    with zipfile.ZipFile(name) as z:
        assert 'formal_results/manifest.json' in z.namelist(), 'Select the formal four-method results archive.'
        members = []
        for member in z.infolist():
            if member.filename.startswith('formal_results/') and not member.is_dir():
                relative = member.filename[len('formal_results/'):]
                target = (destination / relative).resolve()
                assert target.is_relative_to(destination), 'Unsafe ZIP path'
                members.append((member, target))
        for member, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, target.open('wb') as dst:
                import shutil
                shutil.copyfileobj(src, dst)
    print('Results restored. Completed jobs will be skipped.')
''')
    md('''## Batch
''')
    code('''def download_results():
    if not Path(ROOT, 'manifest.json').exists():
        print('No results yet for this experiment.')
        return
    archive = '/content/llome_four_methods_results.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in Path(ROOT).rglob('*'):
            if p.is_file():
                z.write(p, 'formal_results/' + p.relative_to(ROOT).as_posix())
        for p in Path(DATA).glob('*.json*'):
            z.write(p, p.as_posix())
    print('Archive ready. Verify the download:', archive)
    files.download(archive)

try:
    run(*COMMON, '--max-jobs', MAX_JOBS)
finally:
    download_results()  # Save completed results on normal exit or a handled interruption.
''')
    md('''## Progress and results
''')
    code('''summary = json.loads(Path(ROOT, 'summary.json').read_text())
print('All jobs complete:', summary['complete'])
print('Completed pairs:', summary['completed_pairs'])
import pandas as pd
if summary['aggregate']:
    display(pd.DataFrame(summary['aggregate'])[['budget', 'method', 'n', 'success_rate',
        'best_after_evaluation_mean', 'best_after_evaluation_std',
        'actual_truth_queries_mean', 'paired_delta_best_vs_fixed_mean']])
else:
    print('No four-method comparison complete yet. Rerun the previous cell.')
''')
    md('''## Export current results, including partial runs
''')
    code('''download_results()
''')
    return dict(cells=cells, metadata=dict(colab=dict(name='colab_bbo_formal.ipynb'),
                kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                nbformat=4, nbformat_minor=5)


def main():
    root = Path(__file__).resolve().parents[1]
    nb = root / 'colab_bbo_formal.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', 'ls-files'], cwd=root, text=True).splitlines()
    paths = {root / p for p in tracked}
    for folder, pattern in [('bbo_baseline', '*.py'), ('tests', 'test_bbo*.py'), ('tools', '*.py'),
                            ('outputs/bbo_data', '*.json*')]:
        paths.update((root / folder).glob(pattern))
    paths.update(root / p for p in ['requirements-bbo.txt',
                                   'colab_bbo_baseline.ipynb', 'colab_bbo_comparison.ipynb', 'colab_bbo_formal.ipynb'])
    archive = root.parent / 'bundles' / 'rebuilt' / 'llome_bbo_formal.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            if path.is_file():
                z.write(path, 'llome/' + path.relative_to(root).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
