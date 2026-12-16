"""Build the Colab notebook and a portable source bundle (no environments)."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile


def notebook():
    cells = []
    def md(text):
        cells.append(dict(cell_type='markdown', id=f'bbo-cell-{len(cells)}', metadata={}, source=text.splitlines(True)))
    def code(text):
        cells.append(dict(cell_type='code', id=f'bbo-cell-{len(cells)}', execution_count=None, metadata={}, outputs=[], source=text.splitlines(True)))
    md('''# LLOME: Fixed isotropic Gaussian baseline for black-box optimization
''')
    code('''import sys
print('Python version:', sys.version)
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise RuntimeError(
        'Select Runtime > Change runtime type and choose runtime version 2026.07 (26.07). '
        'Select GPU, save and rerun this cell. Restarting the session alone does not change the Python version.'
    )
from google.colab import files
from pathlib import Path
import zipfile
uploaded = files.upload()  # Select llome_bbo_baseline.zip
name = next(n for n in uploaded if n.endswith('.zip'))
with zipfile.ZipFile(name) as z:
    z.extractall('/content')
assert Path('/content/llome/bbo_baseline/__main__.py').exists()
%cd /content/llome
''')
    md('''## Installation
''')
    code('''import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise RuntimeError('Select runtime version 2026.07 (26.07) under Runtime > Change runtime type and rerun from the first cell.')
%pip install -q -r /content/llome/requirements-bbo.txt
''')
    code('''%cd /content/llome
import torch
import subprocess
import sys
import json
from pathlib import Path
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select a GPU runtime.'
print('GPU:', torch.cuda.get_device_name(0))
def run(*args):
    subprocess.run([sys.executable, '-m', 'bbo_baseline', *map(str, args)], check=True)
subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_bbo_baseline.py', 'tests/test_bbo_adaptive.py', '-q'], check=True)
''')
    md('''## Initial data
''')
    code('''DATA = 'outputs/bbo_data'
if not Path(DATA, 'data_summary.json').exists():
    run('prepare', '--output', DATA, '--task-seed', 0, '--seed', 0)
print(Path(DATA, 'data_summary.json').read_text())
assert Path(DATA, 'oracle_state.json').is_file(), 'Select the updated bundle containing the full oracle state.'
''')
    md('''## Supervised fine-tuning
''')
    code('''MODEL = 'outputs/sft_s0'
run('train', '--data', DATA, '--output', MODEL, '--max-pairs', 12000,
    '--epochs', 3, '--batch-size', 8, '--device', 'cuda')
''')
    md('''## Small-budget preflight
''')
    code('''PILOT = 'outputs/pilot_s0'
run('search', '--data', DATA, '--model', MODEL, '--output', PILOT,
    '--steps', 2, '--directions', 4, '--seeds', 2, '--samples-per-seed', 2,
    '--evaluation-repeats', 2, '--device', 'cuda')
pilot = json.loads(Path(PILOT, 'search_summary.json').read_text())
print(json.dumps(pilot, indent=2))
''')
    md('''## Fixed Gaussian baseline
''')
    code('''RUN = 'outputs/fixed_gaussian_s0'
assert pilot['arms']['no_prompt']['syntax_valid_rate'] > 0, 'Resolve invalid generations before increasing the search budget.'
run('search', '--data', DATA, '--model', MODEL, '--output', RUN,
    '--seed', 0, '--steps', 20, '--directions', 16, '--sigma', .1,
    '--learning-rate', .01, '--device', 'cuda')
print(Path(RUN, 'search_summary.json').read_text())
''')
    md('''## Post-search oracle evaluation
''')
    code('''for arm in ['final', 'no_prompt', 'initial']:
    run('evaluate', '--data', DATA, '--run', RUN, '--arm', arm, '--budget', 32)
''')
    md('''## Export
''')
    code('''import zipfile
archive = '/content/llome_bbo_results.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for folder in [DATA, MODEL, PILOT, RUN]:
        for path in Path(folder).rglob('*'):
            if path.is_file():
                z.write(path, path.as_posix())
files.download(archive)
''')
    # files is imported again because installation may have restarted the kernel.
    cells[-1]['source'].insert(0, 'from google.colab import files\n')
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                 language_info=dict(name='python'), accelerator='GPU', colab=dict(name='colab_bbo_baseline.ipynb')),
                nbformat=4, nbformat_minor=5)


def comparison_notebook():
    """Reuse the trained checkpoint; compare fixed vs learned diagonal scales."""
    nb = notebook()
    cells = nb['cells'][:5]
    cells[0]['source'] = '''# Fixed vs learned diagonal Gaussian with a shared trained model
'''.splitlines(True)
    def md(text):
        cells.append(dict(cell_type='markdown', id=f'compare-cell-{len(cells)}', metadata={}, source=text.splitlines(True)))
    def code(text):
        cells.append(dict(cell_type='code', id=f'compare-cell-{len(cells)}', execution_count=None,
                          metadata={}, outputs=[], source=text.splitlines(True)))
    md('''## Restore the trained model
''')
    code('''from google.colab import files
import zipfile
DATA = 'outputs/bbo_data'
MODEL = 'outputs/sft_s0'
if not Path(MODEL, 'bbo_training.json').exists():
    uploaded = files.upload()  # Select a previous results archive, preferably the corrected version.
    name = next(n for n in uploaded if n.endswith('.zip'))
    with zipfile.ZipFile(name) as z:
        assert 'outputs/sft_s0/bbo_training.json' in z.namelist(), 'Select a results archive containing the SFT checkpoint.'
        z.extractall('/content/llome')
assert Path(MODEL, 'bbo_training.json').exists()
assert Path(DATA, 'oracle_state.json').exists(), 'Frozen oracle state missing. Upload the updated code bundle first.'
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.io import read_jsonl
print(validate_history(load_oracle(DATA), read_jsonl(Path(DATA, 'labeled.jsonl'))))
''')
    md('''## Shared experimental settings
''')
    code('''SEED = 0
FIXED = f'outputs/fixed_compare_s{SEED}'
ADAPTIVE = f'outputs/diagonal_compare_s{SEED}'
COMPARISON = f'outputs/comparison_s{SEED}'
COMMON = ['--data', DATA, '--model', MODEL, '--seed', SEED, '--projection-seed', 0,
          '--dimension', 64, '--prompt-length', 8, '--steps', 20, '--directions', 16,
          '--sigma', .1, '--learning-rate', .01, '--seeds', 4, '--samples-per-seed', 4,
          '--evaluation-repeats', 4, '--max-new-tokens', 160, '--temperature', 1.,
          '--score-floor', -50., '--device', 'cuda']
''')
    code('''run('search', *COMMON, '--method', 'fixed', '--output', FIXED)
''')
    code('''run('search', *COMMON, '--method', 'diagonal', '--output', ADAPTIVE,
    '--scale-learning-rate', .02, '--min-std', .02, '--max-std', .5)
print(Path(ADAPTIVE, 'distribution.json').read_text())
''')
    md('''## Oracle scores and matched comparison
''')
    code('''for folder in [FIXED, ADAPTIVE]:
    run('evaluate', '--data', DATA, '--run', folder, '--arm', 'final', '--budget', 32)
run('compare', '--runs', FIXED, ADAPTIVE, '--output', COMPARISON)
print(Path(COMPARISON, 'comparison.csv').read_text(encoding='utf-8-sig'))
''')
    md('''## Export
''')
    code('''from google.colab import files
archive = f'/content/llome_diagonal_comparison_s{SEED}.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for folder in [DATA, MODEL, FIXED, ADAPTIVE, COMPARISON]:
        for path in Path(folder).rglob('*'):
            if path.is_file():
                z.write(path, path.as_posix())
files.download(archive)
''')
    nb['cells'] = cells
    nb['metadata']['colab']['name'] = 'colab_bbo_comparison.ipynb'
    return nb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-data', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    (root / 'colab_bbo_baseline.ipynb').write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    (root / 'colab_bbo_comparison.ipynb').write_text(json.dumps(comparison_notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', 'ls-files'], cwd=root, text=True).splitlines()
    paths = {root / p for p in tracked}
    paths.update((root / 'bbo_baseline').glob('*.py'))
    paths.update(root / p for p in ['tests/test_bbo_baseline.py', 'tests/test_bbo_adaptive.py', 'tools/build_bbo_bundle.py',
                                  'requirements-bbo.txt', 'colab_bbo_baseline.ipynb',
                                  'colab_bbo_comparison.ipynb'])
    if args.include_data:
        paths.update((root / 'outputs/bbo_data').glob('*.json*'))
    archive = root.parent / 'bundles' / 'rebuilt' / 'llome_bbo_baseline.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            if path.is_file():
                z.write(path, 'llome/' + path.relative_to(root).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
