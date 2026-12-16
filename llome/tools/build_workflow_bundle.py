"""Build the AutoDL notebook with exactly four independent algorithm cells."""
import json
from pathlib import Path
import subprocess
import zipfile


def notebook():
    cells = []
    def cell(kind, text):
        value = dict(cell_type=kind, id=f'workflow-{len(cells)}', metadata={}, source=text.splitlines(True))
        if kind == 'code':
            value.update(execution_count=None, outputs=[])
        cells.append(value)
    md = lambda text: cell('markdown', text)
    code = lambda text: cell('code', text)
    md('''# Four independent methods, 100 inputs x 5 refinements x 5 rounds
''')
    md('## Setup 1. Environment and model (once per kernel)')
    code('''import os, sys, json, zipfile, shutil
from pathlib import Path
os.chdir('/root/autodl-tmp/llome')
if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
assert (3, 10) <= sys.version_info[:2] <= (3, 12), sys.version
import numpy as np
import torch, cma
assert np.__version__ == '1.26.4', 'Install requirements-bbo.txt in the terminal and restart the kernel.'
assert torch.cuda.is_available(), 'Check the GPU instance and CUDA support in PyTorch.'
print('Python:', sys.version, '\\nGPU:', torch.cuda.get_device_name(0),
      '\\nPyTorch:', torch.__version__, 'NumPy:', np.__version__, 'CMA:', cma.__version__)
DATA = Path('outputs/bbo_data').resolve()
MODEL = Path('outputs/sft_s0').resolve()
if not (MODEL / 'bbo_training.json').exists():
    archive = Path('/root/autodl-tmp/llome_diagonal_comparison_s0.zip')
    assert archive.exists(), 'Upload the original results archive containing the model to /root/autodl-tmp'
    with zipfile.ZipFile(archive) as z:
        assert 'outputs/sft_s0/bbo_training.json' in z.namelist(), 'The archive does not contain the trained model.'
        root = Path.cwd().resolve()
        for member in z.infolist():
            if member.filename.startswith('outputs/sft_s0/') and not member.is_dir():
                target = (root / member.filename).resolve()
                assert target.is_relative_to(root), 'Unsafe ZIP path'
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.io import read_jsonl
print('Initial data check:', validate_history(load_oracle(DATA), read_jsonl(DATA / 'labeled.jsonl')))
print('Model:', MODEL, '\\nData:', DATA)
''')
    md('''## Setup 2. Shared configuration
''')
    code('''from tools.run_method import run_method, collect_results
GROUP = Path('outputs/main_100_5_5_s0_v1').resolve()
GROUP.mkdir(parents=True, exist_ok=True)
COMMON = ['--data', str(DATA), '--model', str(MODEL),
          '--input-sequences', 100, '--refinement-rounds', 5, '--outer-rounds', 5,
          '--search-steps', 20, '--directions', 16, '--seed-batch-size', 4,
          '--samples-per-seed', 4, '--final-repeats', 5, '--truth-budget', 1000,
          '--train-epochs', 1, '--train-batch-size', 8, '--seed', 0, '--device', 'cuda']
print('Output directory:', GROUP)
print('Select one method below. Each cell runs independently.')
''')
    for method, name in [('fixed', 'Fixed isotropic Gaussian'), ('diagonal', 'Learned diagonal Gaussian'),
                         ('cem', 'CEM elite fitting'), ('cma', 'CMA-ES')]:
        md(f'## Method: {name}')
        code(f"run_method('{method}', GROUP, COMMON)\n")
    md('''## Summary comparison (no computation)
''')
    code('''progress, rows = collect_results(GROUP)
print(json.dumps(progress, ensure_ascii=False, indent=2))
if rows:
    import pandas as pd
    display(pd.DataFrame(rows)[['method', 'outer_round', 'best_after_evaluation',
        'improvement_over_initial', 'cumulative_new_oracle_calls', 'lineage_unique_final']])
else:
    print('No method has completed all rounds. Per-round results are in each method directory under round_metrics.csv.')
''')
    md('''## Export analysis results
''')
    code('''from IPython.display import FileLink, display
archive = Path('llome_workflow_analysis.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(GROUP.rglob('*')):
        if p.is_file() and p.suffix not in ('.safetensors', '.bin', '.pt') and p.name != '.gpu.lock':
            z.write(p, 'workflow_results/' + p.relative_to(GROUP).as_posix())
    for p in DATA.glob('*.json*'):
        z.write(p, 'initial_data/' + p.name)
print('Download link:')
display(FileLink(archive.as_posix()))
''')
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                nbformat=4, nbformat_minor=5)


def main():
    root = Path(__file__).resolve().parents[1]
    nb = root / 'autodl_bbo_workflow.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={root.as_posix()}', 'ls-files'], cwd=root, text=True).splitlines()
    paths = {root / p for p in tracked}
    for folder, pattern in [('bbo_baseline', '*.py'), ('tests', 'test_bbo*.py'), ('tools', '*.py'),
                            ('outputs/bbo_data', '*.json*')]:
        paths.update((root / folder).glob(pattern))
    paths.update([nb, root / 'requirements-bbo.txt'])
    archive = root.parent / 'bundles' / 'rebuilt' / 'llome_bbo_workflow.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):
            if p.is_file():
                z.write(p, 'llome/' + p.relative_to(root).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
