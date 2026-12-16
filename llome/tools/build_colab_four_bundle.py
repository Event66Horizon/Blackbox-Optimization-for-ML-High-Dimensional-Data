"""Four independent Colab 100/5/5 modules; all use 20 evaluations x 16 updates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.build_colab_workflow_bundle import notebook as previous_notebook

METHODS = [('fixed', 'Fixed Gaussian baseline'), ('diagonal', 'Diagonal Gaussian'),
           ('diagonal_vr', 'Variance-reduced diagonal Gaussian'), ('cma', 'CMA-ES reference')]


def notebook():
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, id=f'four-v3-{len(cells)}', metadata={}, source=source.splitlines(True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    md = lambda s: add('markdown', s)
    code = lambda s: add('code', s)
    md('''# Colab: Four methods, 100 x 5 x 5 (v3)
''')
    for cell in copy.deepcopy(previous_notebook()['cells'][1:7]):
        source = ''.join(cell['source']).replace('llome_bbo_colab_diagonal_v2.zip', 'llome_bbo_colab_four_v3.zip')
        source = source.replace("'llome/bbo_baseline/adaptive_vr.py' in z.namelist()",
                                "'llome/tools/colab_four_methods.py' in z.namelist()")
        source = source.replace('Select the v2 bundle with variance-reduced diagonal Gaussian.', 'Select the v3 four-method bundle.')
        add(cell['cell_type'], source)
    md('''## 4. Shared configuration and budget preview (no training or search)
''')
    code('''from tools.colab_four_methods import (METHODS, run_experiment, show_plan, show_progress,
                                      backup_experiment, restore_method, collect_results)
GROUP = Path('/content/llome/outputs/colab_10055_four_v3_m20_b320_s0')
GROUP.mkdir(parents=True, exist_ok=True)
COMMON = ['--data', str(DATA), '--model', str(MODEL),
          '--input-sequences', 100, '--refinement-rounds', 5, '--outer-rounds', 5,
          '--search-steps', 16, '--directions', 20, '--seed-batch-size', 4,
          '--samples-per-seed', 4, '--final-repeats', 5, '--truth-budget', 1000,
          '--train-epochs', 1, '--train-batch-size', 8, '--dimension', 64,
          '--prompt-length', 8, '--max-new-tokens', 160, '--seed', 0, '--device', 'cuda']
planned = show_plan(COMMON)
print('Results directory:', GROUP)
''')
    md('''## Optional checkpoint restore
''')
    code('''uploaded = files.upload()  # Skip on the first run. Restore only after losing progress.
for name in uploaded:
    if name.endswith('.zip'):
        print('Restored:', restore_method(name, GROUP))
del uploaded
''')
    md('''## Progress metrics
''')
    for index, (method, label) in enumerate(METHODS, 1):
        md(f'''## Module {index}/4: {label}
''')
        code(f"run_experiment('{method}', GROUP, COMMON, download=files.download)\n")
    md('## Progress and per-round results for all four methods (no computation)')
    code('''import pandas as pd
display(pd.DataFrame(show_progress(GROUP, COMMON)))
progress, finals = collect_results(GROUP, methods=METHODS)
print('Status:', progress)
metrics = GROUP / 'all_rounds.csv'
if metrics.exists() and metrics.stat().st_size > 3:
    table = pd.read_csv(metrics)
    display(table[['method', 'outer_round', 'best_after_evaluation', 'improvement_over_initial',
                   'cumulative_new_oracle_calls', 'cumulative_inner_objective_calls']])
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, group in table.groupby('method'):
        group = group.sort_values('outer_round')
        ax.plot(group['cumulative_new_oracle_calls'], group['best_after_evaluation'], marker='o', label=method)
    ax.set(xlabel='Cumulative new true-function evaluations', ylabel='Best true Ehrlich score')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(GROUP / 'true_score_by_queries.png', dpi=180)
    plt.show()
else:
    print('No rounds completed. Resume the corresponding method module.')
''')
    md('''## Download a method checkpoint
''')
    code('''METHOD = 'fixed'  # fixed / diagonal / diagonal_vr / cma
archive = backup_experiment(GROUP, METHOD)
if archive:
    files.download(str(archive))
else:
    print('This method has not started. No checkpoint available.')
''')
    md('## Export analysis results')
    code('''collect_results(GROUP, methods=METHODS)
archive = Path('/content/llome_10055_four_v3_analysis.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in GROUP.rglob('*'):
        if p.is_file() and p.suffix not in ('.safetensors', '.bin', '.pt'):
            z.write(p, 'workflow_results/' + p.relative_to(GROUP).as_posix())
    for p in DATA.glob('*.json*'):
        z.write(p, 'initial_data/' + p.name)
files.download(str(archive))
''')
    return dict(cells=cells, metadata=dict(colab=dict(name='colab_bbo_four_methods_v3.ipynb'),
        kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)


def main():
    nb = ROOT / 'colab_bbo_four_methods_v3.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'ls-files'], cwd=ROOT, text=True).splitlines()
    paths = {ROOT / p for p in tracked}
    for folder, pattern in [('bbo_baseline', '*.py'), ('tools', '*.py'), ('tests', 'test_bbo*.py'), ('outputs/bbo_data', '*.json*')]:
        paths.update((ROOT / folder).glob(pattern))
    paths.update([nb, ROOT / 'requirements-bbo.txt'])
    archive = ROOT.parent / 'bundles' / 'rebuilt' / 'llome_bbo_colab_four_v3.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            if path.is_file():
                z.write(path, 'llome/' + path.relative_to(ROOT).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
