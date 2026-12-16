"""Build the standalone Colab population-size experiment; preserve old bundles."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.build_colab_workflow_bundle import notebook as workflow_notebook


def notebook():
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, id=f'diagonal-sweep-{len(cells)}', metadata={}, source=source.splitlines(True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    md = lambda s: add('markdown', s)
    code = lambda s: add('code', s)
    md('''# Variance-reduced diagonal Gaussian evaluation budget
''')
    # Reuse the already tested installation/restart/model-restore cells only.
    for cell in copy.deepcopy(workflow_notebook()['cells'][1:7]):
        source = ''.join(cell['source']).replace('llome_bbo_colab_diagonal_v2.zip', 'llome_bbo_diagonal_sweep.zip')
        source = source.replace("'llome/bbo_baseline/adaptive_vr.py' in z.namelist()",
                                "'llome/tools/diagonal_sweep.py' in z.namelist()")
        source = source.replace('Select the v2 bundle with variance-reduced diagonal Gaussian.', 'Select the matching diagonal_sweep bundle.')
        add(cell['cell_type'], source)
    md('''## 4. Budget preview (no GPU search)
''')
    code('''from tools.diagonal_sweep import SweepConfig, plan, run_population, summarize, backup, restore
MODE = 'budget_cap'
BUDGET_CAP = 1600
FIXED_STEPS = 50
SEARCH_SEEDS = [0]
CONFIG = SweepConfig(mode=MODE, budget_cap=BUDGET_CAP, fixed_steps=FIXED_STEPS)
ROOT = Path(f'/content/llome/outputs/diagonal_population_{MODE}_b{BUDGET_CAP}_t{FIXED_STEPS}_v1')
import pandas as pd
planned = plan(CONFIG, SEARCH_SEEDS)
display(pd.DataFrame(planned['settings']))
print('Planned runs:', planned['jobs'], 'Seeds:', SEARCH_SEEDS)
print('Results directory:', ROOT)
''')
    md('''## Optional checkpoint restore
''')
    code('''uploaded = files.upload()  # Only when resuming in a new session
name = next(n for n in uploaded if n.endswith('.zip'))
print('Restored:', restore(name, ROOT))
del uploaded
''')
    for m in (16, 20, 24, 28, 32):
        md(f'''## Evaluations per update: {m}
''')
        code(f'run_population({m}, ROOT, DATA, MODEL, CONFIG, SEARCH_SEEDS, download=files.download)\n')
    md('''## Tables and oracle score curves (no search)
''')
    code('''report = summarize(ROOT, CONFIG, SEARCH_SEEDS)
print('Completed:', report['completed_jobs'], '/', report['plan']['jobs'], 'Fully paired seeds:', report['complete_seeds'])
if report['runs']:
    table = pd.DataFrame(report['runs'])
    display(table[['rng_seed', 'population', 'steps', 'inner_calls', 'best_after_evaluation',
                   'improvement_over_initial', 'actual_truth_queries', 'common_truth_k',
                   'common_k_best', 'common_k_delta_vs_no_prompt', 'common_k_delta_vs_initial', 'proxy_mean']])
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for seed, group in table.groupby('rng_seed'):
        group = group.sort_values('population')
        ax.plot(group['population'], group['best_after_evaluation'], marker='o', label=f'seed={seed}')
    ax.set(xlabel='Objective evaluations per update (M)', ylabel='Best true Ehrlich score',
           title='Diagonal VR: population-size pilot (actual query caps reported in table)')
    ax.set_xticks(list(CONFIG.populations))
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(ROOT / 'true_score_by_population.png', dpi=180)
    plt.show()
if report['aggregate']:
    display(pd.DataFrame(report['aggregate']))
print('New oracle queries for search results:', report['actual_final_truth_calls'], 'Shared controls:', report['actual_control_truth_calls'])
''')
    md('## Cumulative results')
    code('''archive = backup(ROOT)
if archive:
    files.download(str(archive))
else:
    print('No results available yet.')
''')
    return dict(cells=cells, metadata=dict(colab=dict(name='colab_bbo_diagonal_sweep.ipynb'),
        kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)


def main():
    nb = ROOT / 'colab_bbo_diagonal_sweep.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    tracked = subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}', 'ls-files'], cwd=ROOT, text=True).splitlines()
    paths = {ROOT / p for p in tracked}
    for folder, pattern in [('bbo_baseline', '*.py'), ('tools', '*.py'), ('tests', 'test_bbo*.py'), ('outputs/bbo_data', '*.json*')]:
        paths.update((ROOT / folder).glob(pattern))
    paths.update([nb, ROOT / 'requirements-bbo.txt'])
    archive = ROOT.parent / 'bundles' / 'rebuilt' / 'llome_bbo_diagonal_sweep.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(paths):
            if path.is_file():
                z.write(path, 'llome/' + path.relative_to(ROOT).as_posix())
    print(f'{archive}: {archive.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
