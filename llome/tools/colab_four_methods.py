"""Four independent Colab methods with study-wide checks before expensive work."""
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from bbo_baseline.provenance import checkpoint_digest
from bbo_baseline.suite import atomic_json, file_digest
from bbo_baseline.workflow import plan
from tools.colab_workflow import run_colab_method, backup_method, restore_method
from tools.run_method import collect_results

METHODS = ('fixed', 'diagonal', 'diagonal_vr', 'cma')
LABELS = dict(fixed='Fixed Gaussian', diagonal='Diagonal Gaussian',
              diagonal_vr='Variance-reduced diagonal Gaussian', cma='CMA-ES')
BACKUP_PREFIX = 'llome_10055_four_v3'


def backup_experiment(group, method):
    group = Path(group).resolve()
    return backup_method(group, method, destination=group.parent / f'{BACKUP_PREFIX}_{method}_resume.zip')


def options(common):
    values = list(map(str, common))
    if len(values) % 2 or any(not k.startswith('--') for k in values[::2]):
        raise ValueError('Expected --option value pairs')
    keys = values[::2]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate option')
    return {k[2:].replace('-', '_'): v for k, v in zip(keys, values[1::2])}


def experiment_plan(common):
    opts = options(common)
    required = ('seed', 'input_sequences', 'outer_rounds', 'refinement_rounds',
                'search_steps', 'directions', 'seed_batch_size', 'samples_per_seed',
                'final_repeats', 'truth_budget')
    values = {key: int(opts[key]) for key in required}
    if any(values[key] <= 0 for key in required if key != 'seed') or values['seed'] < 0:
        raise ValueError('Positive counts and a nonnegative RNG seed are required')
    if values['directions'] < 6 or values['directions'] % 2:
        raise ValueError('Four-method comparison needs an even population >= 6')
    if values['seed_batch_size'] > values['input_sequences']:
        raise ValueError('Input minibatch cannot exceed the input count')
    return plan(SimpleNamespace(methods=list(METHODS), **values))


def show_plan(common):
    result = experiment_plan(common)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('Each method runs independently. No other method starts automatically.')
    return result


def fingerprint(common):
    """Exclude local path spellings, but bind data, weights, code and runtime."""
    import torch
    opts = options(common)
    if opts['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Select a GPU runtime.')
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / 'bbo_baseline').glob('*.py')) + [
        root / 'tools/colab_four_methods.py', root / 'tools/colab_workflow.py', root / 'tools/run_method.py']
    data = Path(opts['data'])
    return dict(format='llome-colab-four-methods-v1', methods=list(METHODS),
        parameters={k: v for k, v in opts.items() if k not in ('data', 'model')},
        data_sha256={p.name: file_digest(p) for p in sorted(data.glob('*.json*'))},
        checkpoint_sha256=checkpoint_digest(opts['model']),
        code_sha256={p.relative_to(root).as_posix(): file_digest(p) for p in sources},
        packages={n: version(n) for n in ('torch', 'numpy', 'transformers', 'cma')},
        hardware=torch.cuda.get_device_name(0) if opts['device'] == 'cuda' else 'cpu')


def check_study(group, common):
    experiment_plan(common)
    group = Path(group)
    current = fingerprint(common)
    path = group / 'study.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != current:
        raise ValueError('GPU, dependencies, code, data or settings differ from this experiment. Restore the original environment or use a new GROUP.')
    # Per-method archives carry the study identity, so a fresh Colab session
    # cannot silently mix an imported method with a different environment.
    for method in METHODS:
        method_root = group / method
        if not method_root.exists() or not any(method_root.iterdir()):
            continue
        identity = method_root / 'study_identity.json'
        if not identity.exists():
            raise ValueError(f'{method} lacks the four-method study ID. Do not import older results.')
        if json.loads(identity.read_text(encoding='utf-8')) != current:
            raise ValueError(f'{method} checkpoint does not match the current environment or configuration. Search has not started.')
    if not path.exists():
        atomic_json(path, current)
    print(f"Preflight passed on {current['hardware']}. All four methods share the initial model, data and budget.", flush=True)
    return current


def show_progress(group, common):
    group = Path(group)
    opts = options(common)
    total_outer, total_refine = int(opts['outer_rounds']), int(opts['refinement_rounds'])
    rows = []
    for method in METHODS:
        root = group / method
        rounds = list((root / method).glob('outer_*/round_summary.json'))
        searches = list((root / method).glob('outer_*/refine_*/finished.json'))
        training = list((root / method).glob('outer_*/train/finished.json'))
        progress_path = root / 'progress.json'
        status = json.loads(progress_path.read_text(encoding='utf-8'))['stage'] if progress_path.exists() else 'Not started'
        rows.append(dict(method=method, name=LABELS[method],
            outer=f'{len(rounds)}/{total_outer}', searches=f'{len(searches)}/{total_outer * total_refine}',
            training=f'{len(training)}/{max(0, total_outer - 1)}', status=status))
    return rows


def run_experiment(method, group, common, download=None):
    if method not in METHODS:
        raise ValueError(method)
    group = Path(group).resolve()
    identity = check_study(group, common)
    opts = options(common)
    method_root = group / method
    # The workflow requires its root to be empty until it creates manifest.json.
    # Persist identity during the first backup, including after interruption.
    def save_identity():
        if (method_root / 'manifest.json').exists():
            atomic_json(method_root / 'study_identity.json', identity)
    print(f"\nMethod: {LABELS[method]} ({method}), {opts['outer_rounds']} outer rounds, "
          f"{opts['refinement_rounds']} refinements per round.", flush=True)
    print(f"Per stage: {opts['search_steps']} updates x {opts['directions']} evaluations. "
          'Log fields: outer = outer round, sequence refinement = refinement round, step = optimizer update.', flush=True)
    try:
        run_colab_method(method, group, common, download=download, comparison_methods=METHODS,
                         before_backup=save_identity, backup_prefix=BACKUP_PREFIX)
    finally:
        if (method_root / 'manifest.json').exists():
            atomic_json(method_root / 'study_identity.json', identity)
    return show_progress(group, common)
