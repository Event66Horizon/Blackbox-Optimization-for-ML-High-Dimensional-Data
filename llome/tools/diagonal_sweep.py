"""Frozen-checkpoint population-size study, independent of the outer workflow.

One invocation executes at most one new population/seed job. Finished jobs are
reused; interrupted searches restart in a new attempt, never silently overwrite.
All truth evaluation is post-search. Control arms share the final generation
budget and are evaluated once per RNG seed, without feeding back into search.
"""
import csv
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import zipfile

from bbo_baseline.io import read_jsonl
from bbo_baseline.live import run_live
from bbo_baseline.oracle import load_oracle, validate_history
from bbo_baseline.provenance import checkpoint_digest
from bbo_baseline.suite import atomic_json, file_digest


@dataclass(frozen=True)
class SweepConfig:
    populations: tuple = (16, 20, 24, 28, 32)
    mode: str = 'budget_cap'
    budget_cap: int = 1600
    fixed_steps: int = 50
    final_repeats: int = 128
    truth_budget: int = 256
    device: str = 'cuda'

    def __post_init__(self):
        if self.mode not in ('budget_cap', 'fixed_steps'):
            raise ValueError('Unknown budget mode')
        if not self.populations or len(set(self.populations)) != len(self.populations):
            raise ValueError('Use distinct populations')
        if any(type(m) is not int or m < 4 or m % 2 for m in self.populations):
            raise ValueError('Population must be even and >= 4')
        if any(type(v) is not int or v < 1 for v in
               (self.budget_cap, self.fixed_steps, self.final_repeats, self.truth_budget)):
            raise ValueError('Budgets and repeats must be positive integers')
        if self.mode == 'budget_cap' and self.budget_cap < max(self.populations):
            raise ValueError('Budget must allow at least one full update')
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('Use cpu or cuda')

    def steps(self, population):
        if population not in self.populations:
            raise ValueError('Population not in the planned study')
        return self.budget_cap // population if self.mode == 'budget_cap' else self.fixed_steps


def validate_seeds(seeds):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Use distinct nonnegative integer RNG seeds below 2**32')
    return seeds


def plan(config, seeds=(0,)):
    seeds = validate_seeds(seeds)
    return dict(method='diagonal_vr', mode=config.mode, rng_seeds=seeds,
        jobs=len(seeds) * len(config.populations), input_sequences=4,
        outputs_per_input_per_score=4, training_runs=0, refinement_rounds=1,
        final_candidates_per_arm=16 * config.final_repeats,
        final_truth_cap_per_job=config.truth_budget,
        shared_control_truth_cap_per_seed=2 * config.truth_budget,
        settings=[dict(population=m, pairs=m // 2, steps=config.steps(m),
            inner_calls=m * config.steps(m),
            unused_budget=config.budget_cap - m * config.steps(m) if config.mode == 'budget_cap' else None,
            generated_records=16 * (m * config.steps(m) + 3 * config.final_repeats))
            for m in config.populations],
        note='Random seed is a repeat ID, not an input-sequence count. No outer feedback or retraining. '
             'budget_cap rounds down to whole updates; actual budgets are explicitly reported.')


def search_command(config, m, seed, data, model, output):
    return list(map(str, [sys.executable, '-u', '-m', 'bbo_baseline', 'search',
        '--method', 'diagonal_vr', '--data', Path(data).resolve(), '--model', Path(model).resolve(),
        '--output', output, '--seed', seed, '--steps', config.steps(m), '--directions', m,
        '--dimension', 64, '--prompt-length', 8, '--projection-seed', 0,
        '--sigma', .1, '--learning-rate', .01, '--scale-learning-rate', .02,
        '--min-std', .02, '--max-std', .5, '--vr-kl-limit', .5,
        '--seeds', 4, '--samples-per-seed', 4,
        '--evaluation-repeats', config.final_repeats, '--final-repeats', config.final_repeats,
        '--max-new-tokens', 160, '--temperature', 1, '--score-floor', -50,
        '--device', config.device, '--dtype', 'auto']))


def make_manifest(config, data, model):
    import torch
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select a GPU runtime')
    data = Path(data)
    if len(read_jsonl(data / 'seeds.jsonl')) < 4:
        raise ValueError('Four input sequences are required')
    oracle = load_oracle(data)
    source_root = Path(__file__).resolve().parents[1]
    sources = sorted((source_root / 'bbo_baseline').glob('*.py')) + [Path(__file__).resolve()]
    return dict(format='llome-diagonal-sweep-v1', config=json.loads(json.dumps(asdict(config))),
        checkpoint_sha256=checkpoint_digest(model), oracle_state_id=oracle.state_id,
        initial_validation=validate_history(oracle, read_jsonl(data / 'labeled.jsonl')),
        data_sha256={p.name: file_digest(p) for p in sorted(data.glob('*.json*'))},
        code_sha256={p.relative_to(source_root).as_posix(): file_digest(p) for p in sources},
        packages={name: version(name) for name in ('torch', 'numpy', 'transformers', 'cma')},
        hardware=torch.cuda.get_device_name(0) if config.device == 'cuda' else 'cpu',
        settings=dict(method='diagonal_vr', dimension=64, sigma=.1, learning_rate=.01,
            scale_learning_rate=.02, min_std=.02, max_std=.5, kl_limit=.5,
            input_sequences=4, samples_per_input=4, prompt_length=8, projection_seed=0,
            max_new_tokens=160, temperature=1, score_floor=-50,
            paired_randomness=True, scale_baseline='leave-one-pair-out'))


def ensure_manifest(root, manifest):
    root = Path(root)
    path = root / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Data/model/code/config/environment changed. Use a NEW output directory.')
    elif root.exists() and any(root.iterdir()):
        raise ValueError('Nonempty output directory has no manifest')
    else:
        atomic_json(path, manifest)


def completed_run(job):
    marker = Path(job) / 'completed.json'
    if not marker.exists():
        return None
    name = json.loads(marker.read_text(encoding='utf-8'))['attempt']
    if Path(name).name != name or not name.startswith('attempt_'):
        raise ValueError('Invalid completion marker')
    run = Path(job) / name
    if not (run / 'search_summary.json').is_file() or not (run / 'final_truth_summary.json').is_file():
        raise ValueError(f'Incomplete files behind completion marker: {run}')
    return run


def run_process(command, log, label):
    return run_live(command, log, label=label, process_group=os.name == 'posix')


def evaluate_arm(config, data, run, arm, output, log):
    if not (Path(output) / f'{arm}_truth_summary.json').exists():
        run_process(list(map(str, [sys.executable, '-u', '-m', 'bbo_baseline', 'evaluate',
            '--data', Path(data).resolve(), '--run', run, '--arm', arm,
            '--budget', config.truth_budget, '--output', output])), log, f'truth {arm}')


def shared_controls(config, data, root, seed, run):
    control = Path(root) / f's{seed}' / 'controls'
    if not (control / 'source.json').exists():
        control.mkdir(parents=True, exist_ok=True)
        atomic_json(control / 'source.json', dict(run=Path(run).relative_to(root).as_posix()))
    source = Path(root) / json.loads((control / 'source.json').read_text(encoding='utf-8'))['run']
    for arm in ('no_prompt', 'initial'):
        evaluate_arm(config, data, source, arm, control, control / 'evaluation.log')


def _best_at_k(run, arm, k, initial):
    values = [r['true_score'] for r in read_jsonl(Path(run) / f'{arm}_truth.jsonl')[:k]
              if r['true_score'] is not None]
    return max(([initial] if initial is not None else []) + values, default=None)


def summarize(root, config, seeds=(0,)):
    """Partial rows visible, aggregate statistics only for fully paired RNG seeds."""
    root = Path(root)
    seeds = validate_seeds(seeds)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding='utf-8'))
        if stored['config'] != json.loads(json.dumps(asdict(config))):
            raise ValueError('Summary configuration differs from the stored experiment')
    rows, complete_seeds, controls = [], [], []
    for seed in seeds:
        seed_rows, runs = [], {}
        control_path = root / f's{seed}' / 'controls'
        control_summaries = {}
        for arm in ('no_prompt', 'initial'):
            path = control_path / f'{arm}_truth_summary.json'
            if path.exists():
                control_summaries[arm] = json.loads(path.read_text(encoding='utf-8'))
                controls.append(dict(rng_seed=seed, **control_summaries[arm]))
        for m in config.populations:
            run = completed_run(root / f's{seed}' / f'm{m}')
            if run is None:
                continue
            runs[m] = run
            search = json.loads((run / 'search_summary.json').read_text(encoding='utf-8'))
            if search['inner_objective_calls'] != m * config.steps(m) or search['inner_oracle_calls'] != 0:
                raise ValueError(f'Unexpected search budget or inner truth calls: {run}')
            truth = json.loads((run / 'final_truth_summary.json').read_text(encoding='utf-8'))
            trace = read_jsonl(run / 'trace.jsonl')
            seed_rows.append(dict(rng_seed=seed, population=m, steps=config.steps(m),
                inner_calls=search['inner_objective_calls'], inner_oracle_calls=search['inner_oracle_calls'],
                generated_records=search['generated_sequences'], proxy_mean=search['arms']['final']['proxy_mean'],
                syntax_valid_rate=search['arms']['final']['syntax_valid_rate'],
                best_after_evaluation=truth['best_after_evaluation'], best_new_score=truth['best_new_score'],
                improvement_over_initial=truth['improvement_over_initial'],
                actual_truth_queries=truth['new_oracle_calls'], feasibility_rate=truth['feasibility_rate'],
                elapsed_seconds=search['elapsed_seconds'], final_std_min=search['final_sigma_min'],
                final_std_max=search['final_sigma_max'],
                mean_accepted_step_fraction=statistics.mean(r['accepted_step_fraction'] for r in trace),
                identical_pair_fraction=statistics.mean(r['identical_pair_fraction'] for r in trace),
                common_truth_k=None, common_k_best=None, paired_delta_vs_first=None,
                common_k_delta_vs_no_prompt=None, common_k_delta_vs_initial=None))
        if len(seed_rows) == len(config.populations) and len(control_summaries) == 2:
            complete_seeds.append(seed)
            # Same prefix length in proxy-ranked truth lists; includes controls.
            k = min([r['actual_truth_queries'] for r in seed_rows] +
                    [s['new_oracle_calls'] for s in control_summaries.values()])
            baseline = next(r for r in seed_rows if r['population'] == config.populations[0])
            initial = control_summaries['initial']['best_initial_score']
            for row in seed_rows:
                row['paired_delta_vs_first'] = row['best_after_evaluation'] - baseline['best_after_evaluation']
                row['common_truth_k'] = k
                row['common_k_best'] = _best_at_k(runs[row['population']], 'final', k, initial)
                for arm in ('no_prompt', 'initial'):
                    row[f'common_k_delta_vs_{arm}'] = row['common_k_best'] - _best_at_k(control_path, arm, k, initial)
        rows.extend(seed_rows)
    aggregate = []
    metrics = ('best_after_evaluation', 'improvement_over_initial', 'actual_truth_queries',
               'proxy_mean', 'syntax_valid_rate', 'common_k_best', 'paired_delta_vs_first',
               'common_k_delta_vs_no_prompt', 'common_k_delta_vs_initial', 'elapsed_seconds')
    for m in config.populations:
        group = [r for r in rows if r['population'] == m and r['rng_seed'] in complete_seeds]
        if not group:
            continue
        result = dict(population=m, steps=config.steps(m), inner_calls=m * config.steps(m), n=len(group))
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            result[metric + '_mean'] = statistics.mean(values) if values else None
            result[metric + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        aggregate.append(result)
    summary = dict(plan=plan(config, seeds), completed_jobs=len(rows), complete_seeds=complete_seeds,
        complete=len(complete_seeds) == len(seeds), runs=rows, controls=controls, aggregate=aggregate,
        actual_final_truth_calls=sum(r['actual_truth_queries'] for r in rows),
        actual_control_truth_calls=sum(r['new_oracle_calls'] for r in controls),
        note='n=1 is exploratory, not evidence of stable superiority. Partial jobs excluded from paired means. '
             'Common-K is retrospective: ALL actual truth queries above remain part of cost. '
             'Repeated initial-history validation is reported in individual truth summaries. '
             'Hyperparameter selection uses these truth results; confirmation needs held-out RNG seeds/tasks.')
    if not (root / 'manifest.json').exists():
        return summary  # Viewing an empty study must not obstruct its first run.
    atomic_json(root / 'summary.json', summary)
    for name, records in (('all_runs.csv', rows), ('summary.csv', aggregate)):
        with (root / name).open('w', encoding='utf-8-sig', newline='') as handle:
            if records:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    return summary


def backup(root):
    root = Path(root).resolve()
    if not (root / 'manifest.json').exists():
        return None
    archive = root.parent / (root.name + '_results.zip')
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file() and not path.name.endswith('.tmp'):
                z.write(path, 'sweep_results/' + path.relative_to(root).as_posix())
    temporary.replace(archive)
    return archive


def restore(archive, root):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Results already exist. Continue directly; do not restore over them.')
    with zipfile.ZipFile(archive) as z:
        if 'sweep_results/manifest.json' not in z.namelist():
            raise ValueError('Not a diagonal sweep result archive')
        manifest = json.loads(z.read('sweep_results/manifest.json'))
        if manifest.get('format') != 'llome-diagonal-sweep-v1':
            raise ValueError('Wrong result format')
        targets, seen = [], set()
        for member in z.infolist():
            if member.is_dir():
                continue
            if not member.filename.startswith('sweep_results/'):
                raise ValueError('Unexpected archive entry')
            target = (root / member.filename[len('sweep_results/'):]).resolve()
            if not target.is_relative_to(root) or target == root or target in seen:
                raise ValueError('Unsafe or duplicate ZIP path')
            seen.add(target)
            targets.append((member, target))
        if z.testzip():
            raise ValueError('Corrupted archive')
        for member, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, target.open('wb') as destination:
                shutil.copyfileobj(source, destination)
    return root


def run_population(population, root, data, model, config=None, seeds=(0,), download=None):
    """Run one pending seed at this population. Reinvoke to add further seeds."""
    config = config or SweepConfig()
    config.steps(population)
    seeds = validate_seeds(seeds)
    root = Path(root).resolve()
    ensure_manifest(root, make_manifest(config, data, model))
    for source in Path(data).glob('*.json*'):
        destination = root / 'initial_data' / source.name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    atomic_json(root / 'requested_plan.json', plan(config, seeds))
    try:
        for seed in seeds:
            job = root / f's{seed}' / f'm{population}'
            done = completed_run(job)
            if done:
                shared_controls(config, data, root, seed, done)
                continue
            job.mkdir(parents=True, exist_ok=True)
            attempts = sorted(p for p in job.glob('attempt_*') if p.is_dir())
            if attempts and (attempts[-1] / 'search_summary.json').exists():
                run = attempts[-1]
                print('Search finished previously; continuing truth evaluation only.', flush=True)
            else:
                run = job / f'attempt_{len(attempts) + 1:03d}'
                print(f'Population {population}, RNG seed {seed}: {config.steps(population)} updates, '
                      f'{population * config.steps(population)} inner calls. No training.', flush=True)
                run_process(search_command(config, population, seed, data, model, run), job / 'run.log',
                            f'M={population} seed={seed}')
            evaluate_arm(config, data, run, 'final', run, job / 'run.log')
            atomic_json(job / 'completed.json', dict(attempt=run.name))
            shared_controls(config, data, root, seed, run)
            break
        result = summarize(root, config, seeds)
        print(f"Completed {result['completed_jobs']}/{result['plan']['jobs']} jobs. "
              f"Fully paired RNG seeds: {result['complete_seeds']}", flush=True)
        return result
    finally:
        archive = backup(root)
        if archive:
            print(f'Result backup: {archive}', flush=True)
            if download:
                try:
                    download(str(archive))
                except Exception as error:
                    print(f'Download failed ({error}); download the ZIP manually before closing.', flush=True)
