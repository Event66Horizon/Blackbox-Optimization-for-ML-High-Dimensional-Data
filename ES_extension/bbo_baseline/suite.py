"""Persistent, paired multi-seed experiment queue. One outer round; no training.

Completed jobs are reused only under an identical manifest. Interrupted searches
remain on disk and restart in a new attempt directory. We do not claim mid-search
optimizer resume. Truth results never feed into another search or select a seed.
"""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace
from .compare import compare
from .io import read_jsonl, write_json
from .oracle import load_oracle, validate_history
from .provenance import checkpoint_digest

METHODS = ['fixed', 'diagonal', 'cem', 'cma']


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    write_json(temporary, data)
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def search_command(args, method, seed, budget, output):
    return [sys.executable, '-u', '-m', 'bbo_baseline', 'search',
            '--data', str(Path(args.data).resolve()), '--model', str(Path(args.model).resolve()),
            '--output', str(output), '--method', method, '--seed', str(seed),
            '--steps', str(budget // args.directions), '--directions', str(args.directions),
            '--dimension', '64', '--prompt-length', '8', '--projection-seed', '0',
            '--sigma', '0.1', '--learning-rate', '0.01', '--scale-learning-rate', '0.02',
            '--min-std', '0.02', '--max-std', '0.5', '--elite-fraction', '0.25',
            '--cem-smoothing', '0.7', '--seeds', '4', '--samples-per-seed', '4',
            '--evaluation-repeats', '4', '--final-repeats', str(args.final_repeats),
            '--max-new-tokens', '160', '--temperature', '1', '--score-floor', '-50',
            '--device', args.device, '--dtype', 'auto']


def execute(command, log_path):
    # Stream output to both notebook and persistent log. Child failure stops the
    # queue; it is never treated as a zero-score observation or silently skipped.
    with Path(log_path).open('a', encoding='utf-8') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', bufsize=1) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                process.terminate()
                process.wait()
                raise


def aggregate(root, methods, seeds, budgets):
    """Only full method pairs enter aggregate statistics; no best-seed selection."""
    root = Path(root)
    records, completed_pairs = [], []
    for budget in budgets:
        for seed in seeds:
            pair = root / f'b{budget}' / f's{seed}'
            markers = [pair / m / 'completed.json' for m in methods]
            if not all(p.is_file() for p in markers):
                continue
            runs = [pair / m / json.loads(marker.read_text())['attempt']
                    for m, marker in zip(methods, markers)]
            comparison_path = pair / 'comparison'
            if not (comparison_path / 'comparison.json').exists():
                compare(SimpleNamespace(runs=[str(p) for p in runs], output=str(comparison_path)))
            results = json.loads((comparison_path / 'comparison.json').read_text())['results']
            fixed = next((r for r in results if r['method'] == 'fixed'), None)
            for r in results:
                r['budget'] = budget
                r['paired_delta_best_vs_fixed'] = (r['best_after_evaluation'] - fixed['best_after_evaluation']) if fixed else None
                r['paired_delta_common_best_vs_fixed'] = (r['common_budget_best_after'] - fixed['common_budget_best_after']) if fixed else None
                records.append(r)
            completed_pairs.append(dict(budget=budget, seed=seed))
    metrics = ['best_after_evaluation', 'improvement_over_initial', 'proxy_mean',
               'syntax_valid_rate', 'actual_truth_queries', 'feasibility_rate',
               'elapsed_seconds', 'common_budget_best_after',
               'paired_delta_best_vs_fixed', 'paired_delta_common_best_vs_fixed']
    summary = []
    for budget in budgets:
        for method in methods:
            group = [r for r in records if r['budget'] == budget and r['method'] == method]
            if not group:
                continue
            row = dict(budget=budget, method=method, n=len(group), seeds=[r['seed'] for r in group],
                       success_rate=sum((r['improvement_over_initial'] or 0.) > 0 for r in group) / len(group))
            for metric in metrics:
                values = [r[metric] for r in group if r[metric] is not None]
                row[metric + '_mean'] = statistics.mean(values) if values else None
                row[metric + '_std'] = statistics.stdev(values) if len(values) > 1 else None
            summary.append(row)
    result = dict(planned_search_seeds=seeds, completed_pairs=completed_pairs,
                  complete=len(completed_pairs) == len(seeds) * len(budgets),
                  aggregate=summary,
                  note='Only complete paired seeds enter statistics; std is sample standard deviation. '
                       'This is one checkpoint and one oracle instance, not multiple training seeds or outer rounds. '
                       'Common-K comparison is retrospective; full actual truth query costs are retained.')
    atomic_json(root / 'summary.json', result)
    for name, data in [('all_runs.csv', records), ('summary.csv', summary)]:
        temporary = root / (name + '.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
            if data:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        temporary.replace(root / name)
    return result


def suite(args):
    if len(set(args.methods)) != len(args.methods) or len(args.methods) < 2:
        raise ValueError('Use at least two distinct methods')
    if not args.search_seeds or len(set(args.search_seeds)) != len(args.search_seeds):
        raise ValueError('Search seeds must be nonempty and unique')
    if any(s < 0 or s >= 2**32 for s in args.search_seeds):
        raise ValueError('Search seeds must be in [0, 2**32)')
    if len(set(args.budgets)) != len(args.budgets) or any(b % args.directions for b in args.budgets):
        raise ValueError('Budgets must be distinct and divisible by population/directions')
    if args.directions < 4 or ('cem' in args.methods and args.directions < 5):
        raise ValueError('Population too small for CMA-ES or two CEM elites')
    from importlib.metadata import version
    import torch
    oracle = load_oracle(args.data)
    validation = validate_history(oracle, read_jsonl(Path(args.data) / 'labeled.jsonl'))
    if len(read_jsonl(Path(args.data) / 'seeds.jsonl')) < 4:
        raise ValueError('Formal suite requires four input sequences in seeds.jsonl')
    source_files = sorted(Path(__file__).parent.glob('*.py'))
    manifest = dict(schema_version=1, methods=args.methods, search_seeds=args.search_seeds,
        budgets=args.budgets, directions=args.directions, final_repeats=args.final_repeats,
        truth_budget=args.truth_budget, device=args.device, checkpoint_sha256=checkpoint_digest(args.model),
        oracle_state_id=oracle.state_id, initial_validation=validation,
        data_sha256={p: file_digest(Path(args.data) / p) for p in ['labeled.jsonl', 'seeds.jsonl']},
        code_sha256={p.name: file_digest(p) for p in source_files},
        packages={name: version(name) for name in ['torch', 'numpy', 'transformers', 'cma']},
        hardware=torch.cuda.get_device_name(0) if args.device == 'cuda' and torch.cuda.is_available() else 'cpu',
        fixed_settings=dict(dimension=64, prompt_length=8, projection_seed=0, sigma=.1,
            learning_rate=.01, scale_learning_rate=.02, min_std=.02, max_std=.5,
            elite_fraction=.25, cem_smoothing=.7, input_sequences=4, samples_per_input=4,
            evaluation_repeats=4, max_new_tokens=160, temperature=1., score_floor=-50.))
    plan = dict(jobs=len(args.methods) * len(args.search_seeds) * len(args.budgets),
                methods=args.methods, search_seeds=args.search_seeds, inner_budgets=args.budgets,
                final_candidates_per_job=args.final_repeats * 16, truth_query_cap_per_job=args.truth_budget,
                max_new_jobs_this_invocation=args.max_jobs, outer_rounds=1,
                note='No training or new initial data. Initial data validation is not a novel truth query.')
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan_only:
        return plan
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    root = Path(args.output).resolve()
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Existing suite has different data/model/code/config/environment; use a new output directory')
    elif root.exists() and any(root.iterdir()):
        raise ValueError('Nonempty suite directory has no manifest; choose a new directory')
    else:
        atomic_json(manifest_path, manifest)
    started = 0
    for budget in args.budgets:
        for seed in args.search_seeds:
            for method in args.methods:
                job = root / f'b{budget}' / f's{seed}' / method
                marker = job / 'completed.json'
                if marker.is_file():
                    attempt = job / json.loads(marker.read_text())['attempt']
                    if not (attempt / 'final_truth_summary.json').is_file():
                        raise ValueError(f'Completed result is missing: {attempt}')
                    continue
                if started >= args.max_jobs:
                    result = aggregate(root, args.methods, args.search_seeds, args.budgets)
                    print('Batch limit reached. Repeat the SAME command to continue.', flush=True)
                    return result
                job.mkdir(parents=True, exist_ok=True)
                attempts = sorted(p for p in job.glob('attempt_*') if p.is_dir())
                if attempts and (attempts[-1] / 'search_summary.json').is_file():
                    attempt = attempts[-1]  # Search done; only evaluation remains.
                else:
                    attempt = job / f'attempt_{len(attempts) + 1:03d}'
                    print(f'Starting {method}, seed={seed}, inner budget={budget}', flush=True)
                    execute(search_command(args, method, seed, budget, attempt), job / 'run.log')
                if not (attempt / 'final_truth_summary.json').exists():
                    execute([sys.executable, '-u', '-m', 'bbo_baseline', 'evaluate',
                             '--data', str(Path(args.data).resolve()), '--run', str(attempt),
                             '--arm', 'final', '--budget', str(args.truth_budget)], job / 'run.log')
                atomic_json(marker, dict(attempt=attempt.name))
                started += 1
                aggregate(root, args.methods, args.search_seeds, args.budgets)
    result = aggregate(root, args.methods, args.search_seeds, args.budgets)
    print('All planned jobs complete. See summary.csv and all_runs.csv.', flush=True)
    return result
