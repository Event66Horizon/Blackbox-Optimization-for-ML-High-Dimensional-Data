"""Single-seed multi-round LLOME adapter. All methods start from identical data/model.

Within an outer round, only proxy scores can choose refinement inputs/candidates.
Truth is queried once, AFTER all refinement depths. Each method gets its own
history and subsequent checkpoints. No labels/checkpoints are shared across arms.
"""
import csv
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from .io import read_jsonl, write_json, write_jsonl
from .oracle import load_oracle, validate_history, task_id
from .evaluate import evaluate
from .provenance import checkpoint_digest
from .suite import atomic_json, file_digest
from .live import run_live


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def plan(args):
    count = len(args.methods) * args.outer_rounds * args.refinement_rounds
    calls = args.search_steps * args.directions
    inner = calls * args.seed_batch_size * args.samples_per_seed
    final = args.input_sequences * args.samples_per_seed * args.final_repeats
    diagnostics = 2 * args.input_sequences * args.samples_per_seed
    per_method = {m:dict(inner=0 if m=='sft_only' else inner, final=final,
                         diagnostics=0 if m=='sft_only' else diagnostics) for m in args.methods}
    return dict(methods=args.methods, random_seed=args.seed, input_sequences=args.input_sequences,
        outer_rounds=args.outer_rounds, refinement_rounds=args.refinement_rounds,
        search_steps_per_refinement={m:0 if m=='sft_only' else args.search_steps for m in args.methods},
        inner_calls_per_refinement={m:0 if m=='sft_only' else calls for m in args.methods},
        optimization_input_batch=args.seed_batch_size, total_search_stages=count,
        total_training_stages=len(args.methods) * (args.outer_rounds - 1),
        per_refinement_generations=per_method,
        total_generated_sequence_records=args.outer_rounds * args.refinement_rounds * sum(sum(v.values()) for v in per_method.values()),
        truth_cap_per_method_per_outer=args.truth_budget,
        total_truth_cap=len(args.methods) * args.outer_rounds * args.truth_budget,
        note='Round 1 reuses the supplied SFT checkpoint; later rounds train on each method own accumulated labels. '
             'Generation counts include duplicates/invalid outputs. Initial data collection and validation are separate costs.')


def top_inputs(history, count):
    unique = {}
    for row in history:
        if row['score'] is not None:
            unique.setdefault(tuple(row['particle']), row)
    ordered = sorted(unique.values(), key=lambda r: r['score'], reverse=True)
    if len(ordered) < count:
        raise ValueError(f'Need {count} distinct feasible inputs, only {len(ordered)} available')
    return [dict(particle=r['particle']) for r in ordered[:count]]


def refine_inputs(inputs, candidates):
    """Keep one lineage per input slot; select by proxy only, never by truth.

Duplicate lineages are retained and reported rather than silently replenished.
If all generations for a slot are invalid, carry the old input forward.
"""
    best = {}
    for row in candidates:
        index = row['input_index']
        if not 0 <= index < len(inputs) or row['input_particle'] != inputs[index]['particle']:
            raise ValueError('Candidate lineage does not match input slot')
        if row['syntax_valid'] and (index not in best or row['proxy_score'] > best[index]['proxy_score']):
            best[index] = row
    updated = [dict(particle=best[i]['particle'] if i in best else r['particle']) for i, r in enumerate(inputs)]
    return updated, dict(lineages=len(inputs), unique_next_inputs=len({tuple(r['particle']) for r in updated}),
                         invalid_lineages_carried_forward=len(inputs) - len(best),
                         policy='Highest proxy-scored valid generation per slot; no truth scores; duplicates retained')


def prepare_round_data(base, destination, history, input_count, rebuild):
    """Rebuild improvement pairs from known labels; never call a new oracle."""
    base, destination = Path(base), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ['task.json', 'oracle_state.json']:
        (destination / name).write_bytes((base / name).read_bytes())
    write_jsonl(destination / 'labeled.jsonl', history)
    write_jsonl(destination / 'seeds.jsonl', top_inputs(history, input_count))
    validation = read_jsonl(base / 'valid_pairs.jsonl')
    if not rebuild:
        training = read_jsonl(base / 'train_pairs.jsonl')
    else:
        heldout = {tuple(r['input_particle']) for r in validation}
        finite = [r for r in history if r['score'] is not None]
        particles = np.asarray([r['particle'] for r in finite])
        scores = np.asarray([r['score'] for r in finite])
        training = []
        for i, row in enumerate(finite):
            if tuple(row['particle']) in heldout:
                continue
            distances = (particles != particles[i]).mean(axis=1)
            better = np.flatnonzero((scores > scores[i]) & (distances <= .25))
            nearest = better[np.argsort(distances[better], kind='stable')][:30]
            for j in nearest:
                training.append(dict(input_particle=row['particle'], target_particle=finite[j]['particle'],
                                     input_score=row['score'], target_score=finite[j]['score']))
            if (i + 1) % 500 == 0:
                print(f'[format data] input {i + 1}/{len(finite)}, training pairs={len(training)}', flush=True)
    if not training:
        raise ValueError('No usable improvement pairs for outer training')
    write_jsonl(destination / 'train_pairs.jsonl', training)
    write_jsonl(destination / 'valid_pairs.jsonl', validation)
    atomic_json(destination / 'ready.json', dict(history_size=len(history), train_pairs=len(training),
        validation_pairs=len(validation), validation_policy='Fixed initial validation inputs excluded; targets may overlap, diagnostic only'))


def merge_history(history, scored):
    merged = {tuple(r['particle']): dict(particle=r['particle'], score=r['score']) for r in history}
    for row in scored:
        key = tuple(row['particle'])
        if key in merged:
            raise ValueError('Evaluation unexpectedly includes an already labeled sequence')
        merged[key] = dict(particle=row['particle'], score=row['true_score'])
    return list(merged.values())


def completed_stage(parent, completion):
    marker = Path(parent) / 'finished.json'
    if not marker.exists():
        return None
    attempt = Path(parent) / read(marker)['attempt']
    if not (attempt / completion).is_file():
        raise ValueError(f'Completed stage missing file: {attempt / completion}')
    return attempt


def next_attempt(parent, completion):
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    attempts = sorted(p for p in parent.glob('attempt_*') if p.is_dir())
    if attempts and (attempts[-1] / completion).is_file():
        return attempts[-1]
    return parent / f'attempt_{len(attempts) + 1:03d}'


def summarize(root, args):
    rows = []
    initial_best = max(r['score'] for r in read_jsonl(Path(args.data) / 'labeled.jsonl') if r['score'] is not None)
    for method in args.methods:
        cumulative = 0
        cumulative_inner = 0
        cumulative_search_seconds = cumulative_training_seconds = 0.
        for outer in range(1, args.outer_rounds + 1):
            summary_path = root / method / f'outer_{outer:02d}' / 'round_summary.json'
            if not summary_path.exists():
                break
            r = read(summary_path)
            cumulative += r['new_oracle_calls']
            cumulative_inner += r['inner_objective_calls']
            cumulative_search_seconds += r['search_seconds']
            cumulative_training_seconds += r['training_seconds']
            rows.append(dict(method=method, outer_round=outer, new_oracle_calls=r['new_oracle_calls'],
                cumulative_new_oracle_calls=cumulative, requested_truth_budget=args.truth_budget,
                cumulative_inner_objective_calls=cumulative_inner,
                cumulative_search_seconds=cumulative_search_seconds,
                cumulative_training_seconds=cumulative_training_seconds,
                best_after_evaluation=r['best_after_evaluation'], initial_best=initial_best,
                improvement_over_initial=r['best_after_evaluation'] - initial_best,
                feasible_count=r['feasible_count'], candidate_records=r['candidate_records'],
                unique_novel_candidates=r['unique_novel_candidates'],
                inner_objective_calls=r['inner_objective_calls'], inner_oracle_calls=0,
                search_seconds=r['search_seconds'], training_seconds=r['training_seconds'],
                train_pairs=r['train_pairs'], lineage_unique_final=r['lineage_unique_final']))
    for name, selected in [('round_metrics.csv', rows),
                           ('method_comparison.csv', [r for r in rows if r['outer_round'] == args.outer_rounds])]:
        path = root / name
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
            if selected:
                writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
                writer.writeheader()
                writer.writerows(selected)
        temporary.replace(path)
    atomic_json(root / 'results.json', dict(complete=len(rows) == len(args.methods) * args.outer_rounds,
        rounds=rows, random_seed=args.seed,
        interpretation='One run per method, no seed mean/std or significance claims. '
                       'All methods share initial weights/data but later histories/checkpoints legitimately diverge. '
                       'Compare actual query costs as well as equal caps; this is not a full-budget matched-cost experiment.'))
    return rows


def workflow(args):
    from .subspace import METHODS
    from .history_es import ORACLE, VARIANTS, basis, check_settings
    for method in args.methods:
        check_settings(method, args.dimension, args.directions)
    if any(m in METHODS for m in args.methods) and args.directions % 2:
        raise ValueError('Paired ES needs an even number of evaluations')
    if len(set(args.methods)) != len(args.methods):
        raise ValueError('Methods must be distinct')
    if not 0 <= args.seed < 2**31:
        raise ValueError('Seed must be nonnegative and less than 2**31')
    if args.seed + args.outer_rounds * 10000000 + args.refinement_rounds * 100000 >= 2**32:
        raise ValueError('Derived stage seed exceeds the NumPy RNG range; reduce the base seed or rounds')
    if args.seed_batch_size > args.input_sequences:
        raise ValueError('Input mini-batch exceeds input population')
    if args.dimension < 2 or args.directions < 5:
        raise ValueError('Use dimension >=2, population >=5 for the workflow')
    if 'diagonal_vr' in args.methods and args.directions % 2:
        raise ValueError('diagonal_vr requires an even evaluation population for mirrored pairs')
    experiment = plan(args)
    print(json.dumps(experiment, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return experiment
    import torch
    from importlib.metadata import version
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    root, base = Path(args.output).resolve(), Path(args.data).resolve()
    initial_model = Path(args.model).resolve()
    initial_history = read_jsonl(base / 'labeled.jsonl')
    oracle = load_oracle(base)
    validate_history(oracle, initial_history)
    top_inputs(initial_history, args.input_sequences)
    training_meta = read(initial_model / 'bbo_training.json')
    if training_meta['task_id'] != task_id(oracle.config) or training_meta.get('oracle_state_id') not in (None, oracle.state_id):
        raise ValueError('Initial trained model does not match this oracle instance')
    params = {k: v for k, v in vars(args).items() if k not in ['output', 'data', 'model', 'max_stages', 'plan_only', 'command']}
    manifest = dict(schema_version=1, parameters=params, plan=experiment,
        checkpoint_sha256=checkpoint_digest(initial_model), oracle_state_id=oracle.state_id,
        input_sha256={n: file_digest(base / n) for n in ['labeled.jsonl', 'train_pairs.jsonl', 'valid_pairs.jsonl']},
        code_sha256={p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        packages={p: version(p) for p in ['torch', 'numpy', 'transformers', 'cma']},
        hardware=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu')
    if any(m in VARIANTS or m=='sft_only' for m in args.methods) and oracle.state_id != ORACLE:
        raise ValueError('Use the bundled synthetic task')
    if any(m in VARIANTS and VARIANTS[m].svd for m in args.methods):
        _, meta = basis()
        if meta['initial_checkpoint'] != manifest['checkpoint_sha256']:
            raise ValueError('SVD was fitted on a different initial checkpoint')
        manifest['basis'] = meta
    if (root / 'manifest.json').exists():
        if read(root / 'manifest.json') != manifest:
            raise ValueError('Workflow manifest differs: use a new output folder, do not mix configurations/environments')
    elif root.exists() and any(root.iterdir()):
        raise ValueError('Nonempty output without manifest')
    else:
        atomic_json(root / 'manifest.json', manifest)
    stage_count = 0

    def status(label):
        atomic_json(root / 'progress.json', dict(stage=label, updated_unix=time.time()))
        print('\n' + label, flush=True)

    def stage(parent, completion, command_builder, label):
        nonlocal stage_count
        done = completed_stage(parent, completion)
        if done:
            print(f'[resume] {label} already complete', flush=True)
            return done
        if args.max_stages is not None and stage_count >= args.max_stages:
            raise StageLimit()
        attempt = next_attempt(parent, completion)
        status(label)
        if not (attempt / completion).exists():
            run_live(command_builder(attempt), Path(parent) / 'stage.log', label)
        atomic_json(Path(parent) / 'finished.json', dict(attempt=attempt.name))
        stage_count += 1
        return attempt

    try:
        # Round-major order: all methods finish round 1 before any starts round 2.
        for outer in range(1, args.outer_rounds + 1):
            for method_index, method in enumerate(args.methods, 1):
                rd = root / method / f'outer_{outer:02d}'
                label = f'method {method_index}/{len(args.methods)} {method} | outer {outer}/{args.outer_rounds}'
                if (rd / 'round_summary.json').exists():
                    print(f'[resume] {label} finished', flush=True)
                    continue
                if outer == 1:
                    history, model = initial_history, initial_model
                else:
                    previous = root / method / f'outer_{outer - 1:02d}'
                    history = read_jsonl(previous / 'history_after.jsonl')
                    previous_meta = read(previous / 'round_summary.json')
                    model = initial_model if previous_meta['model_relative'] is None else root / previous_meta['model_relative']
                data = rd / 'data'
                if not (data / 'ready.json').exists():
                    status(label + ' | preparing known-label data')
                    prepare_round_data(base, data, history, args.input_sequences, rebuild=outer > 1)
                if outer > 1:
                    model = stage(rd / 'train', 'bbo_training.json', lambda out: [sys.executable, '-u', '-m',
                        'bbo_baseline', 'train', '--data', str(data), '--model', str(model), '--output', str(out),
                        '--epochs', str(args.train_epochs), '--batch-size', str(args.train_batch_size),
                        '--learning-rate', '0.00001', '--seed', str(args.seed + outer), '--device', args.device],
                        label + ' | training')
                else:
                    status(label + ' | reuse initial SFT checkpoint; no retraining')
                current_inputs = read_jsonl(data / 'seeds.jsonl')
                pool, searches = [], []
                for depth in range(1, args.refinement_rounds + 1):
                    step_dir = rd / f'refine_{depth:02d}'
                    input_file = step_dir / 'inputs.jsonl'
                    if input_file.exists():
                        if read_jsonl(input_file) != current_inputs:
                            raise ValueError('Refinement inputs differ from saved lineage')
                    else:
                        write_jsonl(input_file, current_inputs)
                    # Stage-specific random stream, identical across method arms.
                    seed = args.seed + outer * 10000000 + depth * 100000
                    def search_cmd(out):
                        return [sys.executable, '-u', '-m', 'bbo_baseline', 'search', '--data', str(data),
                            '--model', str(model), '--output', str(out), '--method', method,
                            '--vr-kl-limit', str(getattr(args, 'vr_kl_limit', 0.5)),
                            '--input-file', str(input_file), '--seeds', str(args.input_sequences),
                            '--seed-batch-size', str(args.seed_batch_size), '--samples-per-seed', str(args.samples_per_seed),
                            '--steps', str(args.search_steps), '--directions', str(args.directions),
                            '--evaluation-repeats', '1', '--final-repeats', str(args.final_repeats),
                            '--dimension', str(args.dimension), '--prompt-length', str(args.prompt_length),
                            '--max-new-tokens', str(args.max_new_tokens), '--seed', str(seed), '--device', args.device]
                    search_run = stage(step_dir, 'search_summary.json', search_cmd,
                        label + f' | sequence refinement {depth}/{args.refinement_rounds}')
                    candidates = read_jsonl(search_run / 'final_candidates.jsonl')
                    pool.extend(dict(r, refinement_depth=depth) for r in candidates)
                    current_inputs, lineage = refine_inputs(current_inputs, candidates)
                    atomic_json(step_dir / 'lineage.json', lineage)
                    searches.append(read(search_run / 'search_summary.json'))
                    finished = list(root.glob('*/outer_*/refine_*/finished.json'))
                    timings = [read(p.parent / read(p)['attempt'] / 'search_summary.json')['elapsed_seconds'] for p in finished]
                    remaining = experiment['total_search_stages'] - len(finished)
                    print(f'[overall] search stages {len(finished)}/{experiment["total_search_stages"]}; '
                          f'estimated remaining search/generation {sum(timings) / len(timings) * remaining / 3600:.1f} h '
                          '(training, loading and interrupted attempts additional)', flush=True)
                # Pool all refinement depths BEFORE consulting any new true labels.
                evaluation_dir = rd / 'evaluation'
                if not (evaluation_dir / 'final_truth_summary.json').exists():
                    status(label + f' | true evaluation, cap={args.truth_budget}')
                    write_json(evaluation_dir / 'config.json', dict(task_id=task_id(oracle.config), oracle_state_id=oracle.state_id))
                    write_json(evaluation_dir / 'search_summary.json', dict(inner_oracle_calls=0,
                        inner_objective_calls=sum(s['inner_objective_calls'] for s in searches)))
                    write_jsonl(evaluation_dir / 'final_candidates.jsonl', pool)
                    evaluate(SimpleNamespace(data=str(data), run=str(evaluation_dir), output=None,
                                             arm='final', budget=args.truth_budget))
                truth = read(evaluation_dir / 'final_truth_summary.json')
                merged = merge_history(history, read_jsonl(evaluation_dir / 'final_truth.jsonl'))
                write_jsonl(rd / 'history_after.jsonl', merged)
                known = {tuple(r['particle']) for r in history}
                novel = {tuple(r['particle']) for r in pool if r['syntax_valid']} - known
                trained = read(model / 'bbo_training.json')
                atomic_json(rd / 'round_summary.json', dict(**truth, candidate_records=len(pool),
                    unique_novel_candidates=len(novel), lineage_unique_final=lineage['unique_next_inputs'],
                    model_relative=model.relative_to(root).as_posix() if outer > 1 else None,
                    inner_objective_calls=sum(s['inner_objective_calls'] for s in searches),
                    search_seconds=sum(s['elapsed_seconds'] for s in searches),
                    training_seconds=trained.get('elapsed_seconds', 0.) if outer > 1 else 0.,
                    train_pairs=trained['train_pairs'], history_after=len(merged)))
                summarize(root, args)
                status(label + f' | COMPLETE: best={truth["best_after_evaluation"]}, new truth queries={truth["new_oracle_calls"]}')
    except StageLimit:
        summarize(root, args)
        status('Batch stage limit reached; repeat the identical command to continue')
        return
    summarize(root, args)
    status('ALL METHODS AND OUTER ROUNDS COMPLETE. See method_comparison.csv and round_metrics.csv')


class StageLimit(Exception):
    pass
