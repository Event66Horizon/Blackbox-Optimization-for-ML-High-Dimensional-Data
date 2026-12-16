"""Outer, post-search truth evaluation with explicit novel-sequence budget."""
import json
from pathlib import Path
from .oracle import load_oracle, validate_history, task_id
from .io import read_jsonl, write_json, write_jsonl, finite_or_none


def evaluate(args):
    run, data = Path(args.run), Path(args.data)
    if not (run / 'search_summary.json').is_file():
        raise ValueError('Search has not completed')
    config = json.loads((data / 'task.json').read_text())
    run_config = json.loads((run / 'config.json').read_text())
    if run_config['task_id'] != task_id(config):
        raise ValueError('Evaluation task differs from search task')
    output = Path(args.output) if getattr(args, 'output', None) else run
    destination = output / f'{args.arm}_truth_summary.json'
    if destination.exists():
        raise FileExistsError(f'{destination} already exists; truth evaluation is not repeated silently')
    history = read_jsonl(data / 'labeled.jsonl')
    oracle = load_oracle(data)
    bound_id = run_config.get('oracle_state_id')
    if bound_id is not None and bound_id != oracle.state_id:
        raise ValueError('Search belongs to a different concrete oracle instance')
    validation = validate_history(oracle, history)
    known = {tuple(r['particle']) for r in history}
    candidates = read_jsonl(run / f'{args.arm}_candidates.jsonl')
    ranked = sorted((r for r in candidates if r['syntax_valid']), key=lambda r: r['proxy_score'], reverse=True)
    selected, seen = [], set(known)
    for row in ranked:
        key = tuple(row['particle'])
        if key not in seen:
            seen.add(key)
            selected.append(dict(row))
        if len(selected) == args.budget:
            break
    if selected:
        scores = oracle.score_many([r['particle'] for r in selected])
        for row, score in zip(selected, scores):
            row['true_score'] = finite_or_none(score)
            row['feasible'] = row['true_score'] is not None
    feasible = [r['true_score'] for r in selected if r['feasible']]
    old = [r['score'] for r in history if r['score'] is not None]
    best = max(feasible) if feasible else None
    initial = max(old) if old else None
    summary = dict(arm=args.arm, requested_budget=args.budget, new_oracle_calls=len(selected),
                   unused_budget=args.budget - len(selected), feasible_count=len(feasible),
                   feasibility_rate=len(feasible) / len(selected) if selected else None,
                   best_new_score=best, best_initial_score=initial,
                   best_after_evaluation=max(old + feasible) if old or feasible else None,
                   improvement_over_initial=max(0.0, (best if best is not None else initial) - initial)
                       if initial is not None else None,
                   oracle_state_id=oracle.state_id, oracle_validation=validation,
                   validation_recomputations=len(history), evaluator='frozen-ehrlich-python-v1',
                   legacy_run_without_state_id=bound_id is None,
                   selection='Highest proxy score, unique syntax-valid sequences, excluding initial data; no truth-based selection.')
    write_jsonl(output / f'{args.arm}_truth.jsonl', selected)
    write_json(destination, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary
