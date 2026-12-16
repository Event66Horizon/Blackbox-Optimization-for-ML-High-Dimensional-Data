"""Compare paired search runs, including actual and common truth-query budgets."""
import csv
import json
from pathlib import Path
from .io import read_jsonl, write_json

MATCH_ARGUMENTS = ('dimension', 'prompt_length', 'sigma', 'learning_rate', 'directions', 'steps',
                   'samples_per_seed', 'max_new_tokens', 'evaluation_repeats', 'seeds',
                   'temperature', 'score_floor', 'seed', 'projection_seed')
MATCH_METADATA = ('checkpoint_sha256', 'oracle_state_id', 'objective_version', 'seeds',
                  'model_dtype', 'torch_version', 'device', 'hardware')


def compare(args):
    if len(args.runs) < 2:
        raise ValueError('At least two matched search runs are required')
    configs, searches, truths, selections = [], [], [], []
    for run in map(Path, args.runs):
        read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
        configs.append(read('config.json'))
        searches.append(read('search_summary.json'))
        truths.append(read('final_truth_summary.json'))
        selections.append(read_jsonl(run / 'final_truth.jsonl'))
    reference = configs[0]
    for config in configs:
        missing = [k for k in MATCH_METADATA if k not in config]
        if missing:
            raise ValueError(f'Run lacks comparison metadata {missing}. Re-run search with the same saved SFT checkpoint; no retraining needed.')
        differences = [k for k in MATCH_METADATA if config[k] != reference[k]]
        differences += [k for k in MATCH_ARGUMENTS if config['arguments'][k] != reference['arguments'][k]]
        final_repeats = lambda c: c['arguments'].get('final_repeats') or c['arguments']['evaluation_repeats']
        if final_repeats(config) != final_repeats(reference):
            differences.append('final_repeats')
        if config['arguments'].get('seed_batch_size') != reference['arguments'].get('seed_batch_size'):
            differences.append('seed_batch_size')
        if differences:
            raise ValueError(f'Runs are not matched: {differences}')
    for config, search, truth, selected in zip(configs, searches, truths, selections):
        if truth.get('oracle_state_id') != config['oracle_state_id'] or truth.get('oracle_validation', {}).get('mismatches') != 0:
            raise ValueError('Missing or mismatched validated frozen-oracle evaluation')
        if truth['requested_budget'] != truths[0]['requested_budget']:
            raise ValueError('Requested truth budgets differ')
        if truth['best_initial_score'] != truths[0]['best_initial_score']:
            raise ValueError('Initial data baselines differ')
        expected = config['arguments']['steps'] * config['arguments']['directions']
        if search['inner_objective_calls'] != expected or search['inner_oracle_calls'] != 0:
            raise ValueError('Search query accounting does not match configuration')
        if len(selected) != truth['new_oracle_calls']:
            raise ValueError('Selected candidate count differs from summary')
    common_budget = min(len(s) for s in selections)
    results = []
    for run, config, search, truth, selected in zip(args.runs, configs, searches, truths, selections):
        final = search['arms']['final']
        scores = [r['true_score'] for r in selected[:common_budget] if r['true_score'] is not None]
        distribution_path = Path(run) / 'distribution.json'
        distribution = json.loads(distribution_path.read_text(encoding='utf-8'))
        scales = distribution['final_std']
        results.append(dict(run=str(run), method=config.get('method', 'fixed'), seed=config['arguments']['seed'],
            inner_objective_calls=search['inner_objective_calls'], elapsed_seconds=search['elapsed_seconds'],
            proxy_mean=final['proxy_mean'], syntax_valid_rate=final['syntax_valid_rate'],
            final_generated=final['generated_sequences'], requested_truth_budget=truth['requested_budget'],
            actual_truth_queries=truth['new_oracle_calls'], feasible_count=truth['feasible_count'],
            feasibility_rate=truth['feasibility_rate'], best_new_score=truth['best_new_score'],
            best_after_evaluation=truth['best_after_evaluation'],
            improvement_over_initial=truth['best_after_evaluation'] - truth['best_initial_score'],
            common_truth_budget=common_budget, common_budget_feasible=len(scores),
            common_budget_best_new=max(scores) if scores else None,
            common_budget_best_after=max([truth['best_initial_score'], *scores]),
            sigma_min=min(scales), sigma_max=max(scales), sigma_axis_ratio=max(scales) / min(scales)))
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Comparison output directory must be empty or new')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'comparison.json', dict(matched=True, checkpoint_sha256=reference['checkpoint_sha256'],
        oracle_state_id=reference['oracle_state_id'], results=results,
        common_budget_policy='First K candidates in each existing proxy-ranked evaluation; K=min actual queries. No new truth calls or truth-based reselection.',
        note='One paired seed is descriptive, not evidence of statistical superiority. The final generator uses the search mean for all methods. Common-K metrics are retrospective; actual queries remain the full recorded counts.'))
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2), flush=True)
    return results
