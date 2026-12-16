"""Read-only audit of an old single-round suite ZIP using its frozen oracle."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbo_baseline.oracle import FrozenEhrlich, validate_history


def audit(archive):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, 'Corrupt ZIP'
        def read(name):
            return json.loads(z.read(name))
        def rows(name):
            return [json.loads(line) for line in z.read(name).splitlines() if line.strip()]
        manifest = read('formal_results/manifest.json')
        summary = read('formal_results/summary.json')
        history = rows('outputs/bbo_data/labeled.jsonl')
        oracle = FrozenEhrlich(read('outputs/bbo_data/oracle_state.json'))
        assert oracle.state_id == manifest['oracle_state_id']
        validation = validate_history(oracle, history)
        for name, digest in manifest['data_sha256'].items():
            assert hashlib.sha256(z.read('outputs/bbo_data/' + name)).hexdigest() == digest
        known = {tuple(r['particle']) for r in history}
        initial_best = max(r['score'] for r in history if r['score'] is not None)
        results = []
        reference_args = None
        for pair in summary['completed_pairs']:
            for method in manifest['methods']:
                parent = f'formal_results/b{pair["budget"]}/s{pair["seed"]}/{method}/'
                attempt = read(parent + 'completed.json')['attempt']
                prefix = parent + attempt + '/'
                cfg = read(prefix + 'config.json')
                s = read(prefix + 'search_summary.json')
                truth = read(prefix + 'final_truth_summary.json')
                assert cfg['checkpoint_sha256'] == manifest['checkpoint_sha256']
                assert cfg['oracle_state_id'] == oracle.state_id
                assert cfg['arguments']['seed'] == pair['seed']
                common = {k: v for k, v in cfg['arguments'].items() if k not in ['method', 'output', 'seed']}
                if reference_args is None:
                    reference_args = common
                assert common == reference_args
                trace = rows(prefix + 'trace.jsonl')
                assert len(trace) == cfg['arguments']['steps']
                assert trace[-1]['objective_calls'] == s['inner_objective_calls'] == pair['budget']
                assert s['inner_oracle_calls'] == 0
                counts = {name: len(rows(prefix + name + '_candidates.jsonl'))
                          for name in ['probe', 'initial', 'no_prompt', 'final']}
                assert sum(counts.values()) == s['generated_sequences']
                assert counts['final'] == s['arms']['final']['generated_sequences']
                candidates = rows(prefix + 'final_candidates.jsonl')
                scored = rows(prefix + 'final_truth.jsonl')
                selected, seen = [], set(known)
                for row in sorted((r for r in candidates if r['syntax_valid']),
                                  key=lambda r: r['proxy_score'], reverse=True):
                    key = tuple(row['particle'])
                    if key not in seen:
                        selected.append(row['particle'])
                        seen.add(key)
                    if len(selected) == truth['requested_budget']:
                        break
                assert selected == [r['particle'] for r in scored]
                actual = [oracle.score(r['particle']) for r in scored]
                actual = [v if math.isfinite(v) else None for v in actual]
                assert actual == [r['true_score'] for r in scored]
                assert len(scored) == truth['new_oracle_calls']
                assert sum(v is not None for v in actual) == truth['feasible_count']
                best = max([initial_best] + [v for v in actual if v is not None])
                assert best == truth['best_after_evaluation']
                aggregate = next(r for r in summary['aggregate'] if r['method'] == method and r['budget'] == pair['budget'])
                if aggregate['n'] == 1:
                    assert best == aggregate['best_after_evaluation_mean']
                results.append(dict(method=method, seed=pair['seed'], steps=len(trace),
                    inner_objective_calls=s['inner_objective_calls'], input_sequences=len(cfg['seeds']),
                    generated_records=s['generated_sequences'], final_candidates=len(candidates),
                    novel_truth_queries=len(scored), feasible=truth['feasible_count'], best=best,
                    improvement=best-initial_best, search_minutes=s['elapsed_seconds']/60,
                    first_improving_query=next((i for i,v in enumerate(actual, 1) if v is not None and v>initial_best), None),
                    truth_mismatches=0))
        return dict(archive=Path(archive).name, archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
            experiment='single-round frozen-model optimizer suite; no outer retraining',
            planned_seeds=manifest['search_seeds'], completed_pairs=summary['completed_pairs'], complete=summary['complete'],
            planned_runs=len(manifest['methods'])*len(manifest['search_seeds'])*len(manifest['budgets']),
            completed_runs=len(results), hardware=manifest['hardware'], initial_validation=validation,
            initial_best=initial_best, runs=results,
            total_inner_objective_calls=sum(r['inner_objective_calls'] for r in results),
            total_generated_records=sum(r['generated_records'] for r in results),
            total_new_truth_queries=sum(r['novel_truth_queries'] for r in results),
            total_search_hours=sum(r['search_minutes'] for r in results)/60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
