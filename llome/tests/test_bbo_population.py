import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from bbo_baseline.core import ESConfig
from bbo_baseline.population import CEMConfig, fit_elites, optimize_cem, optimize_cma
from bbo_baseline.io import write_json, write_jsonl
from bbo_baseline.suite import aggregate, suite
from test_bbo_adaptive import matched_fixture


def test_cem_elites_are_maximizers_and_variance_is_mle():
    cfg = CEMConfig(dimension=2, directions=4, elite_fraction=.5, smoothing=1., min_std=.001, max_std=10.)
    samples = torch.tensor([[0., 0.], [1., 1.], [2., 4.], [4., 8.]])
    mean, std = fit_elites(samples, [-10., -5., 1., 2.], torch.zeros(2), torch.ones(2), cfg)
    assert torch.equal(mean, torch.tensor([3., 6.]))
    assert torch.equal(std, torch.tensor([1., 2.]))
    with pytest.raises(ValueError, match='two elites'):
        CEMConfig(directions=4)
    with pytest.raises(FloatingPointError):
        fit_elites(samples, [float('nan')] * 4, mean, std, cfg)


@pytest.mark.parametrize('method', ['cem', 'cma'])
def test_population_optimization_direction_reproducibility_and_budget(method):
    calls = []
    def objective(x, seed):
        calls.append((x.clone(), seed))
        return -float(((x - torch.tensor([.4, -.3, .2])) ** 2).sum())
    common = dict(dimension=3, directions=16, steps=60, sigma=.2, seed=0)
    cfg = CEMConfig(**common) if method == 'cem' else ESConfig(**common)
    optimize = optimize_cem if method == 'cem' else optimize_cma
    before = np.random.get_state()
    first = optimize(objective, cfg)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    first_calls = calls[:]
    calls.clear()
    second = optimize(objective, cfg)
    assert len(calls) == 960 and len({s for _, s in calls}) == 960
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert all(torch.equal(x, y) and s == t for (x, s), (y, t) in zip(first_calls, calls))
    assert torch.linalg.vector_norm(first[0] - torch.tensor([.4, -.3, .2])) < .05
    assert first[2][-1]['objective_calls'] == 960


def test_cma_learns_full_covariance_and_does_not_stop_on_flat_objective():
    def rotated(x, seed):
        return -float((x[0] + x[1]) ** 2 + 30 * (x[0] - x[1]) ** 2)
    cfg = ESConfig(dimension=2, directions=8, steps=20)
    _, std, _, info = optimize_cma(rotated, cfg)
    covariance = np.array(info['final_covariance'])
    assert abs(covariance[0, 1]) > 1e-9
    assert np.linalg.eigvalsh(covariance).min() > 0
    np.testing.assert_allclose(np.diag(covariance), std.numpy() ** 2, rtol=1e-5)
    calls = []
    optimize_cma(lambda x, s: calls.append(s) or -1., cfg)
    assert len(calls) == 160


def test_aggregate_excludes_incomplete_pairs_and_reports_paired_deltas(tmp_path):
    methods = ['fixed', 'diagonal', 'cem', 'cma']
    for method in methods:
        job = tmp_path / 'b4' / 's0' / method
        matched_fixture(job / 'attempt_001', method, 2)
        write_json(job / 'completed.json', dict(attempt='attempt_001'))
    # Only one method finished seed 1: never add it to any aggregate.
    job = tmp_path / 'b4' / 's1' / 'fixed'
    matched_fixture(job / 'attempt_001', 'fixed', 2)
    write_json(job / 'completed.json', dict(attempt='attempt_001'))
    result = aggregate(tmp_path, methods, [0, 1], [4])
    assert not result['complete']
    assert len(result['aggregate']) == 4
    assert all(r['n'] == 1 and r['best_after_evaluation_std'] is None for r in result['aggregate'])
    assert all(r['paired_delta_best_vs_fixed_mean'] == 0 for r in result['aggregate'])


def test_no_novel_candidates_counts_as_zero_improvement_not_missing_success(tmp_path):
    for method in ['fixed', 'diagonal']:
        job = tmp_path / 'b4' / 's0' / method
        run = job / 'attempt_001'
        matched_fixture(run, method, 1)
        truth = json.loads((run / 'final_truth_summary.json').read_text())
        truth.update(new_oracle_calls=0, feasible_count=0, feasibility_rate=None, best_new_score=None,
                     best_after_evaluation=.1, improvement_over_initial=None)
        write_json(run / 'final_truth_summary.json', truth)
        write_jsonl(run / 'final_truth.jsonl', [])
        write_json(job / 'completed.json', dict(attempt='attempt_001'))
    result = aggregate(tmp_path, ['fixed', 'diagonal'], [0], [4])
    assert all(r['success_rate'] == 0 and r['improvement_over_initial_mean'] == 0 for r in result['aggregate'])


def test_suite_resumes_completed_jobs_preserves_interrupted_attempts_and_rejects_drift(tmp_path, monkeypatch):
    import bbo_baseline.suite as module
    from bbo_baseline.oracle import seal_state, task_id
    data, model, out = [tmp_path / n for n in ['data', 'model', 'suite']]
    cfg = dict(num_states=2, dim=2, num_motifs=1, motif_length=1, quantization=1, noise_std=0., random_seed=0)
    state = seal_state(dict(task=cfg, initial_dist=[.5, .5], transition_matrix=[[.5, .5], [.5, .5]],
                            motifs=[[1]], spacings=[[]]))
    write_json(data / 'task.json', cfg)
    write_json(data / 'oracle_state.json', state)
    history = [dict(particle=p, score=float(1 in p)) for p in [[0, 0], [0, 1], [1, 0], [1, 1]]]
    write_jsonl(data / 'labeled.jsonl', history)
    write_jsonl(data / 'seeds.jsonl', history)
    write_json(model / 'config.json', {})
    (model / 'model.safetensors').write_bytes(b'fixture only, never loaded')
    args = SimpleNamespace(data=str(data), model=str(model), output=str(out), methods=['fixed', 'diagonal'],
        search_seeds=[0, 1], budgets=[4], directions=4, final_repeats=2, truth_budget=4,
        device='cpu', max_jobs=1, plan_only=True)
    suite(args)
    assert not out.exists()
    calls=[]
    def fake_execute(command, log):
        if 'search' in command:
            calls.append(command)
            folder = Path(command[command.index('--output') + 1])
            method = command[command.index('--method') + 1]
            seed = int(command[command.index('--seed') + 1])
            config = matched_fixture(folder, method, 2)
            config['arguments']['seed'] = seed
            write_json(folder / 'config.json', config)
        else:
            raise AssertionError('fixture already evaluated')
    monkeypatch.setattr(module, 'execute', fake_execute)
    args.plan_only=False
    result=suite(args)
    assert len(calls)==1 and not result['complete']
    interrupted = out / 'b4' / 's0' / 'diagonal' / 'attempt_001'
    interrupted.mkdir(parents=True)
    (interrupted / 'partial.txt').write_text('keep me')
    args.max_jobs=8
    result=suite(args)
    assert result['complete'] and len(calls)==4
    assert (interrupted / 'partial.txt').read_text()=='keep me'
    assert (interrupted.parent / 'attempt_002' / 'search_summary.json').exists()
    suite(args)
    assert len(calls)==4
    args.truth_budget=5
    with pytest.raises(ValueError, match='different'):
        suite(args)
