import json
from unittest.mock import patch
import pytest
import torch
from test_bbo_baseline import tiny_model, cpu_threads, invoke
from bbo_baseline.adaptive_vr import (VarianceReducedConfig, paired_gradients,
    gaussian_kl, bounded_update, optimize_diagonal_vr)
from bbo_baseline.io import write_json, write_jsonl


def test_paired_gradients_match_analytic_quadratic():
    eps = torch.randn(200000, 3, generator=torch.Generator().manual_seed(19), dtype=torch.float64)
    mu = torch.tensor([.1, -.2, .3], dtype=torch.float64)
    std = torch.tensor([.2, .3, .4], dtype=torch.float64)
    weights = torch.tensor([1., 2., 3.], dtype=torch.float64)
    objective = lambda x: -(weights * x.square()).sum(-1)
    plus, minus = objective(mu + std * eps), objective(mu - std * eps)
    gm, gs = paired_gradients(plus, minus, eps, std)
    assert torch.allclose(gm, -2 * weights * mu, atol=.025)
    assert torch.allclose(gs, -2 * weights * std.square(), atol=.025)
    shifted = paired_gradients(plus - 50, minus - 50, eps, std)
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip((gm, gs), shifted))


def test_constant_objective_has_no_false_mean_or_scale_learning():
    cfg = VarianceReducedConfig(dimension=64, directions=16, steps=100)
    mean, std, trace = optimize_diagonal_vr(lambda z, seed: -50., cfg)
    assert torch.equal(mean, torch.zeros(64))
    assert torch.allclose(std, torch.full((64,), .1), atol=1e-7)
    assert all(r['gradient_norm'] == r['log_std_gradient_norm'] == r['realized_kl'] == 0 for r in trace)


def test_exact_budget_pair_symmetry_randomness_and_reproducibility():
    calls = []
    def objective(x, seed):
        calls.append((x.clone(), seed))
        return -float((x - .2).square().sum())
    cfg = VarianceReducedConfig(dimension=3, directions=16, steps=3)
    result = optimize_diagonal_vr(objective, cfg)
    assert len(calls) == 48
    assert len({s for x, s in calls}) == 24
    assert all(calls[i][1] == calls[i+1][1] for i in range(0, 48, 2))
    assert all(torch.equal(calls[i][0], -calls[i+1][0]) for i in range(0, 16, 2))
    again = optimize_diagonal_vr(objective, cfg)
    assert torch.equal(result[0], again[0]) and torch.equal(result[1], again[1]) and result[2] == again[2]
    assert all(r['realized_kl'] <= cfg.kl_limit for r in result[2])


def test_kl_formula_and_large_update_are_bounded():
    old_mean = torch.zeros(3)
    old_log = torch.full((3,), -2.)
    assert gaussian_kl(old_mean, old_log, old_mean, old_log) == 0
    cfg = VarianceReducedConfig(dimension=3, kl_limit=.05)
    mean, log_std, kl, fraction = bounded_update(old_mean, old_log, torch.full((3,), 1e4),
                                                torch.full((3,), 1e3), cfg)
    assert 0 < fraction < 1 and 0 < kl <= .05
    a = torch.distributions.Independent(torch.distributions.Normal(mean.double(), log_std.double().exp()), 1)
    b = torch.distributions.Independent(torch.distributions.Normal(old_mean.double(), old_log.double().exp()), 1)
    assert kl == pytest.approx(float(torch.distributions.kl_divergence(a, b)), abs=1e-8)


def test_scale_freeze_ablation_and_validation():
    cfg = VarianceReducedConfig(dimension=3, steps=3, scale_learning_rate=0, paired_randomness=False)
    streams = []
    def objective(z, seed):
        streams.append(seed)
        return -float((z - 1).square().sum())
    mean, std, _ = optimize_diagonal_vr(objective, cfg)
    assert torch.allclose(std, torch.full_like(std, .1)) and mean.norm() > 0
    assert len(streams) == len(set(streams))
    for kw in [dict(directions=3), dict(directions=5), dict(kl_limit=-1)]:
        with pytest.raises(ValueError):
            VarianceReducedConfig(**kw)


def test_workflow_defaults_to_three_methods_and_rejects_odd_pair_budget(capsys):
    invoke('workflow', '--data', 'unused', '--model', 'unused', '--output', 'unused', '--plan-only')
    plan = json.loads(capsys.readouterr().out)
    assert plan['methods'] == ['fixed', 'diagonal_vr', 'cma']
    assert plan['total_training_stages'] == 12 and plan['total_generated_sequence_records'] == 594000
    with pytest.raises(ValueError, match='even'):
        invoke('workflow', '--data', 'unused', '--model', 'unused', '--output', 'unused', '--directions', 5, '--plan-only')


def test_vr_real_search_has_no_oracle_access_and_records_paired_calls(tmp_path, tiny_model):
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, task_id
    model, tok = tiny_model
    checkpoint, data, run = [tmp_path / p for p in ['checkpoint', 'data', 'run']]
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    cfg = dict(num_states=5, dim=7, num_motifs=1, motif_length=3, quantization=3, noise_std=0., random_seed=0)
    official = make_oracle(cfg)
    state = snapshot(official, cfg)
    write_json(data / 'task.json', cfg)
    write_json(data / 'oracle_state.json', state)
    write_jsonl(data / 'seeds.jsonl', [dict(particle=list(map(int, official.initial_solution().tolist())))])
    write_json(checkpoint / 'bbo_training.json', dict(task_id=task_id(cfg), oracle_state_id=state['state_id']))
    with patch('bbo_baseline.oracle.FrozenEhrlich.score', side_effect=AssertionError('inner truth leak')):
        invoke('search', '--method', 'diagonal_vr', '--data', data, '--model', checkpoint, '--output', run,
               '--steps', 2, '--directions', 4, '--dimension', 3, '--prompt-length', 2, '--seeds', 1,
               '--samples-per-seed', 1, '--evaluation-repeats', 1, '--final-repeats', 1,
               '--max-new-tokens', 12, '--device', 'cpu')
    summary = json.loads((run / 'search_summary.json').read_text())
    assert summary['inner_objective_calls'] == 8 and summary['inner_oracle_calls'] == 0
    assert summary['generated_sequences'] == 11
    probes = [json.loads(line) for line in (run / 'probe_candidates.jsonl').read_text().splitlines()]
    assert len({r['objective_call'] for r in probes}) == 8
    assert len({r['evaluation_seed'] for r in probes}) == 4
