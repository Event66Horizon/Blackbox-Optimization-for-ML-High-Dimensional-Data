import json
from types import SimpleNamespace
import pytest
import torch
from bbo_baseline.adaptive import DiagonalConfig, diagonal_gradients, optimize_diagonal
from bbo_baseline.core import ESConfig, equation10, optimize
from bbo_baseline.compare import compare, MATCH_ARGUMENTS
from bbo_baseline.io import write_json, write_jsonl


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_diagonal_gradient_matches_analytic_smoothed_quadratic():
    eps = torch.randn(300000, 3, generator=torch.Generator().manual_seed(123))
    mu = torch.tensor([.15, -.2, .1])
    std = torch.tensor([.2, .3, .4])
    weights = torch.tensor([1., 2., 3.])
    values = -(weights * (mu + std * eps).square()).sum(-1)
    mean_grad, scale_grad = diagonal_gradients(values, eps, std)
    assert torch.allclose(mean_grad, -2 * weights * mu, atol=.035)
    assert torch.allclose(scale_grad, -2 * weights * std.square(), atol=.035)
    spherical = torch.full((3,), .1)
    mean_grad, _ = diagonal_gradients(values, eps, spherical)
    assert torch.equal(mean_grad, equation10(values, eps, .1))


def test_zero_scale_learning_rate_reproduces_baseline_queries_and_final_mean():
    fixed_queries, diagonal_queries = [], []
    def objective(log):
        def call(x, seed):
            log.append((x.clone(), seed))
            return -float(((x - .2) ** 2).sum())
        return call
    common = dict(dimension=4, sigma=.1, directions=8, steps=5, learning_rate=.01, seed=12)
    baseline, _ = optimize(objective(fixed_queries), ESConfig(**common))
    adaptive, std, trace = optimize_diagonal(objective(diagonal_queries), DiagonalConfig(**common, scale_learning_rate=0))
    assert torch.equal(baseline, adaptive)
    assert torch.equal(std, torch.full((4,), .1))
    assert len(fixed_queries) == len(diagonal_queries) == 40
    assert all(torch.equal(a, b) and s == t for (a, s), (b, t) in zip(fixed_queries, diagonal_queries))
    assert trace[-1]['objective_calls'] == 40


def test_learning_changes_shape_on_anisotropic_objective_reproducibly():
    cfg = DiagonalConfig(dimension=2, sigma=.3, directions=2048, steps=15,
                         learning_rate=.001, scale_learning_rate=.05, min_std=.01, max_std=1.)
    def objective(x, seed):
        return -float((x.square() * torch.tensor([1., 30.])).sum())
    z, std, trace = optimize_diagonal(objective, cfg)
    again, again_std, again_trace = optimize_diagonal(objective, cfg)
    assert torch.equal(z, again) and torch.equal(std, again_std) and trace == again_trace
    assert .01 <= std[1] < std[0] < .3
    assert std[0] / std[1] > 1.5
    assert trace[-1]['objective_calls'] == cfg.steps * cfg.directions


def test_std_bounds_and_invalid_configuration():
    cfg = DiagonalConfig(dimension=4, steps=3, directions=8, learning_rate=1e-6,
                         scale_learning_rate=1e6, min_std=.05, max_std=.2)
    _, std, trace = optimize_diagonal(lambda x, seed: -float(x.square().sum()), cfg)
    assert ((std >= .05) & (std <= .2)).all()
    assert torch.isfinite(std).all()
    assert all(len(r['sigma_after']) == 4 for r in trace)
    with pytest.raises(ValueError):
        DiagonalConfig(min_std=.2, sigma=.1)
    with pytest.raises(ValueError):
        DiagonalConfig(scale_learning_rate=float('nan'))
    with pytest.raises(ValueError):
        diagonal_gradients([1], torch.ones(1, 2), torch.tensor([0., 1.]))


def matched_fixture(root, method, count):
    args = dict(dimension=2, prompt_length=2, sigma=.1, learning_rate=.01, directions=2,
                steps=2, samples_per_seed=2, max_new_tokens=20, evaluation_repeats=2, seeds=1,
                temperature=1., score_floor=-50., seed=0, projection_seed=0)
    assert set(MATCH_ARGUMENTS) == set(args)
    config = dict(arguments=args, method=method, checkpoint_sha256='same-weights', oracle_state_id='same-function',
                  objective_version='same-objective', seeds=[[0, 1]], model_dtype='torch.float32',
                  torch_version='test', device='cpu', hardware='cpu')
    write_json(root / 'config.json', config)
    write_json(root / 'search_summary.json', dict(inner_objective_calls=4, inner_oracle_calls=0, elapsed_seconds=1.,
        arms=dict(final=dict(proxy_mean=-.1, syntax_valid_rate=1., generated_sequences=4))))
    rows = [dict(particle=[i, 0], true_score=.1 + .1 * i, feasible=True) for i in range(count)]
    write_jsonl(root / 'final_truth.jsonl', rows)
    write_json(root / 'final_truth_summary.json', dict(oracle_state_id='same-function', oracle_validation=dict(mismatches=0),
        requested_budget=4, best_initial_score=.1, new_oracle_calls=count, feasible_count=count,
        feasibility_rate=1., best_new_score=rows[-1]['true_score'], best_after_evaluation=rows[-1]['true_score'],
        improvement_over_initial=rows[-1]['true_score'] - .1))
    write_json(root / 'distribution.json', dict(final_std=[.1, .1] if method == 'fixed' else [.08, .12]))
    return config


def test_comparison_reports_actual_and_common_budget_and_rejects_unmatched(tmp_path):
    a, b = tmp_path / 'fixed', tmp_path / 'diagonal'
    matched_fixture(a, 'fixed', 2)
    config = matched_fixture(b, 'diagonal', 3)
    result = compare(SimpleNamespace(runs=[str(a), str(b)], output=str(tmp_path / 'comparison')))
    assert [r['actual_truth_queries'] for r in result] == [2, 3]
    assert all(r['common_truth_budget'] == 2 for r in result)
    assert result[0]['common_budget_best_new'] == result[1]['common_budget_best_new']
    config['checkpoint_sha256'] = 'different-weights'
    write_json(b / 'config.json', config)
    with pytest.raises(ValueError, match='not matched'):
        compare(SimpleNamespace(runs=[str(a), str(b)], output=str(tmp_path / 'rejected')))
