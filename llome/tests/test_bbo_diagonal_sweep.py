import json
from pathlib import Path
import subprocess
import zipfile
import pytest
from bbo_baseline.io import write_json, write_jsonl
from tools import diagonal_sweep as sweep


def test_budget_plans_and_commands_keep_scoring_and_generation_matched():
    cfg = sweep.SweepConfig()
    plan = sweep.plan(cfg)
    assert plan['rng_seeds'] == [0] and plan['jobs'] == 5
    assert [r['steps'] for r in plan['settings']] == [100, 80, 66, 57, 50]
    assert [r['inner_calls'] for r in plan['settings']] == [1600, 1600, 1584, 1596, 1600]
    assert sum(r['generated_records'] for r in plan['settings']) == 158400
    for m in cfg.populations:
        command = sweep.search_command(cfg, m, 0, 'data', 'model', 'run')
        assert command[command.index('--method') + 1] == 'diagonal_vr'
        assert int(command[command.index('--directions') + 1]) == m
        assert int(command[command.index('--steps') + 1]) == cfg.steps(m)
        for flag, value in [('--seeds', '4'), ('--samples-per-seed', '4'),
                            ('--evaluation-repeats', '128'), ('--final-repeats', '128')]:
            assert command[command.index(flag) + 1] == value
    exact = sweep.plan(sweep.SweepConfig(budget_cap=3360))
    assert all(r['inner_calls'] == 3360 for r in exact['settings'])
    fixed = sweep.plan(sweep.SweepConfig(mode='fixed_steps'))
    assert [r['inner_calls'] for r in fixed['settings']] == [800, 1000, 1200, 1400, 1600]
    for kw in [dict(populations=(15, 16)), dict(populations=(16, 16)), dict(budget_cap=15)]:
        with pytest.raises(ValueError):
            sweep.SweepConfig(**kw)
    with pytest.raises(ValueError):
        sweep.plan(cfg, [0, 0])


@pytest.fixture
def fake_runtime(monkeypatch):
    calls = []
    def make_manifest(cfg, data, model):
        return dict(format='llome-diagonal-sweep-v1', config=json.loads(json.dumps(sweep.asdict(cfg))), model=str(model))
    def execute(command, log, label):
        calls.append(command)
        get = lambda key: command[command.index(key) + 1]
        if 'search' in command:
            output = Path(get('--output'))
            m, steps = int(get('--directions')), int(get('--steps'))
            write_json(output / 'search_summary.json', dict(inner_objective_calls=m * steps,
                inner_oracle_calls=0, generated_sequences=16 * (m * steps + 384),
                arms=dict(final=dict(proxy_mean=-.1, syntax_valid_rate=1)),
                elapsed_seconds=10, final_sigma_min=.05, final_sigma_max=.15))
            write_jsonl(output / 'trace.jsonl', [dict(accepted_step_fraction=.5, identical_pair_fraction=.2)])
            write_json(output / 'fake_config.json', dict(population=m))
        elif 'evaluate' in command:
            run, out, arm = Path(get('--run')), Path(get('--output')), get('--arm')
            m = json.loads((run / 'fake_config.json').read_text())['population']
            # Best full-budget result differs from the equal-K prefix result.
            scores = [.07, .1] if arm == 'final' and m == 20 else [.08]
            write_jsonl(out / f'{arm}_truth.jsonl', [dict(true_score=s, particle=[i]) for i, s in enumerate(scores)])
            write_json(out / f'{arm}_truth_summary.json', dict(arm=arm, best_after_evaluation=max(scores),
                best_new_score=max(scores), best_initial_score=.0625, improvement_over_initial=max(scores)-.0625,
                new_oracle_calls=len(scores), feasibility_rate=1))
        else:
            raise AssertionError(command)
    monkeypatch.setattr(sweep, 'make_manifest', make_manifest)
    monkeypatch.setattr(sweep, 'run_process', execute)
    return calls, execute


def test_one_cell_one_job_shared_controls_paired_summary_and_seed_extension(tmp_path, fake_runtime):
    calls, _ = fake_runtime
    cfg = sweep.SweepConfig(populations=(16, 20), device='cpu')
    root = tmp_path / 'results'
    downloaded = []
    result = sweep.run_population(20, root, tmp_path / 'data', 'model', cfg, download=downloaded.append)
    assert len(calls) == 4  # search, final, and two shared truth controls
    assert result['completed_jobs'] == 1 and not result['aggregate']
    assert not (root / 's0/m16').exists()
    result = sweep.run_population(16, root, tmp_path / 'data', 'model', cfg)
    assert len(calls) == 6  # controls were not queried again
    assert result['complete_seeds'] == [0] and result['complete']
    rows = {r['population']: r for r in result['runs']}
    assert rows[20]['best_after_evaluation'] == .1
    assert rows[20]['common_k_best'] == .07 and rows[16]['common_k_best'] == .08
    assert rows[20]['common_truth_k'] == 1
    assert result['actual_final_truth_calls'] == 3 and result['actual_control_truth_calls'] == 2
    assert all(r['n'] == 1 and r['best_after_evaluation_std'] is None for r in result['aggregate'])
    sweep.run_population(20, root, tmp_path / 'data', 'model', cfg)
    assert len(calls) == 6  # no rerun on another click
    result = sweep.run_population(16, root, tmp_path / 'data', 'model', cfg, seeds=[0, 1, 2])
    assert len(calls) == 10 and result['completed_jobs'] == 3
    assert result['complete_seeds'] == [0] and not (root / 's2').exists()
    assert all(Path(p).is_file() for p in downloaded)
    with pytest.raises(ValueError, match='changed'):
        sweep.run_population(20, root, tmp_path / 'data', 'different_model', cfg)
    with pytest.raises(ValueError, match='Summary configuration'):
        sweep.summarize(root, sweep.SweepConfig(populations=(16, 20), budget_cap=320, device='cpu'))


def test_interrupted_search_preserved_and_restarted_but_finished_search_not_repeated(tmp_path, fake_runtime, monkeypatch):
    calls, execute = fake_runtime
    root = tmp_path / 'results'
    cfg = sweep.SweepConfig(populations=(16,), device='cpu')
    def interrupt(command, log, label):
        out = Path(command[command.index('--output') + 1])
        write_json(out / 'partial.json', {'partial': True})
        raise KeyboardInterrupt
    monkeypatch.setattr(sweep, 'run_process', interrupt)
    with pytest.raises(KeyboardInterrupt):
        sweep.run_population(16, root, 'data', 'model', cfg)
    assert (root / 's0/m16/attempt_001/partial.json').is_file()
    assert not (root / 's0/m16/completed.json').exists()
    assert (root.parent / (root.name + '_results.zip')).exists()
    def fail_truth(command, log, label):
        if 'evaluate' in command:
            raise subprocess.CalledProcessError(1, command)
        execute(command, log, label)
    monkeypatch.setattr(sweep, 'run_process', fail_truth)
    with pytest.raises(subprocess.CalledProcessError):
        sweep.run_population(16, root, 'data', 'model', cfg)
    assert (root / 's0/m16/attempt_002/search_summary.json').is_file()
    assert len(calls) == 1
    monkeypatch.setattr(sweep, 'run_process', execute)
    result = sweep.run_population(16, root, 'data', 'model', cfg)
    assert result['complete'] and len(calls) == 4  # three evaluations, no new search
    assert not (root / 's0/m16/attempt_003').exists()


def test_restore_roundtrip_and_reject_traversal_before_writing(tmp_path, fake_runtime):
    cfg = sweep.SweepConfig(populations=(16,), device='cpu')
    root = tmp_path / 'original'
    sweep.run_population(16, root, 'data', 'model', cfg)
    archive = sweep.backup(root)
    target = tmp_path / 'restored'
    sweep.restore(archive, target)
    assert sweep.summarize(target, cfg)['complete']
    with pytest.raises(FileExistsError):
        sweep.restore(archive, target)
    malicious = tmp_path / 'malicious.zip'
    with zipfile.ZipFile(malicious, 'w') as z:
        z.writestr('sweep_results/manifest.json', json.dumps(dict(format='llome-diagonal-sweep-v1')))
        z.writestr('sweep_results/../../escape.txt', 'no')
    with pytest.raises(ValueError, match='Unsafe'):
        sweep.restore(malicious, tmp_path / 'new')
    assert not (tmp_path / 'new').exists()


def test_view_before_start_does_not_create_obstructing_files(tmp_path):
    root = tmp_path / 'view'
    summary = sweep.summarize(root, sweep.SweepConfig())
    assert summary['completed_jobs'] == 0 and not root.exists()


def test_notebook_has_five_independent_cells_and_explicit_default_budget():
    from tools.build_diagonal_sweep_bundle import notebook
    cells = [''.join(c['source']) for c in notebook()['cells'] if c['cell_type'] == 'code']
    for source in cells:
        compile(source, 'notebook_cell', 'exec')
    assert [s for s in cells if s.startswith('run_population(')] == [
        f'run_population({m}, ROOT, DATA, MODEL, CONFIG, SEARCH_SEEDS, download=files.download)\n'
        for m in (16, 20, 24, 28, 32)]
    assert any("MODE = 'budget_cap'" in s and 'SEARCH_SEEDS = [0]' in s for s in cells)
    assert not any('drive.mount' in s or 'run_colab_method(' in s for s in cells)
