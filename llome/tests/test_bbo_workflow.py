import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from test_bbo_baseline import tiny_model, cpu_threads, invoke
from bbo_baseline.io import read_jsonl, write_json, write_jsonl
from bbo_baseline.workflow import plan, refine_inputs, prepare_round_data
from bbo_baseline.lm import SoftPromptObjective
from tools.run_method import collect_results


def test_default_workload_counts():
    args = SimpleNamespace(methods=['fixed', 'diagonal', 'cem', 'cma'], seed=0,
        outer_rounds=5, refinement_rounds=5, search_steps=20, directions=16,
        input_sequences=100, seed_batch_size=4, samples_per_seed=4, final_repeats=5, truth_budget=1000)
    p = plan(args)
    assert p['total_generated_sequence_records'] == 792000
    assert p['total_search_stages'] == 100
    assert p['total_training_stages'] == 16
    assert p['total_truth_cap'] == 20000
    args.methods = ['fixed']
    assert plan(args)['total_generated_sequence_records'] == 198000


def test_minibatch_reproducible_and_final_covers_all_inputs(tiny_model):
    model, tok = tiny_model
    obj = SoftPromptObjective(model, tok, [[i, 0] for i in range(5)], 2, 5,
        dimension=3, prompt_length=2, samples_per_seed=1, max_new_tokens=8, seed_batch_size=2)
    with patch.object(obj, 'generate', return_value=['[2, 3]']):
        a = obj(torch.zeros(3), 42)
        selected = copy.deepcopy(obj.last_records)
        assert len(selected) == 2 and len({r['input_index'] for r in selected}) == 2
        assert obj(torch.zeros(3), 42) == a and obj.last_records == selected
        obj.evaluate(torch.zeros(3), 42, full_inputs=True)
        assert [r['input_index'] for r in obj.last_records] == list(range(5))


def test_lineage_selection_uses_proxy_only_and_keeps_duplicate_slots():
    inputs = [dict(particle=[0, 0]), dict(particle=[0, 0]), dict(particle=[1, 1])]
    candidates = [dict(input_index=0, input_particle=[0, 0], particle=[2, 2],
        syntax_valid=True, proxy_score=-1., true_score=-100.),
        dict(input_index=0, input_particle=[0, 0], particle=[3, 3],
        syntax_valid=True, proxy_score=-2., true_score=100.),
        dict(input_index=1, input_particle=[0, 0], particle=[2, 2], syntax_valid=True, proxy_score=-3.)]
    updated, audit = refine_inputs(inputs, candidates)
    assert updated == [dict(particle=[2, 2]), dict(particle=[2, 2]), dict(particle=[1, 1])]
    assert audit['invalid_lineages_carried_forward'] == 1 and audit['unique_next_inputs'] == 2
    candidates[0]['input_particle'] = [9, 9]
    with pytest.raises(ValueError, match='lineage'):
        refine_inputs(inputs, candidates)


def test_rebuild_pairs_uses_known_labels_and_excludes_validation_inputs(tmp_path):
    base, out = tmp_path / 'base', tmp_path / 'out'
    write_json(base / 'task.json', {})
    write_json(base / 'oracle_state.json', {})
    a, b, c = [0]*4, [1, 0, 0, 0], [1, 1, 0, 0]
    write_jsonl(base / 'valid_pairs.jsonl', [dict(input_particle=a, target_particle=b)])
    history = [dict(particle=a, score=0), dict(particle=b, score=.2), dict(particle=c, score=.5)]
    prepare_round_data(base, out, history, 2, rebuild=True)
    pairs = read_jsonl(out / 'train_pairs.jsonl')
    assert len(pairs) == 1 and pairs[0]['input_particle'] == b and pairs[0]['target_particle'] == c
    assert pairs[0]['input_score'] < pairs[0]['target_score']


def test_live_subprocess_logs_progress_and_failure(tmp_path, capsys):
    from bbo_baseline.live import run_live
    log = tmp_path / 'live.log'
    run_live([sys.executable, '-u', '-c', 'import time; print("first"); time.sleep(.15); print("last")'],
             log, heartbeat=.05)
    content = log.read_text()
    assert 'first' in content and 'last' in content and 'process active' in content
    with pytest.raises(subprocess.CalledProcessError):
        run_live([sys.executable, '-c', 'raise SystemExit(2)'], log)


@pytest.mark.parametrize('methods', [['fixed', 'diagonal', 'cem', 'cma'],
                                   ['fixed', 'diagonal', 'diagonal_vr', 'cma']])
def test_outer_feedback_all_methods_resume_and_isolation(tmp_path, tiny_model, methods):
    """Real CLI/train/search/optimizers/evaluator, controlled generation for fast feedback coverage."""
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, FrozenEhrlich, task_id
    from bbo_baseline.workflow import workflow
    model, tok = tiny_model
    base, data, root = [tmp_path / p for p in ['base', 'data', 'run']]
    model.save_pretrained(base)
    tok.save_pretrained(base)
    cfg = dict(num_states=5, dim=7, num_motifs=1, motif_length=3,
               quantization=3, noise_std=0., random_seed=0)
    official = make_oracle(cfg)
    state = snapshot(official, cfg)
    oracle = FrozenEhrlich(state)
    # Optimum is only a test fixture; production never uses it to prepare data.
    optimal = list(map(int, official.optimal_solution().tolist()))
    particles = [optimal]
    for index in range(7):
        for value in range(5):
            row = optimal.copy()
            row[index] = value
            if row not in particles:
                particles.append(row)
    # One-edit paths across the motif score plateaus provide genuine improvement pairs.
    for prefix in range(2, 8):
        row = optimal.copy()
        for index in range(prefix):
            row[index] = (row[index] + 1) % 5
        if row not in particles:
            particles.append(row)
    history = [dict(particle=p, score=oracle.score(p)) for p in particles]
    history = [r for r in history if r['score'] is not None]
    write_json(data / 'task.json', cfg)
    write_json(data / 'oracle_state.json', state)
    write_jsonl(data / 'valid_pairs.jsonl', [])
    prepare_round_data(data, tmp_path / 'formatted', history, 2, rebuild=True)
    import shutil
    for filename in ['labeled.jsonl', 'seeds.jsonl', 'train_pairs.jsonl']:
        shutil.copyfile(tmp_path / 'formatted' / filename, data / filename)
    write_json(base / 'bbo_training.json', dict(task_id=task_id(cfg), oracle_state_id=state['state_id'], train_pairs=1))
    args = SimpleNamespace(data=str(data), model=str(base), output=str(root),
        methods=methods, input_sequences=2, refinement_rounds=2,
        outer_rounds=2, search_steps=1, directions=6 if 'diagonal_vr' in methods else 5, seed_batch_size=1, samples_per_seed=1,
        final_repeats=1, truth_budget=2, train_epochs=1, train_batch_size=8, dimension=3,
        prompt_length=2, max_new_tokens=12, seed=0, device='cpu', max_stages=1, plan_only=False)
    calls, truths = [], []
    from bbo_baseline.evaluate import evaluate as real_evaluate
    def evaluate_after_searches(ea):
        parent = Path(ea.run).parent
        assert all((parent / f'refine_{d:02d}' / 'finished.json').exists() for d in [1, 2])
        truths.append(str(parent))
        return real_evaluate(ea)
    def inprocess(command, log_path, label):
        cli = command[4:]
        calls.append(cli)
        if cli[0] == 'search':
            method = cli[cli.index('--method') + 1]
            particle = optimal.copy()
            particle[0] = (particle[0] + 1) % 5
            particle[1] = (particle[1] + 1 + args.methods.index(method)) % 5
            with patch.object(SoftPromptObjective, 'generate', return_value=[json.dumps(particle)]), \
                 patch('bbo_baseline.oracle.FrozenEhrlich.score', side_effect=AssertionError('inner truth leak')):
                invoke(*cli)
        else:
            invoke(*cli)
        return .1
    with patch('bbo_baseline.workflow.run_live', side_effect=inprocess), \
         patch('bbo_baseline.workflow.evaluate', side_effect=evaluate_after_searches):
        workflow(args)
        assert len(calls) == 1 and not truths  # stop only at a complete stage
        args.max_stages = None
        workflow(args)
        assert len(calls) == 20  # 16 searches + 4 genuine training stages
        assert len(truths) == 8
        workflow(args)
        assert len(calls) == 20 and len(truths) == 8  # no repeated truth or training
        args.search_steps = 2
        with pytest.raises(ValueError, match='manifest differs'):
            workflow(args)
    histories = []
    for method in args.methods:
        rd = root / method / 'outer_02'
        current = read_jsonl(rd / 'data' / 'labeled.jsonl')
        previous = read_jsonl(root / method / 'outer_01' / 'history_after.jsonl')
        assert current == previous
        histories.append(json.dumps(previous, sort_keys=True))
        assert (rd / 'train' / 'attempt_001' / 'model.safetensors').exists()
    assert len(set(histories)) > 1  # methods do not share their newly acquired labels
    results = json.loads((root / 'results.json').read_text())
    assert results['complete'] and len(results['rounds']) == 8


def test_aggregate_rejects_mismatched_experiments(tmp_path):
    manifest = dict(parameters=dict(methods=['fixed'], outer_rounds=1, seed=0),
                    plan={}, checkpoint_sha256='same', hardware='same')
    for method in ['fixed', 'diagonal']:
        manifest['parameters']['methods'] = [method]
        write_json(tmp_path / method / 'manifest.json', manifest)
        write_json(tmp_path / method / 'results.json', dict(complete=True,
            rounds=[dict(method=method, outer_round=1, best_after_evaluation=.1)]))
    progress, rows = collect_results(tmp_path)
    assert len(rows) == 2 and progress['cma'] == 'not started'
    manifest['hardware'] = 'different'
    write_json(tmp_path / 'diagonal' / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='Cannot compare'):
        collect_results(tmp_path)


def test_background_worker_records_failure_and_releases_lock(tmp_path, monkeypatch):
    """Exercise worker lifecycle without requiring Linux in the Windows test environment."""
    from tools.run_method import worker
    from unittest.mock import Mock
    lock = Mock(LOCK_EX=2, LOCK_NB=4)
    monkeypatch.setitem(sys.modules, 'fcntl', lock)
    worker_args = ['run_method.py', '--worker', '--group', str(tmp_path),
        '--method', 'fixed', '--', 'workflow', '--methods', 'fixed']
    monkeypatch.setattr(sys, 'argv', worker_args)
    with patch('bbo_baseline.__main__.main', side_effect=RuntimeError('test failure')):
        with pytest.raises(RuntimeError, match='test failure'):
            worker()
    state = json.loads((tmp_path / 'fixed.process.json').read_text())
    assert state['exit_code'] == 1 and state['ended_unix'] >= state['started_unix']
    assert lock.flock.call_args.args[0].closed
    # An occupied lock must fail before replacing an existing job's state.
    lock.flock.side_effect = BlockingIOError
    monkeypatch.setattr(sys, 'argv', worker_args)
    with pytest.raises(RuntimeError, match='Another method'):
        worker()
    assert json.loads((tmp_path / 'fixed.process.json').read_text()) == state


def test_notebook_has_four_independent_algorithm_cells():
    from tools.build_workflow_bundle import notebook
    nb = notebook()
    algorithm_cells = []
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            compile(source, '<notebook>', 'exec')
            if source.startswith('run_method('):
                algorithm_cells.append(source)
    assert algorithm_cells == [f"run_method('{m}', GROUP, COMMON)\n" for m in ['fixed', 'diagonal', 'cem', 'cma']]
