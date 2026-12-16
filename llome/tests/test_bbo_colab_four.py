import copy
import json
from pathlib import Path
from unittest.mock import patch
import zipfile
import pytest
from bbo_baseline.io import write_json
from tools import colab_four_methods as four


def config():
    return ['--data', 'data', '--model', 'model', '--input-sequences', 100,
        '--refinement-rounds', 5, '--outer-rounds', 5, '--search-steps', 16,
        '--directions', 20, '--seed-batch-size', 4, '--samples-per-seed', 4,
        '--final-repeats', 5, '--truth-budget', 1000, '--train-epochs', 1,
        '--train-batch-size', 8, '--dimension', 64, '--prompt-length', 8,
        '--max-new-tokens', 160, '--seed', 0, '--device', 'cuda']


def test_four_method_counts_and_notebook_independence():
    from tools.build_colab_four_bundle import notebook
    p = four.experiment_plan(config())
    assert p['methods'] == ['fixed', 'diagonal', 'diagonal_vr', 'cma']
    assert p['inner_calls_per_refinement'] == 320
    assert p['total_search_stages'] == 100 and p['total_training_stages'] == 16
    assert p['total_generated_sequence_records'] == 792000 and p['total_truth_cap'] == 20000
    cells = [''.join(c['source']) for c in notebook()['cells'] if c['cell_type'] == 'code']
    for source in cells:
        compile(source, 'four_colab', 'exec')
    assert [s for s in cells if s.startswith('run_experiment(')] == [
        f"run_experiment('{m}', GROUP, COMMON, download=files.download)\n" for m in four.METHODS]
    assert not any('drive.mount' in s or '/root/autodl' in s for s in cells)
    common_cell = next(s for s in cells if 'COMMON =' in s)
    scope = dict(Path=Path, DATA=Path('data'), MODEL=Path('model'))
    # Extract and execute only the literal COMMON assignment, without creating /content.
    literal = common_cell[common_cell.index('COMMON ='):common_cell.index('planned =')]
    exec(literal, scope)
    assert scope['COMMON'] == config()


@pytest.mark.parametrize('method', four.METHODS)
def test_each_module_runs_only_itself_backs_up_identity_and_exposes_rounds(tmp_path, method):
    group = tmp_path / 'study'
    identity = dict(format='test', hardware='L4', params='same')
    commands, downloads = [], []
    def execute(command, log, label, process_group):
        assert process_group
        commands.append(command)
        assert command[command.index('--methods') + 1] == method
        assert command[command.index('--directions') + 1] == '20'
        assert command[command.index('--search-steps') + 1] == '16'
        root = group / method
        completed = list((root / method).glob('outer_*/round_summary.json'))
        if len(completed) == 5:
            return
        outer = len(completed) + 1
        assert command[command.index('--max-stages') + 1] == ('5' if outer == 1 else '6')
        write_json(root / 'manifest.json', {})
        rd = root / method / f'outer_{outer:02d}'
        for depth in range(1, 6):
            write_json(rd / f'refine_{depth:02d}/finished.json', {})
        if outer > 1:
            write_json(rd / 'train/finished.json', {})
        write_json(rd / 'round_summary.json', {})
        write_json(root / 'progress.json', dict(stage=f'outer {outer}/5 complete'))
    def download(path):
        downloads.append(path)
        with zipfile.ZipFile(path) as z:
            assert json.loads(z.read('method/study_identity.json')) == identity
    with patch.object(four, 'fingerprint', return_value=identity), \
         patch('tools.colab_workflow.run_live', side_effect=execute), \
         patch('tools.colab_workflow.collect_results') as collect:
        rows = four.run_experiment(method, group, config(), download=download)
        assert len(commands) == len(downloads) == 5
        assert collect.call_args.kwargs['methods'] == four.METHODS
        own = next(r for r in rows if r['method'] == method)
        assert own['outer'] == '5/5' and own['searches'] == '25/25' and own['training'] == '4/4'
        assert all(r['outer'] == '0/5' for r in rows if r['method'] != method)
        four.run_experiment(method, group, config(), download=download)
        assert len(commands) == 6 and len(downloads) == 5  # validation only; no repeated work
        restored = tmp_path / 'restored'
        assert four.restore_method(downloads[-1], restored) == method
        assert four.check_study(restored, config()) == identity


def test_environment_mismatch_rejected_before_any_search(tmp_path):
    old = dict(hardware='T4', params='same')
    current = dict(hardware='L4', params='same')
    write_json(tmp_path / 'fixed/study_identity.json', old)
    write_json(tmp_path / 'fixed/manifest.json', {})
    with patch.object(four, 'fingerprint', return_value=current), \
         patch.object(four, 'run_colab_method') as run:
        with pytest.raises(ValueError, match='Search has not started'):
            four.run_experiment('diagonal', tmp_path, config())
        run.assert_not_called()


def test_interruption_archive_includes_identity(tmp_path):
    identity = dict(hardware='L4', params='same')
    downloads = []
    def interrupt(command, *args, **kwargs):
        write_json(tmp_path / 'fixed/manifest.json', {})
        write_json(tmp_path / 'fixed/fixed/outer_01/refine_01/partial.json', {})
        raise KeyboardInterrupt
    with patch.object(four, 'fingerprint', return_value=identity), \
         patch('tools.colab_workflow.run_live', side_effect=interrupt):
        with pytest.raises(KeyboardInterrupt):
            four.run_experiment('fixed', tmp_path, config(), download=downloads.append)
    assert len(downloads) == 1
    with zipfile.ZipFile(downloads[0]) as z:
        assert json.loads(z.read('method/study_identity.json')) == identity
        assert 'method/fixed/outer_01/refine_01/partial.json' in z.namelist()
