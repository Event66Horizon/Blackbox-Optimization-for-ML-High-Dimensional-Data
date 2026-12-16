import json
from unittest.mock import patch
import zipfile
import pytest
from bbo_baseline.io import write_json
from tools import colab_outer_round as single
from tools import colab_four_methods as four
from test_bbo_colab_four import config


@pytest.mark.parametrize('method', four.METHODS)
def test_one_round_only_repeat_skip_restore_and_next(tmp_path, method):
    identity = {'hardware': 'test'}
    calls, downloads = [], []
    def execute(command, *args, **kwargs):
        p = json.loads(command[-1])
        calls.append(p)
        root = tmp_path / method
        outer = 1 + len(list((root / method).glob('outer_*/round_summary.json')))
        assert p['max_stages'] == (5 if outer == 1 else 6)
        write_json(root / 'manifest.json', {})
        write_json(root / method / f'outer_{outer:02d}/round_summary.json', {})
    with patch.object(four, 'fingerprint', return_value=identity), \
         patch.object(single, 'run_live', side_effect=execute), \
         patch.object(single, 'collect_results'):
        single.run_outer_round(method, 1, tmp_path, config(), downloads.append)
        assert len(calls) == 1
        single.run_outer_round(method, 1, tmp_path, config(), downloads.append)
        assert len(calls) == 1
        with pytest.raises(ValueError, match='Complete or restore'):
            single.run_outer_round(method, 3, tmp_path, config())
        assert len(calls) == 1
        single.run_outer_round(method, 2, tmp_path, config(), downloads.append)
        assert len(calls) == 2
        assert downloads[0] != downloads[-1]
        with zipfile.ZipFile(downloads[-1]) as z:
            assert z.testzip() is None
            assert json.loads(z.read('method/study_identity.json')) == identity
        restored = tmp_path / 'restored'
        four.restore_method(downloads[-1], restored)
        assert four.check_study(restored, config()) == identity


def test_only_evaluation_remaining_uses_zero_stage_limit(tmp_path):
    root = tmp_path / 'fixed'
    write_json(root / 'manifest.json', {})
    write_json(root / 'study_identity.json', {'hardware': 'test'})
    for i in range(1, 6):
        write_json(root / f'fixed/outer_01/refine_{i:02d}/finished.json', {})
    def execute(command, *args, **kwargs):
        assert json.loads(command[-1])['max_stages'] == 0
        write_json(root / 'fixed/outer_01/round_summary.json', {})
    with patch.object(four, 'fingerprint', return_value={'hardware': 'test'}), \
         patch.object(single, 'run_live', side_effect=execute), \
         patch.object(single, 'collect_results'):
        single.run_outer_round('fixed', 1, tmp_path, config())


def test_interrupt_saves_partial_archive(tmp_path):
    def execute(*args, **kwargs):
        write_json(tmp_path / 'fixed/manifest.json', {})
        write_json(tmp_path / 'fixed/fixed/outer_01/refine_01/finished.json', {})
        raise KeyboardInterrupt
    downloads = []
    with patch.object(four, 'fingerprint', return_value={'hardware': 'test'}), \
         patch.object(single, 'run_live', side_effect=execute):
        with pytest.raises(KeyboardInterrupt):
            single.run_outer_round('fixed', 1, tmp_path, config(), downloads.append)
    assert len(downloads) == 1 and 'partial' in downloads[0]
    with zipfile.ZipFile(downloads[0]) as z:
        assert 'method/study_identity.json' in z.namelist()


def test_worker_keeps_original_manifest_parameters_and_zero_budget():
    with patch('bbo_baseline.workflow.workflow') as workflow:
        single.worker(dict(common=config(), method='diagonal_vr', output='run', max_stages=0))
    args = workflow.call_args.args[0]
    assert args.outer_rounds == 5 and args.directions == 20 and args.search_steps == 16
    assert args.max_stages == 0 and args.methods == ['diagonal_vr']


def test_twenty_separate_notebook_cells():
    from tools.build_colab_rounds_bundle import notebook
    sources = [''.join(c['source']) for c in notebook()['cells'] if c['cell_type'] == 'code']
    for source in sources:
        compile(source, 'rounds_notebook', 'exec')
    assert [s for s in sources if s.startswith('run_outer_round(')] == [
        f"run_outer_round('{m}', {i}, GROUP, COMMON, download=files.download)\n"
        for m in four.METHODS for i in range(1, 6)]
    assert not any(s.startswith('run_experiment(') for s in sources)
