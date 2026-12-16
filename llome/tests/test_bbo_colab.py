import json
from pathlib import Path
from unittest.mock import patch
import zipfile
import pytest
from bbo_baseline.io import write_json
from tools.colab_workflow import backup_method, restore_method, next_batch, run_colab_method


@pytest.mark.parametrize('method', ['fixed', 'diagonal_vr'])
def test_resume_backup_preserves_models_and_stages_without_overwriting(tmp_path, method):
    group = tmp_path / 'original'
    root = group / method
    write_json(root / 'manifest.json', {'configuration': 'original'})
    model = root / 'fixed/outer_02/train/attempt_001/model.safetensors'
    model.parent.mkdir(parents=True)
    model.write_bytes(b'checkpoint data')
    write_json(model.parent.parent / 'finished.json', dict(attempt='attempt_001'))
    archive = backup_method(group, method)
    assert archive.is_file()
    restored = tmp_path / 'restored'
    assert restore_method(archive, restored) == method
    assert (restored / method / model.relative_to(root)).read_bytes() == b'checkpoint data'
    assert json.loads((restored / method / 'manifest.json').read_text()) == {'configuration': 'original'}
    with pytest.raises(FileExistsError):
        restore_method(archive, restored)


def test_restore_rejects_path_traversal_before_writing(tmp_path):
    archive = tmp_path / 'bad.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('resume.json', json.dumps(dict(format='llome-colab-workflow-v1', method='fixed')))
        z.writestr('method/manifest.json', '{}')
        z.writestr('method/../../escape.txt', 'bad')
    group = tmp_path / 'out'
    with pytest.raises(ValueError, match='Unsafe'):
        restore_method(archive, group)
    assert not group.exists()


def test_outer_batch_skips_completed_training_and_search(tmp_path):
    assert next_batch(tmp_path, 'fixed', 2, 5) == (1, 5)
    rd = tmp_path / 'fixed/fixed/outer_01'
    write_json(rd / 'refine_01/finished.json', {})
    assert next_batch(tmp_path, 'fixed', 2, 5) == (1, 4)
    write_json(rd / 'round_summary.json', {})
    assert next_batch(tmp_path, 'fixed', 2, 5) == (2, 6)
    second = tmp_path / 'fixed/fixed/outer_02'
    write_json(second / 'train/finished.json', {})
    assert next_batch(tmp_path, 'fixed', 2, 5) == (2, 5)
    write_json(second / 'round_summary.json', {})
    assert next_batch(tmp_path, 'fixed', 2, 5) is None


def test_colab_runs_only_requested_method_and_downloads_each_outer(tmp_path):
    group = tmp_path / 'group'
    commands, downloads = [], []
    def execute(command, log, label, process_group):
        assert process_group
        assert command[command.index('--methods') + 1] == 'cem'
        commands.append(command)
        root = group / 'cem'
        outer = len(commands)
        write_json(root / 'manifest.json', {})
        write_json(root / f'cem/outer_{outer:02d}/round_summary.json', {})
    with patch('tools.colab_workflow.run_live', side_effect=execute), \
         patch('tools.colab_workflow.collect_results') as aggregate:
        run_colab_method('cem', group, ['--outer-rounds', 2, '--refinement-rounds', 5], download=downloads.append)
        assert aggregate.call_count == 1
    assert len(commands) == len(downloads) == 2
    assert [c[c.index('--max-stages') + 1] for c in commands] == ['5', '6']
    assert all(Path(p).is_file() for p in downloads)
    assert not (group / 'fixed').exists()


def test_interruption_attempts_backup_and_does_not_start_another_method(tmp_path):
    group = tmp_path / 'group'
    write_json(group / 'diagonal/manifest.json', {})
    downloads = []
    with patch('tools.colab_workflow.run_live', side_effect=KeyboardInterrupt), \
         patch('tools.colab_workflow.collect_results') as aggregate:
        with pytest.raises(KeyboardInterrupt):
            run_colab_method('diagonal', group, ['--outer-rounds', 5, '--refinement-rounds', 5], download=downloads.append)
        aggregate.assert_not_called()
    assert len(downloads) == 1 and Path(downloads[0]).exists()


def test_colab_notebook_three_main_cells_and_no_drive_or_autodl_path():
    from tools.build_colab_workflow_bundle import notebook
    cells = [''.join(c['source']) for c in notebook()['cells'] if c['cell_type'] == 'code']
    for source in cells:
        compile(source, 'colab_notebook', 'exec')
    algorithms = [s for s in cells if s.startswith('run_colab_method(')]
    assert algorithms == [f"run_colab_method('{m}', GROUP, COMMON, download=files.download, comparison_methods=MAIN_METHODS)\n"
                          for m in ['fixed', 'diagonal_vr', 'cma']]
    assert not any('drive.mount' in s or '/root/autodl' in s or 'run_method(' in s for s in cells)
