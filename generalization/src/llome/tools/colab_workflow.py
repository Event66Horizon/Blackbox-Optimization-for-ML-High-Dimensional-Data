"""Foreground Colab execution and complete, per-method checkpoint backups."""
import json
from pathlib import Path
import shutil
import sys
import zipfile
from bbo_baseline.live import run_live
from tools.run_method import METHODS, SUPPORTED_METHODS, MAIN_METHODS, read, collect_results


def backup_method(group, method, destination=None):
    if method not in SUPPORTED_METHODS:
        raise ValueError(method)
    group = Path(group).resolve()
    root = group / method
    if not (root / 'manifest.json').exists():
        return None
    destination = Path(destination or group.parent / f'llome_workflow_{method}_resume.zip')
    if destination.resolve().is_relative_to(root):
        raise ValueError('Backup archive must be outside the method directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr('resume.json', json.dumps(dict(format='llome-colab-workflow-v1', method=method,
            includes='All method stages and new checkpoints; original SFT model is supplied separately.')))
        for path in sorted(root.rglob('*')):
            if path.is_file():
                z.write(path, 'method/' + path.relative_to(root).as_posix())
    temporary.replace(destination)
    return destination


def restore_method(archive, group):
    """Restore a method into an empty destination; never replace a live experiment."""
    group = Path(group).resolve()
    with zipfile.ZipFile(archive) as z:
        metadata = json.loads(z.read('resume.json'))
        if metadata.get('format') != 'llome-colab-workflow-v1' or metadata.get('method') not in SUPPORTED_METHODS:
            raise ValueError('Not a Colab workflow resume archive')
        method = metadata['method']
        root = group / method
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f'{method} already has local progress. Continue it directly; do not restore over it.')
        if 'method/manifest.json' not in z.namelist():
            raise ValueError('Archive has no experiment manifest')
        members, targets = [], set()
        for member in z.infolist():
            if member.filename == 'resume.json' or member.is_dir():
                continue
            if not member.filename.startswith('method/'):
                raise ValueError('Unexpected archive entry')
            target = (root / member.filename[len('method/'):]).resolve()
            if not target.is_relative_to(root) or target == root or target in targets:
                raise ValueError('Unsafe or duplicate ZIP path')
            targets.add(target)
            members.append((member, target))
        if z.testzip() is not None:
            raise ValueError('Corrupt backup archive')
        for member, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    return method


def next_batch(group, method, outer_rounds, refinement_rounds):
    root = Path(group) / method / method
    for outer in range(1, outer_rounds + 1):
        rd = root / f'outer_{outer:02d}'
        if (rd / 'round_summary.json').exists():
            continue
        remaining = sum(not (rd / f'refine_{d:02d}' / 'finished.json').exists()
                        for d in range(1, refinement_rounds + 1))
        if outer > 1 and not (rd / 'train' / 'finished.json').exists():
            remaining += 1
        return outer, max(1, remaining)
    return None


def run_colab_method(method, group, common, download=None, comparison_methods=METHODS, before_backup=None,
                     backup_prefix=None):
    """Run just this method, checkpoint/download after each outer batch, with live output."""
    if method not in SUPPORTED_METHODS or method not in comparison_methods:
        raise ValueError(method)
    group = Path(group).resolve()
    group.mkdir(parents=True, exist_ok=True)
    common = list(map(str, common))
    outer_rounds = int(common[common.index('--outer-rounds') + 1])
    refinement_rounds = int(common[common.index('--refinement-rounds') + 1])
    command = [sys.executable, '-u', '-m', 'bbo_baseline', 'workflow', *common,
               '--methods', method, '--output', str(group / method)]
    def backup():
        if before_backup:
            before_backup()
        destination = group.parent / f'{backup_prefix}_{method}_resume.zip' if backup_prefix else None
        archive = backup_method(group, method, destination=destination)
        if archive:
            print(f'Checkpoint: {archive} ({archive.stat().st_size / 1024**2:.1f} MB)', flush=True)
            if download:
                try:
                    download(str(archive))
                    print('Download requested. Verify that the file was saved locally.', flush=True)
                except Exception as exc:
                    print(f'Automatic download failed: {exc}. Download the ZIP from the Files panel.', flush=True)
    try:
        while True:
            batch = next_batch(group, method, outer_rounds, refinement_rounds)
            if batch is None:
                # Still run manifest validation; cannot silently accept a changed configuration.
                run_live(command + ['--max-stages', '1'], group / f'{method}.log', method,
                         process_group=True)
                break
            outer, stages = batch
            print(f'\n===== {method}: outer round {outer}/{outer_rounds} =====', flush=True)
            run_live(command + ['--max-stages', str(stages)], group / f'{method}.log', method,
                     process_group=True)
            backup()
            if next_batch(group, method, outer_rounds, refinement_rounds) is None:
                break
    except BaseException:
        print('Run stopped. Saving completed stages. Run the same cell to resume.', flush=True)
        backup()
        raise
    collect_results(group, methods=comparison_methods)
    print(f'{method} complete. Other methods must be started manually.', flush=True)
