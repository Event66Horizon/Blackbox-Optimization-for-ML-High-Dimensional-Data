import sys, json, zipfile, subprocess, time
from pathlib import Path
from google.colab import files
from tools.colab_four_methods import check_study, collect_results
from tools.colab_workflow import backup_method
from bbo_baseline.live import run_live
from bbo_baseline.suite import atomic_json

def vr_part(outer, stop_at=0):
    """0 exports existing progress, 2 stops after refinement two, and 5 completes the round."""
    assert outer in (4, 5) and stop_at in (0, 2, 5)
    busy = subprocess.run(['pgrep', '-af', r' -m (bbo_baseline|tools\.colab_outer_round)( |$)'],
                          capture_output=True, text=True)
    if busy.returncode != 1:
        raise RuntimeError('Experiment running or process status unavailable. Do not start a duplicate. ' + busy.stdout + busy.stderr)
    m = 'diagonal_vr'
    group = Path(GROUP).resolve()
    root = group / m
    rd = root / m / f'outer_{outer:02d}'
    def done(i):
        return (root / m / f'outer_{i:02d}/round_summary.json').is_file()
    if not all(done(i) for i in range(1, outer)):
        raise RuntimeError('Previous round missing. Restore the latest complete cumulative checkpoint.')
    identity = check_study(group, COMMON)
    cfg = identity['parameters']
    assert identity['methods'] == [m] and str(cfg['vr_kl_limit']) == '0'
    assert int(cfg['refinement_rounds']) == int(cfg['outer_rounds']) == 5
    def progress():
        flags = [(rd / f'refine_{i:02d}/finished.json').is_file() for i in range(1, 6)]
        if flags != sorted(flags, reverse=True):
            raise RuntimeError('Nonconsecutive refinement records. Check the archive.')
        return sum(flags)
    n = progress()
    trained = (rd / 'train/finished.json').is_file()
    print(f'Outer round {outer}/5, training complete: {trained}, completed refinements: {n}/5')
    if not done(outer) and stop_at == 5 and n < 2:
        raise RuntimeError('Run the first half of this round and save the ZIP before continuing.')
    if not done(outer) and (stop_at > n or stop_at == 5):
        payload = dict(common=list(map(str, COMMON)), method=m, output=str(root),
                       max_stages=int(not trained) + stop_at - n)
        run_live([sys.executable, '-u', '-m', 'tools.colab_outer_round',
                  '--worker', json.dumps(payload)], group / f'{m}.log',
                 f'{m} outer {outer}/5', process_group=True)
        if progress() < stop_at or (stop_at == 5 and not done(outer)):
            raise RuntimeError('Expected stopping point not reached. Check the log.')
    if not (root / 'manifest.json').is_file():
        raise RuntimeError('Experiment records not found.')
    atomic_json(root / 'study_identity.json', identity)
    if done(outer):
        collect_results(group, methods=(m,))
    tag = 'complete' if done(outer) else f'partial_r{progress():02d}'
    path = group.parent / f'llome_vr_off_{m}_outer{outer:02d}_{tag}_{time.time_ns()}_resume.zip'
    backup_method(group, m, path)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or json.loads(z.read('method/study_identity.json')) != identity:
            raise RuntimeError('ZIP verification failed. Keep the runtime open.')
    print(f'Runtime archive verified, {path.stat().st_size / 2**20:.1f} MiB', path)
    print('Cell finished. Confirm the ZIP was saved locally before starting the next cell.')
    files.download(str(path))

print('Ready. Call vr_part(4, 0) to export, vr_part(4, 2) for the first half and vr_part(4, 5) for the second half. For round 5, change the first argument to 5.')
