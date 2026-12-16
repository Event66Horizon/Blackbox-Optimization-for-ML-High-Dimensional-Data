"""AutoDL notebook controls: detached worker, one GPU job, four separate roots."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

METHODS = ('fixed', 'diagonal', 'cem', 'cma')
SUPPORTED_METHODS = (*METHODS, 'diagonal_vr')
MAIN_METHODS = ('fixed', 'diagonal_vr', 'cma')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def process_token(pid):
    try:
        # Field 22: start time; PID reuse must not be mistaken for our worker.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if stat[0] == 'Z' else stat[19]
    except (OSError, IndexError):
        return None


def alive(state):
    return bool(state.get('token')) and process_token(state['pid']) == state['token']


def run_method(method, group, common):
    """Start/resume ONE method and follow its log; stopping the view keeps it running."""
    if sys.platform != 'linux':
        raise RuntimeError('This background launcher is for AutoDL Linux; use the workflow CLI elsewhere.')
    if method not in METHODS:
        raise ValueError(method)
    group = Path(group).resolve()
    group.mkdir(parents=True, exist_ok=True)
    command = ['workflow', *map(str, common), '--methods', method, '--output', str(group / method)]
    state_path, log_path = group / f'{method}.process.json', group / f'{method}.log'
    active = [read(p) for p in group.glob('*.process.json') if alive(read(p))]
    for state in active:
        if state['method'] != method:
            raise RuntimeError(f"{state['method']} is still running. Wait for it before starting {method}.")
        if state['command'] != command:
            raise RuntimeError('A job with different arguments is already running. Do not change its configuration.')
    offset = max(0, log_path.stat().st_size - 16000) if log_path.exists() else 0
    process = None
    if not active:
        with log_path.open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--worker', '--group', str(group), '--method', method, '--', *command],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8'))
        print(f'{method} started in the background. PID={process.pid}, log: {log_path}', flush=True)
    else:
        print(f'{method} is running. Reconnecting to the log.', flush=True)
    print('Stopping this cell stops log monitoring only. Keep the server running and do not start another method.', flush=True)
    try:
        with log_path.open('rb') as log:
            log.seek(offset)
            while True:
                chunk = log.read()
                if chunk:
                    print(chunk.decode('utf-8', errors='replace'), end='', flush=True)
                running = process.poll() is None if process else alive(read(state_path))
                if not running:
                    print(log.read().decode('utf-8', errors='replace'), end='', flush=True)
                    break
                time.sleep(1)
    except KeyboardInterrupt:
        print('\nLog monitoring stopped. The process is still running. Rerun this cell to reconnect.', flush=True)
        return
    state = read(state_path) if state_path.exists() else {}
    if (process and process.returncode != 0) or state.get('exit_code') != 0:
        raise RuntimeError(f'Run failed. See log: {log_path}')
    results = group / method / 'results.json'
    print(f"{method} command finished. All rounds complete: {read(results)['complete'] if results.exists() else False}", flush=True)


def comparable_manifest(manifest):
    result = dict(manifest)
    result.pop('plan', None)  # Contains the selected method name and derived counts.
    result['parameters'] = {k: v for k, v in manifest['parameters'].items() if k != 'methods'}
    return result


def collect_results(group, methods=METHODS):
    """Validate initial state/config/environment before combining independent runs."""
    group = Path(group)
    reference, rounds, finals, progress = None, [], [], {}
    if not methods or len(set(methods)) != len(methods) or any(m not in SUPPORTED_METHODS for m in methods):
        raise ValueError('Choose distinct supported methods for comparison')
    for method in methods:
        root = group / method
        if not (root / 'manifest.json').exists():
            progress[method] = 'not started'
            continue
        manifest = read(root / 'manifest.json')
        if manifest['parameters']['methods'] != [method]:
            raise ValueError(f'Unexpected methods in {root}')
        comparable = comparable_manifest(manifest)
        if reference is not None and comparable != reference:
            raise ValueError(f'Cannot compare {method}: initial model/data, budget, code or environment differs')
        reference = comparable
        if not (root / 'results.json').exists():
            progress[method] = 'no completed outer round yet'
            continue
        results = read(root / 'results.json')
        progress[method] = 'complete' if results['complete'] else 'incomplete'
        rounds.extend(results['rounds'])
        finals.extend(r for r in results['rounds'] if r['outer_round'] == manifest['parameters']['outer_rounds'])
    for filename, rows in [('comparison.csv', finals), ('all_rounds.csv', rounds)]:
        with (group / filename).open('w', newline='', encoding='utf-8-sig') as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    save(group / 'comparison.json', dict(progress=progress, final_results=finals,
        complete=all(v == 'complete' for v in progress.values()),
        note='Single run per method; no estimate of optimizer random-seed variability.'))
    return progress, finals


def worker():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--group', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    # OS lock closes the double-click race and releases even after a crash.
    with (args.group / '.gpu.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another method is running in this experiment group.')
        state = dict(method=args.method, pid=os.getpid(), token=process_token(os.getpid()),
                     command=command, started_unix=time.time(), exit_code=None)
        path = args.group / f'{args.method}.process.json'
        save(path, state)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        sys.argv = ['bbo_baseline', *command]
        try:
            from bbo_baseline.__main__ import main
            main()
        except BaseException:
            state['exit_code'] = 1
            raise
        else:
            state['exit_code'] = 0
        finally:
            state['ended_unix'] = time.time()
            save(path, state)


if __name__ == '__main__':
    worker()
