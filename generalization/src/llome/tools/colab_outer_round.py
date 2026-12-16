"""Run one outer round without changing the v3 scientific code or identities."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from tools.colab_four_methods import (METHODS, LABELS, check_study, options,
                                     show_progress, collect_results)
from tools.colab_workflow import backup_method
from bbo_baseline.live import run_live
from bbo_baseline.suite import atomic_json


def run_outer_round(method, outer, group, common, download=None):
    if method not in METHODS:
        raise ValueError(method)
    opts = options(common)
    total = int(opts['outer_rounds'])
    if type(outer) is not int or not 1 <= outer <= total:
        raise ValueError('Outer round out of range')
    group = Path(group).resolve()
    root = group / method
    rd = root / method / f'outer_{outer:02d}'
    for previous in range(1, outer):
        if not (root / method / f'outer_{previous:02d}/round_summary.json').exists():
            raise ValueError(f'Complete or restore {method} round {previous} first. This cell does not run missing rounds.')
    identity = check_study(group, common)

    def backup():
        if not (root / 'manifest.json').exists():
            return
        atomic_json(root / 'study_identity.json', identity)
        complete = (rd / 'round_summary.json').exists()
        state = 'complete' if complete else 'partial'
        # A later round never overwrites a previous round's download source.
        destination = group.parent / f'ehrlich_s100000000_{method}_outer{outer:02d}_{state}_resume.zip'
        archive = backup_method(group, method, destination)
        print(f'Cumulative checkpoint: {archive} ({archive.stat().st_size / 1024**2:.1f} MB)', flush=True)
        if download:
            try:
                download(str(archive))
            except Exception as exc:
                print(f'Download request failed: {exc}. Download the ZIP from the Files panel.', flush=True)
        print('Verify that the ZIP was saved and opens locally before continuing. A download request does not confirm completion.', flush=True)

    if (rd / 'round_summary.json').exists():
        print(f'{LABELS[method]} round {outer} already complete. Exporting the checkpoint only.', flush=True)
        backup()
        return show_progress(group, common)

    remaining = sum(not (rd / f'refine_{d:02d}/finished.json').exists()
                    for d in range(1, int(opts['refinement_rounds']) + 1))
    if outer > 1 and not (rd / 'train/finished.json').exists():
        remaining += 1
    # max_stages=0 is intentional when only truth evaluation remains.
    # The public CLI rejects zero; the worker calls the unchanged workflow API.
    payload = dict(common=list(map(str, common)), method=method,
                   output=str(root), max_stages=remaining)
    print(f'{LABELS[method]}: running round {outer}/{total} only. Remaining training and search stages: {remaining}.', flush=True)
    try:
        # Keep three refinement stages for the second half of the round.
        batches = [remaining - 3, 3] if remaining > 3 else [remaining]
        for index, count in enumerate(batches):
            payload['max_stages'] = count
            run_live([sys.executable, '-u', '-m', 'tools.colab_outer_round',
                      '--worker', json.dumps(payload)], group / f'{method}.log',
                     f'{method} outer {outer}/{total}', process_group=True)
            if index + 1 < len(batches):
                backup()
        if not (rd / 'round_summary.json').exists():
            raise RuntimeError('Completion record missing. Check the log and retry this cell.')
    except BaseException:
        backup()
        raise
    backup()
    collect_results(group, methods=METHODS)
    print(f'Round {outer}/{total} complete. Start the next round manually.', flush=True)
    return show_progress(group, common)


def worker(payload):
    from bbo_baseline.workflow import workflow
    values = options(payload['common'])
    values = {k: v if k in ('data', 'model', 'device') else int(v) for k, v in values.items()}
    workflow(SimpleNamespace(**values, methods=[payload['method']], output=payload['output'],
                             max_stages=payload['max_stages'], plan_only=False, command='workflow'))


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use run_outer_round from the notebook')
    worker(json.loads(sys.argv[2]))
