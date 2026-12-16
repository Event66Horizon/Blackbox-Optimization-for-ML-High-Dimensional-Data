"""Read-only audit of a result ZIP against its initial labels; writes separate outputs.

Run with the environment that generated the initial data. This audit does not
train, search, replace results, or use new labels to select candidates.
"""
import argparse
from collections import Counter
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile
import torch
from holo.test_functions.closed_form import Ehrlich


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def audit(archive, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose a new audit directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name))
        def rows(name):
            return [json.loads(x) for x in z.read(name).decode('utf-8').splitlines() if x.strip()]
        base = 'outputs/fixed_gaussian_s0/'
        config = read(base + 'config.json')
        task = read('outputs/bbo_data/task.json')
        initial = rows('outputs/bbo_data/labeled.jsonl')
        known = {tuple(r['particle']): r['score'] for r in initial}
        with contextlib.redirect_stdout(io.StringIO()):
            oracle = Ehrlich(**task, negate=False)

        @torch.no_grad()
        def score(records):
            if not records:
                return []
            values = oracle(torch.tensor([r['particle'] for r in records], dtype=torch.float32)).reshape(-1).tolist()
            return [v if math.isfinite(v) else None for v in values]

        def mismatch(a, b):
            return (a is None) != (b is None) or (a is not None and b is not None and abs(a - b) > 1e-7)

        baseline_scores = score(initial)
        baseline_mismatches = sum(mismatch(r['score'], v) for r, v in zip(initial, baseline_scores))
        if baseline_mismatches:
            raise RuntimeError(f'Reference oracle disagrees with {baseline_mismatches} initial labels. Do not interpret truth results.')
        # Freeze the actual function, not just the random seed, for subsequent diagnosis.
        state = dict(task=task, reference_torch=torch.__version__,
                     initial_dist=oracle.initial_dist.tolist(), transition_matrix=oracle.transition_matrix.tolist(),
                     motifs=[t.tolist() for t in oracle.motifs], spacings=[t.tolist() for t in oracle.spacings])
        write_json(output / 'reference_oracle_state.json', state)
        best_initial = max(v for v in baseline_scores if v is not None)
        result = dict(archive=str(Path(archive).resolve()), reference_torch=torch.__version__,
                      reference_python=sys.version, search_torch=config['torch_version'],
                      initial_labels_checked=len(initial), initial_label_mismatches=baseline_mismatches,
                      initial_best=best_initial, arms={},
                      note='Reference rescoring validates the initial dataset first. Original ZIP is unchanged. Audit queries are separate from experimental budgets.')
        for arm in ('no_prompt', 'initial', 'final'):
            candidates = rows(base + arm + '_candidates.jsonl')
            selected = rows(base + arm + '_truth.jsonl')
            scores = score(selected)
            corrected = [dict(r, archived_true_score=r['true_score'],
                              reference_true_score=s, reference_feasible=s is not None)
                         for r, s in zip(selected, scores)]
            write_json(output / f'{arm}_reference_truth.json', corrected)
            valid = [r for r in candidates if r['syntax_valid']]
            unique = {tuple(r['particle']) for r in valid}
            feasible = [s for s in scores if s is not None]
            result['arms'][arm] = dict(
                generated=len(candidates), syntax_valid=len(valid), unique_valid=len(unique),
                novel_unique=len(unique - known.keys()), evaluated=len(selected),
                known_generated=sum(tuple(r['particle']) in known for r in valid),
                exact_input_copies=sum(r['particle'] == r['input_particle'] for r in valid),
                proxy_mean=statistics.mean(r['proxy_score'] for r in candidates),
                valid_only_proxy_mean=statistics.mean(r['proxy_score'] for r in valid) if valid else None,
                archived_truth_mismatches=sum(mismatch(r['true_score'], s) for r, s in zip(selected, scores)),
                reference_feasible=len(feasible), reference_best_new=max(feasible) if feasible else None,
                reference_mean_feasible=statistics.mean(feasible) if feasible else None,
                reference_improved=sum(s > best_initial for s in feasible),
                reference_matched_best=sum(s == best_initial for s in feasible),
                reference_histogram=dict(Counter(str(s) for s in scores)))
        result['search_summary'] = read(base + 'search_summary.json')
        result['training_history'] = read('outputs/sft_s0/training_history.json')
        trace = rows(base + 'trace.jsonl')
        result['trace'] = trace
        result['audit_oracle_evaluations'] = len(initial) + sum(v['evaluated'] for v in result['arms'].values())
        write_json(output / 'audit_summary.json', result)
        with (output / 'arm_comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=['arm'] + [k for k in result['arms']['final'] if k != 'reference_histogram'])
            writer.writeheader()
            for arm, values in result['arms'].items():
                writer.writerow(dict(arm=arm, **{k: v for k, v in values.items() if k != 'reference_histogram'}))
        print(json.dumps({k: v for k, v in result.items() if k not in ('trace', 'search_summary')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    audit(args.archive, args.output)
