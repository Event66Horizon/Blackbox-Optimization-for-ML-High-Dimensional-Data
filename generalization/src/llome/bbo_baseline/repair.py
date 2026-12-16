"""Re-evaluate an existing result archive without training, search, or torch.

Original files are preserved. The corrected ZIP keeps old truth outputs under
superseded_truth/ and records the provenance of all replacement outputs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile
from .evaluate import evaluate
from .io import read_jsonl, write_json
from .oracle import seal_state, FrozenEhrlich, validate_history


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def repair(archive, state_path, output):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    state = seal_state(json.loads(Path(state_path).read_text(encoding='utf-8')))
    oracle = FrozenEhrlich(state)
    data_prefix, run_prefix = 'outputs/bbo_data/', 'outputs/fixed_gaussian_s0/'
    data, run = output / data_prefix, output / run_prefix
    arms = ('no_prompt', 'initial', 'final')
    replacements = {}
    def place(name, content):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    with zipfile.ZipFile(archive) as source:
        for name in ('task.json', 'labeled.jsonl', 'data_summary.json'):
            place(data_prefix + name, source.read(data_prefix + name))
        task = json.loads((data / 'task.json').read_text(encoding='utf-8'))
        if task != oracle.config:
            raise ValueError('Snapshot belongs to a different task')
        initial = read_jsonl(data / 'labeled.jsonl')
        validation = validate_history(oracle, initial)
        write_json(data / 'oracle_state.json', state)
        replacements[data_prefix + 'oracle_state.json'] = data / 'oracle_state.json'
        for name in ('config.json', 'search_summary.json'):
            place(run_prefix + name, source.read(run_prefix + name))
        summaries, corrections = {}, {}
        for arm in arms:
            name = f'{arm}_candidates.jsonl'
            place(run_prefix + name, source.read(run_prefix + name))
            old_summary = json.loads(source.read(run_prefix + f'{arm}_truth_summary.json'))
            old_rows = [json.loads(x) for x in source.read(run_prefix + f'{arm}_truth.jsonl').decode().splitlines() if x.strip()]
            summaries[arm] = evaluate(SimpleNamespace(data=str(data), run=str(run), output=None,
                                                      arm=arm, budget=old_summary['requested_budget']))
            new_rows = read_jsonl(run / f'{arm}_truth.jsonl')
            # Re-evaluation must not change which candidates are measured or their order.
            strip_truth = lambda r: {k: v for k, v in r.items() if k not in ('true_score', 'feasible')}
            if [strip_truth(r) for r in old_rows] != [strip_truth(r) for r in new_rows]:
                raise ValueError(f'{arm}: candidate selection changed; refusing to publish a correction')
            corrections[arm] = dict(selected_candidates_unchanged=True, evaluated=len(new_rows),
                changed_scores=sum(a['true_score'] != b['true_score'] for a, b in zip(old_rows, new_rows)),
                archived_best_new_score=old_summary['best_new_score'], corrected_best_new_score=summaries[arm]['best_new_score'])
            for suffix in ('truth.jsonl', 'truth_summary.json'):
                name = f'{arm}_{suffix}'
                replacements[run_prefix + name] = run / name
        manifest = dict(schema_version=1, source_archive=archive.name, source_sha256=file_hash(archive),
            oracle_state_id=oracle.state_id, initial_validation=validation, corrections=corrections,
            trained_again=False, searched_again=False, raw_candidates_unchanged=True,
            original_truth_location=run_prefix + 'superseded_truth/',
            experimental_candidate_evaluations=sum(s['new_oracle_calls'] for s in summaries.values()),
            repair_label_recomputations=len(initial) + sum(s['validation_recomputations'] for s in summaries.values()),
            repair_candidate_recomputations=sum(s['new_oracle_calls'] for s in summaries.values()),
            note='Restored concrete function verified against all initial labels. Exact cause of archived cross-environment discrepancy has not been established. No additional candidates selected.')
        write_json(output / 'correction_manifest.json', manifest)
        replacements['correction_manifest.json'] = output / 'correction_manifest.json'
        with (output / 'baseline_results.csv').open('w', encoding='utf-8-sig', newline='') as f:
            fields = ['arm', 'new_oracle_calls', 'feasible_count', 'feasibility_rate', 'best_new_score',
                      'best_initial_score', 'best_after_evaluation', 'improvement_over_initial']
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for arm in arms:
                writer.writerow({k: summaries[arm][k] for k in fields})
        replacements['baseline_results.csv'] = output / 'baseline_results.csv'
        corrected_archive = output / 'llome_bbo_results_corrected.zip'
        with zipfile.ZipFile(corrected_archive, 'w', zipfile.ZIP_DEFLATED) as target:
            for entry in source.infolist():
                if entry.is_dir():
                    continue
                name = entry.filename
                if name in replacements:
                    if name.startswith(run_prefix) and '_truth' in name:
                        name = run_prefix + 'superseded_truth/' + Path(name).name
                    else:
                        continue
                with source.open(entry) as src, target.open(name, 'w') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            for name, path in replacements.items():
                target.write(path, name)
        # Verify that all unchanged members, including weights and candidates,
        # are byte-identical; compare in chunks so model size does not set RAM use.
        with zipfile.ZipFile(corrected_archive) as target:
            for entry in source.infolist():
                if entry.is_dir() or entry.filename in replacements:
                    continue
                with source.open(entry) as a, target.open(entry.filename) as b:
                    while True:
                        left, right = a.read(1024 * 1024), b.read(1024 * 1024)
                        if left != right:
                            raise AssertionError(f'Unexpected change to {entry.filename}')
                        if not left:
                            break
        print(f'Corrected archive: {corrected_archive}', flush=True)
        return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    repair(args.archive, args.state, args.output)
