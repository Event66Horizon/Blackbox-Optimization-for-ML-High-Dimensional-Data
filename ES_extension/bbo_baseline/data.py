"""Single-machine adapter for upstream's Ehrlich / DiscreteEvolution data."""
import json
from pathlib import Path
import numpy as np
import torch
from .io import write_json, write_jsonl, finite_or_none
from .oracle import task_id, snapshot, FrozenEhrlich, validate_history


def make_oracle(config):
    # Imported only by prepare/evaluate. The search module never calls this.
    from holo.test_functions.closed_form import Ehrlich
    return Ehrlich(**config, negate=False)


def new_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}. Choose a new path.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare(args):
    from holo.optim import DiscreteEvolution
    out = new_directory(args.output)
    config = dict(num_states=args.num_states, dim=args.length,
                  num_motifs=args.motifs, motif_length=args.motif_length,
                  quantization=args.quantization, noise_std=0.0, random_seed=args.task_seed)
    oracle = make_oracle(config)
    oracle_state = snapshot(oracle, config)
    torch.manual_seed(args.seed)
    parameter = torch.nn.Parameter(oracle.initial_solution().float())
    optimizer = DiscreteEvolution([parameter], vocab=list(range(args.num_states)),
                                 mutation_prob=args.mutation_prob,
                                 recombine_prob=0.0882, num_particles=args.population,
                                 survival_quantile=0.1)
    unique = {}
    calls = 0

    def closure(params):
        nonlocal calls
        particles = params[0].detach().clone()
        scores = oracle(particles).reshape(-1)
        calls += len(scores)
        for particle, score in zip(particles.tolist(), scores.tolist()):
            seq = tuple(int(v) for v in particle)
            unique[seq] = dict(particle=list(seq), score=finite_or_none(score))
        return -scores  # Upstream optimizer minimizes; our stored score maximizes.

    for step in range(args.generations):
        loss = optimizer.step(closure)
        print(f"data generation {step + 1}/{args.generations}: best={-float(loss):.4f}, queries={calls}", flush=True)
    rows = list(unique.values())
    oracle_validation = validate_history(FrozenEhrlich(oracle_state), rows)
    finite = [r for r in rows if r['score'] is not None]
    # Exact Hamming neighbors, a small-data replacement for upstream NNDescent.
    pairs = []
    if finite:
        particles = np.asarray([r['particle'] for r in finite])
        scores = np.asarray([r['score'] for r in finite])
        for i, row in enumerate(finite):
            distances = (particles != particles[i]).mean(axis=1)
            better = np.flatnonzero((scores > scores[i]) & (distances <= args.max_distance))
            nearest = better[np.argsort(distances[better], kind='stable')][:args.neighbors]
            for j in nearest:
                pairs.append(dict(input_particle=row['particle'], target_particle=finite[j]['particle'],
                                  input_score=row['score'], target_score=finite[j]['score']))
    # Split by input so a given input's pairs never straddle train/validation.
    inputs = sorted({tuple(r['input_particle']) for r in pairs})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(inputs)
    nvalid = max(1, int(len(inputs) * 0.1)) if len(inputs) > 1 else 0
    heldout = set(inputs[:nvalid])
    train = [r for r in pairs if tuple(r['input_particle']) not in heldout]
    valid = [r for r in pairs if tuple(r['input_particle']) in heldout]
    # Known feasible seeds, selected using INITIAL data only.
    seeds = sorted(finite, key=lambda r: r['score'], reverse=True)[:args.seeds]
    write_json(out / 'task.json', config)
    write_json(out / 'oracle_state.json', oracle_state)
    write_jsonl(out / 'labeled.jsonl', rows)
    write_jsonl(out / 'train_pairs.jsonl', train)
    write_jsonl(out / 'valid_pairs.jsonl', valid)
    write_jsonl(out / 'seeds.jsonl', [dict(particle=r['particle']) for r in seeds])
    summary = dict(task_id=task_id(config), oracle_calls=calls, unique_sequences=len(rows),
                   feasible_sequences=len(finite), train_pairs=len(train), valid_pairs=len(valid),
                   seed_count=len(seeds), best_initial_score=max((r['score'] for r in finite), default=None),
                   arguments=vars(args), oracle_state_id=oracle_state['state_id'], oracle_validation=oracle_validation,
                   validation_note='Inputs disjoint; targets may overlap. Diagnostic split only.')
    write_json(out / 'data_summary.json', summary)
    if not train or not seeds:
        raise RuntimeError('No usable improvement pairs/seeds. Inspect data_summary.json; increase generations/population or try another data seed.')
    print(f"Prepared {len(train)} train pairs, {len(valid)} validation pairs in {out}", flush=True)
