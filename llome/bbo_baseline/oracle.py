"""Frozen, portable Ehrlich scoring for the noise-free holo 0.0.1 benchmark.

Generation still uses the official holo implementation. Evaluation uses the
saved concrete function and exact integer motif matching, without random draws,
PyTorch, CUDA, or a dependency on a particular RNG implementation.
"""
import hashlib
import json
import math
from pathlib import Path

STATE_FIELDS = ('schema_version', 'task', 'initial_dist', 'transition_matrix', 'motifs', 'spacings')


def task_id(config):
    # Keep the existing task-configuration identifier for old result archives.
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def state_id(state):
    payload = {k: state[k] for k in STATE_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def seal_state(raw):
    state = {k: raw[k] for k in STATE_FIELDS if k != 'schema_version'}
    state['schema_version'] = 1
    state['provenance'] = raw.get('provenance', {'reference_torch': raw.get('reference_torch')})
    state['state_id'] = state_id(state)
    FrozenEhrlich(state)
    return state


def snapshot(oracle, config):
    import torch
    from importlib.metadata import version
    return seal_state(dict(task=config, initial_dist=oracle.initial_dist.tolist(),
        transition_matrix=oracle.transition_matrix.tolist(), motifs=[x.tolist() for x in oracle.motifs],
        spacings=[x.tolist() for x in oracle.spacings], provenance=dict(
            torch= str(torch.__version__), pytorch_holo=version('pytorch-holo'))))


class FrozenEhrlich:
    def __init__(self, state):
        if state.get('schema_version') != 1 or state.get('state_id') != state_id(state):
            raise ValueError('Invalid or altered oracle snapshot')
        self.state = state
        self.config = state['task']
        self.state_id = state['state_id']
        cfg = self.config
        if cfg.get('noise_std', 0) != 0:
            raise ValueError('Portable evaluation supports noise-free Ehrlich only')
        self.dim, self.num_states = cfg['dim'], cfg['num_states']
        self.initial = state['initial_dist']
        self.transition = state['transition_matrix']
        self.motifs, self.spacings = state['motifs'], state['spacings']
        if len(self.initial) != self.num_states or len(self.transition) != self.num_states:
            raise ValueError('Invalid probability array dimensions')
        for row in [self.initial, *self.transition]:
            if len(row) != self.num_states or any(not math.isfinite(v) or v < 0 for v in row) or not any(row):
                raise ValueError('Invalid probability array')
        if len(self.motifs) != cfg['num_motifs'] or len(self.spacings) != len(self.motifs):
            raise ValueError('Invalid motif count')
        self.offsets = []
        for motif, spacing in zip(self.motifs, self.spacings):
            if len(motif) != cfg['motif_length'] or any(type(v) is not int or not 0 <= v < self.num_states for v in motif):
                raise ValueError('Invalid motif')
            if len(spacing) != len(motif) - 1 or any(type(v) is not int or v < 1 for v in spacing):
                raise ValueError('Invalid spacing')
            offsets = [0]
            for gap in spacing:
                offsets.append(offsets[-1] + gap)
            if offsets[-1] >= self.dim:
                raise ValueError('Motif span exceeds sequence length')
            self.offsets.append(offsets)
        q = cfg.get('quantization')
        if q is not None and (type(q) is not int or q < 1):
            raise ValueError('Invalid quantization')

    def score(self, sequence):
        if len(sequence) != self.dim or any(type(v) is not int or not 0 <= v < self.num_states for v in sequence):
            raise ValueError('Expected a legal integer sequence')
        # For finite nonnegative probabilities, log likelihood > -inf is exactly
        # equivalent to all initial/transition probabilities being positive.
        if self.initial[sequence[0]] == 0 or any(self.transition[a][b] == 0 for a, b in zip(sequence, sequence[1:])):
            return -math.inf
        result = 1.0
        for motif, offsets in zip(self.motifs, self.offsets):
            best_count = max(sum(sequence[start + offset] == token for offset, token in zip(offsets, motif))
                             for start in range(self.dim - offsets[-1]))
            k = len(motif)
            q = self.config.get('quantization') or k
            factor = math.ceil(k / q)
            # Same quantization as holo.elemental.motif_search(mode='present').
            result *= (best_count // factor) / (k / factor)
        return result

    def score_many(self, particles):
        return [self.score(p) for p in particles]


def load_oracle(data):
    data = Path(data)
    path = data / 'oracle_state.json'
    if not path.is_file():
        raise FileNotFoundError('Missing oracle_state.json. Restore the concrete function from the data-generating environment; do not recreate it from a seed on another runtime.')
    oracle = FrozenEhrlich(json.loads(path.read_text(encoding='utf-8')))
    config = json.loads((data / 'task.json').read_text(encoding='utf-8'))
    if oracle.config != config:
        raise ValueError('Oracle snapshot does not match task.json')
    return oracle


def validate_history(oracle, history):
    if not history:
        raise ValueError('Cannot validate an empty initial dataset')
    mismatches = []
    for i, row in enumerate(history):
        actual = oracle.score(row['particle'])
        expected = row['score']
        if ((expected is None) != (actual == -math.inf)
                or (expected is not None and (not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7)))):
            mismatches.append(i)
    if mismatches:
        raise ValueError(f'Oracle validation failed: {len(mismatches)}/{len(history)} initial labels disagree. No new candidates were evaluated.')
    return dict(checked=len(history), mismatches=0, state_id=oracle.state_id)
