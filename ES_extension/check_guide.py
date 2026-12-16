"""Small activation check on the saved synthetic task, no new truth evaluations."""
from pathlib import Path
import sys
from bbo_baseline.core import ESConfig
from bbo_baseline.lm import load_model, SoftPromptObjective
from bbo_baseline.subspace import WeightObjective, optimize_pairs
from bbo_baseline.io import read_jsonl
from bbo_baseline.workflow import top_inputs
import json

if __name__ == '__main__':
    model, tok = load_model(sys.argv[1], 'cpu')
    rows = top_inputs(read_jsonl(Path('outputs/bbo_data/labeled.jsonl')), 100)
    cfg = ESConfig(dimension=32, directions=20, steps=2, seed=10100000)
    for family in (WeightObjective, SoftPromptObjective):
        obj = family(model, tok, [r['particle'] for r in rows], 32, 32,
                     dimension=32, samples_per_seed=4, seed_batch_size=1)
        def show(row, _):
            print(json.dumps(dict(space=family.__name__, **{k:row[k] for k in
                ('step','guide_rank','equal_pair_fraction','gradient_norm','objective_calls')})),flush=True)
        optimize_pairs(obj, cfg, True, show)
