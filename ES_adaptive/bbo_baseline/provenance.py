"""Hash checkpoint contents so method comparisons cannot mix trained models."""
import hashlib
from pathlib import Path


def checkpoint_digest(path):
    root = Path(path)
    files = sorted(p for p in root.iterdir() if p.is_file() and (
        p.suffix == '.safetensors' or p.name.startswith('pytorch_model')
        or p.name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                      'vocab.json', 'merges.txt', 'tokenizer.model')))
    if not files or not any(p.suffix == '.safetensors' or p.name.startswith('pytorch_model') for p in files):
        raise ValueError('No local checkpoint weight files to fingerprint')
    aggregate = hashlib.sha256()
    for path in files:
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        aggregate.update(path.name.encode() + b'\0' + digest.digest())
    return aggregate.hexdigest()
