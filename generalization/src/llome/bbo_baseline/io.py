import ast
import json
import math
from pathlib import Path


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def edit_prompt(particle):
    # Exact textual convention from upstream finetune_utils.
    # formatting_texts_func_edit_pairs: '<inc> ' + JSON(input) + '\n'.
    return "<inc> " + json.dumps([int(v) for v in particle]) + "\n"


def parse_sequence(text, length, num_states):
    """Syntax/range validation ONLY. Never asks Ehrlich about feasibility."""
    end = text.find("]")
    if end < 0:
        return None
    try:
        seq = ast.literal_eval(text[:end + 1].strip())
    except (ValueError, SyntaxError):
        return None
    if not isinstance(seq, list) or len(seq) != length:
        return None
    if any(type(x) is not int or not 0 <= x < num_states for x in seq):
        return None
    return seq


def finite_or_none(value):
    return float(value) if math.isfinite(float(value)) else None
