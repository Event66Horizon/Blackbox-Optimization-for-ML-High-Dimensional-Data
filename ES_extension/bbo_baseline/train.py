"""Single-device supervised edit training; no oracle used here."""
import json
import random
import time
import math
from pathlib import Path
import torch
from .data import new_directory, task_id
from .io import read_jsonl, write_json, edit_prompt
from .lm import load_model, make_batch, context_limit
from .oracle import load_oracle


def train(args):
    out = new_directory(args.output)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    data = Path(args.data)
    oracle_state_id = load_oracle(data).state_id
    rows = read_jsonl(data / 'train_pairs.jsonl')
    valid = read_jsonl(data / 'valid_pairs.jsonl')[:args.validation_limit]
    rng.shuffle(rows)
    if args.max_pairs:
        rows = rows[:args.max_pairs]
    if not rows:
        raise ValueError('Empty training set')
    print(f'[train setup] {len(rows)} pairs, {args.epochs} epoch(s), batch size {args.batch_size}; loading model...', flush=True)
    model, tokenizer = load_model(args.model, args.device, args.dtype, training=True)
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    started = time.perf_counter()
    total_batches = math.ceil(len(rows) / args.batch_size)

    def batch_for(batch):
        batch = make_batch(tokenizer, [edit_prompt(r['input_particle']) for r in batch],
                           [json.dumps(r['target_particle']) for r in batch], model.device)
        if batch['input_ids'].shape[1] > context_limit(model):
            raise ValueError('Training example exceeds model context')
        return batch

    for epoch in range(args.epochs):
        rng.shuffle(rows)
        model.train()
        total, count = 0.0, 0
        for start in range(0, len(rows), args.batch_size):
            batch = batch_for(rows[start:start + args.batch_size])
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ntokens = int(batch['labels'][:, 1:].ne(-100).sum())
            total += float(loss.detach()) * ntokens
            count += ntokens
            index = start // args.batch_size + 1
            if index == 1 or index % 25 == 0 or index == total_batches:
                completed = epoch * total_batches + index
                elapsed = time.perf_counter() - started
                eta = elapsed / completed * (args.epochs * total_batches - completed)
                print(f"[train] epoch {epoch + 1}/{args.epochs}, batch {index}/{total_batches}, "
                      f"loss={float(loss.detach()):.4f}, elapsed={elapsed / 60:.1f}min, ETA={eta / 60:.1f}min", flush=True)
        print(f'[validation] epoch {epoch + 1}/{args.epochs}, examples={len(valid)}', flush=True)
        model.eval()
        vtotal, vcount = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(valid), args.batch_size):
                batch = batch_for(valid[start:start + args.batch_size])
                n = int(batch['labels'][:, 1:].ne(-100).sum())
                vtotal += float(model(**batch).loss) * n
                vcount += n
        record = dict(epoch=epoch + 1, train_loss=total / count,
                      valid_loss=vtotal / vcount if vcount else None)
        history.append(record)
        print(record, flush=True)
        write_json(out / 'training_history.json', history)
    print('[train] saving checkpoint...', flush=True)
    model.config.use_cache = True
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    write_json(out / 'bbo_training.json', dict(arguments=vars(args), train_pairs=len(rows),
               task_id=task_id(json.loads((data / 'task.json').read_text())),
               oracle_state_id=oracle_state_id, history=history,
               elapsed_seconds=time.perf_counter() - started))
