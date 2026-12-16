"""Frozen-model inner search. Does not construct or query Ehrlich."""
import json
import time
from dataclasses import asdict
from pathlib import Path
import torch
from .core import ESConfig, optimize
from .subspace import METHODS, WeightObjective, optimize_pairs
from .history_es import ORACLE, VARIANTS, basis, check_settings, optimize_history
from .data import new_directory, task_id
from .io import read_jsonl, write_json, write_jsonl
from .lm import load_model, SoftPromptObjective
from .oracle import load_oracle
from .adaptive import DiagonalConfig, optimize_diagonal
from .adaptive_vr import VarianceReducedConfig, optimize_diagonal_vr
from .provenance import checkpoint_digest
from .population import CEMConfig, optimize_cem, optimize_cma


def search(args):
    out = new_directory(args.output)
    data = Path(args.data)
    config = json.loads((data / 'task.json').read_text())
    oracle_state_id = load_oracle(data).state_id  # Identity only; no oracle scores.
    check_settings(args.method, args.dimension, args.directions)
    variant = VARIANTS.get(args.method)
    sft_only = args.method == 'sft_only'
    if (variant or sft_only) and oracle_state_id != ORACLE:
        raise ValueError('Only the bundled synthetic task is supported')
    provenance = Path(args.model) / 'bbo_training.json'
    if not provenance.is_file():
        raise ValueError('Use a checkpoint from the train command (missing bbo_training.json).')
    trained = json.loads(provenance.read_text())
    if trained['task_id'] != task_id(config):
        raise ValueError('Training checkpoint belongs to a different Ehrlich task')
    if trained.get('oracle_state_id') not in (None, oracle_state_id):
        raise ValueError('Training checkpoint belongs to a different concrete oracle instance')
    seeds = [r['particle'] for r in read_jsonl(data / 'seeds.jsonl')][:args.seeds]
    seed_file = getattr(args, 'input_file', None)
    if seed_file:
        seeds = [r['particle'] for r in read_jsonl(seed_file)][:args.seeds]
    if len(seeds) < args.seeds:
        raise ValueError(f'Requested {args.seeds} input sequences, found only {len(seeds)}')
    print(f'[search setup] method={args.method}, inputs={len(seeds)}, loading checkpoint...', flush=True)
    common = dict(dimension=args.dimension, sigma=args.sigma, learning_rate=args.learning_rate,
                  directions=args.directions, steps=args.steps, seed=args.seed)
    if args.method == 'diagonal_vr':
        cfg = VarianceReducedConfig(**common, scale_learning_rate=args.scale_learning_rate,
            min_std=args.min_std, max_std=args.max_std, kl_limit=args.vr_kl_limit,
            paired_randomness=not args.vr_independent_randomness, scale_baseline=not args.vr_no_scale_baseline)
    elif args.method == 'diagonal':
        cfg = DiagonalConfig(**common, scale_learning_rate=args.scale_learning_rate,
                             min_std=args.min_std, max_std=args.max_std)
    elif args.method == 'cem':
        cfg = CEMConfig(**common, elite_fraction=args.elite_fraction, smoothing=args.cem_smoothing,
                        min_std=args.min_std, max_std=args.max_std)
    else:
        cfg = ESConfig(**common)
    final_repeats = getattr(args, 'final_repeats', None) or args.evaluation_repeats
    model_digest = checkpoint_digest(args.model)
    model, tokenizer = load_model(args.model, args.device, args.dtype)
    factory = WeightObjective if args.method.startswith('weight_') else SoftPromptObjective
    objective = factory(model, tokenizer, seeds, config['dim'], config['num_states'],
        dimension=args.dimension, prompt_length=args.prompt_length, projection_seed=args.projection_seed,
        samples_per_seed=args.samples_per_seed, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, score_floor=args.score_floor,
        seed_batch_size=getattr(args, 'seed_batch_size', None))
    basis_meta = None
    if variant and variant.svd:
        frames, basis_meta = basis()
        objective.left, objective.right = [frames[k].to(model.device) for k in ('left','right')]
    write_json(out / 'config.json', dict(arguments=vars(args), optimizer=None if sft_only else asdict(cfg),
               basis_meta=basis_meta,
               method=args.method, objective_version=('unprompted-logprob-floor-minibatch-v2'
                   if getattr(args, 'seed_batch_size', None) else 'unprompted-logprob-floor-v1'),
               checkpoint_sha256=model_digest,
               task=config, task_id=task_id(config), oracle_state_id=oracle_state_id,
               seeds=seeds, torch_version=torch.__version__,
               model_dtype=str(model.dtype), device=str(model.device),
               hardware=torch.cuda.get_device_name(model.device) if model.device.type == 'cuda' else 'cpu'))
    started = time.perf_counter()
    arms = {}

    def assess(name, z, use_prompt=True):
        records = []
        repeats = final_repeats if name == 'final' else args.evaluation_repeats
        for repeat in range(repeats):
            # Common fresh random numbers across the three diagnostic arms.
            def generation_progress(done, total):
                if done % 25 == 0 or done == total:
                    print(f'[generation {name}] repeat {repeat + 1}/{repeats}, input {done}/{total}', flush=True)
            objective.evaluate(z, args.seed + 9000000 + repeat * 1000003, use_prompt,
                               full_inputs=True, progress=generation_progress)
            records.extend(objective.last_records)
            print(f'[generation {name}] repeat {repeat + 1}/{repeats}, sequences={len(records)}', flush=True)
        write_jsonl(out / f'{name}_candidates.jsonl', records)
        arms[name] = dict(proxy_mean=sum(r['proxy_score'] for r in records) / len(records),
                          syntax_valid_rate=sum(r['syntax_valid'] for r in records) / len(records),
                          generated_sequences=len(records))
        print(f'{name}: {arms[name]}', flush=True)

    zero = torch.zeros(args.dimension)
    if not sft_only:
        assess('no_prompt', zero, False)
        assess('initial', zero)
    probe_path = out / 'probe_candidates.jsonl'

    calls = 0
    search_started = time.perf_counter()
    def objective_with_log(z, seed):
        nonlocal calls
        value = objective(z, seed)
        calls += 1
        if calls == 1 or calls % 4 == 0:
            elapsed = time.perf_counter() - search_started
            remaining = elapsed / calls * (args.steps * args.directions - calls)
            print(f'[search] step {(calls - 1) // args.directions + 1}/{args.steps}, '
                  f'objective {calls}/{args.steps * args.directions}, '
                  f'elapsed={elapsed / 60:.1f}min, search ETA={remaining / 60:.1f}min', flush=True)
        # Stream potentially tens of thousands of generations, not all in RAM.
        with probe_path.open('a', encoding='utf-8') as handle:
            for r in objective.last_records:
                handle.write(json.dumps(dict(r, evaluation_seed=seed, objective_call=calls), allow_nan=False) + '\n')
        return value

    def on_step(row, z):
        extra = (f", std=[{row['sigma_min']:.4f}, {row['sigma_max']:.4f}]" if 'sigma_min' in row else '')
        if 'beta' in row:
            extra += f", rank={row['guide_rank']}, beta={row['beta']:.4f}, ties={row['equal_pair_fraction']:.0%}"
        print(f"step {row['step']}/{args.steps}: proxy={row['objective_mean']:.4f}, |z|={row['z_norm']:.4f}{extra}", flush=True)
        with (out / 'trace.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')

    extra_distribution = {}
    if sft_only:
        z, final_std, trace = zero, zero, []
        extra_distribution = dict(implementation='unprompted-sft-no-es', space='none')
    elif variant:
        z, final_std, trace, extra_distribution = optimize_history(objective_with_log, cfg, variant, on_step)
        extra_distribution['basis_meta'] = basis_meta
    elif args.method in METHODS:
        z, final_std, trace, extra_distribution = optimize_pairs(
            objective_with_log, cfg, args.method.endswith('_guided'), on_step)
        extra_distribution['space'] = args.method.split('_')[0]
    elif args.method == 'diagonal_vr':
        z, final_std, trace = optimize_diagonal_vr(objective_with_log, cfg, on_step)
        extra_distribution = dict(implementation='paired-score-gradient-v1',
            natural_gradient=False, rank_shaping=False, kl_direction='new || old',
            scale_baseline='leave-one-pair-out' if cfg.scale_baseline else 'disabled',
            paired_randomness=cfg.paired_randomness, kl_limit=cfg.kl_limit)
    elif args.method == 'diagonal':
        z, final_std, trace = optimize_diagonal(objective_with_log, cfg, on_step)
    elif args.method == 'cem':
        z, final_std, trace = optimize_cem(objective_with_log, cfg, on_step)
    elif args.method == 'cma':
        z, final_std, trace, extra_distribution = optimize_cma(objective_with_log, cfg, on_step)
    else:
        z, trace = optimize(objective_with_log, cfg, on_step)
        final_std = torch.full_like(z, args.sigma)
    if calls != (0 if sft_only else args.steps * args.directions):
        raise RuntimeError('Incorrect inner evaluation count')
    assess('final', z, not sft_only)
    write_jsonl(out / 'trace.jsonl', trace)
    if not sft_only:
        torch.save(dict(z=z, std=final_std, **objective.state()), out / 'prompt_state.pt')
        write_json(out / 'distribution.json', dict(method=args.method, mean=z.tolist(),
                   initial_std=[args.sigma] * args.dimension, final_std=final_std.tolist(),
                   final_variance=final_std.square().tolist(),
                   final_generation='Generate at the final mean',
                   implementation_details=extra_distribution))
    write_json(out / 'search_summary.json', dict(method=args.method, arms=arms,
               final_sigma_min=final_std.min().item(), final_sigma_max=final_std.max().item(),
               inner_objective_calls=calls,
               diagnostic_objective_calls=0 if sft_only else 2 * args.evaluation_repeats,
               final_generation_objective_calls=final_repeats,
               total_objective_calls=objective.objective_calls, generated_sequences=objective.generated_sequences,
               generated_tokens=objective.generated_tokens, inner_oracle_calls=0,
               elapsed_seconds=time.perf_counter() - started))
    if arms['final']['syntax_valid_rate'] == 0:
        print('WARNING: final candidates are all malformed. This is a pipeline result, not successful optimization. Train longer / inspect SFT data.', flush=True)
