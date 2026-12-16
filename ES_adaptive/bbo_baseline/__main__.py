import argparse


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def main():
    parser = argparse.ArgumentParser(description='LLOME fixed and adaptive Gaussian black-box search')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Generate Ehrlich data using the official genetic optimizer')
    p.add_argument('--output', required=True)
    for name, default in [('num-states', 32), ('length', 32), ('motifs', 4), ('motif-length', 4),
                          ('quantization', 4), ('population', 1000), ('generations', 20),
                          ('neighbors', 30), ('seeds', 4)]:
        p.add_argument('--' + name, type=positive_int, default=default)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--task-seed', type=int, default=0)
    p.add_argument('--mutation-prob', type=float, default=0.005)
    p.add_argument('--max-distance', type=float, default=0.25)
    p = sub.add_parser('train', help='Supervised improvement-pair training on one device')
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model', default='EleutherAI/pythia-70m-deduped')
    for name, default in [('epochs', 3), ('batch-size', 8), ('validation-limit', 256)]:
        p.add_argument('--' + name, type=positive_int, default=default)
    p.add_argument('--max-pairs', type=positive_int)
    p.add_argument('--learning-rate', type=float, default=5e-5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--dtype', choices=['auto', 'float32', 'bfloat16'], default='auto')
    p = sub.add_parser('search', help='Frozen-model search; ZERO truth queries')
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    for name, default in [('dimension', 64), ('prompt-length', 8), ('directions', 16),
                          ('steps', 20), ('samples-per-seed', 4), ('max-new-tokens', 160),
                          ('evaluation-repeats', 4), ('seeds', 4)]:
        p.add_argument('--' + name, type=positive_int, default=default)
    p.add_argument('--sigma', type=float, default=0.1)
    from .subspace import METHODS
    p.add_argument('--method', choices=['fixed', 'diagonal', 'diagonal_vr', 'cem', 'cma', 'sft_only', *METHODS], default='fixed')
    p.add_argument('--vr-kl-limit', type=float, default=.5, help='diagonal_vr KL(new||old) cap; 0 disables')
    p.add_argument('--vr-independent-randomness', action='store_true', help='Ablation: independent +/- evaluation streams')
    p.add_argument('--vr-no-scale-baseline', action='store_true', help='Ablation: disable leave-one-pair-out scale baseline')
    p.add_argument('--final-repeats', type=positive_int,
                   help='Final generation repeats; defaults to evaluation-repeats for legacy runs')
    p.add_argument('--input-file', help='Optional input sequences JSONL for iterative refinement')
    p.add_argument('--seed-batch-size', type=positive_int,
                   help='Uniform input mini-batch per optimization call; diagnostics use all inputs')
    p.add_argument('--elite-fraction', type=float, default=0.25)
    p.add_argument('--cem-smoothing', type=float, default=0.7)
    p.add_argument('--scale-learning-rate', type=float, default=0.02)
    p.add_argument('--min-std', type=float, default=0.02)
    p.add_argument('--max-std', type=float, default=0.5)
    p.add_argument('--learning-rate', type=float, default=0.01)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--score-floor', type=float, default=-50.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--projection-seed', type=int, default=0)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--dtype', choices=['auto', 'float32', 'bfloat16'], default='auto')
    p = sub.add_parser('evaluate', help='Query true Ehrlich scores AFTER search')
    p.add_argument('--data', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--output', help='Write evaluation to a separate directory; preserve existing results')
    p.add_argument('--budget', type=positive_int, default=32)
    p.add_argument('--arm', choices=['no_prompt', 'initial', 'final'], default='final')
    p = sub.add_parser('compare', help='Compare matched runs after frozen-oracle evaluation')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('suite', help='Resumable paired multi-seed search/evaluation; no retraining')
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--search-seeds', nargs='+', type=int, default=list(range(10)))
    p.add_argument('--budgets', nargs='+', type=positive_int, default=[1600])
    p.add_argument('--methods', nargs='+', choices=['fixed', 'diagonal', 'cem', 'cma'],
                   default=['fixed', 'diagonal', 'cem', 'cma'])
    p.add_argument('--directions', type=positive_int, default=16)
    p.add_argument('--final-repeats', type=positive_int, default=128)
    p.add_argument('--truth-budget', type=positive_int, default=256)
    p.add_argument('--max-jobs', type=positive_int, default=4,
                   help='Maximum new searches per invocation; repeat command to continue')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--plan-only', action='store_true')
    p = sub.add_parser('workflow', help='Single-seed outer feedback and sequence refinement')
    p.add_argument('--data', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+', choices=['fixed', 'diagonal', 'diagonal_vr', 'cem', 'cma', 'sft_only', *METHODS],
                   default=['fixed', 'diagonal_vr', 'cma'])
    for name, default in [('input-sequences', 100), ('refinement-rounds', 5), ('outer-rounds', 5),
                          ('search-steps', 20), ('directions', 16), ('seed-batch-size', 4),
                          ('samples-per-seed', 4), ('final-repeats', 5), ('truth-budget', 1000),
                          ('train-epochs', 1), ('train-batch-size', 8), ('dimension', 64),
                          ('prompt-length', 8), ('max-new-tokens', 160)]:
        p.add_argument('--' + name, type=positive_int, default=default)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--max-stages', type=positive_int,
                   help='Optional limit of newly executed training/search stages per invocation')
    p.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        from .data import prepare
        prepare(args)
    elif args.command == 'train':
        from .train import train
        train(args)
    elif args.command == 'search':
        from .search import search
        search(args)
    elif args.command == 'evaluate':
        from .evaluate import evaluate
        evaluate(args)
    elif args.command == 'compare':
        from .compare import compare
        compare(args)
    elif args.command == 'suite':
        from .suite import suite
        suite(args)
    else:
        from .workflow import workflow
        workflow(args)


if __name__ == '__main__':
    main()
