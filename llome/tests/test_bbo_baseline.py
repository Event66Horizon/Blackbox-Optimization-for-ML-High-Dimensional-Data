import json
import sys
from unittest.mock import patch
import pytest
import torch
from bbo_baseline.core import ESConfig, equation10, optimize
from bbo_baseline.io import parse_sequence, edit_prompt, write_json, write_jsonl
from bbo_baseline.lm import make_batch, target_log_scores, SoftPromptObjective


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def tiny_model():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    vocab = {v: i for i, v in enumerate(['<unk>', '<pad>', '<eos>', '<', 'inc', '>', '[', ']', ','] + [str(i) for i in range(32)])}
    raw = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='<unk>', pad_token='<pad>', eos_token='<eos>')
    torch.manual_seed(123)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=256,
        n_embd=16, n_layer=1, n_head=2, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    return model.eval(), tok


def test_equation10_exact_and_analytic_gradient():
    g = torch.tensor([[1., 2.], [-3., 4.]])
    assert torch.allclose(equation10([2., -1.], g, .5), torch.tensor([5., 0.]))
    rng = torch.Generator().manual_seed(91)
    g = torch.randn(200000, 3, generator=rng)
    z = torch.tensor([.2, -.4, .3])
    sigma = .2
    values = -((z + sigma * g) ** 2).sum(-1)
    # Gaussian smoothing of a quadratic has the same gradient -2z.
    assert torch.allclose(equation10(values, g, sigma), -2 * z, atol=.025)
    with pytest.raises(ValueError):
        equation10([float('nan'), 1], torch.ones(2, 1), .1)


def test_optimizer_fixed_sigma_and_query_budget():
    calls = []
    def objective(z, seed):
        calls.append(seed)
        return -float((z ** 2).sum())
    cfg = ESConfig(dimension=3, directions=5, steps=4)
    a, trace = optimize(objective, cfg)
    assert len(calls) == 20 and len(set(calls)) == 20
    b, again = optimize(objective, cfg)
    assert torch.equal(a, b) and trace == again
    assert all(r['sigma'] == cfg.sigma for r in trace)


def test_syntax_is_not_oracle_feasibility():
    assert parse_sequence('[1, 0, 2] suffix', 3, 3) == [1, 0, 2]
    for text in ['[True, 0, 2]', '[1, 0]', '[1, 0, 3]', 'text [1, 0, 2]', '[1., 0, 2]']:
        assert parse_sequence(text, 3, 3) is None


def test_scores_mask_prompt_pad_and_align_next_token(tiny_model):
    model, tok = tiny_model
    prompts = [edit_prompt([0, 1]), edit_prompt([2])]
    targets = ['[2, 3]', '[4]']
    actual = target_log_scores(model, tok, prompts, targets)
    for i in range(2):
        p = tok.encode(prompts[i], add_special_tokens=False)
        t = tok.encode(targets[i], add_special_tokens=False)
        with torch.no_grad():
            logits = model(torch.tensor([p + t])).logits[0].log_softmax(-1)
        expected = torch.stack([logits[len(p) + j - 1, token] for j, token in enumerate(t)]).mean()
        assert actual[i] == pytest.approx(float(expected), abs=1e-6)
    batch = make_batch(tok, prompts, targets, 'cpu')
    assert (batch['labels'][batch['attention_mask'] == 0] == -100).all()


def test_soft_prompt_freezes_model_and_penalizes_malformed(tiny_model):
    model, tok = tiny_model
    obj = SoftPromptObjective(model, tok, [[0, 1]], 2, 5, dimension=3,
                              prompt_length=2, samples_per_seed=2, max_new_tokens=8)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert all(not p.requires_grad for p in model.parameters())
    assert not torch.equal(obj.prompt_embeddings(torch.zeros(3)), obj.prompt_embeddings(torch.ones(3)))
    assert obj.generate([0, 1], torch.zeros(3), 42) == obj.generate([0, 1], torch.zeros(3), 42)
    with patch.object(obj, 'generate', return_value=['[2, 3]', 'bad']):
        value = obj(torch.zeros(3), 2)
        valid = target_log_scores(model, tok, [edit_prompt([0, 1])], ['[2, 3]'])[0]
        assert value == pytest.approx((valid - 50) / 2)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def invoke(*args):
    from bbo_baseline.__main__ import main
    with patch.object(sys, 'argv', ['bbo_baseline', *map(str, args)]):
        main()


def test_offline_train_search_evaluate_cli(tmp_path, tiny_model):
    model, tok = tiny_model
    base, data, trained, run = [tmp_path / p for p in ['base', 'data', 'trained', 'run']]
    model.save_pretrained(base)
    tok.save_pretrained(base)
    config = dict(num_states=5, dim=7, num_motifs=1, motif_length=3,
                  quantization=3, noise_std=0.0, random_seed=0)
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, FrozenEhrlich
    oracle = make_oracle(config)
    state = snapshot(oracle, config)
    frozen = FrozenEhrlich(state)
    write_json(data / 'task.json', config)
    write_json(data / 'oracle_state.json', state)
    distinct = list(dict.fromkeys(tuple(map(int, p)) for p in oracle.initial_solution(n=30).tolist()))
    x, y = map(list, distinct[:2])
    pair = dict(input_particle=x, target_particle=y, input_score=0., target_score=.1)
    write_jsonl(data / 'train_pairs.jsonl', [pair, pair])
    write_jsonl(data / 'valid_pairs.jsonl', [pair])
    write_jsonl(data / 'seeds.jsonl', [dict(particle=x)])
    write_jsonl(data / 'labeled.jsonl', [dict(particle=x, score=frozen.score(x))])
    invoke('train', '--data', data, '--model', base, '--output', trained, '--epochs', 1, '--device', 'cpu')
    # A truth call from search is an immediate test failure.
    with patch('bbo_baseline.oracle.FrozenEhrlich.score', side_effect=AssertionError('inner oracle leak')):
        invoke('search', '--data', data, '--model', trained, '--output', run, '--device', 'cpu',
               '--steps', 2, '--directions', 2, '--dimension', 3, '--prompt-length', 2,
               '--seeds', 1, '--samples-per-seed', 1, '--evaluation-repeats', 1, '--max-new-tokens', 12)
    summary = json.loads((run / 'search_summary.json').read_text())
    assert summary['inner_oracle_calls'] == 0
    assert summary['inner_objective_calls'] == 4
    assert summary['generated_sequences'] == 7
    assert (run / 'prompt_state.pt').is_file()
    diagonal_run = tmp_path / 'diagonal_run'
    with patch('bbo_baseline.oracle.FrozenEhrlich.score', side_effect=AssertionError('inner oracle leak')):
        invoke('search', '--data', data, '--model', trained, '--output', diagonal_run, '--device', 'cpu',
               '--method', 'diagonal', '--steps', 2, '--directions', 2, '--dimension', 3, '--prompt-length', 2,
               '--seeds', 1, '--samples-per-seed', 1, '--evaluation-repeats', 1, '--max-new-tokens', 12)
    adaptive_summary = json.loads((diagonal_run / 'search_summary.json').read_text())
    distribution = json.loads((diagonal_run / 'distribution.json').read_text())
    assert adaptive_summary['inner_objective_calls'] == 4 and adaptive_summary['inner_oracle_calls'] == 0
    assert adaptive_summary['generated_sequences'] == summary['generated_sequences']
    assert adaptive_summary['arms']['initial'] == summary['arms']['initial']
    assert distribution['method'] == 'diagonal' and len(distribution['final_std']) == 3
    assert max(distribution['final_std']) > min(distribution['final_std'])
    for method in ['cem', 'cma']:
        population_run = tmp_path / method
        with patch('bbo_baseline.oracle.FrozenEhrlich.score', side_effect=AssertionError('inner oracle leak')):
            invoke('search', '--data', data, '--model', trained, '--output', population_run, '--device', 'cpu',
                   '--method', method, '--steps', 2, '--directions', 4, '--dimension', 3, '--prompt-length', 2,
                   '--seeds', 1, '--samples-per-seed', 1, '--evaluation-repeats', 1, '--final-repeats', 3,
                   '--elite-fraction', .5, '--max-new-tokens', 12)
        pop_summary = json.loads((population_run / 'search_summary.json').read_text())
        assert pop_summary['inner_objective_calls'] == 8 and pop_summary['inner_oracle_calls'] == 0
        assert pop_summary['generated_sequences'] == 13
        assert pop_summary['arms']['initial'] == summary['arms']['initial']
        assert pop_summary['arms']['final']['generated_sequences'] == 3
    # Controlled candidates exercise dedup, known-sequence exclusion, and budget.
    write_jsonl(run / 'final_candidates.jsonl', [dict(particle=v, syntax_valid=True, proxy_score=p)
        for v, p in [(x, -.1), (y, -.2), (y, -.3), ([2] * 7, -.4)]])
    invoke('evaluate', '--data', data, '--run', run, '--budget', 1)
    truth = json.loads((run / 'final_truth_summary.json').read_text())
    assert truth['new_oracle_calls'] == 1
    assert truth['best_new_score'] == pytest.approx(frozen.score(y))
    assert truth['oracle_validation']['mismatches'] == 0
    with pytest.raises(FileExistsError):
        invoke('evaluate', '--data', data, '--run', run, '--budget', 1)


def test_real_ehrlich_direction_and_repeatability():
    from bbo_baseline.data import make_oracle
    config = dict(num_states=5, dim=7, num_motifs=1, motif_length=3,
                  quantization=3, noise_std=0.0, random_seed=0)
    a, b = make_oracle(config), make_oracle(config)
    x = a.initial_solution(n=10).float()
    assert torch.equal(a(x), b(x))
    # Optimal solution is used ONLY as a unit-test oracle, never in experiment data.
    assert float(a(a.optimal_solution().float())) == pytest.approx(1.)


@pytest.mark.parametrize('quantization', [None, 1, 2, 3, 4])
@pytest.mark.parametrize('settings', [(5, 12, 2, 3), (32, 32, 4, 4)])
def test_frozen_oracle_matches_official_and_ignores_rng(quantization, settings):
    import copy
    import random
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, FrozenEhrlich
    states, length, motifs, motif_length = settings
    config = dict(num_states=states, dim=length, num_motifs=motifs, motif_length=motif_length,
                  quantization=quantization, noise_std=0.0, random_seed=7)
    official = make_oracle(config)
    state = json.loads(json.dumps(snapshot(official, config)))
    frozen = FrozenEhrlich(state)
    g = torch.Generator().manual_seed(100)
    # holo.optimal_solution asserts score=1, which its quantization does not
    # always allow (e.g. k=3, q=2). Construct the same sequence without that
    # quantization, then compare BOTH scorers under the requested quantization.
    optimum_builder = copy.deepcopy(official)
    optimum_builder._quantization = None
    X = torch.cat([official.initial_solution(n=100).float(),
                   torch.randint(states, (300, length), generator=g).float(),
                   optimum_builder.optimal_solution().reshape(1, -1).float()])
    expected = official(X).reshape(-1).tolist()
    particles = [[int(v) for v in p] for p in X.tolist()]
    torch.manual_seed(999)
    random.seed(999)
    with patch('bbo_baseline.data.make_oracle', side_effect=AssertionError('must not reconstruct')):
        actual = frozen.score_many(particles)
    assert actual == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_oracle_rejects_missing_state_corruption_and_label_mismatch(tmp_path):
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, FrozenEhrlich, load_oracle, validate_history
    config = dict(num_states=5, dim=7, num_motifs=1, motif_length=3,
                  quantization=3, noise_std=0.0, random_seed=0)
    write_json(tmp_path / 'task.json', config)
    with pytest.raises(FileNotFoundError, match='Missing oracle_state'):
        load_oracle(tmp_path)
    oracle = make_oracle(config)
    state = snapshot(oracle, config)
    good = FrozenEhrlich(state)
    x = [int(v) for v in oracle.initial_solution().tolist()]
    with pytest.raises(ValueError, match='initial labels disagree'):
        validate_history(good, [dict(particle=x, score=good.score(x) + .25)])
    state['motifs'][0][0] = (state['motifs'][0][0] + 1) % 5
    with pytest.raises(ValueError, match='altered'):
        FrozenEhrlich(state)


def test_evaluation_stops_before_candidate_scoring_on_bad_initial_labels(tmp_path):
    from bbo_baseline.data import make_oracle
    from bbo_baseline.oracle import snapshot, task_id
    config = dict(num_states=5, dim=7, num_motifs=1, motif_length=3,
                  quantization=3, noise_std=0.0, random_seed=0)
    data, run = tmp_path / 'data', tmp_path / 'run'
    state = snapshot(make_oracle(config), config)
    write_json(data / 'task.json', config)
    write_json(data / 'oracle_state.json', state)
    write_jsonl(data / 'labeled.jsonl', [dict(particle=[0] * 7, score=99.)])
    write_json(run / 'config.json', dict(task_id=task_id(config), oracle_state_id=state['state_id']))
    write_json(run / 'search_summary.json', {})
    with patch('bbo_baseline.oracle.FrozenEhrlich.score_many', side_effect=AssertionError('new query before validation')):
        with pytest.raises(ValueError, match='initial labels disagree'):
            invoke('evaluate', '--data', data, '--run', run)
    assert not (run / 'final_truth_summary.json').exists()
