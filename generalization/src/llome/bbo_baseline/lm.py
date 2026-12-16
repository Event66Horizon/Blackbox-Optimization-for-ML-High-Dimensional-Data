"""Low-dimensional input soft prompts; fixed unprompted likelihood evaluator.

Unlike upstream model_client.compute_likelihoods, this explicitly aligns logits
at t-1 with target token t and masks prompt/padding in log space.
"""
import json
import math
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .io import edit_prompt, parse_sequence


def load_model(path, device="auto", dtype="auto", training=False):
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime or use --device cpu")
    if dtype == "auto":
        dtype = "bfloat16" if device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=getattr(torch, dtype), trust_remote_code=False,
        attn_implementation="eager").to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer needs a pad or EOS token")
    model.train(training)
    model.requires_grad_(training)
    return model, tokenizer


def context_limit(model):
    for name in ("max_position_embeddings", "n_positions", "max_sequence_length"):
        if hasattr(model.config, name):
            return getattr(model.config, name)
    raise ValueError("Cannot determine model context size")


def make_batch(tokenizer, prompts, targets, device):
    """Encode prompt and target separately; identical convention in SFT/scoring."""
    rows, labels = [], []
    for prompt, target in zip(prompts, targets):
        p = tokenizer.encode(prompt, add_special_tokens=False)
        t = tokenizer.encode(target, add_special_tokens=False)
        if not p or not t:
            raise ValueError("Prompt and target must both contain tokens")
        rows.append(p + t)
        labels.append([-100] * len(p) + t)
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    labs = torch.full_like(ids, -100)
    for i, (row, lab) in enumerate(zip(rows, labels)):
        ids[i, :len(row)] = torch.tensor(row, device=device)
        mask[i, :len(row)] = 1
        labs[i, :len(row)] = torch.tensor(lab, device=device)
    return dict(input_ids=ids, attention_mask=mask, labels=labs)


@torch.inference_mode()
def target_log_scores(model, tokenizer, prompts, targets):
    batch = make_batch(tokenizer, prompts, targets, model.device)
    if batch["input_ids"].shape[1] > context_limit(model):
        raise ValueError("Scoring sequence exceeds model context; increase model context or shorten task")
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    labels = batch["labels"][:, 1:]
    keep = labels.ne(-100)
    logps = logits[:, :-1].float().log_softmax(-1)
    gathered = logps.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return ((gathered * keep).sum(-1) / keep.sum(-1)).cpu().tolist()


class SoftPromptObjective:
    """The inner loop has NO access to an oracle object or truth labels.

    F(z) is mean clipped, length-normalized fixed-model log probability.
    Malformed output gets a finite floor. This is syntax validation, NOT an
    Ehrlich feasibility test. The floor also bounds the objective for Eq. 10.
    """
    def __init__(self, model, tokenizer, seeds, length, num_states,
                 dimension=64, prompt_length=8, projection_seed=0,
                 samples_per_seed=4, max_new_tokens=160, temperature=1.0,
                 score_floor=-50.0, seed_batch_size=None):
        if not seeds or min(dimension, prompt_length, samples_per_seed, max_new_tokens) < 1:
            raise ValueError("Non-empty seeds and positive dimensions/counts required")
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(score_floor) or score_floor >= 0:
            raise ValueError("score_floor must be finite and negative")
        self.model, self.tokenizer = model, tokenizer
        model.eval().requires_grad_(False)
        self.seeds = seeds
        if seed_batch_size is not None and not 1 <= seed_batch_size <= len(seeds):
            raise ValueError('seed_batch_size must be between 1 and input sequence count')
        self.seed_batch_size = seed_batch_size
        self.length, self.num_states = length, num_states
        self.dimension, self.prompt_length = dimension, prompt_length
        self.samples_per_seed, self.max_new_tokens = samples_per_seed, max_new_tokens
        self.temperature, self.score_floor = temperature, score_floor
        self.objective_calls = self.generated_sequences = self.generated_tokens = 0
        self.last_records = []
        embeddings = model.get_input_embeddings().weight
        rng = torch.Generator(device="cpu").manual_seed(projection_seed)
        initial_ids = torch.randint(len(tokenizer), (prompt_length,), generator=rng)
        self.p0 = embeddings.detach()[initial_ids.to(model.device)].clone()
        # Unit-scale z gives perturbations of approximately embedding std.
        scale = float(embeddings.detach().float().std().cpu())
        self.projection = (torch.randn(prompt_length * embeddings.shape[1], dimension,
                                      generator=rng) * (scale / math.sqrt(dimension))).to(model.device)
        for seq in seeds:
            n = len(tokenizer.encode(edit_prompt(seq), add_special_tokens=False))
            if n + prompt_length + max_new_tokens > context_limit(model):
                raise ValueError("Prompt plus requested generation exceeds model context")

    def prompt_embeddings(self, z):
        z = torch.as_tensor(z, device=self.model.device, dtype=torch.float32)
        if z.shape != (self.dimension,) or not torch.isfinite(z).all():
            raise ValueError("Invalid z")
        delta = (self.projection @ z).reshape(self.p0.shape)
        return (self.p0.float() + delta).to(self.p0.dtype)

    @torch.inference_mode()
    def generate(self, particle, z, sample_seed, use_prompt=True):
        ids = self.tokenizer.encode(edit_prompt(particle), add_special_tokens=False,
                                    return_tensors="pt").to(self.model.device)
        emb = self.model.get_input_embeddings()(ids)
        if use_prompt:
            emb = torch.cat([self.prompt_embeddings(z)[None], emb], dim=1)
        emb = emb.expand(self.samples_per_seed, -1, -1)
        # Explicit cache-based loop avoids model-specific inputs_embeds slicing
        # in HF generate; only sampled continuation IDs are returned.
        output = self.model(inputs_embeds=emb, use_cache=True)
        rng = torch.Generator(device=self.model.device).manual_seed(sample_seed)
        token_rows = [[] for _ in range(self.samples_per_seed)]
        done = [False] * self.samples_per_seed
        for _ in range(self.max_new_tokens):
            probs = (output.logits[:, -1].float() / self.temperature).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=rng)
            for j, token in enumerate(nxt[:, 0].tolist()):
                if not done[j]:
                    token_rows[j].append(token)
                    self.generated_tokens += 1
                    text = self.tokenizer.decode(token_rows[j], skip_special_tokens=True)
                    done[j] = "]" in text or token == self.tokenizer.eos_token_id
            if all(done):
                break
            output = self.model(input_ids=nxt, past_key_values=output.past_key_values,
                                use_cache=True)
        self.generated_sequences += len(token_rows)
        return [self.tokenizer.decode(row, skip_special_tokens=True) for row in token_rows]

    @torch.inference_mode()
    def evaluate(self, z, sample_seed, use_prompt=True, full_inputs=False, progress=None):
        self.objective_calls += 1
        records = []
        indices = list(range(len(self.seeds)))
        if self.seed_batch_size is not None and not full_inputs:
            # Uniform input mini-batch, independent of z and objective value.
            # Its mean is an unbiased estimate of the full input-set objective.
            indices = random.Random(sample_seed ^ 0x5EEDB47C).sample(indices, self.seed_batch_size)
        for completed, i in enumerate(indices, 1):
            seed = self.seeds[i]
            texts = self.generate(seed, z, sample_seed + i * 100003, use_prompt)
            valid_indices, targets = [], []
            for text in texts:
                seq = parse_sequence(text, self.length, self.num_states)
                records.append(dict(input_index=i, input_particle=seed, particle=seq, raw_output=text,
                                    syntax_valid=seq is not None, proxy_score=self.score_floor))
                if seq is not None:
                    valid_indices.append(len(records) - 1)
                    targets.append(json.dumps(seq))
            if targets:
                scores = target_log_scores(self.model, self.tokenizer,
                                           [edit_prompt(seed)] * len(targets), targets)
                for idx, score in zip(valid_indices, scores):
                    if not math.isfinite(score):
                        raise FloatingPointError('Non-finite fixed-model log probability')
                    records[idx]["proxy_score"] = max(self.score_floor, float(score))
            if progress is not None:
                progress(completed, len(indices))
        self.last_records = records
        return sum(row["proxy_score"] for row in records) / len(records)

    def __call__(self, z, sample_seed):
        return self.evaluate(z, sample_seed)

    def state(self):
        return dict(p0=self.p0.detach().cpu(), projection=self.projection.detach().cpu())
