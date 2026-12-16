"""Score held-out synthetic comparisons using frozen checkpoints only."""
import json, csv, math, gc, statistics, zipfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm

def run(root):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Device',device,flush=True)
    rows=json.loads((root/'heldout.json').read_text())['items']
    assert len(rows)==256 and all(d['sg']>d['sx']>=d['so'] for d in rows)
    assert len({tuple(d[k]) for d in rows for k in ['x','good','other']})==768
    result=[]
    details=[]
    for i,name in enumerate(['sft','fixed','diagonal','diagonal_vr'],1):
        path=root/name
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,use_safetensors=True,
            attn_implementation='eager',torch_dtype=torch.float32).to(device).eval()
        tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        scores=[]
        prompts=['<inc> '+json.dumps(d['x'])+'\n' for d in rows for k in ('good','other')]
        targets=[json.dumps(d[k]) for d in rows for k in ('good','other')]
        with torch.inference_mode():
            for start in tqdm(range(0,len(targets),8),desc=f'{i}/4 {name}'):
                scores.extend(target_log_scores(model,tokenizer,prompts[start:start+8],targets[start:start+8]))
        margins=[scores[j]-scores[j+1] for j in range(0,len(scores),2)]
        assert len(margins)==256 and all(map(math.isfinite,margins))
        wins=sum(v>0 for v in margins)
        ties=margins.count(0)
        result.append(dict(model=name,n=len(margins),wins=wins,ties=ties,accuracy=(wins+.5*ties)/len(margins),
                           mean_logprob_gap=statistics.mean(margins)))
        print(result[-1],flush=True)
        details.extend(dict(model=name,index=j,good_score=scores[2*j],other_score=scores[2*j+1],gap=v) for j,v in enumerate(margins))
        del model,tokenizer
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        for filename,data in [('frozen_summary.csv',result),('frozen_details.csv',details)]:
            with open(filename,'w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    with zipfile.ZipFile('frozen_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for file in ('frozen_summary.csv','frozen_details.csv'): z.write(file)
        z.write(root/'heldout.json','heldout.json')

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



if __name__=='__main__': run(Path('r3_eval'))
