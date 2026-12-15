"""Prompt selection, model loading, sampling and policy-score extraction for the LLM experiments.

The policy is the same for sampling and for gradients:
    pi(y_t | q, y_<t) = softmax(logits / T)[y_t], T = 0.7, no top-k/top-p, no repetition penalty, fp32.
    log pi(y | q) sums over the response tokens (including the sampled EOS), not the prompt.

The score s = grad log pi(y|q) is taken only w.r.t. the last transformer block and the final
norm (~46.8M params) and compressed to D = 16384 with a fixed CountSketch. The sketch is linear,
so the estimator identities still hold for the sketched scores, and E||Sx||^2 = ||x||^2.
Variances reported in the project are of this sketched gradient, not the full-model gradient.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from paths import ROOT, CACHE  # noqa: E402


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    path = Path(path).resolve()
    cfg["_config_path"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
    return cfg


def select_prompts(cfg: dict) -> pd.DataFrame:
    """Random (seeded) choice of dev / eval prompts from the GSM8K train split."""
    df = pd.read_parquet(ROOT / cfg["dataset_path"])
    perm = np.random.default_rng(cfg["prompt_selection_seed"]).permutation(len(df))
    n_dev, n_eval = cfg["n_dev_prompts"], cfg["n_eval_prompts"]
    rows = []
    for rank, idx in enumerate(perm[: n_dev + n_eval]):
        role = "dev" if rank < n_dev else "eval"
        batch = -1 if role == "dev" else (rank - n_dev) // cfg["batch_size_N"]
        rows.append(dict(prompt_id=f"gsm8k-{cfg['dataset_split']}-{int(idx):04d}",
                         dataset_index=int(idx), dataset_split=cfg["dataset_split"],
                         role=role, eval_batch=batch, rank=rank,
                         question=df.iloc[idx]["question"], answer=df.iloc[idx]["answer"]))
    return pd.DataFrame(rows)


def pool_of(response_idx: int, cfg: dict) -> str:
    p, r = cfg["pools"]["pilot"], cfg["pools"]["reference"]
    if response_idx < p:
        return "pilot"
    if response_idx < p + r:
        return "reference"
    return "eval"


def n_responses_per_prompt(cfg: dict) -> int:
    return sum(cfg["pools"].values())


def load_model(cfg: dict, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model_path"])
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model_path"], dtype=dtype,
                                                 attn_implementation="sdpa").to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return tok, model


def build_prompt_ids(tok, question: str, cfg: dict) -> list[int]:
    msgs = [{"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def clean_generation_config(model, cfg: dict):
    """Plain sampling config. The checkpoint's generation_config.json sets top_k=20, top_p=0.8
    and repetition_penalty=1.1, so everything is overridden explicitly here."""
    from transformers import GenerationConfig
    s = cfg["sampling"]
    return GenerationConfig(
        do_sample=True, temperature=s["temperature"], top_p=1.0, top_k=0,
        repetition_penalty=1.0, max_new_tokens=s["max_new_tokens"],
        eos_token_id=[151645, 151643], pad_token_id=151643, bos_token_id=151643,
        num_beams=1, use_cache=True, min_p=None, typical_p=1.0, epsilon_cutoff=0.0,
        eta_cutoff=0.0, no_repeat_ngram_size=0, renormalize_logits=False,
    )


EOS_IDS = (151645, 151643)


def trim_response(ids: list[int]) -> tuple[list[int], bool]:
    """Cut after the first EOS. Returns (ids, truncated)."""
    for i, t in enumerate(ids):
        if t in EOS_IDS:
            return ids[: i + 1], False
    return ids, True


@torch.no_grad()
def generate_chunk(model, prompt_ids, n, seed, gen_cfg, device, return_scores=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    inp = torch.tensor([prompt_ids] * n, device=device)
    att = torch.ones_like(inp)
    t0 = time.perf_counter()
    out = model.generate(input_ids=inp, attention_mask=att, generation_config=gen_cfg,
                         return_dict_in_generate=True, output_scores=return_scores)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    seqs = out.sequences[:, len(prompt_ids):].tolist()
    return seqs, dt, (out.scores if return_scores else None)


def grad_subset_params(model, cfg: dict):
    assert cfg["grad_subset"] == "last_block_plus_final_norm"
    last = len(model.model.layers) - 1
    named = [(f"model.layers.{last}.{n}", p) for n, p in model.model.layers[last].named_parameters()]
    named.append(("model.norm.weight", model.model.norm.weight))
    return named


class CountSketch:
    """Fixed linear map R^P -> R^D with random bucket h(j) and random sign sigma(j)."""

    def __init__(self, num_params: int, dim: int, seed: int, device):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.idx = torch.randint(0, dim, (num_params,), generator=g, dtype=torch.int64).to(torch.int32).to(device)
        self.sign = (torch.randint(0, 2, (num_params,), generator=g, dtype=torch.int8) * 2 - 1).to(device)
        self.dim = dim

    def __call__(self, flat: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, dtype=torch.float32, device=flat.device)
        out.index_add_(0, self.idx, flat * self.sign)
        return out


class ScoreExtractor:
    def __init__(self, model, cfg: dict, device):
        self.model, self.cfg, self.device = model, cfg, device
        self.named = grad_subset_params(model, cfg)
        self.params = [p for _, p in self.named]
        for p in self.params:
            p.requires_grad_(True)
        self.num_params = sum(p.numel() for p in self.params)
        self.sketch = CountSketch(self.num_params, cfg["sketch_dim"], cfg["sketch_seed"], device)
        self.T = cfg["sampling"]["temperature"]
        self._snapshot = [p.detach().clone() for p in self.params]

    def params_unchanged(self) -> bool:
        return all(torch.equal(a, p.detach()) for a, p in zip(self._snapshot, self.params))

    def score(self, prompt_ids: list[int], resp_ids: list[int]):
        t0 = time.perf_counter()
        P, L = len(prompt_ids), len(resp_ids)
        ids = torch.tensor([prompt_ids + resp_ids], device=self.device)
        hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        h = hidden[P - 1 : P + L - 1]  # positions that predict the response tokens
        logits = self.model.lm_head(h).float() / self.T
        logp_tok = torch.log_softmax(logits, dim=-1).gather(1, ids[0, P:].unsqueeze(1)).squeeze(1)
        logp = logp_tok.sum()
        grads = torch.autograd.grad(logp, self.params)
        flat = torch.cat([g.reshape(-1).float() for g in grads])
        sq = float(flat.double().pow(2).sum())
        finite = bool(torch.isfinite(flat).all())
        sk = self.sketch(flat)
        torch.cuda.synchronize()
        return dict(sketch=sk.cpu().numpy(), sqnorm_exact=sq, logprob=float(logp),
                    logprob_tokens=logp_tok.detach().cpu().numpy(), n_tokens=L,
                    finite=finite, seconds=time.perf_counter() - t0)


def describe_param_space(extractor: ScoreExtractor) -> dict:
    return dict(subset=extractor.cfg["grad_subset"],
                tensors=[(n, list(p.shape), p.numel()) for n, p in extractor.named],
                num_params=extractor.num_params, sketch="CountSketch",
                sketch_dim=extractor.cfg["sketch_dim"], sketch_seed=extractor.cfg["sketch_seed"])


def resp_path(cfg, pid):
    return CACHE / "responses" / cfg["run_name"] / f"{pid}.json"


def score_path(cfg, pid):
    return CACHE / "policy_scores" / cfg["run_name"] / f"{pid}.npz"


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def log(msg: str, logfile: Path | None = None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        with open(logfile, "a") as f:
            f.write(line + "\n")
