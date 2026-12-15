"""Quick check on one GPU before the full run: speed, memory, and that the sampling policy
matches the policy used for the gradients.

    python scripts/smoke_test.py --gpu 0      ->  results/smoke/smoke_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--config", default="configs/smoke_test.yaml")
    ap.add_argument("--gen-batch", type=int, default=64)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import llm_core as C
    from paths import LOGS, RESULTS  # noqa: F401
    from verify_rewards import score_response

    cfg = C.load_config(C.ROOT / args.config)
    rep = {}
    dev = "cuda:0"
    t0 = time.time()
    tok, model = C.load_model(cfg, dev)
    rep["model_load_s"] = time.time() - t0
    rep["model_mem_GB"] = torch.cuda.memory_allocated() / 1e9
    gen_cfg = C.clean_generation_config(model, cfg)
    prompts = C.select_prompts(cfg)
    row = prompts.iloc[0]
    pids = C.build_prompt_ids(tok, row.question, cfg)
    rep["prompt_text"] = tok.decode(pids)
    rep["prompt_tokens"] = len(pids)

    # 1. log-probs from generate() should match the teacher-forced softmax(logits / T)
    seqs, dt, scores = C.generate_chunk(model, pids, 4, 7, gen_cfg, dev, return_scores=True)
    ex = C.ScoreExtractor(model, cfg, dev)
    diffs, fulldiffs, n_neg_inf = [], [], 0
    for b, raw in enumerate(seqs):
        ids, trunc = C.trim_response(raw)
        gen_lp = torch.stack([torch.log_softmax(scores[t][b].float(), -1)[ids[t]] for t in range(len(ids))])
        n_neg_inf += int(sum(torch.isinf(scores[t][b]).sum().item() for t in range(0, len(ids), 50)))
        s = ex.score(pids, ids)
        diffs.append(float(np.abs(gen_lp.cpu().numpy() - s["logprob_tokens"]).max()))
        # compare full distributions at a few positions
        with torch.no_grad():
            full = torch.tensor([pids + ids], device=dev)
            lg = model(input_ids=full).logits[0, len(pids) - 1: len(pids) + len(ids) - 1].float() / cfg["sampling"]["temperature"]
            tf = torch.log_softmax(lg, -1)
            for t in range(0, len(ids), max(1, len(ids) // 5)):
                fulldiffs.append(float((torch.softmax(scores[t][b].float(), -1) - tf[t].exp()).abs().sum()))
    rep["policy_consistency"] = dict(
        max_abs_token_logprob_diff=max(diffs), max_total_variation_x2=max(fulldiffs),
        neg_inf_entries_in_processed_scores=n_neg_inf,
        note="-inf entries in the generate() scores would mean some top-k/top-p truncation is active")
    del scores
    torch.cuda.empty_cache()

    # 2. generation speed
    torch.cuda.reset_peak_memory_stats()
    seqs, dt, _ = C.generate_chunk(model, pids, args.gen_batch, 11, gen_cfg, dev)
    trimmed = [C.trim_response(s) for s in seqs]
    ntok = sum(len(i) for i, _ in trimmed)
    rewards = [score_response(tok.decode(i, skip_special_tokens=True), row.answer)["reward"] for i, _ in trimmed]
    rep["generation"] = dict(batch=args.gen_batch, seconds=dt, tokens=ntok, tok_per_s=ntok / dt,
                             resp_per_s=args.gen_batch / dt, mean_len=ntok / args.gen_batch,
                             max_len=max(len(i) for i, _ in trimmed), truncated=sum(t for _, t in trimmed),
                             accuracy=float(np.mean(rewards)), peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)

    # 3. score extraction: speed, determinism, finite values, weights unchanged
    torch.cuda.reset_peak_memory_stats()
    times, sq, sk = [], [], []
    for i, _ in trimmed[:16]:
        s = ex.score(pids, i)
        times.append(s["seconds"]); sq.append(s["sqnorm_exact"]); sk.append(s["sketch"])
        assert s["finite"]
    s_again = ex.score(pids, trimmed[0][0])
    sk = np.stack(sk)
    rep["scoring"] = dict(n=16, mean_s=float(np.mean(times[1:])), resp_per_s=1 / float(np.mean(times[1:])),
                          peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
                          reproducible_max_abs_diff=float(np.abs(s_again["sketch"] - sk[0]).max()),
                          sketch_sqnorm_over_exact=(np.sum(sk ** 2, 1) / np.array(sq)).tolist(),
                          exact_sqnorm=sq, params_unchanged=ex.params_unchanged(),
                          param_space=C.describe_param_space(ex))
    rep["storage_per_response_bytes"] = cfg["sketch_dim"] * 4
    rep["examples"] = [dict(reward=rewards[k], text=tok.decode(trimmed[k][0], skip_special_tokens=True)[-400:])
                       for k in range(3)]
    out = RESULTS / "smoke" / "smoke_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("examples", "prompt_text")}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
