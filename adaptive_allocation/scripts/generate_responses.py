"""Sample responses, compute rewards and policy scores for the selected prompts.

    python scripts/generate_responses.py --config configs/main_experiment.yaml --gpu 0 \
        --worker 0 --num-workers 2 [--stage all|generate|score]

Prompts are split between workers by rank % num_workers. Each prompt is saved to
cache/responses/<run>/<pid>.json and cache/policy_scores/<run>/<pid>.npz, and prompts that are
already done are skipped, so the script can be restarted.
Chunk c of the prompt with dataset index i is sampled with seed
    generation_seed * 1_000_003 + i * 1009 + c.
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
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--stage", default="all", choices=["all", "generate", "score"])
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    import llm_core as C
    from paths import LOGS, RESULTS  # noqa: F401
    from verify_rewards import score_response

    cfg = C.load_config(args.config)
    logfile = LOGS / f"{cfg['run_name']}_worker{args.worker}_gpu{args.gpu}.log"
    prompts = C.select_prompts(cfg)
    mine = prompts[prompts["rank"] % args.num_workers == args.worker]
    n_total = C.n_responses_per_prompt(cfg)
    device = "cuda:0"
    tok, model = C.load_model(cfg, device)
    gen_cfg = C.clean_generation_config(model, cfg)
    extractor = C.ScoreExtractor(model, cfg, device) if args.stage in ("all", "score") else None
    C.log(f"worker {args.worker}/{args.num_workers} on physical GPU {args.gpu}: {len(mine)} prompts, "
          f"{n_total} responses each", logfile)

    for _, row in mine.iterrows():
        pid = row.prompt_id
        rpath, spath = C.resp_path(cfg, pid), C.score_path(cfg, pid)
        prompt_ids = C.build_prompt_ids(tok, row.question, cfg)
        # sampling
        if args.stage in ("all", "generate") and not rpath.exists():
            t0 = time.time()
            bs = cfg["gen_batch_size"]
            responses = []
            for c, start in enumerate(range(0, n_total, bs)):
                n = min(bs, n_total - start)
                seed = cfg["generation_seed"] * 1_000_003 + row.dataset_index * 1009 + c
                try:
                    seqs, dt, _ = C.generate_chunk(model, prompt_ids, n, seed, gen_cfg, device)
                except torch.cuda.OutOfMemoryError:
                    # out of memory: split the chunk, the seeds used are stored in the record
                    torch.cuda.empty_cache()
                    C.log(f"OOM on {pid} chunk {c} (n={n}); splitting into sub-chunks of {max(1, n // 4)}", logfile)
                    seqs, dt, sub = [], 0.0, max(1, n // 4)
                    for k, s0 in enumerate(range(0, n, sub)):
                        sq, d, _ = C.generate_chunk(model, prompt_ids, min(sub, n - s0), seed * 100 + k, gen_cfg, device)
                        seqs += sq
                        dt += d
                    seed = f"{seed}x100+k(sub={sub})"
                for j, raw in enumerate(seqs):
                    ids, truncated = C.trim_response(raw)
                    text = tok.decode(ids, skip_special_tokens=True)
                    ridx = start + j
                    rec = dict(prompt_id=pid, response_id=f"{pid}-r{ridx:03d}", response_idx=ridx,
                               pool=C.pool_of(ridx, cfg), dataset_split=row.dataset_split,
                               dataset_index=int(row.dataset_index), response=text,
                               token_ids=ids, input_tokens=len(prompt_ids), output_tokens=len(ids),
                               truncated=truncated, chunk=c, chunk_seed=seed, chunk_size=n,
                               chunk_seconds=dt, gen_seconds_amortized=dt / n)
                    rec.update(score_response(text, row.answer, truncated))
                    responses.append(rec)
            shard = dict(prompt_id=pid, dataset_index=int(row.dataset_index), role=row.role,
                         eval_batch=int(row.eval_batch), question=row.question, answer=row.answer,
                         prompt_text=tok.decode(prompt_ids), prompt_token_ids=prompt_ids,
                         model=cfg["model_path"], sampling=cfg["sampling"], dtype=cfg["dtype"],
                         generation_seed=cfg["generation_seed"], gpu=args.gpu, responses=responses)
            C.atomic_write_text(rpath, json.dumps(shard))
            acc = np.mean([r["reward"] for r in responses])
            toks = sum(r["output_tokens"] for r in responses)
            C.log(f"GEN {pid} ({row.role}) acc={acc:.3f} tokens={toks} "
                  f"trunc={sum(r['truncated'] for r in responses)} {time.time()-t0:.1f}s", logfile)
        # policy scores
        if args.stage in ("all", "score") and rpath.exists() and not spath.exists():
            shard = json.loads(rpath.read_text())
            t0 = time.time()
            out = {k: [] for k in ("sketch", "sqnorm_exact", "logprob", "n_tokens", "finite", "seconds")}
            for r in shard["responses"]:
                s = extractor.score(shard["prompt_token_ids"], r["token_ids"])
                for k in out:
                    out[k].append(s[k])
            assert extractor.params_unchanged()
            spath.parent.mkdir(parents=True, exist_ok=True)
            tmp = spath.with_suffix(".tmp.npz")
            np.savez(tmp, sketch=np.stack(out["sketch"]).astype(np.float32),
                     sqnorm_exact=np.array(out["sqnorm_exact"]), logprob=np.array(out["logprob"]),
                     n_tokens=np.array(out["n_tokens"]), finite=np.array(out["finite"]),
                     seconds=np.array(out["seconds"]),
                     reward=np.array([r["reward"] for r in shard["responses"]]),
                     response_idx=np.array([r["response_idx"] for r in shard["responses"]]),
                     backward_passes=len(shard["responses"]))
            os.replace(tmp, spath)
            C.log(f"SCORE {pid} n={len(out['seconds'])} {time.time()-t0:.1f}s "
                  f"mean_sqnorm={np.mean(out['sqnorm_exact']):.3g} all_finite={all(out['finite'])}", logfile)
    C.log(f"worker {args.worker} done", logfile)


if __name__ == "__main__":
    main()
