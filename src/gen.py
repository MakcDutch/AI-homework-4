"""Batch generation CLI: one model load, several jobs.

Usage:
  python gen.py --model google/gemma-3-4b-it --jobs jobs.json [--backend vllm|hf] [--dtype float32] [--tp 2]

jobs.json: [{"input": "in.jsonl", "output": "out.jsonl", "n": 1, "temperature": 0.0, "max_tokens": 768}, ...]
in.jsonl lines: {"key": ..., "messages": [{"role": "user", "content": ...}, ...]}
out.jsonl lines: {"key": ..., "outputs": [str, ...]}

Runs in its own process so GPU memory is released when it exits.
"""
import argparse
import json
import os
import time


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chat_ids(tok, messages, enable_thinking=None):
    kw = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking  # Qwen3 chat template switch
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def patch_vllm_fp32_attention():
    """T4 (sm75) has 64 KB shared memory per block. vLLM's Triton attention for Gemma 3 (head size 256) uses
    32-token KV tiles; in float32 that needs 80 KB and the kernel fails to launch. Use 16-token tiles for 4-byte
    dtypes (48 KB). Patches the installed file once, before vLLM (and its worker processes) import it."""
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return
    path = os.path.join(list(spec.submodule_search_locations)[0], "v1", "attention", "ops", "triton_unified_attention.py")
    if not os.path.exists(path):
        print("attention patch: file not found, skipped", flush=True)
        return
    src = open(path, encoding="utf-8").read()
    marker = "# hw4-patch: fp32 tiles"
    if marker in src:
        return
    anchor = '    """Select tile size with Gemma3-specific optimization."""\n'
    if anchor not in src:
        print("attention patch: anchor not found, skipped", flush=True)
        return
    src = src.replace(anchor, anchor + f"    if element_size >= 4:  {marker}\n        return 16\n", 1)
    open(path, "w", encoding="utf-8").write(src)
    print("attention patch: fp32 tile size 16 applied", flush=True)


def run_vllm(args, jobs):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.dtype == "float32":
        patch_vllm_fp32_attention()
    from vllm import LLM, SamplingParams

    kw = dict(
        model=args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        seed=args.seed,
        enforce_eager=not args.cuda_graphs,  # CUDA-graph capture needs extra memory that a T4 does not have in fp32
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        trust_remote_code=True,
    )
    if args.tokenizer:
        kw["tokenizer"] = args.tokenizer
    llm = None
    # Gemma 3 checkpoints are multimodal: load only the language model (newer vLLM) or disable images
    for extra in ({"language_model_only": True}, {"limit_mm_per_prompt": {"image": 0}}, {}):
        try:
            llm = LLM(**extra, **kw)
            print("vLLM engine options:", extra, flush=True)
            break
        except Exception as e:  # text-only model or older vLLM
            print(f"LLM({list(extra)}) failed: {repr(e)[:300]}", flush=True)
            if not extra:
                raise
            import gc

            gc.collect()
    tok = llm.get_tokenizer()
    for job in jobs:
        rows = read_jsonl(job["input"])
        prompts = [{"prompt_token_ids": chat_ids(tok, r["messages"], args.enable_thinking)} for r in rows]
        t = float(job.get("temperature", 0.0))
        sp = SamplingParams(
            n=int(job.get("n", 1)),
            temperature=t,
            top_p=float(job.get("top_p", 0.95)) if t > 0 else 1.0,
            max_tokens=int(job.get("max_tokens", 768)),
            seed=args.seed,
        )
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        res = [{"key": r["key"], "outputs": [o.text for o in out.outputs]} for r, out in zip(rows, outs)]
        write_jsonl(job["output"], res)
        ntok = sum(len(o.token_ids) for out in outs for o in out.outputs)
        print(f"[vllm] {job['output']}: {len(rows)} prompts, {ntok} tokens, {time.time() - t0:.0f}s", flush=True)


def run_hf(args, jobs):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model.eval()
    eos = model.generation_config.eos_token_id
    for job in jobs:
        rows = read_jsonl(job["input"])
        ids = [chat_ids(tok, r["messages"], args.enable_thinking) for r in rows]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        n, t = int(job.get("n", 1)), float(job.get("temperature", 0.0))
        results = [None] * len(ids)
        bs = max(1, args.hf_batch // n)
        t0 = time.time()
        for s in range(0, len(order), bs):
            idx = order[s: s + bs]
            L = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for j, i in enumerate(idx):
                inp[j, L - len(ids[i]):] = torch.tensor(ids[i])
                att[j, L - len(ids[i]):] = 1
            with torch.no_grad():
                g = model.generate(
                    input_ids=inp.to(model.device),
                    attention_mask=att.to(model.device),
                    max_new_tokens=int(job.get("max_tokens", 768)),
                    do_sample=t > 0,
                    temperature=t if t > 0 else None,
                    top_p=float(job.get("top_p", 0.95)) if t > 0 else None,
                    top_k=None,
                    num_return_sequences=n,
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                )
            g = g[:, L:].cpu()
            for j, i in enumerate(idx):
                results[i] = [tok.decode(g[j * n + k], skip_special_tokens=True) for k in range(n)]
            print(f"  {s + len(idx)}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)
        write_jsonl(job["output"], [{"key": r["key"], "outputs": o} for r, o in zip(rows, results)])
        print(f"[hf] {job['output']}: {len(rows)} prompts, {time.time() - t0:.0f}s", flush=True)


def run_mock(args, jobs):
    """No-GPU dry run of the pipeline: deterministic fake outputs (no model, no answers)."""
    import random

    rnd = random.Random(args.seed)
    for job in jobs:
        rows = read_jsonl(job["input"])
        res = []
        for r in rows:
            outs = []
            for _ in range(int(job.get("n", 1))):
                x = rnd.randint(1, 20)
                outs.append(f"Міркую.\n```python\nfrom fractions import Fraction\nprint(Fraction({x}, 4))\n```\nВідповідь: {x}")
            res.append({"key": r["key"], "outputs": outs})
        write_jsonl(job["output"], res)
        print(f"[mock] {job['output']}: {len(rows)} prompts", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "mock"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max_model_len", type=int, default=3072)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=128)
    ap.add_argument("--max_batched_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cuda_graphs", action="store_true")
    ap.add_argument("--hf_batch", type=int, default=32)
    ap.add_argument("--enable_thinking", default=None, choices=[None, "true", "false"])
    args = ap.parse_args()
    if args.enable_thinking is not None:
        args.enable_thinking = args.enable_thinking == "true"
    with open(args.jobs) as f:
        jobs = json.load(f)
    t0 = time.time()
    {"vllm": run_vllm, "hf": run_hf, "mock": run_mock}[args.backend](args, jobs)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
