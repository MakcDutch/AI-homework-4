"""GRPO on verifiable answers (tool-use format), starting from the SFT LoRA adapter.

python train_grpo.py --init user/MamayLM-...-trainsyn-lora --data grpo_problems.jsonl --out run_dir \
    [--steps 100] [--lr 5e-6] [--num_gen 8] [--hub_repo user/name] [--private]

grpo_problems.jsonl: {"prompt": [chat messages], "answer": canonical answer, "statement": problem text}
Reward = 1 if the program in the completion runs and prints the reference answer (after canonical formatting),
plus a small format reward for exactly one ```python block. Writes run_dir/{adapter, merged, train_log.json, config.json}.
"""
import argparse
import json
import os
import time

import hw4lib as H


def completion_text(c):
    if isinstance(c, list):  # conversational format: [{"role": "assistant", "content": ...}]
        c = c[-1]["content"] if c else ""
    if isinstance(c, list):  # content parts
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def correctness_reward(prompts, completions, answer, statement, **kw):
    texts = [completion_text(c) for c in completions]
    ex = H.run_codes([H.extract_code(t) for t in texts], timeout=3, workers=4, start_method="spawn")  # no fork of a CUDA process
    out = []
    for e, a, s in zip(ex, answer, statement):
        pred = H.normalize(e["value"], s) if e["value"] is not None else None
        out.append(1.0 if pred == a else 0.0)
    return out


def format_reward(prompts, completions, **kw):
    out = []
    for c in completions:
        t = completion_text(c)
        n_py = t.count("```python")
        out.append(0.1 if n_py == 1 and t.count("```") == 2 and len(t) < 1500 else (-0.1 if n_py == 0 else 0.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="merged SFT model (a new LoRA is trained on top) or a LoRA adapter repo (continued)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--num_gen", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=4)
    ap.add_argument("--max_completion", type=int, default=320)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--hub_repo", default=None)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    model, tokenizer = FastModel.from_pretrained(model_name=args.init, max_seq_length=1024, load_in_4bit=True)
    if not hasattr(model, "peft_config"):
        model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                         finetune_attention_modules=True, finetune_mlp_modules=True,
                                         r=args.r, lora_alpha=args.r, lora_dropout=0, bias="none", random_state=args.seed)
    else:  # continue training the SFT adapter
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        FastModel.for_training(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train:,}", flush=True)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    ds = Dataset.from_list(rows).shuffle(seed=args.seed)
    print(f"{len(ds)} prompts available, {args.steps * args.prompts_per_step} used", flush=True)

    bf16 = torch.cuda.is_bf16_supported()
    cfg = GRPOConfig(
        output_dir=os.path.join(args.out, "ckpt"),
        learning_rate=args.lr,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        logging_steps=1,
        per_device_train_batch_size=args.num_gen,            # one prompt x num_gen completions per micro-step
        gradient_accumulation_steps=args.prompts_per_step,   # -> prompts_per_step prompts per optimizer step
        num_generations=args.num_gen,
        max_completion_length=args.max_completion,
        temperature=1.0,
        max_steps=args.steps,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        fp16=not bf16,
        bf16=bf16,
    )
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[correctness_reward, format_reward],
                          args=cfg, train_dataset=ds)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    json.dump(trainer.state.log_history, open(os.path.join(args.out, "train_log.json"), "w"))
    config = vars(args) | {"n_prompts_used": args.steps * args.prompts_per_step, "train_minutes": round(minutes, 1),
                           "gpu": torch.cuda.get_device_name(0), "precision": "bf16" if bf16 else "fp16",
                           "trainable_parameters": n_train}
    json.dump(config, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    print(f"trained in {minutes:.1f} min", flush=True)

    model.save_pretrained(os.path.join(args.out, "adapter"))
    tokenizer.save_pretrained(os.path.join(args.out, "adapter"))
    model.save_pretrained_merged(os.path.join(args.out, "merged"), tokenizer)
    print("saved", flush=True)
    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        for sub, repo in [("adapter", args.hub_repo + "-lora"), ("merged", args.hub_repo)]:
            api.create_repo(repo, private=args.private, exist_ok=True)
            api.upload_folder(folder_path=os.path.join(args.out, sub), repo_id=repo, commit_message="upload " + sub)
            print("pushed", repo, flush=True)


if __name__ == "__main__":
    main()
