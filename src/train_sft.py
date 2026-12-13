"""LoRA SFT of a Gemma-3-4B-family model on verified teacher solutions (Unsloth, 4-bit base, T4-friendly).

python train_sft.py --base INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --data a.jsonl,b.jsonl --out run_dir \
    [--epochs 1] [--lr 2e-4] [--r 16] [--hub_repo user/name] [--private]

Writes run_dir/{adapter, merged, train_log.json, config.json}. Loss is computed on the assistant turn only.
"""
import argparse
import json
import os
import random
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True, help="comma-separated jsonl files with {'messages': [...]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--hub_repo", default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--no_merge", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from unsloth import FastModel  # must be imported before transformers/trl
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_len, load_in_4bit=True, full_finetuning=False
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.r,
        lora_alpha=args.r,
        lora_dropout=0,
        bias="none",
        random_state=args.seed,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    rows = []
    for p in args.data.split(","):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    random.Random(args.seed).shuffle(rows)
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False).removeprefix("<bos>") for r in rows]
    tk = getattr(tokenizer, "tokenizer", tokenizer)  # Gemma 3 gives a processor; count with its text tokenizer
    lens = [len(tk(t)["input_ids"]) for t in texts[:500]]
    print(f"{len(texts)} examples; mean tokens {sum(lens) / len(lens):.0f}, max {max(lens)}", flush=True)
    ds = Dataset.from_dict({"text": texts})

    bf16 = torch.cuda.is_bf16_supported()
    cfg = SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.ga,
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=args.seed,
        report_to="none",
        output_dir=os.path.join(args.out, "ckpt"),
        save_strategy="no",
        fp16=not bf16,
        bf16=bf16,
    )
    try:
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=cfg)
    except TypeError:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n")

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    json.dump(trainer.state.log_history, open(os.path.join(args.out, "train_log.json"), "w"))
    config = vars(args) | {"n_examples": len(rows), "train_minutes": round(minutes, 1),
                           "gpu": torch.cuda.get_device_name(0), "precision": "bf16" if bf16 else "fp16"}
    json.dump(config, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    print(f"trained in {minutes:.1f} min", flush=True)

    model.save_pretrained(os.path.join(args.out, "adapter"))
    tokenizer.save_pretrained(os.path.join(args.out, "adapter"))
    if not args.no_merge:
        model.save_pretrained_merged(os.path.join(args.out, "merged"), tokenizer)
    print("saved", flush=True)

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        for sub, repo in [("adapter", args.hub_repo + "-lora"), ("merged", args.hub_repo)]:
            path = os.path.join(args.out, sub)
            if not os.path.isdir(path):
                continue
            api.create_repo(repo, private=args.private, exist_ok=True)
            api.upload_folder(folder_path=path, repo_id=repo, commit_message="upload " + sub)
            print("pushed", repo, flush=True)


if __name__ == "__main__":
    main()
