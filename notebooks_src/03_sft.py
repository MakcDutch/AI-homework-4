# %% [markdown]
# # HW4 · 03 — LoRA SFT on verified teacher solutions (distillation Qwen3-8B → MamayLM-4B)
#
# * Base: `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` (better than Gemma-3-4B-it on validation in notebook 01).
# * Data: verified Qwen3-8B solutions from notebook 02, both formats (`pot` = plan + Python, `cot` = text), with
#   the exact prompts used at inference. Loss only on the assistant answer.
# * QLoRA with Unsloth (4-bit base, LoRA r=16 on attention+MLP of the language model, fp16 on T4).
# * Two runs for the **synthetic-data ablation**: `train` (train-part problems only) vs `trainsyn` (+ synthetic
#   problems from our generators). Both are evaluated on the same validation split in notebook 04.
# * Adapters and merged 16-bit weights are pushed to the Hugging Face Hub.
#
# **Kaggle settings:** GPU T4 (one is enough), Internet on, **Add Input → the output of notebook 02**,
# secret `HF_TOKEN` with **write** access.

# %%
import os, json, subprocess, sys, glob, shutil
OUT = "/kaggle/working/out03" if os.path.exists("/kaggle") else "out03"
os.makedirs(OUT, exist_ok=True)

BASE = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
VARIANTS = {  # name: (data files from notebook 02, epochs)
    "train":    (["sft_pot_train", "sft_cot_train"], 2),
    "trainsyn": (["sft_pot_train", "sft_cot_train", "sft_pot_synthetic", "sft_cot_synthetic"], 1),
}
LR, RANK = 2e-4, 16
PRIVATE = True        # make the repos public before the deadline (required for grading)
REPO_PREFIX = "MamayLM-4B-uk-school-math"
KEEP_MERGED = False   # merged weights are ~9 GB; they are on the Hub after the push

# %%
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("No Kaggle secret HF_TOKEN:", e)
r = subprocess.run("pip install -q unsloth 2>&1 | tail -3", shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])

# %%
# @@TRAIN@@

# %%
def find(name):
    c = glob.glob(f"/kaggle/input/**/{name}.jsonl", recursive=True) + glob.glob(f"out02/{name}.jsonl")
    assert c, f"{name}.jsonl not found — add the output of notebook 02 as input"
    return c[0]

from huggingface_hub import whoami
HF_USER = whoami(token=os.environ.get("HF_TOKEN"))["name"]
print("HF user:", HF_USER)
for name, (files, ep) in VARIANTS.items():
    n = sum(sum(1 for _ in open(find(f))) for f in files)
    print(f"{name}: {n} examples, {ep} epoch(s)")

# %%
results = {}
for name, (files, ep) in VARIANTS.items():
    run = f"{OUT}/{name}"
    repo = f"{HF_USER}/{REPO_PREFIX}-{name}"
    if os.path.exists(f"{run}/config.json"):
        print(name, "already trained"); results[name] = repo; continue
    cmd = [sys.executable, "train_sft.py", "--base", BASE, "--data", ",".join(find(f) for f in files),
           "--out", run, "--epochs", str(ep), "--lr", str(LR), "--r", str(RANK), "--hub_repo", repo]
    if PRIVATE:
        cmd.append("--private")
    print(" ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    open(f"{OUT}/log_{name}.txt", "w").write(p.stdout + "\n" + p.stderr)
    print("\n".join(l for l in p.stdout.splitlines() if any(k in l for k in ("examples", "trained", "pushed", "saved"))))
    if p.returncode != 0:
        print((p.stdout + p.stderr)[-5000:]); raise RuntimeError(f"training {name} failed")
    results[name] = repo
    if not KEEP_MERGED:
        shutil.rmtree(f"{run}/merged", ignore_errors=True)
        shutil.rmtree(f"{run}/ckpt", ignore_errors=True)
json.dump(results, open(f"{OUT}/hub_repos.json", "w"), indent=1)
results

# %% [markdown]
# ## Training loss

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3.5))
for name in VARIANTS:
    log = [x for x in json.load(open(f"{OUT}/{name}/train_log.json")) if "loss" in x]
    ax.plot([x["epoch"] for x in log], [x["loss"] for x in log], lw=2, label=name)
ax.set_xlabel("epoch"); ax.set_ylabel("train loss (assistant tokens)")
ax.grid(alpha=0.3); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/train_loss.png", dpi=150); plt.show()
for name in VARIANTS:
    print(name, json.load(open(f"{OUT}/{name}/config.json")))

# %%
subprocess.run(f"cd {os.path.dirname(os.path.abspath(OUT))} && zip -qr out03.zip {os.path.basename(OUT)} -x '*/merged/*' -x '*/ckpt/*'", shell=True)
print(sorted(os.listdir(OUT)))
