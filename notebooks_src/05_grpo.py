# %% [markdown]
# # HW4 · 05 — GRPO on verifiable answers (bonus: reasoning RL)
#
# * Start: the SFT `trainsyn` model (merged weights from the Hub, loaded in 4-bit); a new LoRA is trained
#   on top with GRPO (TRL `GRPOTrainer` + Unsloth).
# * Task format: tool use (`pot`) — the completion's program is executed; **reward 1** if it prints the reference answer
#   (after canonical formatting), **+0.1** for exactly one ```python block (−0.1 for no code).
# * Prompts: train-part problems + fresh synthetic problems (new seed; statements from val/test removed), sampled with
#   more weight on skills where the SFT model still makes mistakes on validation (`per_skill_val.csv` from notebook 04).
#   After SFT the remaining tool-use errors are mostly misuse of `Fraction` (e.g. a GCD via `limit_denominator`, the
#   fractional part of a mixed number as `numerator / denominator`) in F-REDUCE / F-MIXED.
#   Groups where all 8 completions are right carry no learning signal, so focusing on weak skills matters.
# * Result is pushed to the Hub as `...-grpo` and evaluated with notebook 04 (`REPOS_FILE = "hub_repos_grpo.json"`).
#
# **Kaggle settings:** GPU T4, Internet on, competition data, **outputs of notebooks 03 and 04 as inputs**,
# secret `HF_TOKEN` with write access.

# %%
import os, json, subprocess, sys, glob, shutil
OUT = "/kaggle/working/out05" if os.path.exists("/kaggle") else "out05"
os.makedirs(OUT, exist_ok=True)

INIT_NAME = "trainsyn"  # best SFT model in notebook 04 (both reach 100% with adaptive SC; trainsyn is better greedy: pot 99.0 vs 97.7, cot 95.1 vs 90.5)
STEPS = 100           # optimizer steps
PROMPTS_PER_STEP = 4  # x 8 completions each
LR = 5e-6
PRIVATE = True
REPO_PREFIX = "MamayLM-4B-uk-school-math"

# %%
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("No Kaggle secret HF_TOKEN:", e)
r = subprocess.run("pip install -q unsloth 2>&1 | tail -3", shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])

# %%
# @@HW4LIB@@

# %%
# @@SYNTH@@

# %%
# @@GRPO@@

# %%
import pandas as pd
import hw4lib as H, synth

def find(pattern):
    c = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(f"out0*/{pattern}")
    return c[0] if c else None

train, test, sample = H.load_data()
tr_part, val = H.make_split(train)
repos = json.load(open(find("out03/hub_repos.json")))
summ = pd.read_csv(find("out04/summary_val.csv")) if find("out04/summary_val.csv") else None
if INIT_NAME is None and summ is None:
    INIT_NAME = "trainsyn"
if INIT_NAME is None:
    s = summ[(summ.method == "adaptive_sc") & summ.model.str.startswith("sft_")].sort_values("acc", ascending=False)
    INIT_NAME = s.iloc[0].model.removeprefix("sft_")
INIT = repos[INIT_NAME]
print("GRPO starts from", INIT)

# skill weights from the validation errors of this model: (1 - acc greedy pot) + 0.5 (1 - acc greedy cot) + 0.02
# (pot errors matter most: GRPO trains the tool-use format; cot errors mark skills that are hard in general)
ps = find("out04/per_skill_val.csv")
w = {}
if ps:
    t = pd.read_csv(ps, index_col=0)
    pc, cc = f"sft_{INIT_NAME}:pot", f"sft_{INIT_NAME}:cot"
    if pc in t and cc in t:
        w = ((1 - t[pc]) + 0.5 * (1 - t[cc]) + 0.02).to_dict()
print("skill weights:", {k: round(v, 2) for k, v in sorted(w.items(), key=lambda x: -x[1])[:10]})

# %%
titles = dict(zip(train.skill, train.skill_title))
syn = pd.DataFrame(synth.generate(per_skill=120, seed=777, exclude=set(val.statement) | set(test.statement), titles=titles))
pool = pd.concat([tr_part[["id", "skill", "skill_title", "statement", "answer"]], syn], ignore_index=True)
pool["w"] = pool.skill.map(w).fillna(0.02) if w else 1.0
n_need = int(STEPS * PROMPTS_PER_STEP * 1.2)
chosen = pool.sample(n=min(n_need, len(pool)), weights="w", random_state=0)
rows = [{"prompt": H.build_messages("pot", r), "answer": r["answer"], "statement": r["statement"], "skill": r["skill"]}
        for r in chosen.to_dict("records")]
H.write_jsonl(f"{OUT}/grpo_problems.jsonl", rows)
print(len(rows), "prompts;", chosen.skill.value_counts().head(8).to_dict())

# %%
from huggingface_hub import whoami
HF_USER = whoami(token=os.environ.get("HF_TOKEN"))["name"]
repo = f"{HF_USER}/{REPO_PREFIX}-grpo"
run = f"{OUT}/grpo"
cmd = [sys.executable, "train_grpo.py", "--init", INIT, "--data", f"{OUT}/grpo_problems.jsonl", "--out", run,
       "--steps", str(STEPS), "--prompts_per_step", str(PROMPTS_PER_STEP), "--lr", str(LR), "--hub_repo", repo]
if PRIVATE:
    cmd.append("--private")
print(" ".join(cmd))
p = subprocess.run(cmd, capture_output=True, text=True)
open(f"{OUT}/log_grpo.txt", "w").write(p.stdout + "\n" + p.stderr)
print("\n".join(l for l in p.stdout.splitlines() if any(k in l for k in ("trainable", "prompts", "trained", "pushed", "saved"))))
if p.returncode != 0:
    print((p.stdout + p.stderr)[-5000:]); raise RuntimeError("GRPO failed")
json.dump({"grpo": repo}, open(f"{OUT}/hub_repos_grpo.json", "w"))
shutil.rmtree(f"{run}/merged", ignore_errors=True)
shutil.rmtree(f"{run}/ckpt", ignore_errors=True)

# %% [markdown]
# ## Reward during training

# %%
import matplotlib.pyplot as plt
log = [x for x in json.load(open(f"{run}/train_log.json")) if any("reward" in k for k in x)]
keys = [k for k in log[0] if "correctness" in k and k.endswith("mean")] or [k for k in log[0] if k == "reward"]
k = keys[0]
y = pd.Series([x[k] for x in log])
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(y.values, lw=1, alpha=0.35, color="#4C72B0")
ax.plot(y.rolling(10, min_periods=1).mean().values, lw=2, color="#4C72B0", label="correctness reward, rolling mean of 10 steps")
ax.set_xlabel("optimizer step"); ax.set_ylabel("mean reward of sampled completions")
ax.grid(alpha=0.3); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f"{OUT}/grpo_reward.png", dpi=150); plt.show()
print("first 10 steps:", round(y.head(10).mean(), 3), "| last 10 steps:", round(y.tail(10).mean(), 3))
zero_std = [x.get("frac_reward_zero_std") for x in log if "frac_reward_zero_std" in x]
if zero_std:
    print("share of groups with identical rewards (no signal):", round(sum(zero_std) / len(zero_std), 3))

# %%
subprocess.run(f"cd {os.path.dirname(os.path.abspath(OUT))} && zip -qr out05.zip {os.path.basename(OUT)} -x '*/adapter/*'", shell=True)
print(sorted(os.listdir(OUT)))
