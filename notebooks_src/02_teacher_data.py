# %% [markdown]
# # HW4 · 02 — Teacher solutions (distillation data from Qwen3)
#
# **Teacher:** `Qwen/Qwen3-8B` (open model, non-thinking mode). It is used **only to write training solutions**, never
# to answer test problems.
#
# **Problems:**
# * the train part of `train.csv` (the fixed validation split from notebook 01 is excluded);
# * synthetic problems from our own generators (`synth.py`, 29 skills, answers computed by code); any synthetic
#   statement that occurs in val or test is dropped.
#
# For each problem the teacher writes several solutions in the **same prompt format the student will see**:
# `pot` (plan + Python program) and `cot` (step-by-step text). A solution is kept only if it is **verified**: the program
# runs and prints the correct answer (pot) or the final `Відповідь:` equals the reference (cot) — rejection sampling.
# The teacher is also scored on the validation split for reference (val solutions are *not* used for training).
#
# **Kaggle settings:** GPU T4 ×2, Internet on, competition data, secret `HF_TOKEN`.

# %%
import os, json, subprocess, sys, time, re
OUT = "/kaggle/working/out02" if os.path.exists("/kaggle") else "out02"
os.makedirs(OUT, exist_ok=True)

TEACHER = "Qwen/Qwen3-8B"
BACKEND = "vllm"
HF_FALLBACK = ["--backend", "hf", "--hf_batch", "16"]  # 3rd attempt if vLLM fails twice ([] = no fallback)
DTYPE = "float16"     # Qwen3 is fine in float16
TP = 2
SYN_PER_SKILL = 150   # synthetic problems per skill (29 skills)
N_POT, N_COT = 4, 2   # samples per problem
SMOKE = False

# %%
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("No Kaggle secret HF_TOKEN:", e)
if BACKEND == "vllm":
    r = subprocess.run("pip install -q vllm 2>&1 | tail -3", shell=True, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])

# %%
# @@HW4LIB@@

# %%
# @@SYNTH@@

# %%
# @@GEN@@

# %%
import pandas as pd
import hw4lib as H, synth

train, test, sample = H.load_data()
tr_part, val = H.make_split(train)
titles = dict(zip(train.skill, train.skill_title))
syn = pd.DataFrame(synth.generate(per_skill=SYN_PER_SKILL, seed=2026,
                                  exclude=set(val.statement) | set(test.statement), titles=titles))
syn.to_csv(f"{OUT}/synthetic_problems.csv", index=False)
problems = pd.concat([tr_part.assign(source="train"), syn.assign(source="synthetic"), val.assign(source="val")],
                     ignore_index=True)[["id", "skill", "skill_title", "statement", "answer", "source"]]
if SMOKE:
    problems = problems.groupby("source").head(20)
print(problems.source.value_counts().to_dict())
syn.groupby("skill").head(1).head(8)[["skill", "statement", "answer"]]

# %%
jobs = []
for strat, n, mt in [("pot", N_POT, 768), ("cot", N_COT, 1024)]:
    rows = [{"key": r["id"], "messages": H.build_messages(strat, r)} for r in problems.to_dict("records")]
    H.write_jsonl(f"{OUT}/inputs/{strat}.jsonl", rows)
    out = f"{OUT}/gen/{strat}.jsonl"
    if not os.path.exists(out):
        jobs.append({"input": f"{OUT}/inputs/{strat}.jsonl", "output": out, "n": n, "temperature": 0.7,
                     "top_p": 0.8, "max_tokens": mt})
if jobs:
    json.dump(jobs, open(f"{OUT}/jobs.json", "w"))
    cmd = [sys.executable, "gen.py", "--model", TEACHER, "--jobs", f"{OUT}/jobs.json", "--backend", BACKEND,
           "--dtype", DTYPE, "--tp", str(TP), "--enable_thinking", "false", "--max_model_len", "2048"]
    for extra in ([], ["--gpu_mem", "0.78", "--max_num_seqs", "48", "--max_batched_tokens", "2048"], HF_FALLBACK):
        p = subprocess.run(cmd + extra, capture_output=True, text=True)
        open(f"{OUT}/log_teacher.txt", "a").write(p.stdout + "\n" + p.stderr)
        print("\n".join(l for l in p.stdout.splitlines() if l.startswith(("[vllm]", "[hf]", "done"))))
        if p.returncode == 0:
            break
        print("FAILED:", *[l for l in (p.stdout + p.stderr).splitlines() if "Error" in l][:12], sep="\n  ")
    else:
        print((p.stdout + p.stderr)[-3000:]); raise RuntimeError("teacher generation failed")

# %% [markdown]
# ## Verification (rejection sampling)

# %%
CJK = re.compile(r"[぀-ヿ一-鿿]")

def clean(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()

stmt = dict(zip(problems.id, problems.statement))
gold = dict(zip(problems.id, problems.answer))
verified = []
for strat, mode in [("pot", "code"), ("cot", "text")]:
    gens = H.read_jsonl(f"{OUT}/gen/{strat}.jsonl")
    for g in gens:
        g["outputs"] = [clean(t) for t in g["outputs"]]
    scored = H.score_generations(gens, stmt, mode)
    for g, s in zip(gens, scored.itertuples()):
        for k, (t, p) in enumerate(zip(g["outputs"], s.samples)):
            ok = p == gold[g["key"]]
            good_text = not CJK.search(t) and len(t) < 2500 and (mode == "text" or t.count("```") == 2)
            if mode == "text":
                good_text = good_text and "Відповідь" in t.split("\n")[-1]  # answer line is last
            verified.append({"id": g["key"], "strategy": strat, "k": k, "correct": ok, "clean": good_text,
                             "pred": p, "text": t})
ver = pd.DataFrame(verified).merge(problems[["id", "skill", "source"]], on="id")
ver.to_parquet(f"{OUT}/teacher_all.parquet")

# teacher accuracy (first sample, T=0.7) and share of problems with >=1 verified solution
stats = ver[ver.k == 0].groupby(["strategy", "source"])["correct"].mean().unstack() * 100
cov = ver[ver.correct & ver.clean].groupby(["strategy", "source"])["id"].nunique().unstack()
cov = cov / problems.groupby("source").size() * 100
print("teacher accuracy of sample 0, %"); display(stats.round(1))
print("problems with at least one verified clean solution, %"); display(cov.round(1))

# %%
per_skill_teacher = ver[(ver.k == 0) & (ver.source == "val")].groupby(["skill", "strategy"])["correct"].mean().unstack()
(per_skill_teacher * 100).round(0).sort_values("pot").head(10)

# %% [markdown]
# ## SFT datasets
# One verified solution per problem and format (the first correct clean sample), chat format with the student's prompt.
# Files: `sft_{pot,cot}_{train,synthetic}.jsonl` → combined in notebook 03 (train-only vs train+synthetic ablation).

# %%
probs = problems.set_index("id")
for strat in ["pot", "cot"]:
    for src in ["train", "synthetic"]:
        best = (ver[(ver.strategy == strat) & (ver.source == src) & ver.correct & ver.clean]
                .sort_values(["id", "k"]).groupby("id").head(1))
        rows = []
        for r in best.itertuples():
            msgs = H.build_messages(strat, probs.loc[r.id].to_dict() | {"id": r.id})
            msgs.append({"role": "assistant", "content": r.text})
            rows.append({"id": r.id, "skill": r.skill, "messages": msgs})
        H.write_jsonl(f"{OUT}/sft_{strat}_{src}.jsonl", rows)
        print(f"sft_{strat}_{src}: {len(rows)} examples")

ex = H.read_jsonl(f"{OUT}/sft_pot_train.jsonl")[0]
print(ex["messages"][-1]["content"])

# %% [markdown]
# Few-shot exemplars with teacher solutions (for a `fewshot_teacher` prompting strategy) come from the same files:
# only train-part problems are used as exemplars.

# %%
subprocess.run(f"cd {os.path.dirname(os.path.abspath(OUT))} && zip -qr out02.zip {os.path.basename(OUT)} -x '*/inputs/*' -x '*/gen/*'", shell=True)
print(sorted(os.listdir(OUT)))
