# %% [markdown]
# # HW4 · 01 — Inference & prompting strategies
#
# Both allowed models (Gemma-3-4B-it and MamayLM-Gemma-3-4B) are evaluated on the **same fixed validation
# split** (20% of `train.csv`, stratified by skill, seed 42) with several prompting strategies:
#
# | strategy | what the model does | samples |
# |---|---|---|
# | `direct` | answer only, no reasoning | 1, greedy |
# | `cot` | step-by-step reasoning in Ukrainian, ends with `Відповідь: <число>` | 1, greedy |
# | `cot_notopic` | the same without the `Тема:` line (ablation: does the skill title help?) | 1, greedy |
# | `fewshot` | `cot` + 3 solved train problems of the same skill (intermediate values + answer) | 1, greedy |
# | `pot` | tool use: short plan + Python program; **we execute the code** and read the printed number | 1, greedy |
# | `cot_sc`, `pot_sc` | self-consistency: 5 samples at T=0.7, majority vote | 5 |
#
# Answers are normalized to the competition's canonical format by `hw4lib.canonical` (integer / decimal with a dot /
# irreducible fraction). The format is chosen from how the problem is written (decimal commas → decimal); the value
# always comes from the model.
#
# **Kaggle settings:** Accelerator **GPU T4 ×2**, Internet **on**, competition data added,
# secret `HF_TOKEN` (Add-ons → Secrets) from a Hugging Face account that accepted the Gemma 3 licence
# (and the MamayLM licence, if it asks).

# %%
import os, json, subprocess, sys, time
OUT = "/kaggle/working/out01" if os.path.exists("/kaggle") else "out01"
os.makedirs(OUT, exist_ok=True)

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
BACKEND = "vllm"
HF_FALLBACK = ["--backend", "hf", "--hf_batch", "16"]  # 3rd attempt (slower plain transformers) if vLLM fails twice
DTYPE = "float32"    # T4 has no bfloat16 and Gemma 3 can overflow in float16 -> float32, split over 2 GPUs
TP = 2               # tensor parallel over the two T4s
SMOKE = False        # True: 24 validation problems, 2 strategies, no test — a ~10 min environment check
N_SC = 5             # samples for self-consistency
TEST_MODEL = "mamay" # also run greedy cot + pot on test.csv with this model (first submission)

# %% [markdown]
# ## Setup

# %%
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception as e:
    print("No Kaggle secret HF_TOKEN:", e)

# %%
if BACKEND == "vllm":
    # vLLM brings its own torch build; it is only imported inside gen.py subprocesses
    r = subprocess.run("pip install -q vllm 2>&1 | tail -3", shell=True, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
print(subprocess.run([sys.executable, "-c", "import torch, transformers; print('torch', torch.__version__, '| cuda devices', torch.cuda.device_count(), '| transformers', transformers.__version__)"], capture_output=True, text=True).stdout)
if BACKEND == "vllm":
    print(subprocess.run([sys.executable, "-c", "import vllm; print('vllm', vllm.__version__)"], capture_output=True, text=True).stdout)

# %%
# @@HW4LIB@@

# %%
# @@GEN@@

# %%
import importlib
import pandas as pd
import hw4lib as H
importlib.reload(H)

train, test, sample = H.load_data()
tr_part, val = H.make_split(train)
val[["id", "skill"]].to_csv(f"{OUT}/val_ids.csv", index=False)
print(f"train {len(train)} -> train part {len(tr_part)} + val {len(val)}; test {len(test)}")
if SMOKE:
    val = val.groupby("skill").head(1).head(24).reset_index(drop=True)

# %% [markdown]
# ## Prompts and generation jobs

# %%
STRATS = {  # name: (prompt strategy, mode, n, temperature, max_tokens, use_topic, few-shot)
    "direct":      ("direct", "text", 1,    0.0, 48,   True,  False),
    "cot":         ("cot",    "text", 1,    0.0, 1024, True,  False),
    "cot_notopic": ("cot",    "text", 1,    0.0, 1024, False, False),
    "fewshot":     ("fewshot","text", 1,    0.0, 1024, True,  True),
    "pot":         ("pot",    "code", 1,    0.0, 768,  True,  False),
    "cot_sc":      ("cot",    "text", N_SC, 0.7, 1024, True,  False),
    "pot_sc":      ("pot",    "code", N_SC, 0.7, 768,  True,  False),
}
if SMOKE:
    STRATS = {k: STRATS[k] for k in ["cot", "pot"]}

def make_inputs(df, name, split):
    strat, mode, n, t, mt, topic, fs = STRATS[name]
    rows = []
    for _, r in df.iterrows():
        ex = H.pick_exemplars(tr_part, r, k=3) if fs else None
        rows.append({"key": r["id"], "messages": H.build_messages(strat, r, ex, use_topic=topic)})
    path = f"{OUT}/inputs/{split}_{name}.jsonl"
    H.write_jsonl(path, rows)
    return {"input": path, "n": n, "temperature": t, "max_tokens": mt}

print(json.dumps(H.build_messages("pot", val.iloc[0]), ensure_ascii=False, indent=1)[:1500])

# %%
def run_model(mkey):
    jobs = []
    for name in STRATS:
        j = make_inputs(val, name, "val")
        j["output"] = f"{OUT}/gen/{mkey}/val_{name}.jsonl"
        jobs.append(j)
    if mkey == TEST_MODEL and not SMOKE:
        for name in ["cot", "pot"]:
            j = make_inputs(test, name, "test")
            j["output"] = f"{OUT}/gen/{mkey}/test_{name}.jsonl"
            jobs.append(j)
    jobs = [j for j in jobs if not os.path.exists(j["output"])]  # resume after a crash
    if not jobs:
        print(mkey, "already done"); return
    jp = f"{OUT}/jobs_{mkey}.json"
    json.dump(jobs, open(jp, "w"))
    cmd = [sys.executable, "gen.py", "--model", MODELS[mkey], "--jobs", jp, "--backend", BACKEND,
           "--dtype", DTYPE, "--tp", str(TP)]
    print(" ".join(cmd))
    t0 = time.time()
    # second attempt with a smaller memory footprint if the first one fails (e.g. CUDA OOM at engine start)
    for extra in ([], ["--gpu_mem", "0.78", "--max_num_seqs", "48", "--max_batched_tokens", "2048"], HF_FALLBACK):
        p = subprocess.run(cmd + extra, capture_output=True, text=True)
        log = p.stdout + "\n" + p.stderr
        open(f"{OUT}/log_{mkey}.txt", "a").write(" ".join(extra) + "\n" + log)
        print("\n".join(l for l in p.stdout.splitlines() if l.startswith(("[vllm]", "[hf]", "done", "vLLM engine"))))
        if p.returncode == 0:
            break
        errs = [l for l in log.splitlines() if "Error" in l or "error" in l][:12]
        print("FAILED:", *errs, sep="\n  ")
    else:
        print(log[-3000:])
        raise RuntimeError(f"generation failed for {mkey}")
    print(f"{mkey}: {time.time() - t0:.0f}s")

for mkey in MODELS:
    run_model(mkey)

# %% [markdown]
# ## Sanity check of raw outputs
# Gemma 3 can produce empty or garbled text in float16; check a couple of outputs and the share of empty ones.

# %%
for mkey in MODELS:
    g = H.read_jsonl(f"{OUT}/gen/{mkey}/val_cot.jsonl")
    empty = sum(1 for r in g if len(r["outputs"][0].strip()) < 5)
    print(f"=== {mkey}: {empty}/{len(g)} empty outputs")
    print(g[0]["outputs"][0][:600])
    print("---")
    gp = H.read_jsonl(f"{OUT}/gen/{mkey}/val_pot.jsonl")
    print(gp[0]["outputs"][0][:600])

# %% [markdown]
# ## Scoring

# %%
stmt = dict(zip(pd.concat([train, test]).id, pd.concat([train, test]).statement))

def score(mkey, name, split="val"):
    mode = STRATS[name][1]
    return H.score_generations(H.read_jsonl(f"{OUT}/gen/{mkey}/{split}_{name}.jsonl"), stmt, mode)

preds, summary = {}, []
for mkey in MODELS:
    for name in STRATS:
        p = score(mkey, name)
        preds[(mkey, name)] = p
        ev = H.evaluate(p, val)
        summary.append({"model": mkey, "strategy": name, "acc": ev["acc"], "no_answer": int(p["pred"].isna().sum())})

# hybrids built from already generated outputs
for mkey in MODELS:
    if "pot" in STRATS:
        a, b = preds[(mkey, "pot")], preds[(mkey, "cot")].set_index("id")["pred"]
        h = H.fallback(a, b)
        preds[(mkey, "pot→cot fallback")] = h
        summary.append({"model": mkey, "strategy": "pot→cot fallback", "acc": H.evaluate(h, val)["acc"], "no_answer": int(h["pred"].isna().sum())})
    if "pot_sc" in STRATS:
        a, b = preds[(mkey, "pot_sc")], preds[(mkey, "cot_sc")].set_index("id")["samples"]
        h = a.assign(pred=[H.majority(s + b.get(i, [])) for i, s in zip(a.id, a.samples)])
        preds[(mkey, "pot_sc+cot_sc vote")] = h
        summary.append({"model": mkey, "strategy": "pot_sc+cot_sc vote", "acc": H.evaluate(h, val)["acc"], "no_answer": int(h["pred"].isna().sum())})

summary = pd.DataFrame(summary)
summary.to_csv(f"{OUT}/summary_val.csv", index=False)
table = summary.pivot(index="strategy", columns="model", values="acc").reindex(summary.strategy.unique())
(table * 100).round(1)

# %% [markdown]
# ## Accuracy per skill

# %%
import matplotlib.pyplot as plt
import numpy as np

show = [(m, s) for m in MODELS for s in ["cot", "pot", "pot_sc+cot_sc vote"] if (m, s) in preds]
per_skill = pd.DataFrame({f"{m}:{s}": H.evaluate(preds[(m, s)], val)["per_skill"]["acc"] for m, s in show})
per_skill["n"] = H.evaluate(preds[show[0]], val)["per_skill"]["n"]
per_skill = per_skill.sort_values(f"{show[0][0]}:{show[0][1]}")
per_skill.to_csv(f"{OUT}/per_skill_val.csv")

cols = [c for c in per_skill.columns if c != "n"]
fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 3, 0.32 * len(per_skill) + 1.2))
im = ax.imshow(per_skill[cols].values, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(per_skill)), [f"{s} (n={n})" for s, n in zip(per_skill.index, per_skill.n)], fontsize=8)
for i in range(len(per_skill)):
    for j, c in enumerate(cols):
        v = per_skill[c].iloc[i]
        ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 0.75 else "black")
ax.set_title("Validation accuracy per skill, %")
for s in ax.spines.values():
    s.set_visible(False)
plt.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout()
plt.savefig(f"{OUT}/per_skill_val.png", dpi=150)
plt.show()

# %% [markdown]
# ## Error analysis
# Wrong answers are matched against `typical_errors` (known misconceptions from the dataset); code failures are
# counted by type for tool use.

# %%
rows = []
for (m, s), p in preds.items():
    if s not in ("cot", "pot"):
        continue
    f = H.evaluate(p, val)["frame"]
    wrong = f[~f.correct]
    rows.append({"model": m, "strategy": s, "wrong": len(wrong),
                 "no_answer": int(wrong["pred"].isna().sum()),
                 "matches_typical_error": int(wrong["typical_error"].notna().sum())})
pd.DataFrame(rows)

# %%
for (m, s) in [(m, s) for m in MODELS for s in ("cot", "pot")]:
    f = H.evaluate(preds[(m, s)], val)["frame"]
    te = f.loc[~f.correct, "typical_error"].value_counts().head(8)
    print(f"{m}/{s}: most frequent typical errors ->", dict(te))
    if s == "pot":
        errs = preds[(m, s)]["error"].dropna().str.split(":").str[0].value_counts()
        print(f"{m}/pot: code errors ->", dict(errs))

# %%
# a few wrong answers per model (compact)
for m in MODELS:
    f = H.evaluate(preds[(m, "cot")], val)["frame"]
    print(f"===== {m} / cot: wrong examples")
    for _, r in f[~f.correct].groupby("skill").head(1).head(10).iterrows():
        print(f"[{r.skill}] {r.statement[:90]} | gold={r.answer} pred={r.pred} | {r.typical_error}")

# %% [markdown]
# ## Save predictions and the first submission

# %%
keep = []
for (m, s), p in preds.items():
    keep.append(p.assign(model=m, strategy=s, samples=p["samples"].map(json.dumps), raw=p["raw"].str[:3000]))
pd.concat(keep).to_csv(f"{OUT}/val_predictions.csv", index=False)

if not SMOKE and os.path.exists(f"{OUT}/gen/{TEST_MODEL}/test_pot.jsonl"):
    tp, tc = score(TEST_MODEL, "pot", "test"), score(TEST_MODEL, "cot", "test").set_index("id")["pred"]
    acc = summary.set_index(["model", "strategy"])["acc"]
    best = max(["cot", "pot", "pot→cot fallback"], key=lambda s: acc.get((TEST_MODEL, s), 0))
    if best == "cot":
        final = tc.reset_index()
    elif best == "pot":
        final = tp[["id", "pred"]]
    else:
        final = H.fallback(tp, tc)
    print("test strategy chosen on validation:", TEST_MODEL, best)
    tp.assign(cot_pred=tp.id.map(tc)).drop(columns=["samples"]).to_csv(f"{OUT}/test_predictions.csv", index=False)
    H.make_submission(final, sample, path=f"{OUT}/submission_01_{TEST_MODEL}_{best.split('→')[0]}.csv")

# %%
# one archive to download: Output tab -> out01.zip
base = os.path.dirname(os.path.abspath(OUT))
subprocess.run(f"cd {base} && zip -qr out01.zip {os.path.basename(OUT)} -x '*/inputs/*'", shell=True)
print(sorted(os.listdir(base)))
