# %% [markdown]
# # HW4 · 04 — Evaluation of fine-tuned models and the final submission
#
# * Same validation split as notebook 01: SFT `train` vs SFT `trainsyn` (synthetic-data ablation); base MamayLM
#   numbers are taken from notebook 01.
# * **Adaptive self-consistency.** Greedy `pot` (tool use: the model's program is executed) and greedy `cot` are run
#   for every problem. Where they agree, that answer is kept; only where they disagree (or one has no answer) the
#   model draws `N_SC` more samples of each format and the answer is a majority vote. In notebook 01 this gave the same
#   validation accuracy as voting on every problem (97.4% for base MamayLM) with ~30% of the generation cost.
# * One more prompting strategy for the base model: `fewshot_teacher` — 3 verified Qwen3 `pot` solutions of the same
#   skill from the train part as few-shot examples.
# * The best fine-tuned model on validation produces the test predictions. Model cards on the Hub get the numbers.
#
# **Kaggle settings:** GPU T4 ×2, Internet on, competition data, **outputs of notebooks 02 and 03 as inputs**,
# secret `HF_TOKEN` (write access, for the model cards).

# %%
import os, json, subprocess, sys, time, glob
OUT = "/kaggle/working/out04" if os.path.exists("/kaggle") else "out04"
os.makedirs(OUT, exist_ok=True)

BASE = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
BACKEND = "vllm"
HF_FALLBACK = ["--backend", "hf", "--hf_batch", "16"]  # last attempt (slow) if vLLM fails
DTYPE = "float32"
TP = 2
N_SC = 8          # extra samples per format for problems where greedy pot and cot disagree
RUN_TEST = True
RUN_BASE_FEWSHOT = True
REPOS_FILES = ["hub_repos.json"]  # add "hub_repos_grpo.json" (output of notebook 05) to evaluate the GRPO model
ONLY = None                       # e.g. ["trainsyn", "grpo"]: evaluate only these fine-tuned models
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
# @@GEN@@

# %%
import pandas as pd
import hw4lib as H

def find(pattern):
    c = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(f"out0*/{pattern}")
    return c[0] if c else None

train, test, sample = H.load_data()
tr_part, val = H.make_split(train)
if SMOKE:
    val = val.groupby("skill").head(1).reset_index(drop=True)
    test = test.head(30)
repos = {}
for f in REPOS_FILES:
    if find(f):
        repos |= json.load(open(find(f)))
if ONLY:
    repos = {k: v for k, v in repos.items() if k in ONLY}
MODELS = {"base": BASE} | {f"sft_{k}": v for k, v in repos.items()}
print(MODELS)

sft_pot = find("sft_pot_train.jsonl")  # verified teacher solutions of train-part problems -> few-shot exemplars
TEACHER_SOL = {r["id"]: r["messages"][-1]["content"] for r in H.read_jsonl(sft_pot)} if sft_pot else None
print("teacher exemplars:", len(TEACHER_SOL or {}))
stmt = dict(zip(pd.concat([train, test]).id, pd.concat([train, test]).statement))

# %%
METHODS = {  # name: (prompt, mode, n, temperature, max_tokens, few-shot with teacher solutions)
    "pot":             ("pot", "code", 1,    0.0, 768,  False),
    "cot":             ("cot", "text", 1,    0.0, 1024, False),
    "pot_sc":          ("pot", "code", N_SC, 0.7, 768,  False),
    "cot_sc":          ("cot", "text", N_SC, 0.7, 1024, False),
    "fewshot_teacher": ("pot", "code", 1,    0.0, 768,  True),
}

def job(df, method, mkey, split):
    strat, mode, n, t, mt, fs = METHODS[method]
    path = f"{OUT}/inputs/{mkey}_{split}_{method}.jsonl"
    rows = []
    for r in df.to_dict("records"):
        ex = H.pick_exemplars(tr_part, r, k=3, solutions=TEACHER_SOL) if fs else None
        rows.append({"key": r["id"], "messages": H.build_messages(strat, r, ex)})
    H.write_jsonl(path, rows)
    return {"input": path, "output": f"{OUT}/gen/{mkey}/{split}_{method}.jsonl", "n": n, "temperature": t, "max_tokens": mt}

ATTEMPTS = [["--cuda_graphs"], [], ["--gpu_mem", "0.78", "--max_num_seqs", "48", "--max_batched_tokens", "2048"], HF_FALLBACK]

def generate(mkey, jobs):
    jobs = [j for j in jobs if not os.path.exists(j["output"])]
    if not jobs:
        return
    jp = f"{OUT}/jobs_{mkey}.json"
    json.dump(jobs, open(jp, "w"))
    cmd = [sys.executable, "gen.py", "--model", MODELS[mkey], "--jobs", jp, "--backend", BACKEND,
           "--dtype", DTYPE, "--tp", str(TP)]
    for extra in ATTEMPTS:
        if not extra and extra is HF_FALLBACK:
            continue
        p = subprocess.run(cmd + extra, capture_output=True, text=True)
        open(f"{OUT}/log_{mkey}.txt", "a").write(" ".join(extra) + "\n" + p.stdout + "\n" + p.stderr)
        print("\n".join(l for l in p.stdout.splitlines() if l.startswith(("[vllm]", "[hf]", "done", "[mock]"))))
        if p.returncode == 0:
            return
        print("FAILED", extra, *[l for l in (p.stdout + p.stderr).splitlines() if "Error" in l][:8], sep="\n  ")
    raise RuntimeError(f"generation failed for {mkey}")

def score(mkey, method, split):
    return H.score_generations(H.read_jsonl(f"{OUT}/gen/{mkey}/{split}_{method}.jsonl"), stmt, METHODS[method][1])

def two_phase(mkey, df, split):
    """greedy pot + cot for all problems, extra samples only where they disagree."""
    generate(mkey, [job(df, "pot", mkey, split), job(df, "cot", mkey, split)])
    pot, cot = score(mkey, "pot", split), score(mkey, "cot", split)
    hard = H.disagreements(pot, cot)
    print(f"{mkey}/{split}: greedy pot and cot disagree on {len(hard)}/{len(df)} problems")
    extra = {}
    if hard:
        sub = df[df.id.isin(hard)]
        generate(mkey, [job(sub, "pot_sc", mkey, split), job(sub, "cot_sc", mkey, split)])
        ps, cs = score(mkey, "pot_sc", split), score(mkey, "cot_sc", split).set_index("id")["samples"]
        extra = {i: list(s) + list(cs.get(i, [])) for i, s in zip(ps.id, ps.samples)}
    return {"pot": pot, "cot": cot, "pot→cot fallback": H.fallback(pot, cot.set_index("id")["pred"]),
            "adaptive_sc": H.adaptive_vote(pot, cot, extra)}, len(hard)

# %% [markdown]
# ## Validation

# %%
preds, n_hard = {}, {}
for mkey in MODELS:
    if mkey == "base":
        if RUN_BASE_FEWSHOT and TEACHER_SOL:
            generate(mkey, [job(val, "fewshot_teacher", mkey, "val")])
            preds[(mkey, "fewshot_teacher")] = score(mkey, "fewshot_teacher", "val")
        continue
    out, n_hard[mkey] = two_phase(mkey, val, "val")
    for m, p in out.items():
        preds[(mkey, m)] = p

rows = [{"model": k[0], "method": k[1], "acc": H.evaluate(p, val)["acc"], "no_answer": int(p.pred.isna().sum())}
        for k, p in preds.items()]
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/summary_val.csv", index=False)
print("problems sent to sampling:", n_hard)
(res.pivot(index="method", columns="model", values="acc") * 100).round(1)

# %%
per_skill = pd.DataFrame({f"{k[0]}:{k[1]}": H.evaluate(p, val)["per_skill"]["acc"] for k, p in preds.items()
                          if k[1] in ("pot", "cot", "adaptive_sc", "fewshot_teacher")})
per_skill.to_csv(f"{OUT}/per_skill_val.csv")
(per_skill[per_skill.min(axis=1) < 1] * 100).round(0)

# %%
for (mkey, m), p in preds.items():
    if m != "adaptive_sc":
        continue
    f = H.evaluate(p, val)["frame"]
    print(f"===== {mkey} / {m}: {int((~f.correct).sum())} wrong")
    for _, r in f[~f.correct].head(12).iterrows():
        print(f"[{r.skill}] {r.statement[:80]} | gold={r.answer} pred={r.pred} | {r.typical_error}")
    if (mkey, "pot") in preds:
        errs = preds[(mkey, "pot")]["error"].dropna().str.split(":").str[0].value_counts()
        print("pot code errors:", dict(errs))

# %% [markdown]
# ## Test predictions with the best fine-tuned model on validation

# %%
# rank fine-tuned models by adaptive SC, ties broken by greedy pot, then greedy cot accuracy
piv = res[res.model != "base"].pivot(index="model", columns="method", values="acc")
best = None
if len(piv):
    piv = piv.sort_values(["adaptive_sc", "pot", "cot"], ascending=False)
    display((piv * 100).round(1))
    best = pd.Series({"model": piv.index[0]})
print("best on validation:", None if best is None else best.model)

if RUN_TEST and best is not None:
    mk = best.model
    out, nh = two_phase(mk, test, "test")
    final = out["adaptive_sc"]
    pd.DataFrame({"id": final.id, "adaptive_sc": final.pred,
                  "pot": out["pot"].pred.values, "cot": out["cot"].set_index("id").loc[final.id, "pred"].values}
                 ).to_csv(f"{OUT}/test_predictions.csv", index=False)
    H.make_submission(final, sample, path=f"{OUT}/submission_04_{mk}_adaptive_sc.csv")
    H.make_submission(out["pot→cot fallback"], sample, path=f"{OUT}/submission_04_{mk}_pot_cot_greedy.csv")
    print(f"test: sampled on {nh}/{len(test)} problems")

# %% [markdown]
# ## Model cards (facts generated from the run configs and the validation table)

# %%
def card(name, repo):
    cfgp = find(f"{name}/config.json")
    cfg = json.load(open(cfgp)) if cfgp else {}
    acc = res[res.model == f"sft_{name}"].set_index("method")["acc"].to_dict()
    lines = [
        "---", f"base_model: {BASE}", "language: [uk]", "license: gemma",
        "library_name: peft" if repo.endswith("-lora") else "library_name: transformers",
        "tags: [math, ukrainian, lora, unsloth, distillation]", "---", "",
        f"# {repo.split('/')[-1]}", "",
        f"LoRA fine-tune of [{BASE}](https://huggingface.co/{BASE}) for grade-5 math word problems in Ukrainian "
        "(UCU AI 2026, HW4)." + (" This repo holds the LoRA adapter." if repo.endswith("-lora") else " This repo holds the merged 16-bit weights."), "",
    ] + ([
        "## Training",
        f"* Stage 1 (SFT): `{cfg.get('init')}` — LoRA SFT on verified Qwen3-8B solutions (see its model card).",
        f"* Stage 2 (GRPO, TRL + Unsloth): a new LoRA on top of the merged SFT weights (4-bit base, r={cfg.get('r')}), "
        f"{cfg.get('steps')} steps x {cfg.get('prompts_per_step')} prompts x {cfg.get('num_gen')} completions "
        f"({cfg.get('n_prompts_used')} prompts), lr {cfg.get('lr')}, temperature 1.0; {cfg.get('gpu')}, {cfg.get('precision')}, "
        f"{cfg.get('train_minutes')} min.",
        "* Reward: 1 if the generated Python program prints the reference answer (after canonical formatting), "
        "+0.1 for exactly one ```python block, -0.1 for no code.",
        "* Prompts: train-part problems of the HW4 `train.csv` (the fixed 20% validation split excluded) and new synthetic "
        "problems from our own generators, sampled with more weight on skills with validation errors.", "",
    ] if name == "grpo" else [
        "## Training data",
        f"* {cfg.get('n_examples', '?')} solutions written by **Qwen/Qwen3-8B** (non-thinking mode) and kept only if "
        "verified against the reference answer (program output or final answer).",
        "* Problems: the train part of the HW4 `train.csv` (the fixed 20% validation split excluded)"
        + (" plus synthetic problems from our own Python generators (answers computed by code; statements "
           "that appear in validation or test removed)." if name != "train" else "."),
        "* Two formats with the same prompts as at inference: `pot` (short plan + Python program, executed by the "
        "caller) and `cot` (step-by-step text ending with `Відповідь: <число>`).", "",
        "## Training setup",
        f"* Unsloth QLoRA, 4-bit base, LoRA r={cfg.get('r')}, alpha={cfg.get('r')}, attention + MLP of the language "
        f"model, lr {cfg.get('lr')}, cosine schedule, {cfg.get('epochs')} epoch(s), effective batch "
        f"{cfg.get('bs', 4) * cfg.get('ga', 4)}, max length {cfg.get('max_len')}; {cfg.get('gpu')}, "
        f"{cfg.get('precision')}, {cfg.get('train_minutes')} min. Loss on the assistant turn only.", "",
    ]) + [
        "## Validation accuracy (306 problems, 20% of train.csv, stratified by skill)", "",
        "| method | accuracy |", "|---|---|",
    ] + [f"| {k} | {v * 100:.1f}% |" for k, v in acc.items()] + [
        "", "`pot` answers come from executing the generated program; `adaptive_sc` keeps the answer when greedy `pot` "
        f"and `cot` agree and otherwise votes over {N_SC} extra samples of each format (T=0.7).", "",
        "## Usage", "Prompts, the code executor and the answer normalizer are in the project repository (`hw4lib.py`).",
    ]
    return "\n".join(lines)

if os.environ.get("HF_TOKEN") and repos:
    from huggingface_hub import HfApi
    api = HfApi()
    for name, repo in repos.items():
        for r in (repo, repo + "-lora"):
            try:
                api.upload_file(path_or_fileobj=card(name, r).encode(), path_in_repo="README.md", repo_id=r,
                                commit_message="model card")
                print("card ->", r)
            except Exception as e:
                print("card failed for", r, repr(e)[:200])

# %%
subprocess.run(f"cd {os.path.dirname(os.path.abspath(OUT))} && zip -qr out04.zip {os.path.basename(OUT)} -x '*/inputs/*'", shell=True)
print(sorted(os.listdir(OUT)))
