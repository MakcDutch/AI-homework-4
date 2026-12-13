"""Tables and figures for the report from the downloaded notebook outputs (results/out0*).

python tools/make_report_materials.py  ->  report_materials/*.png, *.md
"""
import json
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import hw4lib as H  # noqa: E402

R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report_materials")
IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, TEXT = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.titleweight": "bold", "axes.titlesize": 10})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


train, test, sample = H.load_data(os.path.join(ROOT, "data"))
tr_part, val = H.make_split(train)

# ---------------------------------------------------------------- 1. prompting (notebook 01, re-scored)
s01 = pd.read_csv(f"{R}/out01/summary_val_rescored.csv")
s04 = pd.read_csv(f"{R}/out04/summary_val.csv")
names = {"direct": "direct (answer only)", "cot": "CoT", "cot_notopic": "CoT without «Тема:» line",
         "fewshot": "few-shot (3 train answers)", "pot": "tool use (Python), greedy",
         "pot→cot fallback": "tool use → CoT if no answer", "cot_sc": "CoT self-consistency (5)",
         "pot_sc": "tool use self-consistency (5)", "pot_sc+cot_sc vote": "vote: tool use + CoT samples (10)"}
t1 = s01.pivot(index="strategy", columns="model", values="acc").reindex(list(names)) * 100
fs = s04[(s04.model == "base") & (s04.method == "fewshot_teacher")].acc
t1.loc["fewshot_teacher"] = [np.nan, float(fs.iloc[0]) * 100 if len(fs) else np.nan]
names["fewshot_teacher"] = "few-shot (3 Qwen3 tool-use solutions)"
t1.index = [names[i] for i in t1.index]
t1 = t1.rename(columns={"gemma": "Gemma-3-4B-it", "mamay": "MamayLM-4B"})
with open(f"{OUT}/table1_prompting.md", "w") as f:
    f.write("Validation accuracy, % (306 problems; base models, no fine-tuning)\n\n")
    f.write(t1.round(1).to_markdown())

fig, ax = plt.subplots(figsize=(7.2, 4.2))
y = np.arange(len(t1))
h = 0.38
for k, (col, c) in enumerate([("Gemma-3-4B-it", BLUE), ("MamayLM-4B", ORANGE)]):
    v = t1[col].values
    ax.barh(y + (k - 0.5) * h, np.nan_to_num(v), height=h - 0.04, color=c, label=col)
    for yi, vi in zip(y, v):
        if not np.isnan(vi):
            ax.text(vi + 0.4, yi + (k - 0.5) * h, f"{vi:.1f}", va="center", fontsize=7.5, color=TEXT)
ax.set_yticks(y, t1.index)
ax.invert_yaxis()
ax.set_xlim(60, 102)
ax.set_xlabel("validation accuracy, %")
ax.set_title("Prompting strategies, base models")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
clean(ax)
plt.tight_layout()
plt.savefig(f"{IMG}/fig1_prompting.png", dpi=200)
plt.close()

# ---------------------------------------------------------------- 2. fine-tuning
rows = []
base = s01[s01.model == "mamay"].set_index("strategy").acc
rows.append({"model": "MamayLM-4B base", "tool use (greedy)": base["pot"], "CoT (greedy)": base["cot"],
             "vote / adaptive SC": base["pot_sc+cot_sc vote"]})
for m, lab in [("sft_train", "SFT: train part (2 413 solutions)"), ("sft_trainsyn", "SFT: train + synthetic (11 013)")]:
    d = s04[s04.model == m].set_index("method").acc
    rows.append({"model": lab, "tool use (greedy)": d["pot"], "CoT (greedy)": d["cot"], "vote / adaptive SC": d["adaptive_sc"]})
if os.path.exists(f"{R}/out04b/summary_val.csv"):
    d = pd.read_csv(f"{R}/out04b/summary_val.csv")
    d = d[d.model == "sft_grpo"].set_index("method").acc
    if len(d):
        rows.append({"model": "SFT train+synthetic + GRPO", "tool use (greedy)": d["pot"], "CoT (greedy)": d["cot"],
                     "vote / adaptive SC": d["adaptive_sc"]})
t2 = pd.DataFrame(rows).set_index("model") * 100
hard = {}
for m in ["sft_train", "sft_trainsyn"]:
    p = H.score_generations(H.read_jsonl(f"{R}/out04/gen/{m}/val_pot.jsonl"), dict(zip(val.id, val.statement)), "code")
    c = H.score_generations(H.read_jsonl(f"{R}/out04/gen/{m}/val_cot.jsonl"), dict(zip(val.id, val.statement)), "text")
    hard[m] = len(H.disagreements(p, c))
with open(f"{OUT}/table2_finetuning.md", "w") as f:
    f.write("Validation accuracy, % (same 306 problems). Base: vote over 5 tool-use + 5 CoT samples on every problem. "
            "SFT: adaptive SC = greedy tool use and CoT; 8+8 extra samples only where they disagree "
            f"(train: {hard['sft_train']} problems, train+synthetic: {hard['sft_trainsyn']}).\n\n")
    f.write(t2.round(1).to_markdown())

# ---------------------------------------------------------------- 3. per-skill heatmap
P = pd.read_pickle(f"{R}/out01/preds_rescored.pkl")
cols = {
    "base CoT": H.evaluate(P[("mamay", "cot")], val)["per_skill"]["acc"],
    "base tool use": H.evaluate(P[("mamay", "pot")], val)["per_skill"]["acc"],
    "base vote": H.evaluate(P[("mamay", "pot_sc+cot_sc vote")], val)["per_skill"]["acc"],
}
ps4 = pd.read_csv(f"{R}/out04/per_skill_val.csv", index_col=0)
cols["SFT+syn CoT"] = ps4["sft_trainsyn:cot"]
cols["SFT+syn tool use"] = ps4["sft_trainsyn:pot"]
cols["SFT+syn adaptive SC"] = ps4["sft_trainsyn:adaptive_sc"]
hm = pd.DataFrame(cols)
n = val.groupby("skill").size()
hm = hm.loc[hm.mean(axis=1).sort_values().index]
hm.round(3).assign(n=n).to_csv(f"{OUT}/table3_per_skill.csv")
fig, ax = plt.subplots(figsize=(6.8, 7.6))
im = ax.imshow(hm.values, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=30, ha="right")
ax.set_yticks(range(len(hm)), [f"{s} (n={n[s]})" for s in hm.index], fontsize=7.5)
for i in range(len(hm)):
    for j in range(hm.shape[1]):
        v = hm.values[i, j]
        ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.78 else TEXT)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Validation accuracy per skill, % (MamayLM-4B)")
plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
plt.tight_layout()
plt.savefig(f"{IMG}/fig2_per_skill.png", dpi=200)
plt.close()

# ---------------------------------------------------------------- 4. error analysis (base models, greedy)
ea = []
for m in ["gemma", "mamay"]:
    for s in ["cot", "pot"]:
        f = H.evaluate(P[(m, s)], val)["frame"]
        w = f[~f.correct]
        errs = P[(m, s)]["error"].dropna()
        ea.append({"model": m, "strategy": s, "wrong": len(w), "no answer": int(w.pred.isna().sum()),
                   "= a typical error from the dataset": int(w.typical_error.notna().sum()),
                   "top skills (wrong)": ", ".join(f"{k} {v}" for k, v in w.skill.value_counts().head(4).items()),
                   "code errors": ", ".join(f"{k} {v}" for k, v in errs.str.split(":").str[0].value_counts().head(4).items()) if s == "pot" else ""})
with open(f"{OUT}/table4_errors.md", "w") as f:
    f.write("Wrong answers of the base models on validation (greedy decoding).\n\n")
    f.write(pd.DataFrame(ea).to_markdown(index=False))

# ---------------------------------------------------------------- 5. teacher data
v = pd.read_parquet(f"{R}/out02/teacher_all.parquet")
td = v.groupby(["strategy", "source"]).apply(lambda d: pd.Series({
    "problems": d.id.nunique(), "accuracy of 1st sample, %": 100 * d[d.k == 0].correct.mean(),
    "with ≥1 verified solution, %": 100 * d[d.correct & d.clean].id.nunique() / d.id.nunique()}), include_groups=False)
with open(f"{OUT}/table5_teacher.md", "w") as f:
    f.write("Qwen3-8B (non-thinking) as the teacher, T=0.7, 4 tool-use + 2 CoT samples per problem\n\n")
    f.write(td.round(1).to_markdown())

# ---------------------------------------------------------------- 6. training curves
fig, ax = plt.subplots(figsize=(6, 3))
for name, c in [("train", BLUE), ("trainsyn", ORANGE)]:
    log = [x for x in json.load(open(f"{R}/out03/{name}/train_log.json")) if "loss" in x]
    ax.plot([x["epoch"] for x in log], [x["loss"] for x in log], lw=2, color=c,
            label={"train": "train part, 2 epochs", "trainsyn": "train + synthetic, 1 epoch"}[name])
ax.set_xlabel("epoch")
ax.set_ylabel("SFT loss (answer tokens)")
ax.legend(frameon=False)
ax.grid(color="#e6e6e6", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(f"{IMG}/fig3_sft_loss.png", dpi=200)
plt.close()
if os.path.exists(f"{R}/out05/grpo_reward.png"):
    shutil.copy(f"{R}/out05/grpo_reward.png", f"{IMG}/fig4_grpo_reward.png")

print(open(f"{OUT}/table1_prompting.md").read(), "\n")
print(open(f"{OUT}/table2_finetuning.md").read(), "\n")
print(open(f"{OUT}/table4_errors.md").read(), "\n")
print(open(f"{OUT}/table5_teacher.md").read())
