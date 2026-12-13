"""Re-score notebook 01 generations (results/out01/gen) with the current hw4lib."""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import hw4lib as H

R = sys.argv[1] if len(sys.argv) > 1 else "results/out01"
train, test, sample = H.load_data("data")
tr_part, val = H.make_split(train)
stmt = dict(zip(pd.concat([train, test]).id, pd.concat([train, test]).statement))
MODE = {"direct": "text", "cot": "text", "cot_notopic": "text", "fewshot": "text", "pot": "code", "cot_sc": "text", "pot_sc": "code"}
preds, rows = {}, []
for m in ["gemma", "mamay"]:
    for s, mode in MODE.items():
        preds[(m, s)] = H.score_generations(H.read_jsonl(f"{R}/gen/{m}/val_{s}.jsonl"), stmt, mode)
    a, b = preds[(m, "pot")], preds[(m, "cot")].set_index("id")["pred"]
    preds[(m, "pot→cot fallback")] = H.fallback(a, b)
    a, b = preds[(m, "pot_sc")], preds[(m, "cot_sc")].set_index("id")["samples"]
    preds[(m, "pot_sc+cot_sc vote")] = a.assign(pred=[H.majority(s + b.get(i, [])) for i, s in zip(a.id, a.samples)])
for (m, s), p in preds.items():
    rows.append({"model": m, "strategy": s, "acc": H.evaluate(p, val)["acc"], "no_answer": int(p.pred.isna().sum())})
res = pd.DataFrame(rows)
res.to_csv(f"{R}/summary_val_rescored.csv", index=False)
print((res.pivot(index="strategy", columns="model", values="acc") * 100).round(1).reindex(res.strategy.unique()))
print(res.pivot(index="strategy", columns="model", values="no_answer").reindex(res.strategy.unique()))
pd.to_pickle(preds, f"{R}/preds_rescored.pkl")
