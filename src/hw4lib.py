"""Shared utilities for HW4 (Ukrainian school math with small LLMs).

Everything here is model-agnostic: data loading and the fixed validation split,
prompt building, answer extraction, canonical answer formatting, safe execution
of model-written Python code, voting and evaluation.
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import math
import os
import re
import signal
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import pandas as pd

SEED = 42
VAL_FRAC = 0.2

# --------------------------------------------------------------------------- data


def find_data_dir() -> str:
    """Locate the competition csv files (Kaggle input or ./data)."""
    cands = glob.glob("/kaggle/input/**/train.csv", recursive=True) + glob.glob("data/train.csv") + glob.glob("../data/train.csv")
    for c in cands:
        d = os.path.dirname(c)
        if os.path.exists(os.path.join(d, "test.csv")):
            return d
    raise FileNotFoundError("train.csv/test.csv not found")


def load_data(data_dir: str | None = None):
    d = data_dir or find_data_dir()
    rd = lambda f: pd.read_csv(os.path.join(d, f), dtype=str, keep_default_na=False)
    return rd("train.csv"), rd("test.csv"), rd("sample_submission.csv")


def make_split(train: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED):
    """Fixed validation split, stratified by skill. Used for ALL comparisons."""
    from sklearn.model_selection import train_test_split

    tr, va = train_test_split(train, test_size=val_frac, random_state=seed, stratify=train["skill"])
    return tr.reset_index(drop=True), va.reset_index(drop=True)


# --------------------------------------------------------------------------- numbers

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_NUM = re.compile(
    r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*-?\d+(?:[ \u00a0\u202f]\d{3})*)?"
)


def _clean(s: str) -> str:
    s = s.replace("\u2212", "-").replace("–", "-")
    s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)  # \frac{a}{b}
    s = s.replace("\\boxed", " ").replace("**", " ").replace("$", " ")
    s = s.replace("{", " ").replace("}", " ").replace("\\,", "").replace("\\!", "")
    return s


def _to_fraction(tok: str) -> Fraction | None:
    tok = re.sub(r"[ \u00a0\u202f]", "", tok)
    try:
        if "/" in tok:
            a, b = tok.split("/")
            a, b = Fraction(a.replace(",", ".")), Fraction(b.replace(",", "."))
            return a / b if b != 0 else None
        tok = tok.replace(",", ".")
        f = Fraction(tok)
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        if decimals > 8:  # float noise such as 0.30000000000000004 or 0.3333333333
            f = f.limit_denominator(10_000)
        return f
    except (ValueError, ZeroDivisionError):
        return None


def parse_number(s) -> Fraction | None:
    """First number in a string -> Fraction. Handles '1 220', '17,7', '3/4', '5 1/2', floats."""
    if s is None:
        return None
    if isinstance(s, (int, Fraction)):
        return Fraction(s)
    if isinstance(s, float):
        if math.isnan(s) or math.isinf(s):
            return None
        return _to_fraction(repr(s))
    s = _clean(str(s))
    m = re.search(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number 5 1/2
    if m and int(m.group(3)) > int(m.group(2)) and int(m.group(3)) != 0 and m.start() == _first_num_pos(s):
        whole = int(m.group(1))
        frac = Fraction(int(m.group(2)), int(m.group(3)))
        return whole - frac if whole < 0 else whole + frac
    m = _NUM.search(s)
    if not m:
        m2 = re.search(r"-?\d+(?:[.]\d+)?(?:e-?\d+)?", s)  # scientific notation from python
        return _to_fraction(m2.group(0)) if m2 else None
    tok = m.group(0)
    sci = re.match(r"e-?\d+", s[m.end():])
    if sci:
        return _to_fraction(tok + sci.group(0))
    return _to_fraction(tok)


def _first_num_pos(s: str) -> int:
    m = re.search(r"-?\d", s)
    return m.start() if m else -1


def canonical(v: Fraction | None, statement: str = "") -> str | None:
    """Canonical answer format of the competition.

    integer -> '1220'; non-integer -> decimal with a dot if the problem is written
    with decimal fractions (e.g. '3,5') and the value is a finite decimal,
    otherwise an irreducible fraction 'a/b'. Verified to reproduce 100% of train answers.
    """
    if v is None:
        return None
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1 and re.search(r"\d,\d", statement or ""):
        # exact conversion of a finite decimal (no float rounding)
        num, den = v.numerator, v.denominator
        k = 0
        while den != 1:
            if den % 10 == 0:
                den //= 10
            elif den % 2 == 0:
                den //= 2
                num *= 5
            else:
                den //= 5
                num *= 2
            k += 1
        sign = "-" if num < 0 else ""
        digits = str(abs(num)).rjust(k + 1, "0")
        s = f"{sign}{digits[:-k]}.{digits[-k:]}".rstrip("0").rstrip(".")
        return s
    return f"{v.numerator}/{v.denominator}"


def normalize(raw, statement: str = "") -> str | None:
    return canonical(parse_number(raw), statement)


# --------------------------------------------------------------------------- answer extraction

_ANS = re.compile(r"(?:Відповідь|відповідь|ВІДПОВІДЬ|Answer|answer)\s*\**\s*[:：]?\s*\**", re.U)


def extract_answer_text(text: str) -> str | None:
    """Return the raw string after the last 'Відповідь:' (or \\boxed{}, or the last number)."""
    if not text:
        return None
    ms = list(_ANS.finditer(text))
    for m in reversed(ms):
        tail = text[m.end(): m.end() + 120].split("\n")[0]
        if re.search(r"\d", _clean(tail)):
            return tail
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if b:
        return b[-1]
    nums = _NUM.findall(_clean(text))
    return nums[-1] if nums else None


def extract_answer(text: str, statement: str = "") -> str | None:
    return normalize(extract_answer_text(text), statement)


# --------------------------------------------------------------------------- code execution (tool use)

_CODE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
_CODE_OPEN = re.compile(r"```(?:python|py|Python)[ \t]*\n(.*)$", re.S)
_LOOKS_LIKE_CODE = re.compile(r"\bprint\s*\(|^\s*\w+\s*=|^\s*(?:from|import|def|for|if)\b", re.M)


def extract_code(text: str) -> str | None:
    """The model's program: the last ```python block. Untagged blocks count only if they look like code —
    models often add an untagged block with the *expected output* after the program."""
    if not text:
        return None
    blocks = _CODE.findall(text)
    tagged = [b for lang, b in blocks if lang.lower() in ("python", "py", "python3")]
    if tagged:
        return tagged[-1]
    code_like = [b for lang, b in blocks if not lang and _LOOKS_LIKE_CODE.search(b)]
    if code_like:
        return code_like[-1]
    m = _CODE_OPEN.search(text)  # unterminated block (generation hit max_tokens)
    return m.group(1) if m else None


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _init_worker():
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    except Exception:
        pass


def school_round(x, ndigits=None):
    """round() as taught at school: halves go up (Python's built-in round uses banker's rounding: round(2.5) == 2).
    Provided to model-written programs in place of the built-in."""
    f = Fraction(str(x)) if isinstance(x, float) else Fraction(x)
    step = Fraction(10) ** (-(ndigits or 0))
    sign = -1 if f < 0 else 1
    r = sign * math.floor(abs(f) / step + Fraction(1, 2)) * step
    if ndigits is None or isinstance(x, int):
        return int(r)
    return float(r) if isinstance(x, float) else r


def _exec_one(code: str, timeout: int = 3) -> dict:
    buf = io.StringIO()
    g = {"__name__": "__main__", "Fraction": Fraction, "math": math, "round": school_round}
    g["input"] = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("input() is disabled"))
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<model>", "exec"), g)
    except _Timeout:
        err = "timeout"
    except BaseException as e:  # noqa: BLE001  (SystemExit etc. too)
        err = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    out = buf.getvalue()[-2000:]
    lines = [l for l in out.strip().splitlines() if l.strip()]
    value = lines[-1] if lines else None
    if value is None:
        for name in ("answer", "result", "відповідь", "res", "ans"):
            if name in g and isinstance(g[name], (int, float, Fraction)):
                value = str(g[name])
                break
    return {"stdout": out, "value": value, "error": err}


def run_codes(codes: list[str | None], timeout: int = 3, workers: int = 4, start_method: str | None = None) -> list[dict]:
    """Execute model-written programs in separate processes (time and memory limited)."""
    res: list[dict | None] = [None] * len(codes)
    todo = [(i, c) for i, c in enumerate(codes) if c]
    for i, c in enumerate(codes):
        if not c:
            res[i] = {"stdout": "", "value": None, "error": "no_code"}
    chunk = 256
    for s in range(0, len(todo), chunk):
        part = todo[s: s + chunk]
        try:
            import multiprocessing as mp

            ctx = mp.get_context(start_method) if start_method else None
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, mp_context=ctx) as ex:
                futs = [ex.submit(_exec_one, c, timeout) for _, c in part]
                for (i, _), f in zip(part, futs):
                    try:
                        res[i] = f.result(timeout=timeout + 10)
                    except Exception as e:  # broken worker / hard timeout
                        res[i] = {"stdout": "", "value": None, "error": f"worker: {type(e).__name__}"}
        except Exception as e:
            for i, _ in part:
                if res[i] is None:
                    res[i] = {"stdout": "", "value": None, "error": f"pool: {type(e).__name__}"}
    return res  # type: ignore[return-value]


# --------------------------------------------------------------------------- prompts

FORMAT_RULE = (
    "Відповідь — одне число: ціле (1220), десятковий дріб (17,7) або звичайний дріб (9/10), "
    "без одиниць вимірювання."
)

PROMPTS = {
    "direct": (
        "Розв'яжи задачу з математики для 5 класу. Не пиши розв'язання, напиши лише відповідь "
        "у форматі «Відповідь: <число>». " + FORMAT_RULE + "\n\n{topic}Задача: {statement}"
    ),
    "cot": (
        "Розв'яжи задачу з математики для 5 класу крок за кроком. Обчислюй уважно, "
        "записуй кожну дію окремо і перевіряй її. В останньому рядку напиши «Відповідь: <число>». "
        + FORMAT_RULE + "\n\n{topic}Задача: {statement}"
    ),
    "pot": (
        "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n"
        "Спочатку одним-двома реченнями поясни, що треба обчислити. Потім напиши програму "
        "в блоці ```python ... ```, яка обчислює відповідь і друкує лише одне число через print(). "
        "Використовуй тільки числа з умови. Для дробів використовуй Fraction з модуля fractions, "
        "а десяткові числа записуй як Fraction('2.5').\n\n{topic}Задача: {statement}"
    ),
}
PROMPTS["fewshot"] = PROMPTS["cot"]
PROMPTS["fewshot_pot"] = PROMPTS["pot"]


def user_prompt(strategy: str, statement: str, topic: str | None = None) -> str:
    t = f"Тема: {topic}\n" if topic else ""
    return PROMPTS[strategy].format(statement=statement, topic=t)


def build_messages(strategy: str, row, exemplars: list[tuple[dict, str]] | None = None, use_topic: bool = True):
    """Chat messages (user/assistant turns). `exemplars` = [(row, solution_text), ...] for few-shot."""
    msgs = []
    for ex_row, sol in exemplars or []:
        msgs.append({"role": "user", "content": user_prompt(strategy, ex_row["statement"], ex_row["skill_title"] if use_topic else None)})
        msgs.append({"role": "assistant", "content": sol})
    msgs.append({"role": "user", "content": user_prompt(strategy, row["statement"], row["skill_title"] if use_topic else None)})
    return msgs


def steps_solution(row) -> str:
    """Few-shot solution text built from train fields only (intermediate values + answer)."""
    try:
        steps = json.loads(row["steps"]) if row["steps"] else []
    except json.JSONDecodeError:
        steps = []
    ans = row["answer"].replace(".", ",") if "/" not in row["answer"] else row["answer"]
    parts = []
    if steps:
        parts.append("Проміжні результати: " + "; ".join(s.replace(".", ",") for s in steps) + ".")
    parts.append(f"Відповідь: {ans}")
    return "\n".join(parts)


def pick_exemplars(pool: pd.DataFrame, row, k: int = 3, seed: int = SEED, solutions: dict | None = None):
    """k exemplars of the same skill from the TRAIN part (never from val/test).

    If `solutions` (id -> text) is given, only problems with a solution are used.
    """
    cand = pool[(pool["skill"] == row["skill"]) & (pool["id"] != row["id"])]
    if solutions is not None:
        cand = cand[cand["id"].isin(solutions.keys())]
    if len(cand) == 0:
        return []
    h = int(re.sub(r"[^0-9a-f]", "", str(row["id"])) or "0", 16)
    cand = cand.sample(n=min(k, len(cand)), random_state=(seed + h) % (2**31))
    out = []
    for _, r in cand.iterrows():
        out.append((r, solutions[r["id"]] if solutions is not None else steps_solution(r)))
    return out


# --------------------------------------------------------------------------- predictions from generations


def answers_from_outputs(texts: list[str], statement: str, mode: str) -> list[dict]:
    """Per sample: {'pred', 'code_value', 'text_pred', 'error'}. mode in {'text', 'code'}."""
    rows = []
    if mode == "text":
        for t in texts:
            rows.append({"pred": extract_answer(t, statement), "error": None})
        return rows
    codes = [extract_code(t) for t in texts]
    ex = run_codes(codes)
    for t, e in zip(texts, ex):
        p = normalize(e["value"], statement) if e["value"] is not None else None
        rows.append({"pred": p, "error": e["error"] if p is None else None, "text_pred": extract_answer(t, statement) if "Відповідь" in t else None})
    return rows


def score_generations(gens: list[dict], statements: dict, mode: str) -> pd.DataFrame:
    """gens = [{'key', 'outputs': [...]}] -> one row per problem with the voted prediction.

    All programs are executed in one batch (much faster than per problem).
    """
    flat = [(gi, t) for gi, g in enumerate(gens) for t in g["outputs"]]
    if mode == "code":
        ex = run_codes([extract_code(t) for _, t in flat])
        per = []
        for (gi, t), e in zip(flat, ex):
            st = statements[gens[gi]["key"]]
            p = normalize(e["value"], st) if e["value"] is not None else None
            per.append({"pred": p, "error": (e["error"] or "unparsable") if p is None else None})
    else:
        per = [{"pred": extract_answer(t, statements[gens[gi]["key"]]), "error": None} for gi, t in flat]
    by = [[] for _ in gens]
    for (gi, _), r in zip(flat, per):
        by[gi].append(r)
    rows = []
    for g, rs in zip(gens, by):
        preds = [r["pred"] for r in rs]
        rows.append({"id": g["key"], "pred": majority(preds) if len(preds) > 1 else preds[0],
                     "samples": preds, "error": rs[0]["error"], "raw": g["outputs"][0]})
    df = pd.DataFrame(rows).astype({"pred": object})
    df.loc[df["pred"].isna(), "pred"] = None  # keep None (not NaN) for missing answers
    return df


def fallback(primary: pd.DataFrame, secondary: pd.Series) -> pd.DataFrame:
    """primary prediction if present, otherwise secondary (indexed by id)."""
    return primary.assign(pred=[p if isinstance(p, str) else secondary.get(i) for i, p in zip(primary["id"], primary["pred"])])


def disagreements(pot: pd.DataFrame, cot: pd.DataFrame) -> list:
    """ids where greedy tool-use and greedy text answers differ (or one is missing)."""
    c = cot.set_index("id")["pred"]
    return [i for i, p in zip(pot["id"], pot["pred"]) if not isinstance(p, str) or p != c.get(i)]


def adaptive_vote(pot: pd.DataFrame, cot: pd.DataFrame, extra: dict[str, list]) -> pd.DataFrame:
    """Adaptive self-consistency: keep the answer when greedy pot and cot agree; otherwise majority vote over
    greedy pot, greedy cot and the extra samples drawn for that problem (ties -> greedy pot)."""
    c = cot.set_index("id")["pred"]
    out = []
    for i, p in zip(pot["id"], pot["pred"]):
        if isinstance(p, str) and p == c.get(i):
            out.append(p)
        else:
            out.append(majority([p, c.get(i)] + list(extra.get(i, []))))
    return pd.DataFrame({"id": list(pot["id"]), "pred": out})


def majority(preds: list[str | None]) -> str | None:
    """Majority vote; ties are broken by the earliest sample."""
    vals = [p for p in preds if p is not None]
    if not vals:
        return None
    cnt = Counter(vals)
    best = max(cnt.values())
    for p in vals:
        if cnt[p] == best:
            return p
    return None


# --------------------------------------------------------------------------- evaluation


def typical_error_id(pred: str | None, typical_errors: str) -> str | None:
    if pred is None:
        return None
    try:
        errs = json.loads(typical_errors) if typical_errors else []
    except json.JSONDecodeError:
        return None
    for e in errs:
        if str(e.get("value")) == pred:
            return e.get("id")
    return None


def evaluate(pred: pd.DataFrame, gold: pd.DataFrame, col: str = "pred") -> dict:
    """pred: id + col. Returns overall accuracy, per-skill table and merged frame."""
    m = gold.merge(pred[["id", col]], on="id", how="left")
    m["correct"] = m[col].fillna("") == m["answer"]
    if "typical_errors" in m.columns:
        m["typical_error"] = [None if c else typical_error_id(p, te) for p, te, c in zip(m[col], m["typical_errors"], m["correct"])]
    per_skill = m.groupby("skill")["correct"].agg(["mean", "count"]).rename(columns={"mean": "acc", "count": "n"})
    return {"acc": float(m["correct"].mean()), "n": len(m), "per_skill": per_skill, "frame": m}


def make_submission(pred: pd.DataFrame, sample: pd.DataFrame, col: str = "pred", path: str = "submission.csv"):
    sub = sample[["id"]].merge(pred[["id", col]], on="id", how="left").rename(columns={col: "answer"})
    n_missing = int(sub["answer"].isna().sum())
    sub["answer"] = sub["answer"].fillna("0")
    assert len(sub) == len(sample) and sub["id"].is_unique
    assert (sub["id"].values == sample["id"].values).all()
    sub.to_csv(path, index=False)
    print(f"saved {path}: {len(sub)} rows, {n_missing} filled with 0")
    return sub


# --------------------------------------------------------------------------- io helpers


def write_jsonl(path: str, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
