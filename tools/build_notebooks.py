"""Build Kaggle notebooks from notebooks_src/*.py (percent format).

`# @@NAME@@` placeholder cells are replaced by `%%writefile` cells with src/ files, so each notebook is
self-contained on Kaggle while the code lives in one place in the repo.
"""
import glob
import os
import re
import sys

import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBED = {"HW4LIB": "hw4lib.py", "GEN": "gen.py", "SYNTH": "synth.py", "TRAIN": "train_sft.py", "GRPO": "train_grpo.py"}


def cells_from_py(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        m = re.match(r"^# %%(.*)$", line)
        if m:
            if kind is not None:
                cells.append((kind, cur))
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            cur = []
        else:
            cur.append(line)
    if kind is not None:
        cells.append((kind, cur))
    return cells


def build(src, override=None):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, lines in cells_from_py(open(src, encoding="utf-8").read()):
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell("\n".join(re.sub(r"^# ?", "", l) for l in lines)))
            continue
        body = "\n".join(lines)
        m = re.fullmatch(r"# @@(\w+)@@", body.strip())
        if m:
            fn = EMBED[m.group(1)]
            code = open(os.path.join(ROOT, "src", fn), encoding="utf-8").read()
            body = f"%%writefile {fn}\n{code.rstrip()}"
        for k, v in (override or {}).items():
            body = re.sub(rf"^{k} = .*$", f"{k} = {v}", body, flags=re.M)
        nb.cells.append(nbformat.v4.new_code_cell(body))
    return nb


if __name__ == "__main__":
    out_dir = os.path.join(ROOT, "notebooks")
    os.makedirs(out_dir, exist_ok=True)
    for src in sorted(glob.glob(os.path.join(ROOT, "notebooks_src", "*.py"))):
        name = os.path.basename(src)[:-3] + ".ipynb"
        nbformat.write(build(src), os.path.join(out_dir, name))
        print("built", name)
    if len(sys.argv) > 1 and sys.argv[1] == "--mock":  # local dry-run copies
        os.makedirs(os.path.join(ROOT, "mockrun"), exist_ok=True)
        for src in sorted(glob.glob(os.path.join(ROOT, "notebooks_src", "*.py"))):
            name = os.path.basename(src)[:-3] + ".ipynb"
            nbformat.write(build(src, {"BACKEND": '"mock"'}), os.path.join(ROOT, "mockrun", name))
