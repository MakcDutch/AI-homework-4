# HW4 code — Ukrainian School Math with Small LLMs (UCU AI 2026)

Grade-5 math word problems in Ukrainian solved by **MamayLM-Gemma-3-4B** (and Gemma-3-4B-it for comparison)
([Kaggle competition](https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026)).

Final pipeline: MamayLM-4B fine-tuned with LoRA on verified Qwen3-8B solutions (train part + our synthetic problems),
optionally + GRPO; the model writes a Python program (executed by us) and a step-by-step solution; when the two greedy
answers disagree, 8+8 more samples are drawn and the answer is a majority vote (adaptive self-consistency).

| model | validation accuracy (306 problems) |
|---|---|
| MamayLM-4B base, tool use → CoT fallback (greedy) | 87.3% |
| MamayLM-4B base, vote over 5 tool-use + 5 CoT samples | 97.7% |
| SFT train part, adaptive self-consistency | 100% |
| SFT train + synthetic (+ GRPO), adaptive self-consistency | 100% |

The report is `report.md` (published with GitHub Pages); its figures are in `images/`.

Models on the Hugging Face Hub (adapter `-lora` and merged weights):
`MakcDutch/MamayLM-4B-uk-school-math-train`, `MakcDutch/MamayLM-4B-uk-school-math-trainsyn`,
`MakcDutch/MamayLM-4B-uk-school-math-grpo`.

## Layout

| path | what |
|---|---|
| `src/hw4lib.py` | data loading, fixed validation split, prompts, answer extraction, canonical answer format, sandboxed execution of model-written Python, voting (incl. adaptive self-consistency), evaluation |
| `src/gen.py` | batch generation CLI (vLLM on 2×T4 in float32, plain transformers fallback); one model load per process |
| `src/synth.py` | our own generators of synthetic problems for the 29 skills (answers computed by code) |
| `src/train_sft.py` | LoRA SFT with Unsloth (4-bit base, fp16 on T4); pushes adapter + merged weights to the Hub |
| `src/train_grpo.py` | GRPO (TRL + Unsloth) with a verifiable reward: the program prints the reference answer |
| `notebooks/*.ipynb` | Kaggle notebooks, self-contained (the `src/` files are embedded as `%%writefile` cells) |
| `notebooks_src/*.py` | sources of the notebooks; `python tools/build_notebooks.py` rebuilds `notebooks/` |
| `results/out0*/` | small outputs of the Kaggle runs: validation summaries, per-skill accuracy, training logs, submissions |
| `report_materials/` | result tables (markdown/csv) and raw facts; figures are in `images/` (`python tools/make_report_materials.py`) |
| `tests/` | unit tests: answer parsing/formatting, code execution, synthetic answers re-checked independently |

## How to reproduce (Kaggle: Internet on, secret `HF_TOKEN`; write access for 03, 05)

| # | notebook | accelerator | inputs | time |
|---|---|---|---|---|
| 1 | `01_prompting.ipynb` — both base models × 10 prompting strategies on validation, first submission | T4 ×2 | competition data | ~3.5 h |
| 2 | `02_teacher_data.ipynb` — Qwen3-8B solutions for train part + synthetic problems, only verified ones kept | T4 ×2 | data | ~2.6 h |
| 3 | `03_sft.ipynb` — LoRA SFT of MamayLM: `train` and `trainsyn` (synthetic-data ablation), push to the Hub | T4 | data, output 02 | ~3 h |
| 4 | `04_eval_submit.ipynb` — SFT models on validation, adaptive SC, test submission, model cards | T4 ×2 | data, outputs 02, 03 | ~4.5 h |
| 5 | `05_grpo.ipynb` — GRPO on top of SFT `trainsyn`, push to the Hub | T4 | data, outputs 03, 04 | ~1.6 h |
| 6 | `04b_eval_grpo.ipynb` — notebook 04 configured for `trainsyn` vs `grpo`, final test submission | T4 ×2 | data, outputs 02, 03, 05 | ~4 h |

Local checks (no GPU): `pip install -r requirements.txt && python -m pytest tests` (needs the competition csv files in `data/`).

## Rules this pipeline keeps

* Test answers come only from MamayLM-4B (our fine-tunes). Qwen3-8B only writes training solutions.
* The model computes the answer. Our code executes the program the model wrote (3 s, 2 GB limits; `round` is
  school rounding, halves up) and writes the number in the canonical format (integer / decimal with a dot /
  irreducible fraction; decimal iff the problem uses decimal commas — reproduces 100% of train answers).
* Validation split: 20% of `train.csv`, stratified by skill, seed 42 — every comparison uses it; never trained on.
* Synthetic problems are produced by our own code; statements that occur in validation or test are removed.
* No proprietary LLM labelled, generated or solved any data.
