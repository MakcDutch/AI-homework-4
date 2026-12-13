Validation accuracy, % (same 306 problems). Base: vote over 5 tool-use + 5 CoT samples on every problem. SFT: adaptive SC = greedy tool use and CoT; 8+8 extra samples only where they disagree (train: 36 problems, train+synthetic: 18).

| model                             |   tool use (greedy) |   CoT (greedy) |   vote / adaptive SC |
|:----------------------------------|--------------------:|---------------:|---------------------:|
| MamayLM-4B base                   |                82   |           82.7 |                 97.7 |
| SFT: train part (2 413 solutions) |                97.7 |           90.5 |                100   |
| SFT: train + synthetic (11 013)   |                99   |           95.1 |                100   |
| SFT train+synthetic + GRPO        |                99.3 |           94.8 |                100   |