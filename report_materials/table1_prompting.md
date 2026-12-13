Validation accuracy, % (306 problems; base models, no fine-tuning)

|                                       |   Gemma-3-4B-it |   MamayLM-4B |
|:--------------------------------------|----------------:|-------------:|
| direct (answer only)                  |            69.6 |         74.8 |
| CoT                                   |            78.8 |         82.7 |
| CoT without «Тема:» line              |            84.6 |         86.6 |
| few-shot (3 train answers)            |            80.7 |         72.9 |
| tool use (Python), greedy             |            77.1 |         82   |
| tool use → CoT if no answer           |            82.7 |         87.3 |
| CoT self-consistency (5)              |            91.5 |         93.5 |
| tool use self-consistency (5)         |            86.6 |         90.5 |
| vote: tool use + CoT samples (10)     |            93.5 |         97.7 |
| few-shot (3 Qwen3 tool-use solutions) |           nan   |         97.7 |