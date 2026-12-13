Qwen3-8B (non-thinking) as the teacher, T=0.7, 4 tool-use + 2 CoT samples per problem

|                      |   problems |   accuracy of 1st sample, % |   with ≥1 verified solution, % |
|:---------------------|-----------:|----------------------------:|-------------------------------:|
| ('cot', 'synthetic') |       4350 |                        98.1 |                           99.5 |
| ('cot', 'train')     |       1220 |                        97.7 |                           99.7 |
| ('cot', 'val')       |        306 |                        96.1 |                           99   |
| ('pot', 'synthetic') |       4350 |                        94.9 |                           98.2 |
| ('pot', 'train')     |       1220 |                        94.2 |                           98.1 |
| ('pot', 'val')       |        306 |                        94.4 |                           99.3 |