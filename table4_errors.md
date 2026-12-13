Wrong answers of the base models on validation (greedy decoding).

| model   | strategy   |   wrong |   no answer |   = a typical error from the dataset | top skills (wrong)                                    | code errors                                                     |
|:--------|:-----------|--------:|------------:|-------------------------------------:|:------------------------------------------------------|:----------------------------------------------------------------|
| gemma   | cot        |      65 |           0 |                                    7 | D-SUB 10, N-SUB-MULTI 7, D-ADD 7, N-ROUND 7           |                                                                 |
| gemma   | pot        |      70 |          18 |                                    7 | N-ROUND 11, D-ADD 7, N-MUL-MULTI 7, N-GCD 6           | AttributeError 10, NameError 4, IndentationError 2, TypeError 2 |
| mamay   | cot        |      53 |           0 |                                    3 | N-SUB-MULTI 10, N-DIV-MULTI 8, D-SUB 7, N-ADD-MULTI 4 |                                                                 |
| mamay   | pot        |      55 |          20 |                                   11 | G-VOL 8, N-DIVREM 7, N-ROUND 7, N-LCM 5               | ValueError 7, SyntaxError 4, AttributeError 3, NameError 3      |