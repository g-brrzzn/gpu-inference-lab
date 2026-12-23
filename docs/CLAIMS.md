# State of the claims

One line per claim, with how far it has been tested. Details are in
[FINDINGS.md](FINDINGS.md) under the F number.

- **Confirmed:** rules fixed before the run, on unused data.
- **Measured:** repeated or direct measurement on this machine; no fixed rules.
- **Exploratory:** seen while looking for ideas; may not hold.
- **Rejected:** tested and dropped.

Everything holds for one GPU (RTX 3070 Ti, Windows) and models of 0.5-7B.

## Confirmed

| Claim | Evidence |
|---|---|
| A stopped vote of 8 from Qwen2.5-1.5B is more accurate on GSM8K than its own single answer: 79.2% vs 71.6% | F35, 250 unused problems, p = 0.0009 |
| That vote takes 1.43x (1.39-1.47) the time of a single answer with a draft model | F35 |

## Measured

| Claim | Evidence |
|---|---|
| The engine decodes faster than llama.cpp on three small models | F16-F26: 1.02-1.50x FP16, 1.14-1.45x INT8 |
| llama.cpp loses that time around its matmul kernels (host sampling, small kernels), not in them | F26 |
| Checking 8 (0.5B) to 16 (1.5B) tokens costs about one weight read | F27 |
| Speculative decoding on the GPU: 1.29x over 8 prompts, up to 1.55x | F29 |
| 16 parallel answers cost 1.5x the step time of one | F30 |
| Stopping at 3 of 8 agreeing saves 21-22% of the vote's time | F31, problems not used to choose the rule |
| Parallel answers drafting for each other decode 1.28-1.31x faster | F32 |
| 32-row steps are 11% faster with launch configs tuned at that width and one-kernel sampling | F33 |

## Exploratory

| Claim | What is missing |
|---|---|
| Qwen2.5-7B Q4_K_M answering once is 3-5 points above the votes | 100 problems cannot resolve it (F34) |
| At equal time, a 3B with a draft model and a voting 1.5B are about as accurate | Different runs, not told apart (F35); the subject of [PROTOCOL2.md](PROTOCOL2.md) |
| When 3 of 8 answers do not agree, the answer is usually wrong (right 21% of the time) | 28 problems (F35); needs its own test as a confidence signal |
| Voting helps outside arithmetic word problems | Never tested |

## Rejected

| Idea | Why |
|---|---|
| Voting takes the time of one answer | True only against plain decoding (F32); 1.43x against a sped-up answer (F35) |
| A megakernel for the whole step | Bounded at 4-7% (F22, F24) |
| Calling the 3B only when the 1.5B answers disagree | No better than the 3B alone (F30) |
| More guesses per parallel answer | 3 guesses tie with 1 (F33) |
| Streaming weights of models larger than VRAM | 1.3x per pass over the CPU on this machine (F33) |
| llama.cpp's Q8_0 loses to its 34-byte blocks | Its large matmuls match the engine's (F26) |

## Threats to validity

- One GPU, one operating system, one model family for the voting results.
- One task for the voting results, with answers that can be compared.
- Models may have seen GSM8K-like data in training. That affects absolute accuracies more
  than comparisons between sizes of one family, but not provably so.
- Comparisons with llama.cpp mix runtime and method.
