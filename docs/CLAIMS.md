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
| Voting also helps on ARC-Challenge: 76.0% vs 69.8% for 1.28x the time | F37, 500 unused questions, p = 0.0005 |
| A 3B with a draft model is more accurate than the voting 1.5B on ARC-Challenge: 83.7% vs 77.1%, for 1.40x the time | F37, 1172 unused questions, p < 0.00001 |
| A stopped vote of 8 from a 4-bit Qwen2.5-7B is more accurate on MMLU-Pro than its own single answer with a draft model: 60.6% vs 55.6%, for 2.23x the time. A gain below 3 points is not excluded | F44, 500 unused questions, p = 0.0066 |
| A model of the memory compressor of this card (differences per byte lane, counts of nonzero words and bytes) predicts the reading speed of new kinds of data | F57, 24 of 26 sets within 15%, mean error 5.0% against 19.8% for the older rule |
| A stopped vote of 8 from Llama-3.2-1B is more accurate on GSM8K than its own greedy answer: 56.6% vs 43.9% | F61, 519 problems, p < 0.000001 |
| With a hard limit of 5 s per question on MMLU-Pro, a 7B asked for its letter just before the limit is right more often than a voting 3B: 56.7% vs 50.3% when the vote may close its answers too, 47.7% when it is cut | F56 (p = 0.040) and F48 (p = 0.0024), the same 300 questions |
| If late answers are thrown away instead, the voting 3B is ahead at 5 s: 47.7% vs 38.3% | F47, same questions, p = 0.0042 |

## Measured

| Claim | Evidence |
|---|---|
| The engine decodes faster than llama.cpp on three small models | F16-F26: 1.02-1.50x FP16, 1.14-1.45x INT8 |
| llama.cpp loses that time around its matmul kernels (host sampling, small kernels), not in them | F26 |
| Checking 8 (0.5B) to 16 (1.5B) tokens costs about one weight read | F27 |
| Speculative decoding on the GPU: 1.29x over 8 prompts, up to 1.55x | F29 |
| 16 parallel answers cost 1.5x the step time of one | F30 |
| The gain of a vote of 8 over greedy comes from counting the answers, and stopping at 3 alike costs at most about one point | F61 on 519 problems (counting +14.3, stopping -0.4); F55 on five used sets (+2.4 to +9.5) |
| Stopping at 3 of 8 agreeing saves 21-22% of the vote's time | F31, problems not used to choose the rule |
| Parallel answers drafting for each other decode 1.28-1.31x faster | F32 |
| 32-row steps are 11% faster with launch configs tuned at that width and one-kernel sampling | F33 |
| A vote of 8 from a 4-bit 7B fits in 8 GB and takes 1.7-1.8x the time of its single answer in llama.cpp | F40, 200 used questions; F41 measured 2.9x, an artefact of the server slot (F42) |
| A 0.5B draft makes the 7B's single answer 1.19x faster in llama.cpp | F42, 8 questions |
| Step times follow from model shape and five GPU constants: 2-6% error on a blind prediction, 14% at worst on known times | F39, this GPU only |

## Exploratory

| Claim | What is missing |
|---|---|
| Qwen2.5-7B Q4_K_M answering once is 3-5 points above the votes | 100 problems cannot resolve it (F34) |
| When 3 of 8 answers do not agree, the answer is usually wrong (right 21% of the time) | 28 problems (F35); needs its own test as a confidence signal |
| Creating a CUDA context every few seconds keeps the card at full clocks under llama-server: 1.46x for a drafted 7B answer, 1.6-1.7x for a vote | F51, switched off and on twice per setting, one machine and driver; only while the machine is in its slow state, whose cause is unknown |
| Compressible memory speeds up unchanged kernels on sorted ids (1.25-2.29x) and sparse matrices (1.09-2.44x), but hardly `torch.mv` (1.06-1.09x) | F53, one run, made-up data |
| llama-server b13893: answers of one request share the first token with `--backend-sampling`, and run 1.6-1.9x slower outside slot 0 | F54, causes read in the source |
| A 32-bit base plus offsets of up to 13 bits compresses in blocks of 128 bytes on this card | F52, F57, inferred from reading speed |
| Compressible memory reads up to 6x faster on this card, if the data are written by a copy and not by a kernel | F49, two kernels tried; cause unknown |
| On MMLU-Pro, from 3 to 20 s per question, the voting 3B would not be the best method even if its vote took half the time | Calculated from stored runs (F58). By the time model of F39 even unlimited arithmetic saves only about 20% |
| The 7B vote gains mostly where the single answer gives no letter | Counted after the verdict of F44: 2.4 points where both gave one, p = 0.21. Needs a test with a longer token limit |
| A split vote marks a likely wrong answer: 64% right against 89% for unanimous ones | AUC 0.72 on ARC (F38), found after the fact |

## Rejected

| Idea | Why |
|---|---|
| Precision chosen by block of weights through compressible memory | About 1% better perplexity than by matrix on the 0.5B, worse on the 1.5B, and it needs 8-bit memory (F50) |
| Under a hard time limit a voting smaller model is the better use of the card | Only if the larger model's late answers are thrown away (F47); asked for its letter in time, the 7B wins by 9.0 points (F48), and by 6.3 if the vote gets the same help (F56) |
| Choosing the model for a hard time limit from the 90th percentile of the times alone | Good on the data that suggested it (F45), up to 22.5 points worse than the best method in the next pilot (F46) |
| Voting takes the time of one answer | True only against plain decoding (F32); 1.43x against a sped-up answer (F35) |
| A voting 1.5B is as good as a 3B with a draft model | 6.6 points worse on ARC-Challenge (F37); F35's near tie was on 250 arithmetic problems |
| A megakernel for the whole step | Bounded at 4-7% (F22, F24) |
| Calling the 3B only when the 1.5B answers disagree | No better than the 3B alone, on two tasks (F30, F38) |
| Draft acceptance as a sign of a wrong answer | Weak outside arithmetic, no better than answer length, already published (F38) |
| More guesses per parallel answer | 3 guesses tie with 1 (F33) |
| Streaming weights of models larger than VRAM | 1.3x per pass over the CPU on this machine (F33) |
| llama.cpp's Q8_0 loses to its 34-byte blocks | Its large matmuls match the engine's (F26) |

## Threats to validity

- One GPU, one operating system, one model family for the voting results.
- Three tasks for the voting results, all with answers that can be compared.
- Models may have seen GSM8K-like data in training. That affects absolute accuracies more
  than comparisons between sizes of one family, but not provably so.
- Comparisons with llama.cpp mix runtime and method.
