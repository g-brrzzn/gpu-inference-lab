# Confirmatory test 4: at 5 seconds per question, does a voting 3B beat the 7B?

**Status: frozen on 2026-12-31**, by the commit that adds this line and before the first question of
arm A was run. Results go in an Outcome section at the end; nothing above it changes.

## Question

Part of H3 of [RESEARCH_PLAN.md](RESEARCH_PLAN.md). The limit is a hard cut: a question without an
answer after T seconds counts as wrong. The simple rule of the plan (M) takes the largest model
whose drafted answer fits the limit on average. At 5 s that is the 7B, which takes 4.8 s. The pilot
(F46) suggests that a vote of the 3B does better there, because it already has answers to count when
the time runs out.

An earlier draft proposed a rule based on the 90th percentile of the times (F45). The pilot spoke
against it, so it is dropped.

## Arms

| Arm | Method | Data |
|---|---|---|
| A | Qwen2.5-3B INT8 in the engine, vote of 8 stopped when 3 agree, 1 guess from the other answers | to be run: `bench/h3_run.py --model 3b --arm V --set test` |
| B | Qwen2.5-7B Q4_K_M in llama.cpp, one greedy answer, 0.5B draft | stored: arm S of protocol 3 |

Up to 1024 tokens per answer, same prompt. A is cut at T by its stored finishing times: the most
common letter among the answers finished by then, the earliest on a tie.

## Questions

300 of the 500 of protocol 3: positions 138-287 and 413-562. On the others the 7B ran at reduced
clocks or was slowed by other programs, which would favour A. The 3B has not run on any of them.

## Decision (applied by `bench/h3_judge.py`)

T = 5.0 s, two-sided sign test on the questions where only one arm is right.

| Result | Reading |
|---|---|
| p < 0.05, A ahead | rule M fails at this limit: a smaller model that votes is the better use |
| p < 0.05, B ahead | rule M holds at this limit |
| anything else | undecided; the gap is reported with its 95% interval |

Reported, deciding nothing: both arms at 3, 4, 6, 7, 8, 10 and 12 s, times, clocks.

Power with 300 questions, if one arm alone is right on 35-45% of them: 0.71-0.82 for a true gap of 10
points, 0.51-0.61 for 8, 0.23-0.29 for 5. The pilot's gap is 7 points, so "undecided" is a likely outcome.

## GPU time

5.4 s per question: about 27 minutes, in two sessions of about 14, plus about 2 minutes of loading each.

## Known limits

- The results of B were known when this was written, and T was chosen with them in view. Only A is
  blind.
- B ran in another runtime and at 4 bits. The test compares two ways to use the card, not two models.
- Asking the model for a final answer when time runs out, as in the EMNLP 2025 study of
  [RELATED_WORK.md](RELATED_WORK.md), could help B and is not tested.
- One task, one limit, one seed. The model is loaded beforehand.

## Outcome (added after the run; everything above is unchanged)

Run on 2026-12-31 in two sessions, 20 minutes of questions in all. `results/h3_test_3b_V.json`,
`results/h3_verdict.json`.

- **Verdict: rule M fails at this limit.** At 5 s the voting 3B has 47.7% right and the 7B 38.3%: gap
  9.3 points (95% interval 3.3-15.3), only A right on 59 questions, only B on 31, p = 0.0042.
- **Other limits** (A / B, %): 3 s 30.3 / 14.0; 4 s 45.3 / 26.0; 6 s 50.7 / 50.0; 7 s 51.0 / 53.7; 8 to
  12 s 51.3 / 55.7. From 6 s on the two are not told apart.
- **Times:** 4.01 s per question for A and 4.80 s for B. A was done within 5 s on 229 questions, B on
  171. The memory clock was full throughout on 295 questions for A and on all 300 for B.

A took 4.0 s per question and not the 5.4 s of the pilot: its steps took 8.8 ms instead of 12.0. Less of
the GPU memory was in use by other programs (about 0.5 GB at the start, against about 1.2 GB or more
around the pilot), which is the likely cause.
