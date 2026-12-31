# Confirmatory test 3: does voting help the largest model that fits?

**Status: frozen on 2026-12-28**, by the commit that adds this line and before the first
question of the test set was run. Results go in an Outcome section at the end; nothing above it
changes.

## Question

When no larger model fits in memory, the choice left is one answer or several. Does a vote
of the largest model that fits beat its own single answer, and at what cost in time? This is
H2 of [RESEARCH_PLAN.md](RESEARCH_PLAN.md). F41 suggests a gain (10 points on 88 questions,
p = 0.064); it needs its own data.

## Arms

Qwen2.5-7B-Instruct Q4_K_M in llama.cpp b13554, on the RTX 3070 Ti 8 GB, up to 1024 tokens
per answer, same prompt ending in "Please reason step by step, and put the letter of your
final answer within \\boxed{}." (`bench/protocol3.py`).

| Arm | Method | Settings (F42) |
|---|---|---|
| S | one greedy answer | 0.5B Q8_0 draft model, 4 guesses per round |
| V | vote of 8, temperature 0.7, whole vocabulary | 8 requests, sampled on the GPU, really stopped when 3 agree |

If no 3 agree, V takes the most common letter, the earliest one on a tie. An answer without
a letter counts as wrong for S and gives no vote in V.

## Data

MMLU-Pro test split in the fixed random order of `bench/pilot_vote_7b.py`, positions 88-587:
500 questions never run before. Both arms answer all of them.

## Decision rules (applied by `bench/protocol3_judge.py`)

Gap is V minus S in points, with its 95% bootstrap interval; p is the two-sided sign test.
The first row that applies counts.

| Result | Reading |
|---|---|
| p < 0.05 and V below S | voting is worse |
| interval entirely below 3 points | H2 rejected |
| p < 0.05 and interval entirely above 3 points | H2 supported, gain above 3 points |
| p < 0.05 and interval above 0 | H2 supported: voting helps, but a gain below 3 points is not excluded |
| anything else | undecided |

**Time** is reported as mean V / mean S with its 95% interval and decides nothing. The clocks
are left to the driver, which can halve the memory clock (F43), so two ratios are given:

- **At equal clocks** (the main one): only questions where the memory clock stayed full (9000
  MHz or more) in both arms, or reduced (4000-6000 MHz) in both. Reported if at least 100
  questions qualify.
- **As the GPU ran:** all questions, with the number of questions in each clock state per arm.
  If the driver treats the arms differently, this ratio includes that.

Accuracy uses all questions.

Power, with exactly one arm right on 22% of the questions (F41): 0.63 for a true gap of 5
points, 0.90 for 7, 1.00 for 10.

## Reported, but deciding nothing

Answers without a letter, the gap on questions where both arms gave one, answers cut at 1024
tokens, votes stopped at 3, ms per token, core clock.

## Expected outcome

V ahead by 5-9 points with p < 0.05, at 2-2.5x the time of S (2.4x in the rehearsal).

## Known limits

- A vote also differs from S by sampling instead of greedy decoding. In F41 one sampled
  answer was 4.6 points above the greedy one, so part of a gain may come from that.
- One model, one task, one GPU, one seed per answer.

## Running it

Arms take turns in blocks of 25 questions, and the order changes from block to block. Short
sessions with pauses between them, about 3.5 hours of GPU in all at reduced clocks. The
script never prints accuracy on the test set, and the judge refuses to report before both
arms are complete.

## Rehearsal

Positions 0-24 (used by F41), 2026-12-28, `results/protocol3_rehearsal.json`. Both arms ran
all 25 questions at the reduced clock. S took 6.54 s per question and V 15.67 s: 2.40x, 95%
interval 2.15-2.69. 24 of 25 votes stopped at the third equal answer; stopped answers were gone
within 1.0 s. S was right on 9 and V on 14, which is not new evidence: F41 used these questions.
The core clock was added to the stored data after this run and checked with `--check`; it
changes no rule.

## Outcome (added after the run; everything above is unchanged)

Run on 2026-12-28 and 2026-12-31, `results/protocol3_test.json` and
`results/protocol3_verdict_test.json`. Both arms answered all 500 questions.

- **Verdict: H2 supported; voting helps, but a gain below 3 points is not excluded.** V is right on
  60.6% and S on 55.6%, gap 5.0 points (95% interval 1.6-8.4), only V right on 52 questions,
  only S on 27, p = 0.0066.
- **Time at equal clocks:** 2.23x (2.16-2.29), 11.89 s against 5.34 s, on 481 questions. As the
  GPU ran: 2.21x (2.12-2.29) on all 500.
- **Clocks:** S full on 442 questions, reduced on 50, mixed on 8; V 441, 47 and 12. Median core
  clock 1905 MHz for S and 1818 MHz for V.
- **Answers without a letter:** 45 for S and 10 for V. Where both gave a letter (454 questions)
  the gap is 2.4 points. S reached the 1024-token limit on 37 questions.
- **Votes stopped at 3:** 447 of 500. Stopped answers were gone within 1.05 s. Median ms per
  token: 8.9 for S, 17.9 for V.

The expected outcome held: 5-9 points, p < 0.05, at 2-2.5x the time.

**Conditions of the run.** Other programs kept the CPU busy during part of the sessions of
2026-12-31, which can lengthen the times of either arm. One session ended with an error before
the first question of a block: the server had not finished loading the model. No question was
lost or answered twice.
