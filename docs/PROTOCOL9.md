# Confirmatory test 9: does a vote also help a model of another family?

**Status: frozen on 2027-01-01**, by the commit that adds this line and before the first answer of the test was produced. Results go in an Outcome section at the end;
nothing above it changes.

## Question

All votes so far were tested on Qwen2.5. Yang et al. (arXiv 2611.11201) report that votes can hurt models of 1B and less. Does a vote of 8 that stops when 3 agree beat one greedy answer of
Llama-3.2-1B-Instruct?

## Arms (`bench/llama_vote.py`)

| Arm | Method |
|---|---|
| S | one greedy answer |
| V | 8 answers at temperature 0.7, one guess per step from the other answers; the most common one wins, and the vote ends when 3 agree |

Engine with INT8 weights, at most 512 tokens per answer, prompt and reading of the answer as in protocol 1. In V all 8 answers run to their end and the stop is replayed from the stored times, so
that the parts of the gain can be separated. The date that Llama's template writes into the prompt is fixed.

Data: GSM8K test problems 800 to 1318 (519). Problems 800 to 1049 were used once for Qwen (protocol 1), and the rest never. No Llama answer to any of them has been seen. Arms alternate in order. The run is
split into sessions and continues where it stopped.

## Decision (applied by `bench/llama_vote.py --judge`, once, after all 519)

Two-sided sign test on the problems where only one arm is right.

| Result | Reading |
|---|---|
| p < 0.05, V ahead | the vote helps this model |
| p < 0.05, S ahead | the vote hurts this model |
| anything else | not told apart |

Reported, deciding nothing: the gap with its 95% bootstrap interval, its parts (sampling, counting, stopping, as in F55) and the times.

## Expected outcome

The vote helps, by 5 to 10 points. The gain comes from counting, sampling alone changes little, and stopping early costs at most one point.

## Known limits

- One model, one task, one sampling seed.
- S has no draft model, because no smaller Llama 3.2 exists. The ratio of times is therefore not comparable with those of protocols 1 to 3, which makes accuracy the only verdict.
- The speed settings of the engine for several rows were not tuned for this model.

## Trial

Problems 0 to 29 (`results/llama_vote_trial.json`): 10 right for S and 13 for V. With about a quarter of the problems right in one arm only, 519 problems find a true gap of 8 points in more than 90% of cases.

Check of the vote path: with sampling almost switched off (temperature 0.0001) all 8 answers equalled the greedy one on 6 of 7 problems. On the seventh they split at a word where the two best scores were almost equal
(26.67 and 26.64).

## Outcome (added after the run; everything above is unchanged)

Run on 2027-01-01 in three sessions, `results/llama_vote_test.json`, `results/llama_vote_verdict.json`.

- **Verdict: the vote helps.** V has 56.6% right and S 43.9%: 12.7 points (95% interval 8.9 to 16.6), only V right on 92 problems, only S on 26, p < 0.000001.
- **Parts of the gain:** counting +14.3 (12.0 to 16.8), sampling alone -1.2 (-4.5 to 1.8), stopping at 3 alike -0.4 (-1.5 to 0.6).
- **Times:** 0.64 s for S and 0.76 s for V. S had no draft model.
- 94 of the 4152 sampled answers reached the limit of 512 tokens.

The direction was expected, the size was not: 5 to 10 points were expected.
