# Confirmatory test 2: a larger model with drafts against a smaller model that votes

**Status: draft. Not frozen; nothing has been run.** It is frozen by the commit that
fills in the open items below. After that only an "Outcome" section may be added.

## Question

Decoding one answer leaves most of the GPU's arithmetic idle. At equal time, is that
arithmetic better spent on (a) drafting for a model about twice the size, or (b) voting
with the smaller model?

F35 suggests (a) is at least as good. It came from looking at results, so it needs its
own data.

## Arms

| Arm | Method | Runtime | Expected time (F32, F34, F35) |
|---|---|---|---|
| A | Qwen2.5-1.5B INT8, stopped vote of 8, sibling drafting | engine | 1.1 s |
| B | Qwen2.5-3B INT8, one greedy answer, 0.5B draft | engine | 1.1 s |

A and B are the primary pair: same engine, same weight format, about the same time.
Secondary, only if gate 1 passes: Qwen2.5-7B Q4_K_M with a 0.5B draft in llama.cpp, one
answer, against the 3B vote. That pair mixes runtimes and stays descriptive.

## Data

ARC-Challenge test (multiple choice, about 1170 questions): a second task, with
comparable answers, never used here. Settings are chosen on its validation split only.

Why not the 269 unused GSM8K problems: `bench/power_sign_test.py` gives them a power of
0.20-0.25 for a true gap of 3 points, against 0.74-0.87 for 1172 questions. They stay
reserved as a second, smaller check on arithmetic.

## Measures and decision rules

1. **Time match.** Mean time A / mean time B within 0.90-1.10; otherwise the accuracy
   comparison is reported as a trade and not as "at equal time".
2. **Accuracy.** Two-sided sign test, p < 0.05. B better: drafting for a larger model
   wins. A better: voting wins. Neither: the two are reported as not told apart, with
   the 95% interval of the gap, and voting's case rests on memory (1.8 GB of weights
   against 4.0 GB).

Time is wall time from the tokenized prompt to the extracted answer, as in test 1.

## Running it

Sessions of at most 20 minutes of GPU, resumable. Accuracy is not looked at until all
questions are done, since stopping when it looks good would break the test.

## Open items before freezing

1. **Gate: is the 7B arm worth having?** Measure llama.cpp with the 7B and a 0.5B draft
   for 2 minutes. If drafting does not speed it up, as with the 1.5B (F28), drop the arm.
2. **Stopping rule for four options.** With 8 answers over 4 options, 3 equal answers
   happen easily by chance, so "3 agree" is a weaker signal than with free numbers.
   Choose the rule on the validation split.
3. **Prompt and extraction** for a letter answer, checked on the validation split.
4. **Ceiling.** If both arms exceed 90% on the validation split, the task is too easy to
   separate them; use a harder one.
5. **k for arm B**, picked on the validation split as in test 1.
6. **Expected outcome**, written down.
