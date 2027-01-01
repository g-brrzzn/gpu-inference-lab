# Confirmatory test 5: does the voting 3B still win if the 7B may close its answer?

**Status: frozen on 2027-01-01**, by the commit that adds this line and before the first closing letter of the test was
produced. Results go in an Outcome section at the end; nothing above it changes.

## Question

In protocol 4 (F47) a 7B that had not finished after 5 s was simply cut and counted as wrong. Prior work (Sun et
al., EMNLP 2025, see [RELATED_WORK.md](RELATED_WORK.md)) finds that asking for the final answer just before the
limit beats a plain cut. Does the 3B's lead of 9.3 points at 5 s survive against a 7B that does this?

## Arms

| Arm | Method | Data |
|---|---|---|
| A | Qwen2.5-3B, vote of 8 stopped when 3 agree, cut at T | stored: protocol 4 |
| C | Qwen2.5-7B, one drafted answer; if it is not done by T, it is stopped 0.1 s before T and asked for its letter | answers done by T stored (protocol 3); the closing letters are new |

**Closing** (`bench/h3_close.py`). The stored text is cut at the token reached at T - 0.1 s, assuming an even pace
within the answer. Then `\n\nTime's up. Therefore, the final answer is \boxed{` is added and the 7B gives one letter,
greedy, with only A to J allowed. The text so far is loaded into the cache first, as it would be in real use,
and only the closing request is timed. A letter that takes more than 0.1 s counts as wrong.

The 300 questions are those of protocol 4. At T = 5 s, 129 answers of the 7B are closed this way.

## Decision (applied by `bench/h3_close.py --judge`)

T = 5.0 s, two-sided sign test on the questions where only one arm is right.

| Result | Reading |
|---|---|
| p < 0.05, A ahead | F47 holds against this rival too |
| p < 0.05, C ahead | the 7B is the better use at 5 s if it closes its answers |
| anything else | not told apart: F47 holds only against a 7B that is cut |

Reported, deciding nothing: the same at 3, 4, 6, 7 and 8 s, how many closing letters are right, and how many
are late.

## Expected outcome

Not told apart. The 7B has 38.3% at 5 s without closing; if a third of the 129 closing letters are right it reaches
about 52%, against 47.7% for the 3B.

## Known limits

- The results of A, and of C's finished answers, were known when this was written. Only the closing letters are new.
- The 3B gets no such help: when its time runs out, only its finished answers count. Its texts were not stored.
- The prompt does not warn the model about the limit, as Sun et al. do.
- The token reached at the cut is an estimate.
- One closing phrase, chosen without comparing alternatives.

## Trial

`results/h3_close_trial.json`: questions 388-412, which are not in the test, with 0.3 s set aside. The letter took
0.02 s in the median and 0.05 s at most, so the time set aside was lowered to 0.1 s, which favours C.

## Outcome (added after the run; everything above is unchanged)

Run on 2027-01-01, `results/h3_close_test.json`, `results/h3_close_verdict.json`.

- **Verdict: the 7B is ahead at 5 s.** C has 56.7% right and A 47.7%: 9.0 points for C (95% interval 3.7-14.7), only C
  right on 51 questions, only A on 24, p = 0.0024.
- **Closing letters:** 55 of 129 right. They took 0.02 s in the median and 0.05 s at most; none was late.
- **Other limits** (C / A, %): 3 s 51.3 / 30.3; 4 s 53.7 / 45.3; 6 s 58.3 / 50.7; 7 s 57.3 / 51.0; 8 s 57.0 / 51.3.

The expected outcome was wrong: "not told apart" was expected, with a third of the closing letters right. It was 43%.
