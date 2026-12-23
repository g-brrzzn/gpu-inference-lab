# Confirmatory test 2: a larger model with drafts against a smaller model that votes

**Status: frozen by the commit that contains this line, before any question of the test
split was run.** Only an "Outcome" section may be added below. The first draft is in
commit 6d3dbf6; what changed is listed at the end.

## Question

Decoding one answer leaves most of the GPU's arithmetic idle. Is that arithmetic better
spent on drafting for a model twice the size, or on voting with the smaller model?

F35 suggested the two are about even. It came from looking at results, so it needs its
own data, and voting had only been tried on arithmetic word problems.

## Arms

All in the engine, INT8 weights, 512-token cap, same prompt ending in "Please reason step
by step, and put the letter of your final answer within \\boxed{}."
(`bench/arc_test.py`, settings in `results/arc_settings.json`).

| Arm | Method | Settings |
|---|---|---|
| A | Qwen2.5-1.5B, vote of 8, temperature 0.7, sibling drafting | stopped when 3 agree |
| B | Qwen2.5-3B, one greedy answer, 0.5B draft model | k = 4 |
| C | Qwen2.5-1.5B, one greedy answer, 0.5B draft model | k = 4 |

Chosen on the validation split: k on questions 0-14 (fastest of 3, 4, 6, 8); the stopping
rule on questions 0-149, by replaying full votes (3 agreeing: 82.7% in 1.06 s; every other
rule from 2 to 8 agreeing: 80.7-81.3%).

## Data

ARC-Challenge test split, never run before: all 1172 questions for A and B, the first 500
for C. Options are lettered A, B, C, ... in their given order.

## Decision rules (applied by `bench/arc_judge.py`)

Primary, A against B on 1172 questions:

1. **Accuracy.** One arm is more accurate if the two-sided sign test gives p < 0.05.
2. **Not worse.** A is "not worse" if the 95% bootstrap interval of its accuracy gap to B
   stays above -3 points.
3. **Time.** A is faster if the 95% interval of mean time A / mean time B is below 1.

| Result | Reading |
|---|---|
| A more accurate, or A not worse and faster | voting is the better use on this task |
| B more accurate | a trade: accuracy for time, and voting is not the better use |
| None of these | undecided: the gap is not resolved |

Secondary, A against C on 500 questions: voting helps the 1.5B outside arithmetic if A is
more accurate with p < 0.05.

Power, with 21% of questions where only one arm is right (validation): for A against B,
0.59 for a true gap of 3 points, 0.83 for 4, 0.96 for 5; for A against C,
0.65 for 5 points, 0.92 for 7, 0.99 for 9.

## Expected outcome

A faster, about 0.7x the time of B. B 1-3 points more accurate and not resolved by the
sign test, so most likely "undecided". Voting helps the 1.5B by 3-6 points, possibly too
little to confirm with 500 questions.

## Running it

One arm per process, in sessions of at most 18 minutes, alternating arms so that no arm
gets all the warm or all the cold hours. The script prints counts and times on the test
split, never accuracy; the judge refuses to report before every planned question is done.

## Changes from the draft

- The time match (0.90-1.10) was dropped: on validation A takes 0.7x the time of B, whose
  draft model is accepted less often on this task. "Not worse and faster" replaces it.
- The 7B arm was dropped without measuring it. It would add about 50 minutes of GPU and
  mix runtimes with methods.
- Arm C was added to test voting itself on a second task.

## Outcome (added after the run; everything above is unchanged)

- **B is more accurate:** 83.7% against 77.1% for A, gap 6.6 points (95% interval
  4.3-9.0), only B right on 143 questions, only A on 66, p < 0.00001.
- **A is faster:** 0.71x the time of B (0.70-0.72), 1.05 s against 1.47 s.
- **Reading, by the table above:** a trade, and voting is not the better use on this task.
- **Voting helps the 1.5B outside arithmetic:** 76.0% against 69.8% for C on 500
  questions, 54 against 23, p = 0.0005, at 1.28x the time (1.25-1.31).

The expected outcome was wrong on accuracy: a gap of 1-3 points and "undecided" were
expected, and the gap was 6.6 points. The time ratio was as expected.
