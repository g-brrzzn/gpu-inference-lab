# Where the work stands and what comes next

Written 2026-12-27, updated 2026-12-31, so that the work can be continued in a new session with no other context.
Update it when a step is finished. Background: [RESEARCH_PLAN.md](RESEARCH_PLAN.md) (question
and hypotheses), [FINDINGS.md](FINDINGS.md) (F44 is the latest result),
[CLAIMS.md](CLAIMS.md) (what is proven and what is not).

## In short

- **Question:** on one GPU (RTX 3070 Ti 8 GB) and with a time limit per answer, what gives the
  most accurate answers: a larger model, a draft model, or voting? The scope is this GPU only.
- **H1** (step times can be predicted): holds here (F39).
- **H2** (voting helps the largest model that fits): supported (F44). The 7B vote gains 5.0
  points on 500 MMLU-Pro questions, p = 0.0066, for 2.23x the time. A gain below 3 points is not
  excluded, and much of it is questions where the single answer gave no letter.
- **H3** (the best choice for a time limit can be predicted): not started.
- **Now:** protocol 3 is finished and written down. Next: step 6, the design of H3.

## State of the files

F40-F43 and the frozen protocol 3 are committed on the branch `protocol-3`, not merged into
`main`. There is no git remote, so the only copy is on this disk.

Not in git, needed by the scripts: `models/`, `third_party/llama.cpp-b13554/`, and
`.cache/data/mmlu_pro/` (see [SETUP.md](SETUP.md)).

## Step 1: GPU clocks (settled: left to the driver)

The driver often holds the GPU at reduced clocks under llama-server (F43). Decision of
2026-12-28: the clocks are not locked, because the question is how to run models better on the
card as it behaves. The control panel setting did not change it. Protocol 3 stores the clocks
with each question and compares times at equal clocks; accuracy does not depend on them.

## Step 2: rehearsal (done 2026-12-28)

Questions 0-24, numbers in [PROTOCOL3.md](PROTOCOL3.md). Runner, stopping and judge work. The
vote took 2.4x the time of the single answer, not the 1.6x expected from one question.

## Step 3: freeze the rules (done 2026-12-28)

The commit that marks `docs/PROTOCOL3.md` as frozen is the proof that the rules came before the
first test question. Do not change the arms, rules, runner or judge afterwards.

## Step 4: the test (done 2026-12-31)

500 of 500 questions in both arms, judged once: `results/protocol3_verdict_test.json`.

## Step 5: write it down (done 2026-12-31)

Outcome section in PROTOCOL3.md, F44, CLAIMS.md, ROADMAP.md, RESEARCH_PLAN.md and AGENTS.md.

## Step 6: H3 on this GPU

Not designed in detail. Outline:

1. List the configurations: 1.5B, 3B and 7B, each with one drafted answer or a stopped vote.
2. Predict the time of each from H1. The constants of F39 are for the engine with INT8 weights;
   the 7B runs in llama.cpp at 4 bits and needs its own.
3. Take accuracy per model from a small set of used questions.
4. For several time limits, write down the predicted best choice and commit it.
5. Run on questions or a task not used before.
6. Compare with the simple rule: the largest model that fits the memory and the time limit,
   answering once with a draft. If the prediction only repeats that rule, the rule is the result.

Known risk: on ARC-Challenge the simple rule loses only for limits between about 1.05 and 1.47 s.

## Step 7: the paper

Question, map of choices, the confirmatory tests, what failed. Closest prior work: arXiv
2510.10964 (memory budget, not time); others in RELATED_WORK.md. arXiv 2510.10964 and
2611.11201 were read only in part: read both in full before claiming novelty.

## Smaller open points

- Repeat the 3B steps at 1 and 2 parallel answers, the two worst cells of F39 (-14%, -13%).
- Would the gain of F44 survive a limit above 1024 tokens? 37 single answers were cut there, and
  the gap is 2.4 points (p = 0.21) where both arms gave a letter.
- Is part of the vote's gain just sampling instead of greedy decoding? In F41 one sampled answer
  was 4.6 points above the greedy one. Protocol 3 does not separate the two.
- Were the engine's own timings affected by the reduced clock (F43)? Not checked.
- Did the reduced clock cause the slowdown of F28? The ratio fits; not tested.
- In F41, 7-8 equal answers were right 29 times in 37, against 19 in 51 otherwise. Agreement as
  a confidence signal would need its own test.
- The status section of README.md is older than this file.

## Unused data (keep it that way until a frozen protocol uses it)

- MMLU-Pro test, fixed order of `bench/pilot_vote_7b.py`: positions 588-12003 free.
- GSM8K test 1050-1318. ARC-Challenge is used up.

## Working rules that are easy to miss

- Before asking for approval of a run, state how long it takes and how long the GPU is busy.
- Ask before downloads, commits and changes to system settings.
- Before testing a gain, check that "any of the 8 right" is well above the single answer (F40).
- In llama-server send 8 requests for 8 answers: `n_cmpl` is slow outside slot 0 and, with
  `--backend-sampling`, gives all answers the same first token (F42).
- Store the memory clock next to every llama-server timing (F43).
- Never run two GPU measurements at the same time.
