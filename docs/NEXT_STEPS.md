# Where the work stands and what comes next

Written 2026-12-27, updated 2027-01-01, so that the work can be continued in a new session with no other context.
Update it when a step is finished. Background: [RESEARCH_PLAN.md](RESEARCH_PLAN.md) (question
and hypotheses), [FINDINGS.md](FINDINGS.md) (F44-F55 are the latest results),
[CLAIMS.md](CLAIMS.md) (what is proven and what is not).

## In short

- **Question:** on one GPU (RTX 3070 Ti 8 GB) and with a time limit per answer, what gives the
  most accurate answers: a larger model, a draft model, or voting? The scope is this GPU only.
- **H1** (step times can be predicted): holds here (F39).
- **H2** (voting helps the largest model that fits): supported (F44). The 7B vote gains 5.0
  points on 500 MMLU-Pro questions, p = 0.0066, for 2.23x the time. A gain below 3 points is not
  excluded, and much of it is questions where the single answer gave no letter.
- **H3** (the best choice for a time limit can be predicted): the simple rule is the result on MMLU-Pro. A
  voting 3B beats a 7B that is cut at 5 s (F47), but a 7B asked for its letter just before the limit beats the
  3B by 9.0 points, p = 0.0024 (F48), and is ahead at every limit from 3 to 8 s.
- **Now:** five confirmatory tests are finished and the paper has a draft. Next: the plan below.

## Plan (2027-01-01, for one card)

The project asks one question: **what can one consumer card do for one person, and what limits it?** The engine is a tool for that. It is not meant to become a
runtime. No other card is available for now, so every claim stays limited to this one, and the evidence has to come from
elsewhere: repeated runs under other conditions, predictions written down before the measurement, and a second family of models.

| # | Phase | GPU | Done when |
|---|---|---|---|
| 1 | **Close the holes of the reports** | about 10 min | the vote gets the same help as the 7B ([PROTOCOL6.md](PROTOCOL6.md)), the speed tables say what they include, the repository has a licence |
| 2 | **Compression: predict, then measure** | 2 sessions of 5 min | a small model built from the rules of F52 predicts the reading speed of data it has not seen, and the predictions are committed first. Also new: 13-15 bits, 64-bit words, and the cost of compressing again by a copy |
| 3 | **Repeat the findings about the card** | 2 min on each of 3 days | F49, F52 and F53 hold on three days, one of them after a restart, with driver version and uptime stored. The clocks of F51 are looked at on the same occasions |
| 4 | **How far do the results on votes reach?** | part 1 none, part 2 about 15 min | part 1: from stored times, a map of which method wins if a vote cost more or less against one answer, as it would on a card with another ratio of arithmetic to bandwidth (a card that is faster at everything only moves the time limit). Part 2: one frozen test of vote against single answer on Llama-3.2, a family not used for votes so far |
| 5 | **INT4 in the engine**, only if an estimate says so | estimate: none | the estimate compares the gain with llama.cpp's Q4_K_M at equal perplexity. It is the only way to run the 7B in the engine: at INT8 its weights alone take about 7.6 GB |

What this cannot replace: whether the compression behaves the same on other Ampere cards or on Ada stays unknown, and the reports have to say so. The scripts are
public, so others can run them.

Not planned, with the reason:

- A system that picks model, draft or vote by itself: the rule from times alone failed (F46), and the strategies are known for one family of models only.
- Batching for several users, faster prefill, more runtimes to compare: they do not serve the question above.
- Models of 14B and more: they do not fit, and streaming them was estimated at 1.3 times the speed of the CPU (F33).

When the slow clocks come back (F51): one minute of `bench/clock_states.py`, before anything else.

## State of the files

Everything up to F55 is on `main` and on `protocol-3`, which are equal. The repository on GitHub is public.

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

Done 2026-12-31 in the short form of [PROTOCOL4.md](PROTOCOL4.md): `results/h3_verdict.json`, F47.

Then corrected by [PROTOCOL5.md](PROTOCOL5.md), 2027-01-01, F48: the 7B wins if it is asked for its letter in time.

Tests are kept short: reuse stored answers and compute the sample size first.

## Step 7: the paper

First draft in [PAPER.md](PAPER.md), 2027-01-01. Its numbers were checked against `results/`. Open:

- Review of the text, the title and the order of the results.
- Author names and where to publish it.
- **How new it is** ([RELATED_WORK.md](RELATED_WORK.md), last section): little. Most results confirm known ones on
  other hardware. Decide whether the text is a paper or a technical report.
- Optional, short GPU session: ask the 3B's unfinished answers for a letter as well, so that both sides of F48 have
  the same help. Its texts were not stored, so the vote has to run again.

## Step 8: something new, specific to this card

Started 2027-01-01. F49: compressible memory works on this card, which was not found documented. Its use for weights with
precision by block was tested and dropped (F50). Left, in short sessions:

1. **Reduced clocks (F51):** remedy found, `scripts/keep_clocks.py`, 1.5-1.7x. The slowdown comes and goes with a state of the machine.
   Find what switches it: run `bench/clock_states.py --conditions draft --seconds 24` (1 minute) at different moments and compare
   the stored context. Ruled out in the good state: browser, video, 3D drawing, nobody at the PC, the load itself. Left: the other programs
   of the slow period, and time since start or sleep. Do not publish a cause before that.
2. **Memory compression (F49, F52):** the rules are measured. Open: a real use, for example sorted indices of a sparse matrix or a search
   index, and the same scripts on another card.
3. Texture units to decode weights: an estimate first, no GPU.

## Smaller open points

- Repeat the 3B steps at 1 and 2 parallel answers, the two worst cells of F39 (-14%, -13%).
- Would the gain of F44 survive a limit above 1024 tokens? 37 single answers were cut there, and
  the gap is 2.4 points (p = 0.21) where both arms gave a letter.
- Were the engine's own timings affected by the reduced clock (F43)? Not checked.
- Did the reduced clock cause the slowdown of F28? The ratio fits; not tested.
- In F41, 7-8 equal answers were right 29 times in 37, against 19 in 51 otherwise. Agreement as
  a confidence signal would need its own test.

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
