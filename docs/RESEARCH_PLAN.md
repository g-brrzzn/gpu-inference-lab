# Research plan

Written 2026-12-23, after two confirmatory tests (F35, F37); scope narrowed to one GPU on
2026-12-27. It says where something new
could still be found, how each idea could fail, and in what order to spend GPU time.

## What is not new here

Kernel fusion, speculative decoding, drafting between parallel answers, voting, stopping
votes early, and small models with many samples against large ones all have prior work
([RELATED_WORK.md](RELATED_WORK.md)). Two more ideas were dropped on 2026-12-23 without
using the GPU (F38): draft acceptance as a sign of a wrong answer, and calling the larger
model when a vote is split. A faster kernel would not change this.

## Where something new may be

Prior work compares methods by operations, tokens or accuracy, mostly on server GPUs. The
open question seen from this project is a decision:

> Given a GPU's memory, bandwidth and arithmetic rate, and a time limit per answer, which
> use of the idle arithmetic gives the most accurate answer: a larger model, drafting, or
> voting? Can that be predicted before running it?

F35 and F37 are two points of that map. No paper answering it for one user on a consumer
GPU was found, in searches that were short. Close neighbours: arXiv 2505.19634 (splitting
concurrency between branches and speculation), arXiv 2605.30851 (how much parallelism is
nearly free), arXiv 2404.00725 (small models with many samples, by compute).

**Scope: one GPU, the RTX 3070 Ti 8 GB.** No second GPU is available, so nothing here is
claimed for other hardware.

The closest neighbour found is "Not All Bits Are Equal" (arXiv 2510.10964, found
2026-12-27, main sections read): model size, precision and votes under a fixed *memory*
budget, Qwen3 models, with latency measured separately on an A100 80 GB. It reports that
votes pay off only from about 4.2 GB of weights up. No draft models or prediction of the
best configuration were seen in it. What remains here is a *time* limit on a card where
memory also binds, with drafting as a third option.

## Hypotheses

| | Hypothesis | Fails if |
|---|---|---|
| H1 | Time per answer follows from a few short measurements (weight bytes, bandwidth, cost per row, tokens accepted) | error above 15% on configurations not used to fit it |
| H2 | When no larger model fits in memory, voting on the largest one that fits beats its single answer by 3 points or more | the 95% interval of the gain includes 0, or lies below 3 points |
| H3 | On this GPU, H1 plus accuracy measured once per model picks the best configuration for a time limit, on a task not used to build it | it picks a configuration more than 3 points below the best one measured, or does no better than the simple rule below |

**Simple rule H3 must beat:** the largest model that fits the memory and the time limit,
answering once with a draft model. On ARC-Challenge (F37) that rule loses only for limits
between about 1.05 and 1.47 s, where the voting 1.5B beats the drafted 1.5B. If the
prediction only repeats the rule, the rule is the result.

H3 is the possible contribution. H1 and H2 are what it stands on. H2 alone would turn
F37's advice into a tested rule; H1 alone is a useful tool.

## Order of work

| Step | Work | GPU time | Stop or change course if |
|---|---|---|---|
| 1 | Read the three neighbours in full and search again, looking for H3 | none | someone has done H3: change the question |
| 2 | H1 on stored runs: fit on some configurations, predict the others | none | the error is above 15% after one revision |
| 3 | H2, as protocol 3: 7B in 4 bits, one answer against a vote, on a harder task | pilot done (F40), then sessions | a pilot on the harder task shows no room for 3 points |
| 4 | H3 on this GPU: choices for several time limits committed before running a new task | sessions | the choices never differ from the simple rule |
| 5 | Paper: question, map, two or three confirmatory tests, what failed | none | |

Steps 1 and 2 come first because they cost no GPU time and can end the idea.

### Progress

- **Step 1, done 2026-12-23.** arXiv 2505.19634, read in full: finds the best split between
  branches and drafts by running the system, has no predictor, does not set a larger model
  against votes at equal time, does not discuss memory limits. arXiv 2605.30851, read
  except its appendices H-J: predicts how many positions are nearly free on data-center
  GPUs, not accuracy or a choice of method. arXiv 2404.00725 was seen in search results
  only. Two wider searches found latency predictors for unseen GPUs (arXiv 2606.28565,
  2607.02391) and hardware-aware search of speculative settings (arXiv 2611.22296), and no
  H3. The question stays open as far as was looked.
- **Step 2, done 2026-12-23.** H1 holds on this GPU (F39): 6% mean error on models left out,
  2-6% on a blind prediction.
- **Step 3, first pilot done 2026-12-27 (F40).** Eight answers of the 7B fit (5.6 GB peak)
  at 1.7-1.8x the time of one. ARC-Challenge and GSM8K are too easy for it: at most 2-3
  points to gain.
- **Step 3, second pilot done 2026-12-27 (F41).** On MMLU-Pro there is room: the vote leads by
  10 points on 88 questions (p = 0.064). Go on to protocol 3 once its open points are closed.
- **Step 3, open points closed 2026-12-27 (F42).** The slow votes came from the server slot.
  Settings for protocol 3: vote as 8 requests sampled on the GPU; rival with the 0.5B as
  draft, 4 guesses. Expected ratio about 1.6x.
- **Step 3, protocol 3 drafted** ([PROTOCOL3.md](PROTOCOL3.md)). Rehearsed on 2026-12-28 with the
  clocks left to the driver (F43), then frozen.
- **Step 3, done 2026-12-31 (F44).** H2 is supported: the 7B vote gains 5.0 points (95% interval
  1.6-8.4, p = 0.0066) at 2.23x the time. The interval reaches below 3 points, so the size named
  in H2 is not proven. Next: step 4, H3.
- **Step 4, drafted 2026-12-31** ([PROTOCOL4.md](PROTOCOL4.md)). The limit is read as a hard cut per
  question. A rule from times alone looked good on stored runs (F45) and failed in the pilot (F46). The
  protocol now asks one short question: does a voting 3B beat the 7B at 5 s, where the simple rule
  picks the 7B?
- **Step 4, done in part 2026-12-31 (F47).** At 5 s the voting 3B beats the 7B by 9.3 points
  (p = 0.0042), so the simple rule fails there. H3 as written, a prediction of the best method for any
  limit, is not shown: the one rule tried failed (F46). Next: step 5, the paper.
- **Step 4, corrected 2027-01-01 (F48).** F47 does not survive a better rival: a 7B asked for its letter just before
  the limit beats the voting 3B by 9.0 points at 5 s (p = 0.0024). On this task the simple rule holds from 3 to
  8 s, provided the answer is asked for in time. By the plan's own terms, the rule is then the result.
- **Open for H1:** repeat the 3B steps at 1 and 2 answers, the two worst cells of F39.

## Rules kept from now on

- Ideas are looked for in used data; claims are tested on unused data with rules
  committed first.
- Sample size is computed before a comparison (F36).
- The rival is always the best known use of the same hardware, sped up as far as the
  proposed method is.
- Every idea gets a literature search before GPU time.
- What fails is written down with the same care (docs/CLAIMS.md, Rejected).

## Unused data

GSM8K test 1050-1318 (269 problems). ARC-Challenge is used up. MMLU-Pro test, positions
588 onwards of the fixed order in `bench/pilot_vote_7b.py` (11416 questions).
