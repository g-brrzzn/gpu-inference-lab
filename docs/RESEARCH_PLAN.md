# Research plan

Written 2026-12-23, after two confirmatory tests (F35, F37). It says where something new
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

## Hypotheses

| | Hypothesis | Fails if |
|---|---|---|
| H1 | Time per answer follows from a few short measurements (weight bytes, bandwidth, cost per row, tokens accepted) | error above 15% on configurations not used to fit it |
| H2 | When no larger model fits in memory, voting on the largest one that fits beats its single answer by 3 points or more | the 95% interval of the gain includes 0, or lies below 3 points |
| H3 | H1 plus accuracy measured once per model picks the best configuration for a time limit on a GPU it has not seen | it picks a configuration more than 3 points below the best one measured |

H3 is the possible contribution. H1 and H2 are what it stands on. H2 alone would turn
F37's advice into a tested rule; H1 alone is a useful tool.

## Order of work

| Step | Work | GPU time | Stop or change course if |
|---|---|---|---|
| 1 | Read the three neighbours in full and search again, looking for H3 | none | someone has done H3: change the question |
| 2 | H1 on stored runs: fit on some configurations, predict the others | none | the error is above 15% after one revision |
| 3 | H2, as protocol 3: 7B in 4 bits, one drafted answer against a vote | pilot 15 min, then sessions | the pilot shows that votes at that size need more memory than there is |
| 4 | H3 on a second GPU, predictions committed before the run | another machine | no second GPU: the paper claims one GPU only |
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
- **Step 4 can come before step 3.** H1 is only worth much if its constants can be
  measured in minutes on another GPU and still predict it. A free cloud notebook GPU (for
  example a T4: older architecture, 16 GB, about half the bandwidth) would do.

## Rules kept from now on

- Ideas are looked for in used data; claims are tested on unused data with rules
  committed first.
- Sample size is computed before a comparison (F36).
- The rival is always the best known use of the same hardware, sped up as far as the
  proposed method is.
- Every idea gets a literature search before GPU time.
- What fails is written down with the same care (docs/CLAIMS.md, Rejected).

## Unused data

GSM8K test 1050-1318 (269 problems). ARC-Challenge is used up. Protocol 3 needs a new
set of about 1000 questions or more.
