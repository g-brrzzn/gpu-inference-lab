# A larger model, a draft model, or a vote? Using idle arithmetic on one 8 GB GPU

Technical report, draft of 2027-01-01. Numbers come from the files in `results/`; F numbers refer to [FINDINGS.md](FINDINGS.md).

## Abstract

When a language model serves one user, the GPU spends its time reading weights and most of its arithmetic is idle. A draft model can use
that arithmetic to make one answer faster. Writing several answers at once and taking a vote uses it to make the answer more accurate. If
memory allows, a larger model is a third option. This report compares the three by wall-clock time on an RTX 3070 Ti with 8 GB, using Qwen2.5
models of 1.5B, 3B and 7B and a Llama-3.2 of 1B, in seven tests whose rules were committed before the run.

A vote of 8 answers, stopped when 3 agree, beat one answer of the same model in the four cases tested, by 5.0 to 12.7 points. On the three Qwen
models it took 1.28 to 2.23 times as long as an answer sped up by a draft model. Counting average time, a 3B with a draft model beat a voting 1.5B by 6.6 points and
took 1.40 times as long. With a hard limit of 5 s per question and late answers thrown away, a voting 3B had 47.7% right and a 7B 38.3%,
although the 7B needs only 4.8 s on average. That order reversed once the 7B was asked for its answer 0.1 s before the limit: it then
had 56.7% right. It stayed ahead, by 6.3 points (p = 0.040), when the vote's unfinished answers were asked for as well. In these tests the best use of a time limit was the larger model with a draft model, asked for its answer before time
runs out. Votes helped when about twice the time was acceptable.

## 1. Introduction

Decoding one token reads every weight of the model once. With a single user nothing else shares that read,
so the speed is set by memory bandwidth and the arithmetic units wait. On the card used here, a step that
produces 16 answers of a 1.5B model takes 1.5 times as long as a step that produces one (F30).

A small GPU offers three ways to use this. A small draft model can guess the next tokens, which the main model checks in one pass [1]. The model
can write several answers at once, and the most common one wins [2]. Or the memory can hold a larger model, as far as it goes.

All three are known, and so is the fact that averages mislead under deadlines. The open question for a person with one card is which of them
gives the most right answers within a time limit. Most work on this counts tokens, operations or memory, or reports average latency on
other hardware (section 2).

This report adds wall-clock comparisons on a consumer GPU in which the single answer always has a draft model. Against that rival a vote
costs more than it first seems. The rules, questions and expected outcome of the seven tests were committed before each run, and two of the
outcomes went against expectations. One of the tests also shows how a comparison can go wrong: a smaller model that votes beat a larger one only
because the larger one's unfinished answers were thrown away.

## 2. Related work

Self-consistency [2] and speculative decoding [1] are standard. Drafting between parallel samples [3] and stopping samples early [4] are also
known, and both are used here. Wang et al. [5] study how to divide a GPU between parallel branches and speculation by latency, without setting a
larger model against votes at equal time. Hassid et al. [6] compare small models with many samples against large ones at equal compute.

Kim et al. [7] divide a fixed amount of memory among model size, precision, generation length and votes. In their tests votes pay off from
about 4.2 GB of weights up. They measure latency on an A100 for single answers of different lengths, not for votes. Yang et al. [8] find that votes
of 5 from models of 0.5B and 1B can turn right answers into wrong ones. In one of their settings, with 200 problems, the vote is 3 points
below a single answer. They count passes and report no times.

The closest work is "Probe, Predict, Plan" [11]. On Apple laptops it predicts decode time from a short hardware probe, then picks model size,
reasoning budget and number of votes for a time limit. At about equal estimated time, one answer of a 4B beats a vote of a 1.7B by 8.7 to 11.9
points, which agrees with section 5.2. Its limits hold on average over questions, and draft models are not among its options. On phones, a study of
mobile NPUs [12] finds that small models with parallel samples scored by a reward model can beat larger ones at lower average latency.

"Late but Valuable" [13] looks at deadlines for the thinking and fast modes of hosted models. It shows that reporting the on-time rate and the
quality of answers separately overstates the value of slow answers. It compares neither model sizes nor votes.

Sun et al. [9] cut 30 models at token budgets, translate those to latency on an A800, and find medium sizes best under strict limits. They
also find that asking for a final answer just before the limit beats a plain cut. EdgeReasoning [10] measures sizes, token budgets and parallel votes
on a Jetson AGX Orin by average latency. Neither includes draft models, a vote of a small model against one answer of a larger one at
equal time, or percentiles of the time.

The search behind this section was short. Work [10], [11], [12] and [13] was read in part, and [6] only in
search results.

## 3. Setup

| | |
|---|---|
| GPU | RTX 3070 Ti, 8 GB, 562 GB/s measured; it also drives the display |
| System | Ryzen 5 7600, Windows 11, driver 610.88 |
| 1.5B, 3B | Qwen2.5-Instruct, INT8 weights, our engine (PyTorch and Triton, one CUDA graph per step) |
| 7B | Qwen2.5-7B-Instruct Q4_K_M, llama.cpp b13554 |
| Draft model | Qwen2.5-0.5B-Instruct, 4 guesses per round (6 on GSM8K) |

A single answer is greedy and uses the draft model. A vote is 8 answers at temperature 0.7, decoded together. The run ends when 3 agree;
if no 3 do, the most common answer wins. In the engine the answers of a vote also guess
for each other, one token at a time [3]. In llama.cpp they are 8 requests sampled on the GPU.

Time is wall time per question, prompt included, with the model already loaded. Answers are limited to 512
tokens, and to 1024 on MMLU-Pro. An answer from which no number or letter can be read counts as wrong.

For each test a file with the arms, questions and decision rules was committed first
([1](PROTOCOL.md), [2](PROTOCOL2.md), [3](PROTOCOL3.md), [4](PROTOCOL4.md), [5](PROTOCOL5.md), [6](PROTOCOL6.md), [7](PROTOCOL9.md)). Accuracy is compared with a two-sided sign test on the
questions where only one arm is right; intervals are 95% bootstrap intervals. In tests 1 to 3 and 7 no arm had seen
the questions. In test 4 the answers of the 7B came from test 3 and were known when the limit was
chosen; only the 3B's were new. In test 5 only the closing letters were new, and in test 6 only the 71 questions on which the
3B had been late. Tests 4 to 6 share the same 300 questions.

## 4. What a vote costs

Votes look almost free if they are compared with an answer decoded token by token. On GSM8K the stopped vote of
the 1.5B took 1.03 times as long as that (F32). One answer can use the idle arithmetic too, and against
an answer with a draft model the same vote takes 1.43 times as long (F35). We use the second comparison
throughout.

Step times can be predicted. A model with five constants of the GPU, fitted on the 0.5B and 1.5B, was off by 6%
on average and 14% at worst on models left out, and by 2 to 6% on a prediction committed before it was
measured (F39).

## 5. Results

### 5.1 Votes beat one answer of the same model, for more time

| Model | Task | Questions | One answer | Vote | Gap | p | Time |
|---|---|---|---|---|---|---|---|
| 1.5B | GSM8K | 250 | 71.6% | 79.2% | 7.6 | 0.0009 | 1.43x |
| Llama-3.2-1B | GSM8K | 519 | 43.9% | 56.6% | 12.7 | < 0.000001 | 1.19x, no draft model |
| 1.5B | ARC-Challenge | 500 | 69.8% | 76.0% | 6.2 | 0.0005 | 1.28x |
| 7B | MMLU-Pro | 500 | 55.6% | 60.6% | 5.0 | 0.0066 | 2.23x |

In the test on Llama all 8 answers were stored, so the gain can be taken apart. Counting brought 14.3 points (12.0 to 16.8). Sampling instead of greedy decoding changed the result by -1.2 (-4.5 to
1.8), and stopping at 3 alike by -0.4 (-1.5 to 0.6).

For the 7B the interval of the gap is 1.6 to 8.4 points, so a small gain is not excluded. Part of it comes from
answers that never ended: one answer gave no letter on 45 questions, the vote on 10. Where both gave a letter
the gap is 2.4 points (p = 0.21, counted after the verdict). A longer limit per answer might
shrink the gain. This was not tested.

### 5.2 On average time, a larger model with a draft beats a smaller one that votes

On 1172 questions of ARC-Challenge the 3B with a draft model had 83.7% right in 1.47 s, and the voting 1.5B 77.1% in
1.05 s. The gap is 6.6 points (4.3 to 9.0, p < 0.00001). We had expected 1 to 3 points. If the larger model fits
in memory and the extra time is acceptable, it is the better use of the card.

### 5.3 The average hides the late answers

Now let each question have a hard limit: no answer by then counts as wrong. A vote that is cut still counts the
answers already finished.

![Share of questions answered right within a time limit](figures/deadline.svg)

*Share of questions answered right within the limit. Colors: model. Dashed: vote. Points: the 7B asked for its answer just before the limit (section 5.5). For the 7B's vote, the time at
which each answer ended is estimated from its length.*

On ARC-Challenge at 1.5 s, the 3B has 53.4% right and the voting 1.5B 75.4%, on the same 500 questions, although the 3B needs 1.47 s
on average (F45, stored runs). The common rule "the largest model that fits the limit" fails there if "fits" means on
average.

### 5.4 Test: if late answers are thrown away, a voting 3B beats the 7B at 5 s

| Limit | 3 s | 4 s | **5 s** | 6 s | 7 s | 8-12 s |
|---|---|---|---|---|---|---|
| 3B, vote | 30.3% | 45.3% | **47.7%** | 50.7% | 51.0% | 51.3% |
| 7B, one answer | 14.0% | 26.0% | **38.3%** | 50.0% | 53.7% | 55.7% |

The test was at 5 s, on 300 questions of MMLU-Pro: 9.3 points for the 3B (3.3 to 15.3), 59 questions against 31,
p = 0.0042. The 7B takes 4.8 s on average but is done within 5 s on only 171 of the 300 questions. The 3B's vote
is done on 229, and often has some answers to count on the others.

The lead is narrow in time. From 6 s on the two are not told apart, and from 8 s the 7B is 4.3 points ahead (p = 0.19). It
also depends on speed (calculated afterwards from the same runs): with the 3B 1.2 times slower the result stands, with it 1.35 times slower it does
not (p = 0.12), and with the 7B 10% faster the two are level.

### 5.5 Test: a 7B that is asked in time wins

Cutting an unfinished answer wastes the reasoning already written. Here the 7B is stopped 0.1 s before the limit, the words
"Time's up. Therefore, the final answer is" are added, and it gives one letter. This takes 0.02 s, since the text so far is
already in the cache. The 300 questions are those of section 5.4.

| Limit | 3 s | 4 s | **5 s** | 6 s | 7 s | 8 s |
|---|---|---|---|---|---|---|
| 3B, vote | 30.3% | 45.3% | **47.7%** | 50.7% | 51.0% | 51.3% |
| 7B, asked in time | 51.3% | 53.7% | **56.7%** | 58.3% | 57.3% | 57.0% |

At 5 s the 7B is 9.0 points ahead (3.7 to 14.7), 51 questions against 24, p = 0.0024. We had expected the two to be level. Of the
129 answers closed this way 55 were right. So most of the 3B's lead in section 5.4 came from throwing the 7B's answers away.
That asking beats cutting was known for single answers [9].

### 5.6 Test: the same help for the vote

Section 5.5 helps only one side. Here the voting 3B gets the same: just before 5 s every unfinished answer is asked for its letter, and all 8 count. This
takes 0.06 s. The 71 questions on which the vote had been late ran again, against the real clock.

The 3B rises from 47.7% to 50.3%, and the 7B stays ahead by 6.3 points (0.7 to 12.0), 48 questions against 29, p = 0.040. The letters themselves added nothing to the
vote. Counting only the finished answers of the same run gives the same number of right answers, so the rise came from drawing the answers again. Of the 3B's
letters 23% were right, against 43% of the 7B's.

### 5.7 Would another card change this?

A card that is faster at everything only moves the time limits. The order of the methods depends on what a vote costs against one answer, and so on the ratio of arithmetic to memory bandwidth. In the
time model of section 4, a vote would cost about 0.8 of today's time with unlimited arithmetic and 1.5 times as much with a quarter of it.

![Best method by time limit and cost of a vote](figures/vote_cost.svg)

*Best method if the votes took more or less time than measured (calculated, F58). Hatched: a vote. Pale: not told apart from the second best, p above 0.05 at that point.*

On MMLU-Pro the voting 3B is the best method nowhere from 3 to 20 s, even at half its cost, because it has at most 51.3% right with any amount of time. On ARC-Challenge the voting 1.5B
has a window at short limits that closes if votes get dearer. Unfinished answers are lost there, which favors votes (section 5.5). The model was checked on this card only, so this is an estimate.

## 6. What did not work

A rule that used only times looked good at first: take the largest model that finishes 90% of questions in time, and let it vote if the vote fits
too. On stored data it came within 2.2 points of the best method (F45). In the next pilot it was up to 22.5 points worse, because on a hard
task a large model that is often late beat a small one that is on time (F46). No rule was found that picks the best method for any limit.

Calling the larger model only when the votes disagree was no better than the larger model alone, on two tasks (F30, F38). How often the draft
model's guesses were accepted was a weak sign of a wrong answer, and had already been published (F38). Streaming the weights of a model larger than
the GPU's memory was estimated at 1.3 times the speed of the CPU and dropped (F33).

## 7. Limitations

- One GPU, one operating system, mostly one family of models, three tasks with short answers that can be compared.
- The 7B runs in another program and at 4 bits. Tests that include it compare ways to use the card, not models.
- One sampling seed per question.
- A vote differs from the single answer in two ways: it samples, and it counts. The confirmatory runs cannot separate them. In five older sets with all 8
  answers stored, counting gained 2.4 to 9.5 points each time, and sampling alone had no steady effect (F55). On MMLU-Pro, with 88 questions, sampling may
  account for part of the gain.
- In section 5.6 only the questions on which the 3B was late ran again, which favors the 3B. The result there is close to the 5% line.
- The tasks are multiple choice or a number. Where a guess is worth nothing, asking early may help less.
- The driver sometimes halves the memory clock under llama.cpp (F43). Section 5.1 compares the 7B's times only at equal
  clocks, and section 5.4 uses only questions on which the 7B was not slowed.

## 8. Conclusion

The larger model with a draft model won both tests against a smaller one that votes: on ARC-Challenge by average time, for 1.4 times the time, and on
MMLU-Pro at 5 s per question, once its answer was asked for before the time ran out. Adding a vote gave 5 points on the 7B for about twice the time. The average time of a model was a poor
guide to a hard limit: at 5 s the 7B, with an average of 4.8 s, had finished only 171 of 300 questions.

## Reproducing

| Result | Scripts | Files in `results/` |
|---|---|---|
| 5.1, GSM8K | `bench/confirm_vote.py` | `confirm_vote_qwen2.5-1.5b.json` |
| 5.1, 5.2, ARC | `bench/arc_test.py`, `bench/arc_judge.py` | `arc_verdict_test.json` |
| 5.1, Llama | `bench/llama_vote.py` | `llama_vote_verdict.json` |
| 5.1, MMLU-Pro | `bench/protocol3.py`, `bench/protocol3_judge.py` | `protocol3_verdict_test.json` |
| 5.3 | `bench/h3_map.py`, `bench/plots.py deadline` | `h3_map.json` |
| 5.4 | `bench/h3_run.py`, `bench/h3_judge.py`, `bench/h3_robust.py` | `h3_verdict.json`, `h3_robust.json` |
| 5.5 | `bench/h3_close.py` | `h3_close_verdict.json` |
| 5.6 | `bench/h3_close_vote.py` | `h3_close_vote_verdict.json` |
| 5.7 | `bench/vote_cost_map.py` | `vote_cost_map.json` |
| 4 | `bench/predict_time.py`, `bench/predict_round.py` | `predict_time.json` |

## References

1. Leviathan et al., "Fast Inference from Transformers via Speculative Decoding", arXiv 2211.17192.
2. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", arXiv 2203.11171.
3. Li et al., "Speculative Decoding for Multi-Sample Inference", arXiv 2503.05330.
4. "MARS: Margin-Adversarial Risk-controlled Stopping for Parallel LLM Test-time Scaling", arXiv 2606.12935.
5. Wang et al., "Faster and Better LLMs via Latency-Aware Test-Time Scaling", arXiv 2505.19634.
6. Hassid et al., arXiv 2404.00725.
7. Kim et al., "Not All Bits Are Equal: Scale-Dependent Memory Optimization Strategies for Reasoning Models", arXiv
   2510.10964.
8. Yang et al., "When Self-Consistency Hurts: The Hidden Cost of Majority Voting in Small Language Models", arXiv
   2611.11201.
9. Sun et al., "An Empirical Study of LLM Reasoning Ability Under Strict Output Length Constraint", EMNLP 2025,
   pages 7652-7671.
10. Kubwimana and Huang, "EdgeReasoning: Characterizing Reasoning LLM Deployment on Edge GPUs", arXiv 2511.01866.
11. Deshmukh, "Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices", arXiv 2612.40754.
12. "Scaling LLM Test-Time Compute with Mobile NPU on Smartphones", EuroSys 2026, arXiv 2509.23324.
13. "Late but Valuable: Why Deadlines Change the Measured Value of LLM Reasoning", arXiv 2611.11910.
