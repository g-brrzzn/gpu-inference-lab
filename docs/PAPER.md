# A larger model, a draft model, or a vote? Using idle arithmetic on one 8 GB GPU

**Draft of 2027-01-01.** Numbers come from the files in `results/`; F numbers refer to
[FINDINGS.md](FINDINGS.md).

## Abstract

When a language model serves one user, most of the GPU's arithmetic is idle: time goes into reading the
weights. That arithmetic can check the guesses of a draft model, which makes one answer faster, or
produce several answers at once and take a vote, which makes the result more accurate. Memory permitting,
a larger model is a third option. We compare the three by wall-clock time on one consumer card (RTX 3070 Ti,
8 GB) with Qwen2.5 models of 1.5B, 3B and 7B, in five tests whose rules were committed before the run.
(1) A vote of 8 answers, stopped when 3 agree, beats one answer of the same model in all three cases tested,
by 5.0 to 7.6 points, but takes 1.28 to 2.23 times as long as an answer sped up by a draft model. (2) If time is
counted on average, a 3B with a draft model beats a voting 1.5B by 6.6 points for 1.40 times the time. (3) If
each question has a hard limit and late answers are thrown away, the order can reverse: at 5 s a voting 3B has 47.7%
right and a 7B 38.3%, although the 7B needs only 4.8 s on average. (4) The reversal is an artefact of throwing answers
away: a 7B that is asked for its answer 0.1 s before the limit has 56.7% right, 9.0 points more than the 3B, and is ahead at
every limit from 3 to 8 s. On this card the plain advice holds: use the largest model that fits, speed it up with a draft
model, and ask for the answer before time runs out. Votes are worth adding only when more time is acceptable.

## 1. Introduction

Decoding one token reads every weight of the model once. With a single user nothing else shares that read,
so the speed is set by memory bandwidth and the arithmetic units wait. On the card used here, a step that
produces 16 answers of a 1.5B model takes 1.5 times as long as a step that produces one (F30).

There are three ways to use this on a small GPU:

- **Draft:** a small model guesses the next tokens and the main model checks them in one pass [1].
- **Vote:** the model writes several answers at once and the most common one wins [2].
- **Larger model:** use the memory for more weights, as far as it goes.

All three are known. What a person with one card needs is the choice between them: **given this GPU and a time
limit, which one gives the most right answers?** Work on this question mostly counts tokens, operations or
memory, or reports average latency on other hardware (section 2).

That parallel answers are cheap, that votes help, and that averages mislead under deadlines is known. Contributions:

1. Wall-clock comparisons of the three options on a consumer GPU, where a single answer is always sped up by
   a draft model. Against that rival a vote costs more than it seems.
2. Five tests with rules, questions and expected outcome committed before the run, including the
   outcomes that went against expectations.
3. A warning for comparisons under a time limit: a smaller model that votes beat a larger one only because the larger
   one's unfinished answers were thrown away. Asking for the answer in time reversed the result.

## 2. Related work

**Votes and time.** Self-consistency [2] and speculative decoding [1] are standard. Drafting between parallel
samples [3] and stopping samples early [4] are also known, and both are used here. Wang et al. [5] study how to divide a GPU
between parallel branches and speculation, by latency; they do not set a larger model against votes at equal
time. Hassid et al. [6] compare small models with many samples against large ones at equal compute.

**Memory.** Kim et al. [7] look for the best use of a fixed amount of memory among model size, precision and
votes, and find that votes pay off from about 4.2 GB of weights up. Their budget is memory; in the parts we
read, time per question is not compared between votes and single answers.

**When votes hurt.** Yang et al. [8] find that votes of 5 from models of 0.5B and 1B can turn right answers
into wrong ones, and lose about 3 points to a single answer in one setting. They count passes, not time.

**Choosing for a time limit.** "Probe, Predict, Plan" [11] is the closest work. On Apple laptops it predicts decode time from
a short hardware probe and picks model size, reasoning budget and number of votes for a limit. At about equal
estimated time a single answer of a 4B beats a vote of a 1.7B by 8.7 to 11.9 points, in line with section 5.2. Its
limits hold on average over questions, and it has no draft models. On phones, a study of mobile NPUs [12] finds
that small models with parallel samples scored by a reward model can beat larger ones at lower average latency.

**Deadlines.** "Late but Valuable" [13] shows, for thinking and fast modes of hosted models, that on-time rate and
answer quality reported separately overstate the value of slow answers. It does not compare model sizes or votes.

**Model size under a token budget.** Sun et al. [9] cut 30 models at token budgets, map those to latency on
an A800, and find medium sizes best under strict limits. They also find that asking for a final answer just before the
limit beats a plain cut. EdgeReasoning [10] measures sizes, token budgets
and parallel votes on a Jetson AGX Orin, by average latency. We
found in these two no draft models as an option, no vote of a small model against one answer of a larger one at
equal time, and no time percentiles.

Our search was short. Parts of [7] and [8] were read through a summary, and [9] was searched for these points
rather than read in full.

## 3. Setup

| | |
|---|---|
| GPU | RTX 3070 Ti, 8 GB, 562 GB/s measured; it also drives the display |
| System | Ryzen 5 7600, Windows 11, driver 610.88 |
| 1.5B, 3B | Qwen2.5-Instruct, INT8 weights, our engine (PyTorch and Triton, one CUDA graph per step) |
| 7B | Qwen2.5-7B-Instruct Q4_K_M, llama.cpp b13554 |
| Draft model | Qwen2.5-0.5B-Instruct, 4 guesses per round (6 on GSM8K) |

**One answer** is greedy and uses the draft model. **Vote** means 8 answers at temperature 0.7, decoded together;
the run ends when 3 agree, otherwise the most common answer wins. In the engine the answers of a vote also guess
for each other, one token each [3]. In llama.cpp they are 8 requests sampled on the GPU.

Time is wall time per question, prompt included, with the model already loaded. Answers are limited to 512
tokens, and to 1024 on MMLU-Pro. An answer from which no number or letter can be read counts as wrong.

**Tests.** For each one a file with the arms, questions and decision rules was committed first
([1](PROTOCOL.md), [2](PROTOCOL2.md), [3](PROTOCOL3.md), [4](PROTOCOL4.md), [5](PROTOCOL5.md)). Accuracy is compared with a two-sided sign test on the
questions where only one arm is right; intervals are 95% bootstrap intervals. In tests 1 to 3 no arm had seen
the questions. In test 4 the answers of the 7B came from test 3 and were known when the limit was
chosen; only the 3B's were new. In test 5 only the closing letters were new.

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
| 1.5B | ARC-Challenge | 500 | 69.8% | 76.0% | 6.2 | 0.0005 | 1.28x |
| 7B | MMLU-Pro | 500 | 55.6% | 60.6% | 5.0 | 0.0066 | 2.23x |

For the 7B the interval of the gap is 1.6 to 8.4 points, so a small gain is not excluded. Part of it comes from
answers that never ended: one answer gave no letter on 45 questions, the vote on 10. Where both gave a letter
the gap is 2.4 points (p = 0.21, counted after the verdict). A longer limit per answer might
shrink the gain.

### 5.2 On average time, a larger model with a draft beats a smaller one that votes

On 1172 questions of ARC-Challenge the 3B with a draft model had 83.7% right in 1.47 s, and the voting 1.5B 77.1% in
1.05 s. The gap is 6.6 points (4.3 to 9.0, p < 0.00001). We had expected 1 to 3 points. If the larger model fits
in memory and the extra time is acceptable, it is the better use of the card.

### 5.3 The average hides the late answers

Now let each question have a hard limit: no answer by then counts as wrong. A vote that is cut still counts the
answers already finished.

![Share of questions answered right within a time limit](figures/deadline.svg)

*Share of questions answered right within the limit. Colors: model. Dashed: vote. For the 7B's vote, the time at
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
already in the cache. The questions are the same 300.

| Limit | 3 s | 4 s | **5 s** | 6 s | 7 s | 8 s |
|---|---|---|---|---|---|---|
| 3B, vote | 30.3% | 45.3% | **47.7%** | 50.7% | 51.0% | 51.3% |
| 7B, asked in time | 51.3% | 53.7% | **56.7%** | 58.3% | 57.3% | 57.0% |

At 5 s the 7B is 9.0 points ahead (3.7 to 14.7), 51 questions against 24, p = 0.0024. We had expected the two to be level. Of the
129 answers closed this way 55 were right. Section 5.4 therefore says more about the cost of throwing answers away than about votes.
That asking beats cutting was known for single answers [9]; here it decides between a larger model and a vote.

## 6. What did not work

- **A voting small model as the answer to hard time limits**: sections 5.4 and 5.5.

- **A rule from times alone.** "The largest model that finishes 90% of questions in time, with a vote if that fits
  too" came within 2.2 points of the best method on stored data (F45). In the next pilot it was up to 22.5
  points worse, because on a hard task a large model that is often late beats a small one that is on time (F46).
  We have no rule that picks the best method for any limit.
- **Calling the larger model only when the votes disagree** was no better than the larger model alone, on two tasks
  (F30, F38).
- **Draft acceptance as a sign of a wrong answer** was weak, and already published (F38).
- **Running models larger than the GPU's memory** by streaming weights was estimated at 1.3 times the CPU's
  speed and dropped (F33).

## 7. Limitations

- One GPU, one operating system, one family of models, three tasks with short answers that can be compared.
- The 7B runs in another program and at 4 bits. Tests that include it compare ways to use the card, not models.
- One sampling seed per question.
- Votes also differ from the single answer by sampling instead of greedy decoding. We did not separate the two.
- In section 5.5 only the 7B is asked for its answer. The 3B's unfinished answers were not, which might help its vote too.
- The tasks are multiple choice or a number. Where a guess is worth nothing, asking early may help less.
- The driver sometimes halves the memory clock under llama.cpp (F43). Section 5.1 compares the 7B's times only at equal
  clocks, and section 5.4 uses only questions on which the 7B was not slowed.

## 8. Conclusion

On this card the idle arithmetic is worth using, and the plain advice survived our tests: take the largest model that fits in
memory and give it a draft model; add a vote if about twice the time is acceptable. Under a hard limit, do not trust the
average time and do not throw away unfinished answers: ask for the answer just before the limit. Without that step our own
comparison pointed to the wrong method.

## Reproducing

| Result | Scripts | Files in `results/` |
|---|---|---|
| 5.1, GSM8K | `bench/confirm_vote.py` | `confirm_vote_qwen2.5-1.5b.json` |
| 5.1, 5.2, ARC | `bench/arc_test.py`, `bench/arc_judge.py` | `arc_verdict_test.json` |
| 5.1, MMLU-Pro | `bench/protocol3.py`, `bench/protocol3_judge.py` | `protocol3_verdict_test.json` |
| 5.3 | `bench/h3_map.py`, `bench/plots.py deadline` | `h3_map.json` |
| 5.4 | `bench/h3_run.py`, `bench/h3_judge.py`, `bench/h3_robust.py` | `h3_verdict.json`, `h3_robust.json` |
| 5.5 | `bench/h3_close.py` | `h3_close_verdict.json` |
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
