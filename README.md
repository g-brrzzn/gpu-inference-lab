# Language models on one 8 GB graphics card

What an RTX 3070 Ti can do with language models when a single person uses it, measured. The project covers how fast one answer can get, what
to do with the arithmetic that stays idle, how to spend a limited time per question, and two behaviors of the card that we did not find
documented.

Everything ran on one machine: RTX 3070 Ti 8 GB, Ryzen 5 7600, Windows 11, driver 610.88. Each number comes from a script in `bench/` and a
file in `results/`, and has an entry (F1 to F61) in [docs/FINDINGS.md](docs/FINDINGS.md).

## Results

| Question | Answer |
|---|---|
| How fast can a small model get? | A small engine written for this card decodes 1.02 to 1.50 times as fast as llama.cpp in FP16 and 1.14 to 1.45 times in INT8, on three models of 0.5B to 1.5B |
| Does a vote of several answers help? | Yes, by 5.0 to 12.7 points in four tests, on two families of models. On the three Qwen models it takes 1.28 to 2.23 times as long as one answer with a draft model |
| A small model that votes, or a larger one? | The larger one. It won on average time, for 1.4 times the time, and within a 5 s limit once it was asked for its answer before the end |
| Can the card read memory faster than its bandwidth? | Yes, up to 6 times faster for data that compress, and a simple model predicts which ones do. Dense model weights do not |
| Why does llama-server sometimes slow down? | The card drops to lower clocks. A new CUDA context restores them, for 1.5 to 1.7 times the speed. The cause is unknown |

## Which setup should you use?

This is the practical advice from sections 2 and 3, for one person who runs a language model on their own graphics card. It uses three ideas:

- **Model size.** 3B means 3 billion learned numbers. Larger models are usually right more often, but they need more memory and more time.
- **Draft model.** A tiny second model guesses the next words, and the main model checks several guesses at once. The quality stays the same and the answer comes sooner.
- **Vote.** The model answers the same question up to 8 times, and the most common answer wins. This takes longer and is right more often.

```mermaid
flowchart TD
    S1["<b>Step 1</b><br/>Pick the largest model that fits<br/>in the memory of your card"] --> S2["<b>Step 2</b><br/>Add a draft model<br/>to get answers sooner"]
    S2 --> Q{"<b>Step 3</b><br/>What matters<br/>most to you?"}
    Q -- "a quick answer" --> A["<b>One answer</b><br/>Nothing else to do"]
    Q -- "an answer by<br/>a fixed time" --> B["<b>Ask in time</b><br/>Just before the limit, tell the<br/>model to give its final answer"]
    Q -- "the best answer, even if<br/>it takes twice as long" --> C["<b>Vote</b><br/>Up to 8 answers, stop<br/>as soon as 3 agree"]
    classDef step fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef goal fill:#dcfce7,stroke:#16a34a,color:#111827
    class S1,S2,Q step
    class A,B,C goal
```

*Blue: what to do and decide. Green: where you end up.* The tests behind it used multiple-choice questions and short math problems, so other tasks may differ.

## 1. How fast can one answer get?

Each new token needs one pass over all the weights, so memory bandwidth sets a ceiling: 562 GB/s on this card, divided by the size of the model.

![Share of the bandwidth limit reached by each runtime](docs/figures/roofline.svg)

llama.cpp loses most of its time around the large matrix products. Its kernels for those are as fast as ours on large matrices. But it copies the
scores of every token to the CPU to pick the next one, and it runs many small steps as separate kernels.

![Time per token, llama.cpp and the engine](docs/figures/breakdown.svg)

The engine in [`engine/`](engine/) keeps the whole step on the GPU and fuses the small steps into the large ones. It gives the same tokens as the
reference implementation in FP16, up to exact ties, and its INT8 weights have almost the same perplexity as FP16.

![Speed of the engine against llama.cpp](docs/figures/speedup.svg)

These speeds favor llama.cpp: its benchmark leaves out the choice of each token, which the engine's times include. The lead shrinks as models grow. llama.cpp's 4-bit format was still 10 to 20% faster than the engine's INT8 on the two larger models, with worse perplexity. The engine
supports two model families and no server, so it is a tool for measuring and no replacement for llama.cpp.

More: [docs/STUDY.md](docs/STUDY.md) and [docs/ENGINE.md](docs/ENGINE.md).

## 2. What to do with the idle arithmetic

While the weights stream in, most of the arithmetic units wait. One step that produces 16 answers of a 1.5B model takes only 1.5 times as long as a
step that produces one. That room can go to a draft model, which makes one answer faster, or to several answers and a vote, which makes the
result more accurate.

Seven tests compared the options. The rules, the questions and the expected outcome of each were committed before it ran.

![Accuracy gaps of the seven tests](docs/figures/tests.svg)

*Each line is one comparison, with the vote on the right. The test on ARC-Challenge holds two of them. In the last three rows both models had 5 seconds per question.*

Votes helped the same model in all four tests, most of all a small Llama, which rose from 43.9% to 56.6%. The gain came from counting the answers, and stopping at 3 alike cost at most about one
point (F55, F61). Votes look almost free next to an answer decoded token by token. Against an answer with a draft
model, which is the fair rival, they cost 28 to 123% more time.

A larger model was the better use of the card when it fit. On 1172 questions of ARC-Challenge a 3B with a draft model had 83.7% right, and a voting
1.5B 77.1%, for 1.4 times the time.

## 3. Spending a limited time per question

An average hides late answers. The 7B needs 4.8 s per question on average, yet it finished only 171 of 300 questions within 5 s.

![Share of questions answered right within a time limit](docs/figures/deadline.svg)

*Color shows the model and dashes show a vote. The points show the 7B when it is asked for its answer 0.1 s before the limit.*

The first version of this test threw unfinished answers away, and a voting 3B beat the 7B, 47.7% to 38.3%. Then the 7B was stopped
just before the limit and asked for its letter, which takes 0.02 s. It rose to 56.7% and won. At 3 s it already had 51.3% right, as much as the voting 3B
with no limit. A comparison under a time limit can name the wrong winner if it discards unfinished answers. The vote then got
the same help: its unfinished answers were asked for a letter too. The 7B stayed ahead, 56.7% to 50.3% (p = 0.040).

Would a card with more arithmetic change the picture? By the time model of this project even unlimited arithmetic would make a vote only about 20% cheaper.

![Best method by time limit and cost of a vote](docs/figures/vote_cost.svg)

*Calculated from stored runs. Hatched areas are votes, and pale areas are too close to call. From 3 to 20 s on MMLU-Pro the voting 3B is the best nowhere, even if its vote took half the time. On the left, unfinished answers
are lost, which favors votes.*

That asking beats cutting was already known for single answers. The full report, with the related work, is [docs/PAPER.md](docs/PAPER.md).

## 4. The card can compress its memory

CUDA programs can ask for compressible memory. On this card the request is granted, and some data then read far faster than the memory bandwidth
allows.

![Reading speed of compressible memory, and gains of unchanged programs](docs/figures/compression.svg)

It only worked for data that arrived through a copy. The same data written by our kernels stayed uncompressed, zeros included, and a kernel that
overwrites one word undoes the compression of about 256 bytes around it.

What compresses follows simple rules. The card seems to treat 32-bit words like pixels: in every block of 128 bytes it looks at how much each of the 4 bytes differs from the word 4 places before, and at how many words or
bytes are zero. A model built on this from 249 probes was tested on 26 new kinds of data, with the predictions committed before the measurement.

![Measured and predicted reading speed for 26 kinds of data](docs/figures/compression_model.svg)

24 of 26 predictions were within 15%, with a mean error of 5.0%. Layout matters: a photo reads 2.1 times as fast in RGBA and no faster in RGB.

Sorted ids and sparse matrices gained 1.1 to 2.4 times in speed with kernels that were not changed. NVIDIA's own sparse library gained less than 10% in
four of six cases, and the other two ran at reduced speed. Model weights gained nothing, and an attempt to arrange them so that they compress did not pay off either.

More: [docs/CARD.md](docs/CARD.md).

## 5. Clocks that drop under llama-server

At times the card falls to about half its memory clock while llama-server keeps it busy. Creating a second CUDA context and destroying it at once
brings the full clocks back for about 10 seconds.

![Time per token with the remedy off and on](docs/figures/clocks.svg)

*One dot per request, 7B with a draft model. During "remedy on" a context was created every 4 seconds. The second phase starts fast because the
helper program had just been started.*

[`scripts/keep_clocks.py`](scripts/keep_clocks.py) does this whenever the card is in use and its clocks have dropped. It needs only Python and no
administrator rights:

```powershell
python scripts\keep_clocks.py
```

The card draws more power at full clocks and gets hotter. The slowdown came and went without a change on our side, and what triggers it is still
unknown.

## 6. Two defects in llama-server

Both were found on the way and were still present in build b13893 of 2027-01-01.

| One request for 8 answers | Expected | Measured |
|---|---|---|
| Pairs of answers that share the first token, with `--backend-sampling` | about 1.5% | 100% |
| Time per step when the request lands outside slot 0 | 14 ms | 24 to 27 ms |

The first one spoils any vote taken that way. Eight separate requests avoid both, and `--kv-unified` avoids the second. The causes are traced
in F54, and [`bench/llama_defects.py`](bench/llama_defects.py) checks any build with nothing but Python.

## 7. What did not work

| Idea | Outcome |
|---|---|
| One persistent kernel for the whole step | At most 4 to 7% to gain on this generation of cards |
| Calling the larger model only when votes disagree | No better than the larger model alone, on two tasks |
| A rule that picks the method from times alone | Good on old data, up to 22.5 points worse than the best method on the next task |
| 4-bit weights in the engine | About 6% faster than llama.cpp on the 7B at equal quality, by estimate. Not built |
| Streaming a model larger than the GPU memory | 1.3 times the speed of the CPU, by estimate |
| More precision only where weights need it, through compression | 1% better on one model, worse on the other |

[docs/CLAIMS.md](docs/CLAIMS.md) lists every claim as confirmed, measured, exploratory or rejected.

## How much of this is new?

Little of sections 1 to 3. Fusion, draft models, votes and early stopping all have prior work, and a paper of December 2026 already picks model
size and votes for an average time limit on Apple laptops. In short searches we did not find the rules of the memory compression on a GeForce card, the
effect of how the data are written, or a new CUDA context as a remedy for the dropped clocks. Nobody has repeated these measurements on another card yet.
[docs/RELATED_WORK.md](docs/RELATED_WORK.md) has the details.

## Limits

One card, one driver and one operating system. The votes were tested mostly on Qwen2.5, once on Llama-3.2, and on three tasks with short answers. The 7B ran in llama.cpp at 4
bits and the smaller models in our engine at 8 bits, so those tests compare ways to use the card. Apart from the model of the compression, the measurements of sections 4 and 5 are
exploratory, without rules fixed beforehand.

## Repeating the measurements

Windows, an NVIDIA driver with CUDA 13.0 or later, [uv](https://docs.astral.sh/uv/) and git. The setup takes about 13.5 GB, plus the 3B (sections 2 and 3) and
the 7B, which has to be fetched separately ([docs/SETUP.md](docs/SETUP.md)).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe bench\engine_decode.py --backend triton --weights int8
.venv\Scripts\python.exe bench\compress_probe.py
.venv\Scripts\python.exe bench\plots.py
```

Results from other cards are the most useful addition, above all for `bench/compress_probe.py` and `bench/clock_states.py`.

| Folder | Content |
|---|---|
| `engine/` | the engine, speculative decoding, parallel answers |
| [`bench/`](bench/README.md) | one script per question, with an index |
| `results/` | the output of those scripts |
| `docs/` | findings, test rules, reports |
| `scripts/` | setup, comparisons, `keep_clocks.py` |

## Reading further

| Document | For |
|---|---|
| [STUDY.md](docs/STUDY.md), [ENGINE.md](docs/ENGINE.md) | where the time of one token goes, and the engine in detail |
| [PAPER.md](docs/PAPER.md) | the seven tests on models, votes and time limits |
| [CARD.md](docs/CARD.md) | memory compression and clocks |
| [FINDINGS.md](docs/FINDINGS.md) | every result in order, failures included |
| Test rules [1](docs/PROTOCOL.md), [2](docs/PROTOCOL2.md), [3](docs/PROTOCOL3.md), [4](docs/PROTOCOL4.md), [5](docs/PROTOCOL5.md), [6](docs/PROTOCOL6.md), [7](docs/PROTOCOL7.md), [8](docs/PROTOCOL8.md), [9](docs/PROTOCOL9.md) | what was fixed before each test, and its outcome |
| [NEXT_STEPS.md](docs/NEXT_STEPS.md) | what is open |

## Licence

Code and texts: [MIT](LICENSE).
