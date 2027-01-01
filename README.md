# Language models on one 8 GB graphics card

Chatbots such as ChatGPT run on large computers in data centers. Smaller language models also run at home, on the graphics card of a gaming PC. This project measures how
well that works on one such card, an NVIDIA RTX 3070 Ti with 8 GB of memory, and looks for ways to get faster or better answers out of it.

It is a set of experiments with the code to repeat them. Some ideas worked, others failed, and both are written down.

## What was found

| Question | Short answer |
|---|---|
| Can a small model answer faster? | Yes. A program written for this card was up to 1.5 times as fast as llama.cpp, a popular tool for running models at home |
| Does it help to ask the same question several times? | Yes. Taking the most common of up to 8 answers gave 5 to 13 more right answers per 100 questions, for more time |
| Is a small model with that trick better than a larger model? | No. The larger model won, as long as it was told to finish before the time ran out |
| Can the card read its memory faster than its normal speed? | Yes, up to 6 times, for data with a lot of repetition. A simple set of rules predicts which data |
| Why does the card sometimes slow down for no clear reason? | It drops to a lower speed while it is busy. The cause is unknown, but a small script here brings the speed back |

## Words used here

| Word | Meaning |
|---|---|
| Token | A piece of text, about a short word. Models write one token after another |
| Weights | The numbers a model has learned. 3B means 3 billion of them, and a larger model has more |
| FP16, INT8, 4-bit | How much memory each weight takes: 16, 8 or 4 bits. Fewer bits are faster to read and less exact |
| Memory bandwidth | How much data the card can read from its memory per second |
| Kernel | A small program that runs on the graphics card |
| Engine | The program in this repository that runs the models |
| llama.cpp, llama-server | A widely used free program for running models at home, and its version for serving requests |
| Draft model | A tiny second model that guesses the next tokens. The main model checks several guesses at once, so the same quality arrives sooner |
| Vote | The model answers the same question up to 8 times and the most common answer wins. A voting 3B is a 3B model used this way |
| Points | Percentage points. From 70% to 76% right is 6 points |
| p | How likely a difference this large would be if both sides were equally good. Below 0.05 is usually taken as a real difference |

Codes such as F55 are entry numbers in [docs/FINDINGS.md](docs/FINDINGS.md), the list of all results.

## Which setup should you use?

This is the practical advice from sections 2 and 3, for one person who runs a language model on their own graphics card.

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

Speed depends mostly on how fast the card can read its memory. To write one token, it has to read nearly all the weights of the model once. This card reads 562 GB per second, so a model of 1 GB can
write at most about 560 tokens per second.

The chart shows how close each program comes to that limit. 100% would be perfect.

![Share of the memory speed limit reached by each program](docs/figures/roofline.svg)

*F16 and FP16 are 16-bit weights, Q8_0 and INT8 are 8-bit weights.*

llama.cpp does the heavy calculations as well as the engine does. It loses time around them: it sends data to the main processor to choose each token, and it runs many small steps one by one. The engine keeps
everything on the graphics card and merges the small steps into the large ones.

![Where the time for one token goes, in llama.cpp and in the engine](docs/figures/breakdown.svg)

On three models of 0.5B to 1.5B this made it 1.02 to 1.50 times as fast as llama.cpp with 16-bit weights, and 1.14 to 1.45 times with 8-bit weights.

![Speed of the engine against llama.cpp](docs/figures/speedup.svg)

*1.0 is the speed of llama.cpp. The thin lines show how much the result varied.*

The quality did not suffer. With 16 bits the engine writes the same text as the reference program, apart from rare exact ties, and with 8 bits it predicts text almost equally well.

There are limits to this. The advantage shrinks as models grow, and the 4-bit format of llama.cpp was still 10 to 20% faster on the two larger models, with lower quality. The engine knows only two families of models
and has no server, so it does not replace llama.cpp. The comparison itself favors llama.cpp, because its benchmark leaves out the time to choose each token.

More: [docs/STUDY.md](docs/STUDY.md) and [docs/ENGINE.md](docs/ENGINE.md).

## 2. Is it worth asking several times?

Yes, if you can wait a little longer. A graphics card that answers one person spends most of its time waiting for memory, and its calculating units are mostly idle. They can work on several answers at the same time: for a 1.5B
model, a step that writes 16 answers takes only 1.5 times as long as a step that writes one.

The same idle units can also serve a draft model, which makes one answer faster. So the fair question is whether to use them for speed or for a vote. Seven tests looked at this, with three public exams:

| Exam | Questions |
|---|---|
| GSM8K | Short math problems in words, at school level |
| ARC-Challenge | Science questions from school, multiple choice |
| MMLU-Pro | Harder questions from many subjects, multiple choice with up to ten options |

The rules, the questions and the expected result of each test were saved in this repository's history before it ran, so that they could not be adjusted to the outcome.

![Results of the seven tests](docs/figures/tests.svg)

*How to read it: each line compares a vote with a rival. A dot on the right means that the vote had more right answers, and the number says by how many points. The line around the dot shows the uncertainty. If it does not touch zero,
the difference is probably real. In the last three rows both models had 5 seconds per question.*

The vote beat a single answer of the same model in all four comparisons, by 5.0 to 12.7 points. A small Llama gained the most, from 43.9% to 56.6% right. The gain comes from counting the answers, and stopping as soon as 3 agree
costs at most about one point (F55, F61).

On the three Qwen models a vote took 1.28 to 2.23 times as long as one answer with a draft model.

If a larger model fits on the card, it is the better choice. On 1172 questions of ARC-Challenge a 3B with a draft model had 83.7% right and a voting 1.5B 77.1%. The 3B took 1.4 times as long.

## 3. What if there is a time limit?

Then tell the model to give its answer just before the time runs out. This changed the winner in our test.

Averages are misleading here. A 7B model needs 4.8 seconds per question on average, which sounds fine for a limit of 5 seconds. Yet it finished only 171 of 300 questions in time.

Right answers on 300 questions of MMLU-Pro, with 5 seconds for each:

| Unfinished answers | 3B with a vote | 7B, one answer |
|---|---|---|
| thrown away | **47.7%** | 38.3% |
| 7B asked for its answer in time | 47.7% | **56.7%** |
| both asked in time | 50.3% | **56.7%** |

Asking takes 0.02 seconds for the 7B. The last row is close to the edge of what counts as a real difference (p = 0.040). A comparison that throws unfinished answers away can name the wrong winner.

![Share of questions answered right within a time limit](docs/figures/deadline.svg)

*How to read it: the further right, the more time per question. Each color is a model, and dashed lines are votes. The green dots show the 7B when it is asked for its answer in time. At 3 seconds it already has 51.3% right, as many as the
voting 3B reaches with no limit.*

Would a more powerful card change this? Probably not much. By our estimate, even unlimited calculating power would make a vote only about 20% cheaper.

![Best method by time limit and by the cost of a vote](docs/figures/vote_cost.svg)

*The best method for each time limit, if votes took less time (lower) or more time (higher) than on this card. Striped areas are votes, and pale areas are too close to call. Calculated from stored runs. From 3 to 20 seconds on MMLU-Pro the voting 3B is the best nowhere,
even if its vote took half the time. On the left, unfinished answers are thrown away, which favors votes.*

That asking in time helps was already known for single answers. The full report is [docs/PAPER.md](docs/PAPER.md).

## 4. The card can compress its memory

Some programs could run up to 2.4 times as fast on this card by changing only how they ask for memory. The card has a little-known feature for this: it can compress data on the way from its memory, like a ZIP file that is unpacked while it is read. CUDA, NVIDIA's
toolkit for programming its cards, lets a program request it.

![Reading speed of compressed memory, and gains of unchanged programs](docs/figures/compression.svg)

*Left: how fast different kinds of data are read. The dashed line is the normal speed. Right: how much faster programs became without changing their calculations.*

It has a catch. In our tests only data that were copied into the memory got compressed. The same data written by our kernels stayed uncompressed, even if they were all zeros, and overwriting a single number undoes the compression of about
256 bytes around it.

No description of which data compress was found, so 249 small experiments were used to work it out. The card appears to treat data like the pixels of a picture. It looks at blocks of 128 bytes and stores only how much each byte differs
from the one a few places before. Blocks with small differences or many zeros become faster to read.

These rules were then tested on 26 new kinds of data, such as text, sound and a photo, with the predictions saved before the measurement.

![Measured and predicted reading speed for 26 kinds of data](docs/figures/compression_model.svg)

*Blue bars: measured. Orange dots: predicted beforehand. Grey crosses: an older, simpler rule.*

24 of 26 predictions were within 15%, with an average error of 5.0%. The way data are stored matters a lot: the same photo is read 2.1 times as fast with four bytes per pixel, and no faster with three.

| What | Gain |
|---|---|
| Sorted lists of numbers, and tables that are mostly empty (sparse matrices) | 1.1 to 2.4 times |
| NVIDIA's own library for such tables | less than 10% in four of six cases. The other two ran while the card was slowed down |
| Weights of language models | none, and rearranging them did not pay off either |

More: [docs/CARD.md](docs/CARD.md).

## 5. When the card slows down by itself

If answers from llama-server suddenly take about 1.5 times as long, the card may have dropped to a lower speed. This happens at times on this PC, although the card is busy. Other people report it too.

A small script in this repository brings the speed back. It opens a second connection to the card and closes it at once, which wakes the card up for about 10 seconds, and it repeats this when needed:

```powershell
python scripts\keep_clocks.py
```

![Time per token with the remedy off and on](docs/figures/clocks.svg)

*Each dot is one request to a 7B model, and lower is faster. Blue: with the remedy. The second part without it starts fast because the test program had just opened its own connection.*

With it, answers were 1.5 to 1.7 times as fast as in the slow state. It needs only Python and no administrator rights. The card uses more power and gets hotter at full speed. What starts the slowdown is still unknown: it
comes and goes by itself.

## 6. Two bugs in llama-server

This section is for people who use llama-server and request several answers at once (`n_cmpl`). Both bugs were still there in build b13893, the version tested on 2027-01-01.

| One request for 8 answers | Should be | Is |
|---|---|---|
| With `--backend-sampling`: pairs of answers that start with the same token | about 1.5% | 100% |
| Time per step when the request does not land in the first slot | 14 ms | 24 to 27 ms |

The first bug spoils any vote, because the answers are no longer independent. To avoid both, send 8 separate requests. `--kv-unified` also avoids the second one. F54 explains the causes, and
[`bench/llama_defects.py`](bench/llama_defects.py) checks any version with nothing but Python.

## 7. What did not work

| Idea | What happened |
|---|---|
| Running the whole calculation as one long kernel | At most 4 to 7% to gain on this generation of cards |
| Calling the larger model only when the votes disagree | No better than the larger model alone, on two exams |
| Choosing the best method from its speed alone | Good on old data, then up to 22.5 points worse than the best method on the next exam |
| 4-bit weights in the engine | About 6% faster than llama.cpp on a 7B at equal quality, by estimate. Not built |
| Running a model that is larger than the card's memory | Only 1.3 times the speed of the main processor, by estimate |
| Using more bits only for the weights that need them, with the help of compression | 1% better on one model, worse on the other |

[docs/CLAIMS.md](docs/CLAIMS.md) lists every claim as confirmed, measured, exploratory or rejected.

## How much of this is new?

Little in sections 1 to 3. Draft models, votes and stopping early were known, and a paper of December 2026 already chooses model size and votes for an average time limit on Apple laptops. Three things did not turn up in short searches: the rules of
the memory compression on a card for home use, the effect of how the data are written, and the remedy for the slowdown. Nobody has repeated these measurements on another card yet. Details are in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

## Limits

Everything ran on one PC: RTX 3070 Ti 8 GB, Ryzen 5 7600, Windows 11, driver 610.88. Other cards may behave differently.

Votes were tested mostly on Qwen2.5, once on Llama-3.2, and on three exams with short answers. The 7B ran in llama.cpp with 4 bits and the smaller models in the engine with 8 bits, so those tests compare ways to use the card. Apart from the rules
of the compression, the measurements of sections 4 and 5 are exploratory, without rules fixed beforehand.

## Repeating the measurements

Each number comes from a script in `bench/` and a file in `results/`. You need Windows, an NVIDIA driver with CUDA 13.0 or later, [uv](https://docs.astral.sh/uv/) and git. The setup takes about 13.5 GB. The 3B and the 7B models have to be
fetched separately ([docs/SETUP.md](docs/SETUP.md)).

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
