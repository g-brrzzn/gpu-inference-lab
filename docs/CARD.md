# Two undocumented behaviors of an RTX 3070 Ti, measured

Draft of 2027-01-01. One card (RTX 3070 Ti 8 GB, Ampere GA104), Windows 11, driver 610.88. Every number comes from a script in
`bench/` and a file in `results/`. F numbers refer to [FINDINGS.md](FINDINGS.md).

## Summary

CUDA programs can ask for compressible memory on this card, and reads then get up to six times faster. The data must arrive through a
copy. The kernels we tried wrote uncompressed data. The compression works on blocks of 128 bytes and accepts 32-bit words that share
a base and differ by up to about 12 bits. Unchanged kernels ran 1.1 to 2.4 times faster on sorted ids and sparse matrices.
Language model weights did not compress.

The same card sometimes drops to lower clocks while llama-server keeps it busy, and answers take about 1.5 times as long. Creating a
CUDA context and destroying it at once brings the full clocks back for about 10 seconds. The cause of the drop is unknown.

## Memory compression

CUDA has a flag for compressible memory, `CU_MEM_ALLOCATION_COMP_GENERIC`. NVIDIA describes the feature for its Hopper data center
cards and says that the hardware picks one of several algorithms, or none. The data take the same space as before, and
only the traffic between memory and chip shrinks.

Reports on GeForce and Ampere cards are mixed. Two threads on NVIDIA's forum show no gain on an A100
([264173](https://forums.developer.nvidia.com/t/compute-data-compression-does-not-work/264173),
[160474](https://forums.developer.nvidia.com/t/compute-data-compression-in-ampere-a100/160474)). The first of them mentions a gain on an
RTX 4090. A third found none for sparse solvers on an RTX 3090 and a 4090
([302504](https://forums.developer.nvidia.com/t/about-hardware-memory-compression/302504)).

### How the data are written decides

| Data, GB/s read | Normal memory | Compressible, written by a kernel | Compressible, written by a GPU copy |
|---|---|---|---|
| zeros | 544 | 543 | 3519 |
| one constant | 553 | 549 | 1469 |
| 90% zero words | 561 | 554 | 1409 |
| 8-bit integers in 32-bit words | 560 | 548 | 915 |
| random words | 565 | 554 | 555 |

Copies from the host and `cuMemsetD32` work as well (F49). Two kinds of kernel were tried, PyTorch's own and one written in Triton.
Other ways of storing may behave differently. This could explain some of the reports above, but none of them says how the data were
written, so it remains a guess.

### The rules, inferred from reading speed

Zero and random data were laid out in turns. Runs of 32 or 64 bytes read at normal speed, and runs of 128 bytes or more read faster, so
the block is 128 bytes long. The next table uses 32-bit words that share a random base within each block and add a random
offset (F52).

| Random bits in the offset | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| GB/s | 1351 | 930 | 892 | 559 |

Incompressible data read at 558 GB/s. Speeds cluster around 1.6 to 1.7 times that, 2.4 to 2.6 times, and about 6 times for zeros.
Offsets of 13 to 15 bits and 64-bit words were not tested.

A kernel that overwrites a single word undoes the compression around it. With one word overwritten in every 256 bytes of zeros the speed
fell from about 3300 to 906 GB/s. With one in every 64 KB it stayed at 3409.

### What it is good for

The programs below were not changed. Only the allocation was, plus the copy that fills it (F53).

| Case, 67 million entries | Compressible memory | Ids packed in software |
|---|---|---|
| scan of sorted ids, mean gap 2 | 2.29x | 3.00x |
| scan, mean gap 120 | 1.66x | 1.75x |
| scan, mean gap 1000 | 1.25x | did not fit |
| sparse matrix, random values | 1.09x to 1.23x | 0.97x to 1.23x |
| sparse matrix, all values equal to one | 2.16x and 2.44x | 1.17x and 1.25x |
| `torch.mv` on the same matrices, full clocks | 1.06x to 1.09x | |

Packing the ids in software is as good or better on plain lists, if the program can be rewritten. The matrices were made up and their
rows line up with the blocks, which favors the compression. In the last matrix with equal values all times were about twice as long as
in the others, so the card was probably at lower clocks.

Weights of Qwen2.5 did not compress in any of seven layouts. Storing them as two 4-bit halves, with the upper half
zero where precision is not needed, gave about 1% better perplexity than mixing precisions by matrix on the 0.5B model and worse
perplexity on the 1.5B (F50).

## Lower clocks under llama-server

On some occasions the memory clock fell from 9251 to 5001 MHz and the cores from about 1770 to 780 MHz a few seconds after
llama-server started to answer, while the card reported 75 to 96% use. The same complaint exists for other cards on Windows 11
([llama.cpp issue 17880](https://github.com/ggml-org/llama.cpp/issues/17880)).

Creating a second CUDA context raised the clocks at once, and they fell again about 10 seconds later. The remedy was switched off and on twice
for each setting, with a Qwen2.5 7B at 4 bits (F51).

| | Clocks fallen | With `scripts/keep_clocks.py` |
|---|---|---|
| One answer with a draft model, ms per token | 14.6 to 18.0 | 10.4 and 11.3 |
| Eight answers at once, ms per step | 23.0 to 24.4 | 14.1 and 14.1 |

The script needs only Python and no administrator rights. It acts when the card is in use and its memory clock has dropped. The card
then draws more power: with an earlier version that renewed the context every 4 seconds it reached 83 degrees, against 60 without it.

Four other remedies did nothing or made things worse: a tiny kernel every 5 ms, tiny kernels always queued, a window redrawn 60 times a second, and
asking Windows not to throttle the server.

About ten minutes after the last slow run the problem was gone, with nothing changed on purpose. In this good state a browser, a 1080p video, a
3D drawing, an unattended PC and artificial loads did not bring it back. The driver gave "GPU idle" as the reason for the low clocks, but it also gave
it later at full clocks, so that message explains nothing.

## Repeating this on another card

```
python bench/compress_probe.py      # does the way of writing matter on your card?
python bench/compress_rules.py      # block size and offsets
python bench/compress_use.py        # sorted ids and sparse matrices
python bench/clock_states.py        # clocks under llama-server, one minute
```

The first three need PyTorch and Triton, and the last one llama-server and the model (see [SETUP.md](SETUP.md)). All four use Windows
library names. Results from other Ampere cards, from Ada cards and from Linux would show how general any of this is.

## Limits

One card, one driver and one operating system were used. Most cases ran once, with several repeats inside the run. The
compression rules are inferred from speed alone. The search for earlier work was short: four web pages and a few searches for each topic.
