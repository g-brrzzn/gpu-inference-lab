# Confirmatory test 7: does a model of the memory compression predict data it has not seen?

**Status: frozen on 2027-01-01**, by the commit that adds this line, the predictions in `results/compress_predictions.json` and the program, before any of the new data
was measured. Results go in an Outcome section at the end; nothing above it changes.

## Question

F52 gave rough rules for the memory compression of the RTX 3070 Ti. 249 finer probes (`bench/compress_explore.py`) led to a model that gives the class of every block of 128
bytes from its content. Does it predict the reading speed of kinds of data that were not used to build it?

## Model (`bench/compress_predict.py`)

A block is 32 words of 4 bytes, in rows of 4 words. Each byte is compared with the same byte 4 words before (in the first row, 1 word before), modulo 256. The block gets the
best class that any of these allows:

| Way | 4:1 | 2:1 |
|---|---|---|
| Bits for the largest difference in each of the 4 byte lanes, summed | up to 6, or 5 if the top byte varies | up to 14 |
| Nonzero words | up to 6 | up to 14 |
| Nonzero bytes | up to 15 | up to 47 |
| Words that differ from the one 4 before, plus the nonzero words 1 to 3 | up to 6, a word inside a 4 x 4 square counts 3 times | up to 9 |

Two zero blocks that form a pair of 256 bytes are 8:1. Speeds against normal memory: 1, 1.69, 2.56 and 5.2, fitted on the probes. The time of a buffer is the sum over
its blocks. On the 249 probes the mean error is about 5%. They were used to build the model, so this says little.

## Data

26 sets of 256 MiB: 14 from real text, sound, a photo and model weights, 12 made by programs, such as row starts, edges, masks and labels. The sound and the photo are files that come with Windows 11.
All of them are in `new_data` of the program. The predictions were computed from the data and stored before any measurement.

## Decision (applied by `bench/compress_predict.py --test`)

The data reach compressible memory by a GPU copy. Compressible and normal memory are read in turns, 20 times each, and the ratio of the medians is compared with the prediction.

The model holds if both are true:

1. at least 80% of the sets (21 of 26) are within 15% of the prediction;
2. the mean error is at most half of that of the old rule, which knows only what F52 says (words within 2^5 of each other 4:1, within 2^13 2:1, zeros 8:1).

Anything else: the model fails.

## Expected outcome

The model holds. The riskiest predictions are the photo in RGBA (1.82, old rule 1.01), the masks (1.69 to 2.56, old rule 1.00 to 1.08), token ids in 64 bits (1.69, old rule 1.01) and positions in 64 bits
(1.02, although 32-bit positions reach 2.4).

## Known limits

- One card and one driver. The model describes speed, and says nothing certain about how the hardware is built.
- Two of the 249 probes are still in the wrong class: a top byte that counts up by 4, and two odd words at the start of a block of equal words.
- Many sets do not compress under either rule, which flatters the old rule's mean error.

## Outcome (added after the run; everything above is unchanged)

Run on 2027-01-01, `results/compress_predict_test.json`.

- **Verdict: the model holds.** 24 of 26 sets are within 15% of the prediction (old rule: 15). The mean error is 5.0%, against 19.8% for the old rule.
- The two misses are data that compress better than predicted: grey values as float32 (2.33 measured, 1.71 predicted) and labels 0 to 9 as float32 (1.61, 1.09). In both the two low
  bytes of a word are mostly zero, so the hardware probably has a further way that the model lacks. Two sets inside the limit, the photo in RGBA and the thinned weights, also
  compress better than predicted, by about 13%.
- No set compressed clearly less than predicted. The largest error in that direction is 4%.
