# Repeat test 8: do the findings about the memory compression hold on other days?

**Status: frozen on 2027-01-01**, by the commit that adds this line and before the first run of `bench/card_repeat.py`. Results go in an Outcome section at the end;
nothing above it changes.

## Question

F49, F53 and F57 were measured on one day, in one session of Windows. With no second card available, the least that can be checked is whether they hold on this card at other times.

## Runs

`bench/card_repeat.py`, once on each of three different dates, at least one of them less than 2 hours after a restart of Windows. Driver, hours since the start and clocks are stored. Random data are
new on every date, except for the 26 kinds of data of protocol 7, which are compared with the predictions stored there.

A run that ends with an error or that shares the GPU with another heavy program is repeated on the same date, and both are mentioned. Every completed run counts.

## Rules (applied by `bench/card_repeat.py --judge`)

Speeds are given against normal memory, read in turns. A part holds if it passes on every day.

| Part | Passes if |
|---|---|
| Writing (F49) | written by a GPU copy: zeros at least 4.5x, a constant 2.2x, 8-bit numbers 1.45x; all three written by a kernel: at most 1.1x |
| Limits (F57) | at each limit for 4:1 the inner side is at least 2.2x and the outer one between 1.45x and 1.9x; at each limit for 2:1 the inner side is at least 1.45x and the outer one at most 1.1x |
| Kinds (F57) | at least 21 of 26 within 15% of the stored prediction, mean error at most 10% |
| Use (F53) | scan of sorted ids at least 1.9x for a mean gap of 2 and 1.4x for 120; sparse rows within a window of 1000 at least 1.1x for random values and 1.8x for ones |

Recorded, deciding nothing: 24 seconds of a drafted 7B under llama-server with its clocks (F51), and the gains of cuSPARSE.

## Expected outcome

All four parts hold. Hardware rules should not depend on the day. The part most likely to fail is the use in programs, where a slow state of the clocks could change the ratio.

## Known limits

The same card, driver and operating system on all days. The bounds were set about 10 to 15% below the values of the first day, which were known.
