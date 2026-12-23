# Confirmatory test 1: stopped vote against a sped-up single answer

Written and committed before the run. F30-F34 were exploratory: ideas were chosen while
looking at results, and GSM8K test problems 0-799 have all been used. Problems 800-1318
had never been run when this was written.

## Claim under test

On this GPU, 8 parallel answers from a small model, stopped when 3 agree, are more
accurate than one answer from the same model, in about the same time.

F32 compared against one answer from plain decoding. The vote drafts tokens and the
single answer did not, which favours the vote.

## Arms (same engine, same INT8 weights, Qwen2.5-1.5B-Instruct)

- **S, single:** one greedy answer with speculative decoding, Qwen2.5-0.5B-Instruct INT8
  as the draft model (F29). The number of drafted tokens k is the fastest of 3, 4 and 6
  on problems 0-14. Checked for the end of the answer every 4 rounds (about 16 tokens).
- **V, vote:** 8 answers at temperature 0.7, one guessed token each (F32), really stopped
  when 3 agree; otherwise the majority of the 8. Checked every 16 steps.

Prompt, 512-token cap and answer extraction as in F30. S and V alternate problem by
problem, in alternating order.

## Data

GSM8K test problems 800-1049 (250). No setting changes after the run starts.

## Measures and decision rules

Time is wall time per problem from the tokenized prompt to the extracted answer,
including prefill (both models for S).

1. **Accuracy.** Supported if V is more accurate and the two-sided sign test on the
   problems where only one arm is right gives p < 0.05.
2. **"About the same time".** Supported if mean time V / mean time S <= 1.10. The 95%
   interval comes from a paired bootstrap over problems.

If 1 holds and 2 fails, the claim is restated as a trade: that many points for that
much more time. If 1 fails, voting is not supported on fresh problems.

Expected before the run: 1 holds (F32: +7 points); 2 fails, with a ratio of 1.4-1.5 (F29:
one answer 1.50x faster on a math prompt).

## Secondary, descriptive only

- Decode time without prefill: this engine's prefill is not optimized and S pays it twice.
- The same time ratio for Qwen2.5-3B-Instruct on problems 0-39 (already used, so no
  accuracy claim), with the same draft model and k tuned the same way.

## Outcome (added after the run; everything above is unchanged)

1. Accuracy: **supported**. V 79.2%, S 71.6%; only V right 25, only S right 6, p = 0.0009.
2. About the same time: **not supported**. V / S = 1.43, 95% interval 1.39-1.47.

Restated claim: on GSM8K, the stopped vote of 8 from Qwen2.5-1.5B is 7.6 points more
accurate than its own sped-up single answer and takes 43% more time. Details: F35.
