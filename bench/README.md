# Scripts

One script per question. Each writes a file of the same name to `results/`, unless its first lines say otherwise, and those lines also give the exact command and the GPU time. F numbers refer to
[docs/FINDINGS.md](../docs/FINDINGS.md). Run them from the root of the repository, one at a time: two measurements at once disturb each other.

## The card (F49 to F59)

| Script | Question |
|---|---|
| `compress_probe.py` | Does compressible memory read faster, and for which data? |
| `compress_rules.py`, `compress_explore.py` | What does the compressor look at? |
| `compress_predict.py` | Does a model of it predict data it has not seen? |
| `compress_use.py` | Do unchanged programs gain from it? |
| `card_repeat.py` | Do these findings hold on other days? |
| `block_precision.py` | Does precision chosen by block make weights compress with a gain? |
| `clock_states.py`, `clock_cause.py`, `idle_map.py` | When do the clocks fall under llama-server, and what brings them back? |
| `llama_defects.py` | Does a llama-server build have the two defects of F42? Needs only Python |

## Draft models, votes and time limits

| Script | Question |
|---|---|
| `confirm_vote.py`, `arc_test.py`, `protocol3.py`, `h3_run.py`, `h3_close.py`, `h3_close_vote.py`, `llama_vote.py` | The seven tests with fixed rules |
| `arc_judge.py`, `protocol3_judge.py`, `h3_judge.py` | The judges of three of them. The others judge themselves |
| `parallel_votes.py`, `early_vote.py`, `vote_parts.py` | What does a vote gain, and from which step? |
| `h3_map.py`, `h3_robust.py`, `vote_cost_map.py` | How do the results change with the time limit and the speed? |
| `spec_decode.py`, `spec_sim.py`, `sibling_draft.py`, `sibling_draft_sim.py` | How much do guessed tokens save? |
| `pilot_vote_7b.py`, `h3_pilot.py`, `power_sign_test.py`, `speed_7b.py` | Pilots, sample sizes and speed checks |
| `cascade_sim.py`, `free_signals.py`, `offload_probe.py`, `early_vote_sim.py` | Ideas checked offline |

## Speed of the engine

| Script | Question |
|---|---|
| `engine_decode.py`, `long_context.py`, `perplexity.py` | How fast is the engine, and does it keep the quality? |
| `hf_decode.py`, `run_llama_bench.py`, `exl3_bench.py`, `llama_spec.py`, `llama_gsm8k.py` | The same for other runtimes |
| `membw.py`, `roofline.py`, `predict_time.py`, `predict_round.py`, `int4_estimate.py` | Where are the limits, and can times be predicted? |
| `gemv_shapes.py`, `grid_sync.py`, `launch_overhead.py`, `persistent_chain.py`, `multi_token_cost.py`, `mm_rows_cost.py`, `attn_decode_variants.py`, `parallel_step_profile.py` | What do single kernels and launches cost? |
| `tune_gemv.py`, `tune_mm_int8.py`, `tune_mm_rows.py` | Settings for the kernels |
| `analyze_nsys.py`, `kernels_by_name.py`, `dump_graph_launches.py`, `engine_profile_run.py`, `gguf_layers.py` | Tools for profiling |
| `plots.py` | All figures, drawn from `results/` |
