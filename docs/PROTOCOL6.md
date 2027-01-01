# Confirmatory test 6: does the 7B stay ahead if the voting 3B may close its answers too?

**Status: frozen on 2027-01-01**, by the commit that adds this line and before the first new answer of the test was produced. Results go
in an Outcome section at the end; nothing above it changes.

## Question

In protocol 5 (F48) a 7B that was asked for its letter just before a limit of 5 s beat a voting 3B, 56.7% to 47.7%. The 3B had no such help:
its unfinished answers were dropped. Does the 7B stay ahead when both sides may close their answers?

## Arms

| Arm | Method | Data |
|---|---|---|
| A | Qwen2.5-3B, vote of 8 stopped when 3 agree; if it has not ended just before T, every unfinished answer is asked for its letter and all 8 are counted | the 229 questions whose vote ended by T are stored (protocol 4); the other 71 run again |
| C | Qwen2.5-7B, one drafted answer, asked for its letter 0.1 s before T | stored (protocols 3 and 5) |

Closing for A (`bench/h3_close_vote.py`): the vote runs against the real clock. No block of 16 steps starts that would probably end after T - 0.15 s. Then the
closing words of protocol 5 are added to all 8 texts, and one pass over their caches gives one letter each, greedy, with only A to J allowed.
Letters count as much as finished answers. A tie goes to the answer that comes first, finished answers before letters. All of this is timed.
If a question ends after T, only its finished answers count.

The 300 questions are those of protocols 4 and 5.

## Decision (applied by `bench/h3_close_vote.py --judge`)

T = 5.0 s, two-sided sign test on the questions where only one arm is right.

| Result | Reading |
|---|---|
| p < 0.05, C ahead | the 7B is the better use at 5 s, with the same help on both sides |
| p < 0.05, A ahead | the voting 3B is the better use at 5 s; F48 came from the one-sided help |
| anything else | not told apart with the same help; F48 holds only against a vote that is cut |

Reported, deciding nothing: how many of the 71 are right when cut, now, and with the 7B; how many ended in time in the new run; how many ran over T.

## Expected outcome

The gap shrinks and the 7B stays ahead in numbers, but p may miss 0.05. On the 71 questions the stored vote has 8 right when cut at 5 s and 19 when it runs to
its end, and the 7B has 19. With about 19 right the 3B would reach 51.3%, against 56.7% for the 7B.

## Known limits

- All results of C, and those of A on 229 questions, were known when this was written.
- Only questions on which A was late run again. Some may end in time by chance now, and no question that ended in time gets a second draw.
  This favors A.
- The closing of A runs against the clock. That of C used a stored text and an estimated cut.
- One closing phrase and one limit. A reserve of 0.15 s, chosen on the trial.

## Trial

Questions 388-412, which are not in the test (`results/h3_close_vote_trial.json`): 5 of 25 were closed, closing took 0.06 s in the median and 0.13 s at most, and no
question ran over 5 s. On three of these questions the 24 letters equalled those of the engine's reference path.

## Amendment, before any answer of the test was stored or seen

The first start, on 2027-01-01 at about 16:54, ended with an error and wrote no file. On one question reading the prompt took almost the whole 5 s, and the
program could not handle a vote without a single step. At about that time another job with a dozen processes had started on the same PC. Reading all 71 prompts
again, without producing answers, took 0.28 to 1.23 s each.

Changes: the program now handles that case (every answer is asked for its letter after its first token), and the time to read the prompt is stored. The test starts
only when no other heavy job is running. Arms, questions, limit, reserve and decision stay as they are.
