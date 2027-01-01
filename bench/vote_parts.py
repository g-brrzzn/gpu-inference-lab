"""Where does the gain of a vote come from: sampling, counting, or stopping early? Stored answers only, no GPU.

Method:   on questions where every one of 8 sampled answers was stored, compare four ways to answer:
          greedy (one answer, the most likely token each time), sample (one sampled answer, mean over the 8),
          full (the most common of the 8) and early (stop when 3 finished answers agree, in order of their end).
          sampling = sample - greedy, counting = full - sample, stopping = early - full.
Judgment: 95% bootstrap intervals over questions. Exploratory: the questions had been used before.

Usage: python bench/vote_parts.py
"""
import json
import random
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
K, FIRST, DRAWS = 8, 3, 4000


def most_common(answers):
    """Most common answer that could be read; the earliest one wins a tie."""
    valid = [a for a in answers if a is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None


def stopped(answers, ends):
    """Answer of the vote that stops as soon as FIRST finished answers agree."""
    counts = Counter()
    for _, a in sorted(zip(ends, answers), key=lambda x: x[0]):
        if a is not None:
            counts[a] += 1
            if counts[a] == FIRST:
                return a
    return most_common(answers)


def load():
    """(name, rows of (right greedy, share of right samples, right full, right early))."""
    for model in ("1.5b", "3b"):
        rows = json.load(open(RESULTS / f"parallel_votes_qwen2.5-{model}.json"))["rows"]
        yield f"{model} gsm8k", [(r["gold"], r["greedy"], r["samples"][:K], r["sample_lens"][:K]) for r in rows]
    for task in ("gsm8k", "arc", "mmlu_pro"):
        rows = json.load(open(RESULTS / f"pilot_vote_7b_{task}.json"))["rows"]
        yield f"7b {task}", [(r["gold"], r["single"], r["answers"], r["ends_s"]) for r in rows]


def main():
    rng, out = random.Random(0), {}
    for name, rows in load():
        assert all(len(s) == K == len(e) for _, _, s, e in rows), name
        right = [(g == gold, sum(a == gold for a in s) / K, most_common(s) == gold, stopped(s, e) == gold) for gold, g, s, e in rows]

        def parts(sample):
            greedy, one, full, early = (100 * sum(c) / len(sample) for c in zip(*sample))
            return {"sampling": one - greedy, "counting": full - one, "stopping": early - full, "total": early - greedy}
        draws = [parts(rng.choices(right, k=len(right))) for _ in range(DRAWS)]
        res = {"n": len(right), **{k: round(100 * sum(c) / len(right), 1) for k, c in zip(("greedy", "sample", "full", "early"), zip(*right))}}
        for part, value in parts(right).items():
            d = sorted(x[part] for x in draws)
            res[part] = [round(value, 1), round(d[int(0.025 * DRAWS)], 1), round(d[int(0.975 * DRAWS)], 1)]
        out[name] = res
        print(name, res)
    json.dump(out, open(RESULTS / "vote_parts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
