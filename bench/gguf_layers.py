import sys
from collections import defaultdict
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
per = defaultdict(lambda: [0, set(), None])
for t in r.tensors:
    if t.name.startswith("blk."):
        key = t.name.split(".", 2)[2]
    else:
        key = t.name
    p = per[key]
    p[0] += int(t.n_bytes)
    p[1].add(t.tensor_type.name)
    p[2] = list(t.shape)
for k, (b, types, shape) in sorted(per.items(), key=lambda x: -x[1][0]):
    print(f"{k:<28} {b / 2**20:8.2f} MiB total  types={sorted(types)} shape={shape}")
