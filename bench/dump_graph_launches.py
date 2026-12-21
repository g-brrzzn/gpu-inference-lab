import sqlite3, sys
from collections import Counter
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id, value from StringIds"))
L = c.execute("select r.correlationId, r.start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where s.value like 'cudaGraphLaunch%' order by r.start").fetchall()
prev_end = None
for cid, ls in L[-12:]:
    ks = sorted(c.execute("select start,end,shortName,gridX,gridY,blockX from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=?", (cid,)).fetchall())
    span = (ks[-1][1] - ks[0][0]) / 1e3
    gap_prev = (ks[0][0] - prev_end) / 1e3 if prev_end else 0
    prev_end = ks[-1][1]
    big = max(ks, key=lambda k: k[1] - k[0])
    fams = Counter(names[k[2]][:18] for k in ks)
    print(f"corr={cid} n={len(ks)} span={span:.0f}us idle_before={gap_prev:.0f}us longest={names[big[2]][:30]} {(big[1]-big[0])/1e3:.0f}us grid={big[3]}x{big[4]}")
    print("    ", dict(fams.most_common(6)))
# non-graph kernels in the same window
t0 = c.execute("select min(start) from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=?", (L[-12][0],)).fetchone()[0]
eager = c.execute("select k.start,k.end,k.shortName from CUPTI_ACTIVITY_KIND_KERNEL k where k.start>=? and k.correlationId not in (%s)" % ",".join(str(x[0]) for x in L), (t0,)).fetchall()
print("eager kernels in window:", Counter(names[e[2]][:30] for e in eager).most_common(8))
mem = c.execute("select count(*), sum(bytes), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY where start>=?", (t0,)).fetchone()
print("memcpy in window: count, bytes, ns =", mem)
