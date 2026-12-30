"""Raw answers and executed moves of a few episodes of a result folder (read only)."""
import collections, json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/results.jsonl")]
c = collections.Counter(); ex = []
for r in rows:
    for t in r["trajectory"]:
        d = t.get("delta") or {}
        c[json.dumps(d.get("requested"))] += 1
print("episodes", len(rows), "most common requests"); [print("  ", n, k) for k, n in c.most_common(8)]
r = rows[0]; print("keys", sorted(r)[:40])
for t in r["trajectory"][:3]: print(repr(t["answer"])[:260], "|", json.dumps(t.get("delta"))[:400])
