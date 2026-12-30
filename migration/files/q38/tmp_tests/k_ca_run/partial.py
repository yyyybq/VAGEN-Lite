"""partial.py SRC_FOLDER DEST : copy the finished lines of a results.jsonl still being written (smoke folders only)."""
import json, os, sys
s, d = sys.argv[1:3]
assert "/q38-ca-smoke/" in s and "/q38-ca-smoke/" in d
ok, bad = [], []
for n, l in enumerate(open(s + "/results.jsonl")):
    try: json.loads(l); ok.append(l)
    except ValueError: bad.append((n, len(l), l[:60]))
os.makedirs(d, exist_ok=True); open(d + "/results.jsonl", "w").writelines(ok)
print("lines ok", len(ok), "not readable", bad[:5])
r = json.loads(ok[0]); print(sorted(r)[:60]); t = r["trajectory"]; print(json.dumps(t[1] if len(t) > 1 else t[0])[:900])
