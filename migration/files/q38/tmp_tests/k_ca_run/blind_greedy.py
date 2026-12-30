"""What greedy decoding gives when the model knows only the training answers, not the picture:
character by character, take the most common next character among all answers that share the prefix
(prefix within the current number only = the model does not even link the three numbers)."""
import collections, json, re, sys
A = []
for l in open(sys.argv[1]):
    for m in json.loads(l)["messages"]:
        if m["role"] == "assistant": A.append(re.search(r"\{.*\}", m["content"], re.S).group(0))
def greedy(S):
    p = ""
    while True:
        c = collections.Counter(s[len(p)] for s in S if s.startswith(p) and len(s) > len(p))
        if not c: return p
        ch, n = c.most_common(1)[0]; p += ch
        S = [s for s in S if s.startswith(p)]
print("answers", len(A), "| whole answer:", greedy(list(A)))
for k in ("forward_m", "right_m", "yaw_deg"):
    V = [re.search(rf'"{k}": (-?[0-9.]+)', a).group(1) + "," for a in A]
    d = collections.Counter(re.sub(r"^-", "", v)[:3] for v in V)
    print(k, "greedy alone:", greedy(list(V)), "| share negative %.2f" % (sum(v[0] == "-" for v in V) / len(V)), "| first digits", [(a, round(n / len(V), 2)) for a, n in d.most_common(5)])
