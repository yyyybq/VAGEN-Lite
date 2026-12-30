"""Longest first prompt of the think format over the RL pool: (prompt - task text) is constant up to a few pose digits, so
max = that constant (trial records) + the longest task text.   python -B pool_prompt.py LF_THINK POOL..."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/umm/users/yinbaiqiao/q38/models/Qwen3.8-27B")
n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
texts = {}
for p in sys.argv[2:]:
    for l in open(p):
        r = json.loads(l); d = r["task_description"]; texts.setdefault(d, r["task_id"])
rest = []
for l in open(sys.argv[1] + "/trajectory_train.jsonl"):
    m = json.loads(l)["messages"][:2]
    t = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    d = max((x for x in texts if x in t), key=len, default=None)
    if d: rest.append(n(t.replace("<image>", "")) + 66 * t.count("<image>") - n(d))
L = sorted(((n(d), d) for d in texts), reverse=True)
print("matched", len(rest), "constant part min/max", min(rest or [0]), max(rest or [0]), "| distinct texts", len(L), "longest", L[0][0], L[1][0], L[2][0])
if rest: print("upper bound of a first prompt", max(rest) + L[0][0], "+ 7168 =", max(rest) + L[0][0] + 7168)
print(L[0][1])
