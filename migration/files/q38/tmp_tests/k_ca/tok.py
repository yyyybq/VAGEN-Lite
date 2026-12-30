"""Token lengths of the trial records with the 27B tokenizer: per answer, per env turn, and a 12-turn worst case."""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/umm/users/yinbaiqiao/q38/models/Qwen3.8-27B")
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for fmt in ("json_delta", "json_delta_think"):
    A, U, S = [], [], []
    for split in ("train", "val"):
        for line in open(f"{sys.argv[1]}/lf_{fmt}/trajectory_{split}.jsonl"):
            m = json.loads(line)["messages"]
            S.append(len(tok(m[0]["content"])["input_ids"]))
            for i, x in enumerate(m[1:]):
                n = len(tok(x["content"])["input_ids"])
                (U if x["role"] == "user" and i > 0 else A if x["role"] == "assistant" else []).append(n)
    # <image> -> 64 image tokens + 2 markers; chat markers of a user turn + the assistant header with an empty think block ~ 14
    env = [u + 66 + 14 for u in U]
    print(fmt, "answers p50/p90/max", q(A, .5), q(A, .9), max(A), "| later user turns p50/max", q(env, .5), max(env), "| system max", max(S))
    print("   12 answers + 11 env turns: p50", 12 * q(A, .5) + 11 * q(env, .5), " all-max", 12 * max(A) + 11 * max(env), " at 384 a turn", 12 * 384 + 11 * max(env))
