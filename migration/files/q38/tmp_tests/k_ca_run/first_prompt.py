"""First-prompt tokens (system + first user turn, one 256x256 picture) per format, from trial records: must leave room for
the whole-episode answer budget inside vLLM's 8192.  python -B first_prompt.py LF_DIR BUDGET [LIMIT]"""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/umm/users/yinbaiqiao/q38/models/Qwen3.8-27B")
lf, budget = sys.argv[1], int(sys.argv[2]); lim = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
ns = []
for f in ("trajectory_train.jsonl", "trajectory_val.jsonl"):
    for k, l in enumerate(open(f"{lf}/{f}")):
        if k >= lim: break
        m = json.loads(l)["messages"][:2]
        assert [x["role"] for x in m] == ["system", "user"], [x["role"] for x in m]
        t = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ns.append(len(tok(t.replace("<image>", ""), add_special_tokens=False)["input_ids"]) + 66 * t.count("<image>"))
ns.sort()
print(lf.split("/")[-1], len(ns), "first prompts: min", ns[0], "median", ns[len(ns)//2], "max", ns[-1], "| budget", budget, "sum max", ns[-1] + budget, "of 8192")
