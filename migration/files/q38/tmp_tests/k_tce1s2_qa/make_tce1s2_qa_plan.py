"""The probe eval-only chain of PREREG_Q38 v2.5 section 4.8.6 (report only):

  qa    q38-tce1s2-qa    probe 838 (256 tokens) only, no P0, on the third 辛-1ep seed q38tce1s2 at step 150.
                      Built from item 3.6's plan k_c36_qa/plans/qa/plan.json (as section 4.6.5's k_r12_qa plan was):
                      the same keys and values, except tr / sft_dir / model / job_prefix, the models (eval.models,
                      qa_eval.out / models), and the note.

Writes k_tce1s2_qa/plans/qa/plan.json and plans/PLANS.sha256 (refuses to overwrite with different bytes).  Reads only
otherwise.  usage (login node): python3 -I -B make_r12_qa_plan.py
"""
import hashlib
import json
import os
import sys

U = "/mnt/umm/users/yinbaiqiao"
RUNS = f"{U}/q38/runs"
K = f"{U}/q38/tmp_tests/k_tce1s2_qa"
REF = f"{U}/q38/tmp_tests/k_c36_qa/plans/qa/plan.json"
REF_SHA = "bccabf98b96956b3af8f5e113c2e33e521ba79801edb452a497a4c90b5d7a421"


def ckpt(rel, step):
    return f"{RUNS}/{rel}/checkpoints/global_step_{step}/actor/huggingface"


MODELS = {"q38tce1s2_150": ckpt("q38-tce1-rl/s20261021/rl_run_q38tce1s2", 150)}
TR = f"{RUNS}/q38-tce1s2-qa"


def main():
    raw = open(REF, "rb").read()
    if hashlib.sha256(raw).hexdigest() != REF_SHA:
        sys.exit("STOP: item 3.6's qa plan is not the recorded one")
    ref = json.loads(raw)
    p = dict(ref)
    p.update({"tr": TR, "sft_dir": f"{TR}/sft_unused", "model": next(iter(MODELS.values())), "job_prefix": "q38-t2q",
              "eval": {"models": {n: {"model": m, "options": []} for n, m in MODELS.items()}}})
    rq = ref["qa_eval"]
    assert set(rq) == {"out", "easi", "probe", "models"} and rq["easi"] == [], rq
    assert all(v == {"model": v["model"], "options": []} for v in ref["eval"]["models"].values()), ref["eval"]
    p["qa_eval"] = {"out": f"{TR}/qa", "easi": [], "probe": rq["probe"], "models": list(MODELS)}
    p["note"] = ("PREREG_Q38 v2.5 section 4.8.6 (report only). Eval-only, commit 066e03ba "
                 "(qwen38-mx), pool h800, started through k_eval1214/relaunch_hi2.py (image "
                 "wc-dev:cci-20261125070041, HIGH). Built from k_c36_qa/plans/qa/plan.json (item 3.6): probe 838 at "
                 "256 tokens only; q38tce1s2 at step 150.")
    changed = sorted(k for k in set(ref) | set(p) if ref.get(k) != p.get(k))
    assert changed == ["eval", "job_prefix", "model", "note", "qa_eval", "sft_dir", "tr"], changed
    assert list(p) == list(ref), "key order"
    for n, m in MODELS.items():
        if not os.path.isfile(f"{m}/config.json") or not os.path.exists(m.split("/actor/huggingface")[0] + "/COMPLETE"):
            sys.exit(f"STOP: model {n} {m} incomplete")
    if not os.path.isfile(p["qa_eval"]["probe"]):
        sys.exit(f"STOP: missing {p['qa_eval']['probe']}")
    d = f"{K}/plans/qa"
    text = json.dumps(p, indent=1, ensure_ascii=False) + "\n"
    line = f"{hashlib.sha256(text.encode()).hexdigest()}  {d}/plan.json"
    sums_f = f"{K}/plans/PLANS.sha256"
    have = open(sums_f).read().splitlines() if os.path.exists(sums_f) else []
    if os.path.exists(f"{d}/plan.json"):
        if open(f"{d}/plan.json").read() != text:
            sys.exit(f"STOP: {d}/plan.json exists and differs")
        print(f"{d}/plan.json exists, byte-identical")
    else:
        os.makedirs(d, exist_ok=True)
        open(f"{d}/plan.json", "w").write(text)
    if any(x.endswith(f"  {d}/plan.json") and x != line for x in have):
        sys.exit("STOP: PLANS.sha256 has another line for this plan")
    if line not in have:
        have.append(line)
    open(sums_f, "w").write("\n".join(have) + "\n")
    print("keys changed vs item 3.6's qa plan:", changed)
    same = {k: ref[k] for k in ref if k not in changed}
    print("keys kept as in item 3.6's plan:", json.dumps(same, ensure_ascii=False))
    print(json.dumps({k: v for k, v in p.items() if k in ("tr", "job_prefix", "qa_eval")}, ensure_ascii=False))
    print(line)


if __name__ == "__main__":
    main()
