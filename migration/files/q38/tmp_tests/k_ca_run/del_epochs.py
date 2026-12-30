"""del_epochs.py cad|cat [--yes]: after a group's registered epoch pick, delete the weight shards of its 9 unpicked
SFT epochs and of the duplicate final fp32 copy in the model root (user 2026-12-29 "按清单删", part 2).

The pick is read from the chain's own decision (progress.json) and must equal the one ca_read.picked() recomputes from
the ten val-413 results by the registered rule; the chain itself may still run (it only evaluates the picked epoch then).
Run like ca_read.py: cd $CA; $PY -B $K/del_epochs.py GROUP.
Only *.safetensors; configs, trainer states, logs and all results stay.  Without --yes: checks and list only."""
import glob, json, os, sys, time
U = "/mnt/umm/users/yinbaiqiao"; Q = f"{U}/q38"; K = f"{Q}/tmp_tests/k_ca_run"; R = f"{Q}/runs/q38-ca"
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def need(c, m):
    if not c: print("REFUSE", m); sys.exit(2)
need(len(sys.argv) in (2, 3) and sys.argv[1] in ("cad", "cat") and sys.argv[2:] in ([], ["--yes"]), "arguments")
g = sys.argv[1]; T = f"{R}/sft_{g}"; M = f"{T}/lf_q38{g}/model"; note = f"{T}/lf_q38{g}"
def find(o, k):
    if isinstance(o, dict):
        if k in o and isinstance(o[k], dict) and "best" in o[k]: return o[k]
        for v in o.values():
            r = find(v, k)
            if r: return r
    return None
pr = json.load(open(f"{T}/progress.json")); dec = find({k: v for k, v in pr.items() if k not in ("plan", "env")}, "decision")
need(dec, "the chain has not picked yet"); best = dec["best"]; keep = dec["model"].rstrip("/"); e = int(best.rsplit("_e", 1)[1])
sys.path.insert(0, K); import ca_read
v, mine = ca_read.picked(g); need(len(v) == 10 and mine == e, f"recomputed pick {mine} from {len(v)} epochs, the chain says {e}")
print({k: v[k]["solved"] for k in sorted(v)}, "max unreadable %.4f" % max(x["unreadable_share"] for x in v.values()))
st = pr.get("steps", {}).get("sft_eval", {}); need(st.get("state") == "done", f"sft_eval is {st.get('state')}")
steps = sorted(int(d.rsplit("-", 1)[1]) for d in glob.glob(f"{M}/checkpoint-*"))
need(steps == [153 * i for i in range(1, 11)], f"checkpoints {steps}"); need(keep == f"{M}/checkpoint-{153*e}", f"model {keep}")
def rows(s, n, name):
    p = f"{R}/sets/q38ca_eval_{s}/{name}"; need(os.path.exists(f"{p}/done.json"), f"{p} not done")
    c = sum(1 for l in open(f"{p}/results.jsonl") if l.strip()); need(c == n, f"{p}: {c} rows")
for i in range(1, 11): rows("val_v2", 413, f"sft_q38{g}_e{i}")
def shards(d): return sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
def snap(d): return {f: os.path.getsize(f"{d}/{f}") for f in os.listdir(d)}
ks = snap(keep); need(len(shards(keep)) == 11 and "bf16_manifest.json" in ks, "the picked checkpoint is not complete")
dirs = [f"{M}/checkpoint-{s}" for s in steps if s != 153 * e] + [M]; fs = []
for d in dirs:
    need(os.path.realpath(d) == d and d != keep, d); s = shards(d); need(len(s) == (3 if d == M else 11), f"{d}: {len(s)} shards")
    for f in s:
        p = f"{d}/{f}"; st = os.lstat(p); need(os.path.isfile(p) and not os.path.islink(p) and st.st_nlink == 1, p); fs.append((p, st.st_size))
gb = sum(b for _, b in fs) / 1e9; print(f"{g}: picked epoch {e} ({keep[len(R)+1:]}); {len(fs)} files, {gb:.1f} GB from {len(dirs)} folders"); need(len(fs) == 102 and 590 < gb < 612, "size")
for pid in filter(str.isdigit, os.listdir("/proc")):
    try: a = open(f"/proc/{pid}/cmdline").read()
    except OSError: continue
    need(f"sft_{g}" not in a or "del_epochs" in a or "relaunch" in a or "k_ca_run/start.sh" in a.replace("\0", " "), f"process {pid} still works on sft_{g}")
for p in glob.glob(f"{K}/plans/*/plan.json") + glob.glob(f"{R}/rl_*/plan.json"):
    s = open(p).read(); need(not any(f"{d}\"" in s for d in dirs if d != M) or "/smoke_cad_e1/" in p, f"{p} names an unpicked epoch")
if len(sys.argv) == 2: print("CHECK ONLY, nothing deleted"); sys.exit(0)
with open(f"{K}/removed_1229.tsv", "a") as log:
    for p, b in fs: os.remove(p); log.write(f"{utc()}\t{p}\t{b}\n"); log.flush()
with open(f"{note}/WEIGHTS_DELETED_20261229.txt", "a") as f: f.write(f"{utc()} deleted on the user's approval of 2026-12-29 (weight shards only): the 9 unpicked epochs and the final fp32 copy, {len(fs)} files, {gb:.1f} GB; kept epoch {e}\n")
need(not any(os.path.exists(p) for p, _ in fs) and snap(keep) == ks, "after-check"); print(utc(), "DONE; picked epoch unchanged")
