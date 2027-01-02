"""What is in place on this machine and what is missing, before any job starts.  Reads only.

    python3 -I -B migration/check.py --root ROOT [--full]      --full: also the sha256 of checkpoint-459 (~55 GB)
                                                               and of each thinking epoch already here (~55 GB each)
Exit 0: the continuous-action RL can start; 1: something it needs is missing.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREES = {"VAGEN-Lite-q38-ca": "a859e444", "VAGEN-Lite-q38mx": "066e03ba"}
BASE_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
TEMPLATE = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"  # chat_template.jinja of that revision


def digest(p, algo=hashlib.sha256):
    h = algo()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def shards(d):
    try:
        names = set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values())
    except OSError:
        return None
    return [n for n in sorted(names) if not (d / n).is_file()], len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    root, bad = a.root.resolve(), []

    def line(need, name, ok, note=""):
        print(f"  {'ok     ' if ok else 'MISSING' if need else 'missing (later)'}  {name}{'  ' + note if note else ''}")
        if need and not ok:
            bad.append(name)

    print("code")
    for t, c in TREES.items():
        r = subprocess.run(["git", "-C", str(root / t), "log", "-3", "--format=%h %s"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        log = r.stdout.decode().splitlines()
        ok = bool(log) and (log[0].startswith(c) or (len(log) > 1 and "relocate.py" in log[0] and log[1].startswith(c)))
        line(t.endswith("ca"), t, ok and (root / t / "verl/verl/__init__.py").is_file(), log[0][:60] if log else "")

    print("weights")
    base = root / "q38/models/Qwen3.8-27B"
    s = shards(base)
    line(True, "base model Qwen3.8-27B", bool(s) and not s[0], f"{s[1] - len(s[0])} of {s[1]} files" if s else "download it (README, section 3)")
    tpl = base / "chat_template.jinja"
    if tpl.is_file():
        line(True, "  its chat template is the August one", digest(tpl) == TEMPLATE, f"else: download revision {BASE_REV[:8]}, not main")
    ck = root / "q38/runs/q38-ca/sft_cad/lf_q38cad/model/checkpoint-459"
    s = shards(ck)
    line(True, "checkpoint-459 (continuous SFT, epoch 3)", bool(s) and not s[0], f"{s[1] - len(s[0])} of {s[1]} files" if s else "download it, README section 3")
    cat = root / "q38/runs/q38-ca/sft_cat/lf_q38cat/model"
    have = [n for n in range(153, 1531, 153) if (lambda x: x and not x[0])(shards(cat / f"checkpoint-{n}"))]
    line(False, "thinking SFT checkpoints", len(have) == 10, f"{len(have)} of 10")

    print("scenes (InteriorGS)")
    for d, files in (("InteriorGS_ply", ("3dgs_compressed.ply", "labels.json", "occupancy.json", "occupancy.png", "structure.json")),
                     ("InteriorGS_meta", ("labels.json", "occupancy.json", "occupancy.png", "structure.json"))):
        p = root / d
        n = sum(all((x / f).is_file() for f in files) for x in p.iterdir() if x.is_dir()) if p.is_dir() else 0
        line(True, d, n >= 1000, f"{n} of 1000 complete")

    print("environments")
    for n, p in (("training (q38/envs/verl)", "q38/envs/verl/bin/python"), ("render service (.conda/envs/vagen-lite)", ".conda/envs/vagen-lite/bin/python"),
                 ("gcc 12.4 (.conda/envs/probe-spatial)", ".conda/envs/probe-spatial/bin/x86_64-conda-linux-gnu-gcc"),
                 ("gsplat kernels", "gsplat_cuda_validated_20261007/gsplat_cuda.so")):
        line(True, n, (root / p).exists())
    if (root / "q38/envs/verl/bin/python").exists():
        r = subprocess.run([str(root / "q38/envs/verl/bin/python"), "-I", "-B", "-c", "import importlib.util as u; raise SystemExit(u.find_spec('flash_attn') is None)"])
        line(True, "flash-attn in the training environment", r.returncode == 0)

    print("machine")
    smi = shutil.which("nvidia-smi")
    out = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], stdout=subprocess.PIPE).stdout.decode().strip().splitlines() if smi else []
    line(False, "cards", len(out) >= 8, f"{len(out)}: {out[0]}" if out else "none seen here")
    if out and int(out[0].rsplit(",", 1)[1].strip().split(".")[0]) < 580:
        line(True, "cuda-compat for a driver below 580", (root / "q38/envs/cuda-compat/13-0/usr/local/cuda-13.0/compat/libcuda.so.1").exists(), "README, section 4")
    mem = int(next(x for x in open("/proc/meminfo") if x.startswith("MemTotal")).split()[1]) / 1e6
    print(f"           {os.cpu_count()} CPU threads, {mem:.0f} GB memory (the RL guard stops a run at 1600 GB used), "
          f"{shutil.disk_usage(root).free / 1e12:.1f} TB free under {root}")

    if a.full:
        print("contents")
        for x in (HERE / "sha256_checkpoint-459.txt").read_text().splitlines():
            h, n = x.split()[0], Path(x.split()[1]).name
            line(True, f"checkpoint-459/{n}", (ck / n).is_file() and digest(ck / n) == h)
        epochs = {}
        for x in (HERE / "sha256_thinking_epochs.txt").read_text().splitlines():
            h, n = x.split()
            epochs.setdefault(n.split("/")[0], []).append((h, n))
        for e, files in epochs.items():
            if (cat / e).is_dir():
                wrong = [n for h, n in files if not ((cat / n).is_file() and digest(cat / n) == h)]
                line(False, f"thinking {e}", not wrong, f"{len(files) - len(wrong)} of {len(files)} files" + (f"; wrong: {wrong[:3]}" if wrong else ""))
    print("the continuous-action RL can start" if not bad else f"not ready: {len(bad)} missing: " + "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
