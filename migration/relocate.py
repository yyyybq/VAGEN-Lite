"""Rewrites the old machine's root folder to this one's, for a machine without root (restore.sh --relocate).

    python3 -I -B migration/relocate.py --root ROOT

Rewritten: every text file that came from migration/archives and migration/files, and the tracked files of the two run
folders (docs/, migration/ and the verl submodule excepted), which are then committed on their local branches.  The
plans' commit, the tools' commits and every recorded sha256 of a rewritten file follow, so the launch checks still hold.
The meaning of nothing changes; the commits of the run folders differ from the registered a859e444 / 066e03ba by paths only.
"""
import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

OLD = b"/mnt/umm/users/yinbaiqiao"
RUNS = {"VAGEN-Lite-q38-ca": "a859e444f3ce985e9fec3e84f341252fea8d4349",
        "VAGEN-Lite-q38mx": "066e03babcdbe202242ab6331e2ef6f9c2620e85"}


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), *a], check=True, stdout=subprocess.PIPE).stdout.decode().strip()


def sha(b):
    return hashlib.sha256(b).hexdigest().encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    root = ap.parse_args().root.resolve()
    new, here = str(root).encode(), Path(__file__).resolve().parent
    if any(c in new for c in b" \t\"'#|&\\$"):
        raise SystemExit(f"{root}: choose a path without spaces or special characters")
    if new.startswith(OLD):
        raise SystemExit(f"{root} lies below the old root: nothing to rewrite, use --link")

    commits = {}  # old commit -> new one, full and as the plans shorten it
    for name, old in RUNS.items():
        d = root / name
        files = [f for f in git(d, "grep", "-lI", "-e", OLD.decode(), "--", ".", ":!docs", ":!migration", ":!verl").splitlines()] \
            if git(d, "rev-parse", "HEAD") == old else []
        for f in files:
            p = d / f
            if not p.is_symlink():
                p.write_bytes(p.read_bytes().replace(OLD, new))
        if files:
            git(d, "add", "-u", "--", ".", ":!verl")
            git(d, "-c", "user.name=relocate", "-c", "user.email=relocate@localhost", "commit", "-q", "-m",
                f"paths of this machine: {OLD.decode()} -> {root} (relocate.py; {len(files)} files, nothing else)")
        head = git(d, "rev-parse", "HEAD")
        commits[old.encode()], commits[old[:8].encode()] = head.encode(), head[:8].encode()
        print(f"{name}: {len(files)} files, {old[:8]} -> {head[:8]}")

    names = [p.relative_to(here / "files") for p in (here / "files").rglob("*") if p.is_file()]
    for a in sorted((here / "archives").glob("*.tar.gz")):
        with tarfile.open(a) as t:
            names += [Path(m.name) for m in t.getmembers() if m.isfile()]
    before, text = {}, {}
    for n in dict.fromkeys(names):
        p = root / n
        if p.is_file() and not p.is_symlink():
            b = p.read_bytes()
            if b"\0" not in b[:65536]:
                before[p], text[p] = b, b.replace(OLD, new)
    for p in text:  # commits: only where a program reads them, notes keep the registered ones
        if p.suffix in (".py", ".sh") or p.name in ("plan.json", "progress.json"):
            for k in (b'"commit": "%s"', b'COMMIT = "%s"', b"MXHEAD=%s"):
                for old, cur in commits.items():
                    if len(old) == 40 or k.startswith(b'"') or k.startswith(b"COMMIT"):
                        text[p] = text[p].replace(k % old, k % cur)
    small = [p for p in text if len(text[p]) < 2_000_000]  # the files that may record hashes of others
    known = {sha(before[p]): p for p in text}
    for _ in range(6):  # a file that records a hash changes itself, and may be recorded in turn
        moved = {old: sha(text[p]) for old, p in known.items() if sha(text[p]) != old}
        known.update({cur: known[old] for old, cur in moved.items()})
        n = 0
        for p in small:
            t = text[p]
            for old, cur in moved.items():
                if old in t:
                    t, n = t.replace(old, cur), n + 1
            text[p] = t
        if not n:
            break
    else:
        raise SystemExit("the recorded hashes do not settle")
    done = 0
    for p, t in text.items():
        if t != before[p]:
            p.write_bytes(t)
            done += 1
    print(f"packed files: {done} of {len(text)} rewritten")
    left = [str(p.relative_to(root)) for p, t in text.items() if OLD in t]
    if left:
        raise SystemExit(f"old paths left: {left[:5]}")


if __name__ == "__main__":
    main()
