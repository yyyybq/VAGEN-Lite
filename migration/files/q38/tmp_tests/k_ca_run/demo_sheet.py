"""One picture per demo for the short report: the route from above (new arcs over the old demo's grid path) and the
picture at every turn's start with the move the demo gives there.  Reads a finished delta_demos folder only.
    python -B demo_sheet.py OUT_OF_DEMOS SOURCE SCENES_ROOT DEST        (cwd = the ca tree)
Picked by rule, not by hand: per family the first demo in file order with 2-3 turns, no collision, a turn that both
moves and turns, and its end picture rendered (else without that last wish); then the first demo with a collision."""
import contextlib, io, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Polygon, Rectangle
from PIL import Image
from data_gen.interiorgs_v10.contract import yaw_of
from data_gen.interiorgs_v10.delta_demos import read_jsonl
from data_gen.interiorgs_v10.make_viewer import scene_geometry, task_path
from data_gen.interiorgs_v10.pilot import TARGET_COLORS, safe_name
from data_gen.interiorgs_v10.scene import load_scene
from vagen.envs.active_spatial.delta_action import Arc, answer_json, displaced

out, source, scenes, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
dest.mkdir(parents=True, exist_ok=True)
plans = [p for p in read_jsonl(out / "plans.jsonl") if p["ok"]]
rows = {str(r["task_id"]): r for r in read_jsonl(source / "rows.jsonl")}
fig_of = lambda tid, k: out / "frames" / "plain" / safe_name(f"{tid}__c{k}")
both = lambda p: any(math.hypot(m[0], m[1]) > 0.05 and abs(m[2]) > 3 for m in p["moves"])
picked = []
for fam in sorted({p["task_type"] for p in plans}):
    a = [p for p in plans if p["task_type"] == fam and not p["blocked"] and len(p["moves"]) in (2, 3) and both(p)]
    a = [p for p in a if fig_of(p["task_id"], len(p["moves"])).exists()] or a
    if a: picked.append((fam, a[0]))
b = [p for p in plans if p["blocked"] and len(p["moves"]) <= 5]
if b: picked.append(("collision", b[0]))
T = lambda c2w: (float(c2w[0, 3]), float(c2w[1, 3]), math.degrees(yaw_of(c2w)))
index = []
for name, p in picked:
    row, tid, n = rows[p["task_id"]], p["task_id"], len(p["moves"])
    with contextlib.redirect_stdout(io.StringIO()):
        scene = load_scene(scenes / p["scene_id"], p["scene_id"])
    labels = json.loads((scenes / p["scene_id"] / "labels.json").read_text())
    targets = [str(e["id"]) for e in row["target_object"]["objects"]]
    geo = scene_geometry(scene, labels, set(targets))
    cols = n + 1 if fig_of(tid, n).exists() else n
    fig = plt.figure(figsize=(5.0 + 2.9 * cols, 4.6), dpi=100)
    grid = fig.add_gridspec(1, cols + 1, width_ratios=[5.0] + [2.9] * cols, wspace=0.05)
    ax = fig.add_subplot(grid[0])
    for poly in geo["rooms"]: ax.add_patch(Polygon(poly, closed=True, facecolor="#eef1ea", edgecolor="#b9c0b3", lw=0.8))
    for x0, y0, x1, y1 in geo["walls"]: ax.plot([x0, x1], [y0, y1], color="#2f3337", lw=1.4)
    for oid, label, x0, y0, x1, y1, z0, z1 in geo["objects"]:
        s = targets.index(oid) if oid in targets else None
        c = "#9aa1a9" if s is None else TARGET_COLORS["ABC"[s]]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=s is not None, facecolor=c, alpha=1 if s is None else 0.35, edgecolor=c, lw=0.6 if s is None else 1.6))
        if s is not None: ax.text(x1, y1, f" {'ABC'[s]}", color=c, fontsize=11, weight="bold")
    old = np.asarray(task_path(row), float)
    ax.plot(old[:, 0], old[:, 1], color="#e07b00", lw=1.0, ls="--", marker="o", ms=2.5, label="old grid path")
    poses = [np.asarray(p["start"], float)] + [np.asarray(q, float) for q in p["poses"]]
    pts = [T(poses[0])]
    for k in range(n):
        arc, req = Arc(tuple(p["moves"][k])), np.linalg.norm(poses[k + 1][:2, 3] - poses[k][:2, 3])
        whole = math.hypot(*p["moves"][k][:2])
        stop = 1.0 if not (p["blocked"] and req < whole - 1e-3) else req / max(whole, 1e-9)
        pts += [T(displaced(poses[k], arc.at(stop * t))) for t in np.linspace(0, 1, 25)[1:]]
    pts = np.asarray(pts)
    ax.plot(pts[:, 0], pts[:, 1], color="#7a3cc4", lw=2.0, label="new arc")
    boxes = [(o[2], o[3], o[4], o[5]) for o in geo["objects"] if o[0] in targets]
    xs = [*pts[:, 0], *old[:, 0], *[v for b_ in boxes for v in (b_[0], b_[2])]]; ys = [*pts[:, 1], *old[:, 1], *[v for b_ in boxes for v in (b_[1], b_[3])]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 1.0
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    L = 0.13 * half
    for k, q in enumerate(poses):
        x, y, yaw = T(q)
        c = "#111111" if k == 0 else "#7a3cc4"
        ax.add_patch(FancyArrow(x, y, L * math.cos(math.radians(yaw)), L * math.sin(math.radians(yaw)), width=0.1 * L, head_width=0.4 * L, head_length=0.35 * L, length_includes_head=True, color=c))
        ax.text(x, y - 0.25 * L, "start" if k == 0 else str(k), color=c, fontsize=9, ha="center", va="top", weight="bold")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9); ax.set_title(f"{name}   {p['scene_id']}", fontsize=9)
    for k in range(cols):
        im = fig.add_subplot(grid[k + 1]); im.imshow(Image.open(fig_of(tid, k)).convert("RGB")); im.set_xticks([]); im.set_yticks([])
        im.set_title("start" if k == 0 else (f"after turn {k}" + ("  (success)" if k == n else "")), fontsize=9)
        if k < n:
            m = p["moves"][k]
            hit = p["blocked"] and np.linalg.norm(poses[k + 1][:2, 3] - poses[k][:2, 3]) < math.hypot(m[0], m[1]) - 1e-3
            im.set_xlabel(f"turn {k + 1}: forward {m[0]:+.2f} m\nright {m[1]:+.2f} m, yaw {m[2]:+.0f} deg\n{p['units'][k]:.1f} units" + ("  BLOCKED" if hit else ""), fontsize=9)
    f = dest / f"{name}.png"; fig.savefig(f, bbox_inches="tight"); plt.close(fig)
    prompt = json.dumps(row.get("instruction") or row.get("task_prompt") or "")
    index.append({"picture": f.name, "task_id": tid, "task_type": p["task_type"], "scene_id": p["scene_id"], "split": p["split"], "turns": n, "old_turns": p["old_turns"], "old_actions": p["old_actions"], "units": round(sum(p["units"]), 2), "moves": [answer_json(tuple(m)) for m in p["moves"]], "think": p["think"], "task_text": prompt[:400]})
(dest / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False))
print(json.dumps([{k: i[k] for k in ("picture", "task_id", "turns", "old_turns", "units")} for i in index]))
