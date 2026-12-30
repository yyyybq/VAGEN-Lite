"""Safe fields of submit commands: only whitelisted flags are printed (the commands hold env values)."""
import json, sys, shlex, re
OK = ("--workspace-name", "--aec2-name", "--container-image-url", "--worker-spec", "--worker-nodes", "--priority", "--quota-type", "--training-framework", "--storage-mount", "--job-name", "--cluster", "--pool", "--resource", "--retry", "--normal-priority", "--dc")
for f in sys.argv[1:]:
    r = json.load(open(f)); c = r.get("command"); c = c if isinstance(c, list) else shlex.split(c or "")
    out = {}; names = []
    for i, a in enumerate(c):
        k, _, v = a.partition("=")
        if k.startswith("--"):
            names.append(k)
            if k in OK: out[k] = v or (c[i + 1] if i + 1 < len(c) else "")
    print(f.split("/q38/")[1][:70], r.get("job_id"), r.get("utc")); print("   ", {k: re.sub(r"^.*/", ".../", x) if k == "--container-image-url" else x[:120] for k, x in out.items()}); print("    other flags:", sorted(set(names) - set(out)))
