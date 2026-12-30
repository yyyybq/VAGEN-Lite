#!/bin/bash
# Build the formal SFT set of one group from the released demos (as C0's was built: same settings, same tool).
#   build_lf.sh cad|cat DEMO_FOLDER          DEMO_FOLDER/release.json must say released
. "$(dirname "$0")/env.sh"
g=$1; D=$2
case "$g" in cad) F=json_delta;; cat) F=json_delta_think;; *) echo "REFUSE group $g"; exit 1;; esac
$PY -I -B -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r["released"] is True and all(r["conditions"].values()) else 1)' "$D/release.json" || { echo "REFUSE: $D/release.json is not released"; exit 1; }
O=$Q/runs/q38-ca/sft_$g/lf_q38$g; [ ! -e "$O" ] || { echo "REFUSE: $O exists"; exit 1; }
mkdir -p "$Q/runs/q38-ca/sft_$g"; cd "$CA" || exit 1
env -i "${E[@]}" nice -n 19 $VPY -B -m vagen.q38.sft.lf_data build --src "$D/lf_$F" --out "$O" --model "$Q/models/Qwen3.8-27B" --profile formal \
  --set 'accelerator_config={gradient_accumulation_kwargs: {sync_each_batch: true}}' --bf16-copy in_place > "$Q/runs/q38-ca/sft_$g/lf_build.log" 2>&1
rc=$?; tail -n 4 "$Q/runs/q38-ca/sft_$g/lf_build.log" | cut -c1-400; [ $rc = 0 ] || { echo "build rc=$rc"; exit $rc; }
for s in train val; do cp -n "$D/lf_$F/trajectory_$s.ids.json" "$O/"; done
$VPY -I -B - "$O/train.yaml" "$Q/runs/q38-c0-sft/lf_q38c0/train.yaml" <<'PYEOF'
import sys, yaml
a, b = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
d = {k: (a.get(k, "-"), b.get(k, "-")) for k in sorted(set(a) | set(b)) if a.get(k, "-") != b.get(k, "-")}
print("train.yaml keys", len(a), "different from C0's:", len(d)); [print("  ", k, *(str(x)[:110] for x in v), sep="  |  ") for k, v in d.items()]
PYEOF
wc -l "$O"/trajectory_*.jsonl; ls "$O" | tr '\n' ' '; echo
