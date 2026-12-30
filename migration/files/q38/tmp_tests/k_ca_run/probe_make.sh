#!/bin/bash
# The probe chain (838 questions, 256 tokens) for one weight of the continuous-action groups, PREREG_Q38 v2.6 4.9.2
# (report only).  Copies the tools of q38tce1s2's probe by named replacements into k_ca_qa/<NAME>/ and writes its plan.
#   probe_make.sh NAME WEIGHTS PREFIX      NAME e.g. q38cad_sft / q38cads0s1_150, PREFIX e.g. q38-caq1
# then: cd k_ca_qa/NAME; bash launch.sh qa --check ; setsid nice -n 19 bash launch.sh qa >> logs/launch_qa.log 2>&1 &
set -eu
T=/mnt/umm/users/yinbaiqiao/q38/tmp_tests; N=$1; W=$2; P=$3; O=$T/k_ca_qa/$N; S=$T/k_tce1s2_qa
PY=/mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python
[ ! -e "$O" ] || { echo "REFUSE: $O exists"; exit 1; }
case "$W" in */global_step_*/actor/huggingface) [ -e "${W%/actor/huggingface}/COMPLETE" ] || { echo "REFUSE: no COMPLETE"; exit 1; };; esac
$PY -I -B - "$W" <<'PYEOF'
import json, os, sys
w = sys.argv[1]; ix = json.load(open(w + "/model.safetensors.index.json"))["weight_map"]
miss = [f for f in sorted(set(ix.values())) if not os.path.isfile(f"{w}/{f}")]
sys.exit(f"REFUSE: missing shards {miss}" if miss or not os.path.isfile(w + "/config.json") else 0)
PYEOF
mkdir -p "$O/logs" "$O/plans"
sed -e "s#^K = .*#K = \"$O\"#" -e "s#^MODELS = .*#MODELS = {\"$N\": \"$W\"}#" -e "s#^TR = .*#TR = \"/mnt/umm/users/yinbaiqiao/q38/runs/q38-ca-qa/$N\"#" \
  -e "s#\"q38-t2q\"#\"$P\"#" -e "s#v2.5 section 4.8.6#v2.6 section 4.9.2#g" -e "s#q38tce1s2 at step 150#$N#" \
  -e 's#if not os.path.isfile(f"{m}/config.json") or not os.path.exists(m.split("/actor/huggingface")\[0\] + "/COMPLETE"):#if not os.path.isfile(f"{m}/config.json"):#' \
  "$S/make_tce1s2_qa_plan.py" > "$O/make_plan.py"
sed -e "s#^K=.*#K=$O#" -e "s#TR=\$RUNS/q38-tce1s2-qa; *PREFIX=q38-t2q;#TR=\$RUNS/q38-ca-qa/$N; PREFIX=$P;#" -e "s#v2.5 section 4.8.6#v2.6 section 4.9.2#g" \
  -e "s#3031c89cfc7a1ada563eb2304a87b84717e8cc87#e3b5ee1987dba3d3af0edd5aea81216e3c152e3b#" -e "s#k_tce1s2/prereg_pushed.txt#k_ca_run/prereg_pushed.txt#g" -e "s#PREREG v2.5 push#PREREG v2.6 push#" \
  -e 's#^mkdir "\$TR"#mkdir -p "$(dirname "$TR")" \&\& mkdir "$TR"#' -e "s#launch_tce1s2_qa#launch#g" -e "s#make_tce1s2_qa_plan#make_plan#g" "$S/launch_tce1s2_qa.sh" > "$O/launch.sh"
bash -n "$O/launch.sh"; diff "$S/launch_tce1s2_qa.sh" "$O/launch.sh" > "$O/logs/launch.diff" || true; diff "$S/make_tce1s2_qa_plan.py" "$O/make_plan.py" > "$O/logs/make.diff" || true
echo "diff lines: launcher $(grep -c '^>' "$O/logs/launch.diff"), plan maker $(grep -c '^>' "$O/logs/make.diff"); old names left: $(grep -c "^[^#]*tce1s2" "$O/launch.sh" "$O/make_plan.py" | tr '\n' ' ')"
/usr/bin/env python3 -I -B "$O/make_plan.py" | cut -c1-300
