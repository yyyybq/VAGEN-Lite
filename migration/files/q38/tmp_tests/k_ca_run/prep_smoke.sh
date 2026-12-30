#!/bin/bash
# smoke inputs: set folders, stand-in pictures for trial4's records (links to C0's pictures), the smoke LF folder
set -eu
. /mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_run/env.sh
S=$Q/runs/q38-ca-smoke; MR=$Q/runs/q38-main-rl/sets; T4=$Q/tmp_tests/k_ca/trial4_203510
[ ! -e "$S" ] || { echo "REFUSE: $S exists"; exit 1; }
mkdir -p $S/sets/q38cas_eval_val_v2 $S/sets/q38cas_eval_val_mini20 $S/sft
cp $MR/q38rl_eval_val_v2/{tasks.jsonl,source.json} $S/sets/q38cas_eval_val_v2/
cp $MR/q38rl_eval_val_v2/source.json $S/sets/q38cas_eval_val_mini20/; head -20 $MR/q38rl_eval_val_v2/tasks.jsonl > $S/sets/q38cas_eval_val_mini20/tasks.jsonl
$PY -I -B - <<PYEOF
import json, os
T="$T4"; src="/mnt/umm/users/yinbaiqiao/models_runs/sft_v10_newformat_20261024/frames/plain"
os.makedirs(f"{T}/frames/plain", exist_ok=True)
want=sorted({i for f in ("trajectory_train.jsonl","trajectory_val.jsonl") for l in open(f"{T}/lf_json_delta/{f}") for i in json.loads(l)["images"]})
have=[]
with os.scandir(src) as it:
    for e in it:
        if e.name.endswith(".png"): have.append(e.path)
        if len(have)>=len(want): break
for w,h in zip(want,have):
    if not os.path.lexists(w): os.symlink(h,w)
print(len(want),"stand-in pictures linked")
PYEOF
cd $CA
env -i "${E[@]}" nice -n 19 $VPY -B -m vagen.q38.sft.lf_data build --src $T4/lf_json_delta --out $S/sft/lf_q38cad --model $Q/models/Qwen3.8-27B \
  --profile smoke --set 'accelerator_config={gradient_accumulation_kwargs: {sync_each_batch: true}}' --bf16-copy in_place > $S/sft/lf_build.log 2>&1 || { tail -5 $S/sft/lf_build.log; exit 1; }
cp $T4/lf_json_delta/trajectory_{train,val}.ids.json $S/sft/lf_q38cad/
ls $S/sft/lf_q38cad; grep -E "epoch|save_s|eval_s|output_dir|attn|template" $S/sft/lf_q38cad/train.yaml
$PY -I -B $K/mk_plans.py smoke
