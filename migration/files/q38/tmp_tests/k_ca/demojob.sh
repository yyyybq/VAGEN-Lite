#!/bin/bash
# demojob.sh NAME PER_FAMILY|none : settings + frozen code of one demo job (nothing is submitted)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=/mnt/umm/users/yinbaiqiao; PY=$B/.conda/envs/vagen-lite/bin/python; OUT=$B/q38/sft/$1
[ -e $OUT ] && { echo "$OUT exists"; exit 1; }
mkdir -p $OUT; PF=$2; [ "$PF" = none ] && PF=null
cat > $OUT/job_settings.json <<EOT
{"source": "$B/models_runs/sft_v10_newformat_20261024", "scenes_root": "$B/InteriorGS_meta",
 "train_yaml": "$B/models_runs/chains/m_qwen3vl8b_formal_sft_20261026/lf_q3formal/train.yaml",
 "workers": 13, "renderers": 4, "per_family": $PF}
EOT
cd $B/VAGEN-Lite-q38-ca && $PY data_gen/interiorgs_v10/pilot_sco.py prepare --pilot $OUT --gs-root $B/InteriorGS_ply --command "delta_demos job"
ls -la $OUT/job | awk '{print $5,$9}'
