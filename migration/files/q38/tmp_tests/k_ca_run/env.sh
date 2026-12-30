# sourced: E = the sparse anchors' chain environment with the p2 tree replaced by the ca tree (values are never printed)
Q=/mnt/umm/users/yinbaiqiao/q38; K=$Q/tmp_tests/k_ca_run; CA=/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-ca
VPY=$Q/envs/verl/bin/python; PY=/mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python
HI2=$Q/tmp_tests/k_eval1214/relaunch_hi2.py
mapfile -d '' E < $Q/tmp_tests/k_image/env_gb_3478567
for i in "${!E[@]}"; do
  case "${E[$i]}" in PWD=*|PYTHONPATH=*|VAGEN_LITE_WORKTREE=*|OLDPWD=*) E[$i]=${E[$i]//VAGEN-Lite-q38-p2/VAGEN-Lite-q38-ca} ;; esac
done
E+=(VAGEN_LITE_JOB_PRIORITY=HIGH)
