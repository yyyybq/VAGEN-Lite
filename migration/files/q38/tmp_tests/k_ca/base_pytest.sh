#!/bin/bash
# the pytest-style q38 tests on the frozen tree, to compare with the new tree's results
cd /mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-p2 || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/mnt/umm/users/yinbaiqiao/.conda/envs/vagen-lite/bin/python; K=/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca
for m in agent_loop alog_sync agent_loop_turns critic_meta_init_cpu critic_model_cpu rollout_dump trainer sft_lf_video sft_lf turn_arms value_loss; do echo $m; done | xargs -P 3 -I{} sh -c "timeout 200 nice -n 19 $PY -m pytest -q -p no:cacheprovider vagen/q38/tests/test_{}.py > $K/t0/py_test_{}.py.log 2>&1"
for m in agent_loop alog_sync agent_loop_turns critic_meta_init_cpu critic_model_cpu rollout_dump trainer sft_lf_video sft_lf turn_arms value_loss; do
a=$(grep -E "^(FAILED|ERROR) " $K/t0/py_test_$m.py.log | cut -d" " -f1,2 | sort | md5sum | cut -c1-8); b=$(grep -E "^(FAILED|ERROR) " $K/t1/py_test_$m.py.log | cut -d" " -f1,2 | sort | md5sum | cut -c1-8)
echo "$m $([ $a = $b ] && echo same || echo DIFF) | $(tail -1 $K/t0/py_test_$m.py.log | cut -c1-80)"; done > $K/t0/py_compare.txt
