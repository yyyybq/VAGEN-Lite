# 近迁移评测要的模拟器

近迁移要在四个权重都定下来之后才跑，只报、不参与判定。所以这里只存了重建要的材料，**没有整理成一键安装，也没有在新机器上试过**。

| 部件 | 版本 | 在这里的材料 |
|---|---|---|
| RoboCasa365（`robocasa` 1.0.1）、robosuite 1.5.2、mujoco 3.3.1 | — | `setup_robocasa365.sh`、`download_robocasa365.sh`（素材约 23 GB） |
| diffusion_policy，`https://github.com/robocasa-benchmark/diffusion_policy.git` | `41212698b6f481ed92a55f0d5f1778ec56bea417` | `diffusion_policy.diff`、`setup_policy_venv.sh` |
| starVLA，`https://github.com/starVLA/starVLA.git` | `4507931a625c844404c4a76128fb116536d8ca7c` | `starVLA.diff` |
| 模拟器的 Python 3.10.20 | — | `freeze_sim_py.txt`（旧环境里的全部包） |

评测进程用的路径（都在 `$ROOT/probe_spatial/robocasa365/` 或 `$ROOT/VAGEN-Lite/` 下）：

- 模拟器的 Python：`policies/diffusion_policy/.venv/bin/python`。
- `PYTHONPATH`：`VAGEN-Lite/playground/Runtime/robocasa_client`、代码目录、`VAGEN-Lite/third_party/starVLA`、`robocasa365/robocasa`、`robocasa365/robomimic`。
- 渲染用 `MUJOCO_GL=osmesa`，另设 `NUMBA_DISABLE_JIT=1`。

启动脚本是 `$ROOT/q38/tmp_tests/k_ca_run/nt_weight.sh`，它要用的源码副本在 `$ROOT/q38/tmp_tests/k_ca_nt/`，600 道题在 `$ROOT/downstream_runs/n/n2_20261103/instances_600.jsonl`。旧机器上的安装过程记在 `README_旧机器.md`。
