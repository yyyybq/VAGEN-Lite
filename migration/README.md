# 在新服务器上接手：q38 连续坐标动作实验

实验在 2026-12-30 按用户要求暂停。这个文件夹里有接着跑要用的脚本、数据和说明；放不进 GitHub 的（模型权重、场景）在第 2 节写了从哪来。

**先知道三件事**

1. **本机跑任务的后端只用假任务测过。** 旧服务器靠 sco 提交任务；新服务器没有 sco，由 `local/` 里的程序在本机排队起任务。第一次真跑先看着它过第一次更新（第 5 节）。
2. **RL 要 9 张卡：** 训练 8 张，渲染服务 1 张。只有 8 张时看第 5 节。
3. **连续版 RL 的评测结果还没有产生，也没人看过。** 判定规则先登记好了（`docs/PREREG_Q38.md` 第 4.9 节），9 份评测全部跑完才能一起打开。

## 1. 停在哪

| 训练任务 | 状态 | 接着跑要什么 |
|---|---|---|
| 连续版 SFT（只写 JSON） | 训完，按登记挑了第 3 轮（验证集 413 题做对 143 题） | — |
| 思考版 SFT（先写思考再写 JSON） | 训完，还没挑轮次 | — |
| 连续版 RL，种子 20261019 | 交过，没拿到卡就暂停了，等于没跑 | 第 3 轮权重 `checkpoint-459` |
| 思考版 RL，种子 20261019 | 没交 | 思考版挑中的那一轮 |

| 评测任务 | 状态 | 接着跑要什么 |
|---|---|---|
| 连续版第 3 轮 new59 | 跑完，没读 | — |
| 连续版第 3 轮 test / accept | 跑了 61 / 292、131 / 200 题 | `checkpoint-459` |
| 思考版验证集 第 1、2、3、5 轮 | 跑完 | — |
| 思考版验证集 第 4、6–10 轮 | 跑了 99–211 / 413 题 | 这 6 轮的权重 |
| 四个权重的近迁移和探针 | 没开始，只报、不参与判定 | 第 6 节 |

## 2. 哪些在这里，哪些要另外拿

| 内容 | 大小 | 从哪来 |
|---|---|---|
| 代码（两份运行副本）、verl | — | GitHub，`restore.sh` 自动取 |
| 题集、评测已有的结果、SFT 数据和日志、示范的轨迹 | 30 MB | `archives/` |
| 计划、启动和读数脚本 | 3.5 MB | `files/` |
| **`checkpoint-459`** | 55 GB | 你的 Hugging Face 私有仓库 `q38-cont-action-sft-weights`（2027-01-02 传的）；`sha256_checkpoint-459.txt` 是核对用的 |
| **思考版 SFT 的 10 轮权重** | 547 GB | 你的 Hugging Face **公开**仓库 `q38-cont-action-sft-think-weights`（2027-01-02 传完）；`sha256_thinking_epochs.txt` 是核对用的 |
| 基座 Qwen3.8-27B | 53 GB | Hugging Face，公开，**必须用下面写的版本** |
| InteriorGS 场景 | 44 GB | Hugging Face，要先在网页上同意许可 |
| 示范的画面 | 2.5 GB | 只有重训 SFT 才要，可以重新渲染 |

旧服务器上的位置（`$OLD` = `/mnt/umm/users/yinbaiqiao`）：

- `$OLD/q38/runs/q38-ca/sft_cad/lf_q38cad/model/checkpoint-459`
- `$OLD/q38/runs/q38-ca/sft_cat/lf_q38cat/model/checkpoint-{153,306,…,1530}`

## 3. 放好文件

选一个大盘上的文件夹当根目录，下面叫 `$ROOT`。一条 RL 训练时最多占约 0.9 TB（任务书第 8 节的估计），另加权重和场景约 0.2 TB，留 1.5 TB 比较稳。

```bash
export ROOT=/data/q38root                       # 换成你的
git clone -b qwen38-cont-action https://github.com/yyyybq/VAGEN-Lite.git $ROOT/VAGEN-Lite
bash $ROOT/VAGEN-Lite/migration/restore.sh --link        # 有 root 权限；推荐
# bash $ROOT/VAGEN-Lite/migration/restore.sh --relocate  # 没有 root 权限
```

- `--link` 把旧路径 `/mnt/umm/users/yinbaiqiao` 做成指向 `$ROOT` 的链接，所有文件一个字不改。用容器时，也可以直接把 `$ROOT` 挂到这个路径。
- `--relocate` 把计划、脚本和两份运行副本里的旧路径改成 `$ROOT`，并各做一个本地提交。登记的提交号 `a859e444` 会因此变掉，内容只差路径。

然后放权重和场景：

```bash
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --local-dir $ROOT/q38/models/Qwen3.8-27B
hf auth login                                   # 私有仓库和 InteriorGS 都要登录；InteriorGS 先在它的网页上同意许可
hf download spatialverse/InteriorGS --repo-type dataset --local-dir $ROOT/InteriorGS_ply
rsync -a --exclude '*.ply' --exclude .cache $ROOT/InteriorGS_ply/ $ROOT/InteriorGS_meta/
HF_USER=你的账号名
hf download $HF_USER/q38-cont-action-sft-weights --include 'sft_cad/*' --local-dir $ROOT/q38/runs/q38-ca   # 仓库里的路径就是 q38-ca 下的路径
# 思考版，只有第 5 节第 3 步和思考版 RL 要用，可以晚点再下：
hf download $HF_USER/q38-cont-action-sft-think-weights --include 'sft_cat/*' --local-dir $ROOT/q38/runs/q38-ca
```

**基座的版本不能省。** 主分支 2026-11-07 改了聊天模板，用新的会让提示词和训练时不一样。

## 4. 配环境

按顺序跑。要 conda、能上外网；版本都锁在 `env/freeze_*.txt`。

```bash
cd $ROOT/VAGEN-Lite/migration/env
bash install_compilers.sh      # gcc 12.4
bash install_render_env.sh     # 渲染服务；最后一步要显卡
bash install_verl_env.sh       # 训练和评测，约 20 GB
bash build_flash_attn.sh       # 要显卡，10–40 分钟
vim $ROOT/env.sh               # 填这台机器用哪几张卡
python3 -I -B ../check.py --root $ROOT --full   # 逐文件核对两份权重；思考版只核对已经下载的轮次
```

- **显卡：** 旧机器是 H800（80 GB）。编译参数默认给 H100 / H800；别的卡要改 `TORCH_CUDA_ARCH_LIST` 和 `FLASH_ATTN_CUDA_ARCHS`，两个脚本里有说明。
- **驱动低于 580：** 要先装 NVIDIA 的 `cuda-compat-13-0`（580.196.07），解开到 `$ROOT/q38/envs/cuda-compat/13-0`。
- **这四个安装脚本没有在新机器上跑过。** 它们是从旧环境的安装记录和版本清单整理出来的。

`check.py` 最后一行写 `the continuous-action RL can start` 才往下走。

## 5. 接着跑

```bash
L=$ROOT/VAGEN-Lite/migration/local; K=$ROOT/q38/tmp_tests/k_ca_run; R=$ROOT/q38/runs/q38-ca
# 先用假任务测一遍本机后端，约半分钟
(cd $ROOT/VAGEN-Lite-q38-ca && VAGEN_LITE_WORKTREE=$PWD PYTHONPATH=$PWD $ROOT/q38/envs/verl/bin/python -B $L/test_local_jobs.py)

bash $L/start_local.sh --check new rl_cad   # 只检查
bash $L/start_local.sh new rl_cad           # 1. 连续版 RL（优先）
bash $L/start_local.sh go $R/sft_cad        # 2. 补完连续版第 3 轮的 test、accept
bash $L/start_local.sh go $R/sft_cat        # 3. 补完思考版的验证集，自动挑轮次
bash $L/start_local.sh status               # 看队列；进度在各运行目录的 PROGRESS.md
```

- **几条可以一起起：** 任务按先后排队，前面的 8 卡任务拿到卡之前，后面的不会插队。
- **第 3 步要那 10 轮权重：** 缺权重时链会停下，并写出 `no epoch checkpoints` 或 `no model to evaluate`；放好后再跑一次同样的 `go` 就接着走。不影响第 1、2 步。
- **第一次更新之后核对：** `cd $ROOT/VAGEN-Lite-q38-ca && $ROOT/q38/envs/verl/bin/python -I -B $K/ca_started.py $R/rl_cad_s20261019/plan.json`。
- **只有 8 张卡：** 在 `env.sh` 里把 `VAGEN_LOCAL_RENDERER_CARD` 设成其中一张，渲染和训练共用它，显存可能不够；或者在另一台机器起渲染服务，把地址写进 `$R/rl_cad_s20261019/rl_run_q38cads0s1/renderer_external.json`：`{"endpoint": "http://主机:端口/render"}`。
- **内存：** 整机内存用到 1,600 GB 时守卫会停掉 RL，这是登记过的规则。内存更小的机器，先估一下够不够。
- **思考版 RL：** 第 3 步挑出轮次后，`$ROOT/q38/envs/verl/bin/python -I -B $K/mk_plans.py rl --start cat=<挑中的权重文件夹>` 生成计划，再 `start_local.sh new rl_cat`。

**拿不到 `checkpoint-459` 时，重训连续版 SFT**（旧机器上 8 卡约 6 小时，另加 10 轮验证集评测）：

1. 渲染示范画面：`cd $ROOT/VAGEN-Lite-q38-ca`，用渲染环境的 Python 调 `data_gen.interiorgs_v10.delta_demos.render(Path("$ROOT/q38/sft/ca_demos_20261228c"), "$ROOT/InteriorGS_ply", 进程数)`。
2. 把 `$R/sft_cad` 改名留着，跑 `bash $K/build_lf.sh cad $ROOT/q38/sft/ca_demos_20261228c`，再 `start_local.sh new sft_cad`。

重训出来的是另一份权重，要重新按登记挑轮次，并在 PREREG 里补一行说明。

## 6. 读数、近迁移、探针

- **读数：** `$K/ca_read.py`，用法在文件开头。`rl` 模式会自己检查 9 份评测齐没齐，不齐就拒绝打开。
- **近迁移：** 要另装 RoboCasa365 模拟器（素材 23 GB）和 starVLA。旧机器的安装脚本、版本清单和改动在 `sim/`，没有整理成一键安装。工具是 `$K/nt_weight.sh`；提交脚本 `nt_submit.py` 还是给 sco 用的，要改。
- **探针：** `$K/probe_make.sh` 生成计划，用 `VAGEN-Lite-q38mx` 那份代码，`start_local.sh new <计划文件>` 起。探针的题图是 InteriorGS 的渲染图，许可不允许公开，不在这里；旧服务器和用户电脑的 `VAGEN-Lite-migration-20261230/binaries/probe_images.tar` 各有一份。

## 7. 规矩

完整的在 `docs/任务书_连续坐标动作.md`。最要紧的：

- 每条 RL 只跑一次。被守卫停下或发散，先报用户，不重跑、不换种子。
- 判定只看第 150 次更新对起点 SFT：705 题里多对 22 题以上，且配对检验 p < 0.05，才算 RL 有用。
- 格式开关 `prompt_format_example` 在每一步都要带上。漏了，成功率会静默变成 0。
- 删东西、加种子、加奖励组、重交失败的任务、改停止条件或评测规则，都先问用户。
- 两份运行副本不要改代码；改了，链会拒绝启动。
- `$K/start.sh`、`status_ca.py`、`render_submit.py`、`nt_submit.py` 依赖 sco，在新机器上不能用。
