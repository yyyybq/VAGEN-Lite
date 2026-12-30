# RoboCasa365 server setup

Isolated install at `/mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365`.
Upstream source is in `robocasa/`; the virtual environment is `.venv/`;
datasets go in `datasets/` unless `ROBOCASA_DATASET_BASE_PATH` is set.

## Current status

Working:

- Python 3.13.14 venv with RoboCasa's pinned numeric stack (`numpy==2.2.5`,
  `numba==0.61.2`, `scipy==1.15.3`, `mujoco==3.3.1`).
- `mink==0.0.5` installed `--no-deps` to bypass its stale `numpy<2` marker.
- Editable `robocasa==1.0.1` plus `robosuite==1.5.2`.
- `python smoke_test.py`: MuJoCo step and task registry (65 atomic / 252
  composite) succeed.

Installed kitchen assets: `tex`, `objs_lw`, `fixtures_lw`, `objs_objaverse`,
`tex_generative`. `objs_aigen` is a resumable Box zip (~5.5 GB).

### Offscreen rendering

The node has a real `libEGL_nvidia.so.595.71.05` but no system `libEGL.so.1`.
A user-local GLVND copy lives in `.gl/`. `env.sh` sets `LD_LIBRARY_PATH` and
`MUJOCO_GL=egl`. Verified:

- MuJoCo `Renderer` 64x64
- Kitchen gym `enable_render=True` produced a 256x256
  `video.robot0_agentview_left` frame (mean 105)

```bash
source /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/env.sh
python /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/render_smoke.py
python /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/eval_offscreen.py \
  --task PickPlaceCounterToCabinet --split target --rollouts 1 --steps 20
```

`enable_render=False` still builds a physics-only env with black image
placeholders (`headless_gym_smoke.py`).

### Datasets

410 Box tars (50 target + 360 pretrain, including MimicGen). The curl-resume
downloader is `download_datasets_curl.py`. It skips extracted dirs and continues
past a single failed tar.

```bash
bash download_robocasa365.sh --datasets target
bash download_robocasa365.sh --datasets pretrain
python dataset_status.py
```

Human-only and MimicGen-only subsets:

```bash
bash download_robocasa365.sh --datasets target-human
bash download_robocasa365.sh --datasets pretrain-human
bash download_robocasa365.sh --datasets pretrain-mimicgen
```

### Policy eval stack

Kitchen `.venv` has CPU `torch==2.9.1+cpu` and `lerobot==0.3.3` (no
`pynput`/`evdev`; CUDA torch stays in isolated policy venvs).
`policies/{diffusion_policy,openpi,Isaac-GR00T}` are cloned. Do not
`pip install -e` those extras into `.venv`.

```bash
bash setup_eval_stack.sh
python lerobot_dataset_smoke.py
bash setup_policy_venv.sh diffusion_policy
bash setup_policy_venv.sh openpi
bash setup_policy_venv.sh Isaac-GR00T

# Environment-level offscreen eval (random actions, no checkpoint)
bash run_policy_eval.sh env --task PickPlaceCounterToCabinet --split target

# Official policy evals after a checkpoint exists
bash run_policy_eval.sh diffusion --checkpoint <ckpt> --task_set atomic --split target
bash run_policy_eval.sh openpi-serve --port=8000 policy:checkpoint \
  --policy.config=<dataset-soup> --policy.dir=<ckpt>
bash run_policy_eval.sh openpi-eval --args.port 8000 --args.task_set atomic \
  --args.split target --args.log_dir <ckpt>
bash run_policy_eval.sh groot --model_path <ckpt> --task_set atomic --split target
```

## Setup and smoke test

```bash
bash /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/setup_robocasa365.sh
source /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/env.sh
python /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/smoke_test.py
```

This server has no default `python` command. The setup script uses the first
available Python 3.11/3.13 interpreter and keeps packages local to this
directory. `pynput/evdev` is omitted because this is a headless evaluation
server and the kernel headers needed to build `evdev` are unavailable.

## Assets and datasets

Official asset zips are about 10 GB total. Box HEAD requests 404 here, but
ranged GET works. Approximate zip sizes:

- `tex`: 543 MB
- `fixtures_lw`: 530 MB
- `objs_lw`: 792 MB
- `objs_objaverse`: 2.16 GB
- `objs_aigen`: 5.77 GB

A kitchen env needs at least `tex` + `objs_lw` (+ fixture/object packs for
the task). Download examples:

```bash
bash /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/download_robocasa365.sh --assets tex
bash /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/download_robocasa365.sh --assets objs_lw
bash /mnt/umm/users/yinbaiqiao/probe_spatial/robocasa365/download_robocasa365.sh --assets all
```

The downloader skips dataset directories that already exist. A single target
sample is hundreds of MB; the full distribution is much larger.

## Evaluation entry points

After assets are installed, create target environments with `split="target"`.
Policy-specific benchmark commands live under `robocasa/docs/benchmarking/`
(Diffusion Policy, pi, and GR00T) and are wrapped by `run_policy_eval.sh`.
