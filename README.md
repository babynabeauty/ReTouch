# ReTouch

🎉 **ReTouch was accepted to AAAI 2027!**

[ReTouch: Empowering Contact-Rich Dexterous Manipulation with Online-Refined Tactile Prediction](https://arxiv.org/abs/2608.01824)
uses real-time tactile feedback to update predictions of future contact and refine the remaining actions during
dexterous manipulation.

This repository contains the training code for the main XHand experiment.
We will publicly release the trained ReTouch checkpoints and the full XHT-Dataset, which contains 900 real-world
demonstrations across seven tasks.

## Release checklist

- [x] Release the training code
- [ ] Release the trained ReTouch checkpoints
- [ ] Release the full XHT-Dataset

## Overview

![ReTouch overview showing tactile patch encoding, recovery from slip, and the seven XHT-Dataset tasks](figures/intro.png)

## Framework

![ReTouch architecture showing the Tactile-Patch Encoder, the Hindsight and Foresight Action Experts, and online refinement of tactile predictions and actions](figures/framework.png)

## Main experiment

```text
XHand demonstrations
  -> xhand_patch_force_three_head_encoder_pretrain        20k steps, batch 32
  -> pi0_xhand_dual_patch_pretrained_f4_h16_async_freeze  5k steps, batch 8
  -> pi0_xhand_dual_patch_pretrained_f4_h16_async         75k steps, batch 8
```

Stage 1 pretrains the patch-informed tactile encoder with the balanced three-head objective: patch load
distribution, per-patch 3D force, and patch contact state. Stage 2A initializes pi0 and both tactile branches
with the pretrained encoder and freezes the tactile encoder. Stage 2B loads the Stage 2A parameters and trains
the full policy end-to-end.

The two policy runs form one logical 80k-step learning-rate schedule. Stage 2B starts the schedule at global
policy step 5k and therefore does not repeat warmup; its optimizer state is newly initialized because it is a
separate training run. Every stage uses a 1k-step warmup followed by cosine decay from `2.5e-5` to `2.5e-6`.
Asynchronous refinement samples offsets from `{4, 8, 12}` and supervises only the unexecuted action suffix.

The only custom configurations are:

- `xhand_patch_force_three_head_encoder_pretrain`
- `pi0_xhand_dual_patch_pretrained_f4_h16_async_freeze`
- `pi0_xhand_dual_patch_pretrained_f4_h16_async`

`pi0_libero` is retained solely as the original openpi reference configuration.

## Environment

The locked environment targets NVIDIA GPUs on Linux. The reference container uses:

- Ubuntu 22.04
- CUDA 12.4.1 with cuDNN
- Python 3.11 (Python 3.12 is also accepted by the package metadata)
- JAX 0.5.3 with CUDA 12 support
- PyTorch 2.7.1
- `uv` for dependency resolution and installation

The default pipeline exposes eight GPUs. Stage 1 uses data parallelism with FSDP size 1; the policy stages use
FSDP size 4. Consequently, the number of visible GPUs must be divisible by four for the unmodified pipeline.
Four or eight visible GPUs are topology-compatible, subject to available VRAM. Exact GPU model, VRAM, CPU, and
RAM requirements depend on the local dataset and are not encoded in this release.

### Option A: host installation

Install a CUDA-12-compatible NVIDIA driver, Python 3.11, and `uv`. From the repository root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen --no-dev --python 3.11
```

This creates `.venv/` locally; no environment is bundled in the submitted archive. Verify that both frameworks
can see the GPUs:

```bash
.venv/bin/python -c "import jax, torch; print(jax.devices()); print(torch.cuda.is_available())"
```

The first run may require network access to obtain the PaliGemma tokenizer. It is cached under
`~/.cache/openpi` by default; set `OPENPI_DATA_HOME` to use another cache location. The dataset and model
checkpoints are not downloaded automatically.

### Option B: Docker

The included `Dockerfile` reproduces the Linux/CUDA/Python base environment:

```bash
docker build -t retouch-training .
docker run --rm -it --gpus all \
  -v "$PWD/data:/workspace/reTouch/data:ro" \
  -v "$PWD/assets:/workspace/reTouch/assets" \
  -v "$PWD/checkpoints:/workspace/reTouch/checkpoints" \
  -v "$PWD/logs:/workspace/reTouch/logs" \
  retouch-training
```

The NVIDIA Container Toolkit is required on the host. `assets`, `checkpoints`, and `logs` are mounted read-write
because normalization statistics and training outputs are written there.

## Required inputs

Before training, arrange the dataset, normalization statistics, and π₀ base checkpoint as follows:

```text
data/
  xhand_main/
    meta/info.json
    data/...
assets/
  retouch_main/
    xhand_main/
      norm_stats.json
checkpoints/
  pi0_base/
    params/
```

`xhand_main` is a placeholder name and may be replaced by a local LeRobot-compatible dataset path. The asset ID
must match the dataset name unless `DATA_ASSET_ID` is set explicitly.
To reproduce the paper's split, use only the 800 training trajectories for normalization statistics, encoder
pretraining, and policy training. The other 100 trajectories form the held-out offline test set.

## Normalization statistics

Compute normalization statistics before launching the pipeline:

```bash
uv run --no-sync scripts/compute_norm_stats.py \
  --config-name pi0_xhand_dual_patch_pretrained_f4_h16_async \
  --repo-id data/xhand_main \
  --asset-id xhand_main \
  --assets-dir assets/retouch_main
```

The expected result is `assets/retouch_main/xhand_main/norm_stats.json`.

## Training

Run all three stages with the paper-aligned defaults:

```bash
bash scripts/run_patch_encoder_pretrain_pipeline.sh data/xhand_main
```

On a four-GPU machine, select the visible devices explicitly:

```bash
GPUS=0,1,2,3 bash scripts/run_patch_encoder_pretrain_pipeline.sh data/xhand_main
```

The pipeline disables W&B logging, uses random seed `42`, and writes logs and checkpoints under `logs/` and
`checkpoints/`. Important overrides are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PYTHON` | `.venv/bin/python` | Python executable used for training |
| `GPUS` | `0,1,2,3,4,5,6,7` | Values passed to `CUDA_VISIBLE_DEVICES` |
| `BASE_PARAMS` | `checkpoints/pi0_base/params` | Base pi0 parameter directory |
| `ASSET_DIR` | `assets/retouch_main` | Normalization-statistics root |
| `DATA_ASSET_ID` | dataset basename | Normalization-statistics asset ID |
| `STAGE1_BATCH_SIZE` | `32` | Encoder-pretraining global batch size |
| `STAGE2_BATCH_SIZE` | `8` | Policy global batch size |
| `NUM_WORKERS` | `2` | Data-loader workers |
| `RUN_TAG` | generated timestamp | Experiment/checkpoint suffix |
| `RESUME` | `0` | Set to `1` to resume an interrupted run |
| `ALLOW_OVERWRITE` | `0` | Set to `1` to replace an existing run |

`RESUME=1` and `ALLOW_OVERWRITE=1` are mutually exclusive. To resume, reuse the original `RUN_TAG`:

```bash
RUN_TAG=<existing-run-tag> RESUME=1 \
  bash scripts/run_patch_encoder_pretrain_pipeline.sh data/xhand_main
```

Expected checkpoint flow:

```text
Stage 1 checkpoint
  -> Stage 2A loads pi0 base parameters and the pretrained tactile encoder
Stage 2A checkpoint
  -> Stage 2B loads policy parameters and initializes a new optimizer state
Stage 2B checkpoint
  -> final end-to-end policy
```

## License

Apache 2.0; see `LICENSE`. The retained vision-language, training, and checkpoint components derive from
[Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi).
