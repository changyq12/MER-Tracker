# Kubric Data Generation

This document describes the full Kubric-based dataset generation pipeline used in this repository.

The intended workflow is:

1. Set up the Kubric generation environment with Docker.
2. Use this repository's generation wrapper to launch the container and generate 6-view Kubric scenes.
3. Convert `view_4` and `view_5` into DVS event data and save the results back into each scene directory.

Important:

- This directory is only for generating the Kubric dataset and its DVS annotations.

## Upstream Reference

The Kubric scene-generation code in this repository is based on the multi-view point-tracking branch of ETH Zurich VLG's Kubric repository:

- Kubric repository:
  https://github.com/ethz-vlg/kubric/tree/multiview-point-tracking
- Upstream worker reference:
  https://github.com/ethz-vlg/kubric/blob/multiview-point-tracking/challenges/point_tracking_3d/worker.py

For environment setup and Docker usage, follow the installation approach from the Kubric repository and then use the local wrapper script in this repository to run generation.

## Directory Layout

```text
data_generation/kubric/
  README.md
  point_tracking_3d/
    generate_train_gpu.sh
    worker.py
  dvs/
    process_dataset.sh
    process_dataset_test.sh
    v2e_batch_one.py
```

## Target Camera Layout

The current MER-Tracker dataset convention is:

- `6` views per scene
- `view_0`, `view_1`, `view_2`, `view_3` are RGB
- `view_4`, `view_5` are the views later converted into DVS event streams

The Kubric stage itself still generates normal rendered image sequences for all 6 views.
The DVS stage then converts `view_4` and `view_5` from RGB frame sequences into event data.

## Stage 1: Set Up Kubric With Docker

Use the Docker-based setup from the upstream Kubric repository:

```bash
git clone https://github.com/ethz-vlg/kubric.git
cd kubric
git checkout multiview-point-tracking
docker pull kubricdockerhub/kubruntu
```

In this repository, the actual data generation is launched by:

- [generate_train_gpu.sh](point_tracking_3d/generate_train_gpu.sh)

This script runs Docker directly and mounts:

- the current repository to `/workspace`
- the output dataset root to `/data/kubric-multiview`

So after Docker is available and the image exists locally, you do not need to run the upstream worker manually.

## Stage 2: Generate 6-View Kubric Scenes

Main files:

- [generate_train_gpu.sh](point_tracking_3d/generate_train_gpu.sh)
- [worker.py](point_tracking_3d/worker.py)

The wrapper command:

```bash
bash data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 100 6
```

means:

- generate scene seeds `1` through `100`
- generate `6` cameras per scene
- use `train` split by default

Generate the training split:

```bash
cd /your_home/mer-tracker

bash data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 100 6
```

Generate the test split:

```bash
cd /your_home/mer-tracker

SPLIT=test bash data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 30 6
```

### Important Environment Variables

```bash
HOST_REPO_ROOT=/your_home/mer-tracker
HOST_OUTPUT_ROOT=/your_data_root/kubric-multiview
SPLIT=train
DOCKER_IMAGE=franorajic/nvidia-pytorch-blender-kubric:0.2
DOCKER_CMD="sudo docker"
OBJECTS_SPLIT=train
BACKGROUNDS_SPLIT=train
```

### Default Output Root

```bash
/your_data_root/kubric-multiview
```

Expected structure after Kubric generation:

```text
/your_data_root/kubric-multiview/
  train/
    1/
      cameras.npz
      tracked_objects.json
      tracks_3d.npz
      tracks_segmentation_ids.npz
      view_0/
      view_1/
      view_2/
      view_3/
      view_4/
      view_5/
  test/
    1/
      ...
```

Each `view_*` directory contains the rendered frame sequence and related annotations produced by Kubric, such as:

- `rgba_*.png`
- `depth_*.tiff`
- `segmentation_*.png`
- `metadata.json`
- `object_id_to_segmentation_id.json`
- `tracks_2d.npz`

## Stage 3: Convert View 4 and View 5 Into DVS Data

After the 6-view Kubric scenes are generated, run the DVS conversion scripts in:

- [process_dataset.sh](dvs/process_dataset.sh)
- [process_dataset_test.sh](dvs/process_dataset_test.sh)
- [v2e_batch_one.py](dvs/v2e_batch_one.py)

These scripts are intended to convert only:

- `view_4`
- `view_5`

for each scene.

Generate DVS for the training split:

```bash
cd /your_home/mer-tracker

SCENE_START=1 SCENE_END=100 \
bash data_generation/kubric/dvs/process_dataset.sh
```

Generate DVS for the test split:

```bash
cd /your_home/mer-tracker

SCENE_START=1 SCENE_END=20 \
bash data_generation/kubric/dvs/process_dataset_test.sh
```

### DVS Prerequisites

The DVS conversion scripts expect:

- a Conda environment named `v2e`
- a local `v2e.py`
- `SuperSloMo39.ckpt`

For setting up the `v2e` Conda environment, refer to the official repository:

- https://github.com/SensorsINI/v2e

Default paths used by the scripts:

```bash
V2E_PY=/your_home/v2e/v2e.py
SLOMO_CKPT=/your_home/v2e/input/SuperSloMo39.ckpt
```

### Single-View Manual Conversion

```bash
cd /your_home/mer-tracker

conda activate v2e

python data_generation/kubric/dvs/v2e_batch_one.py \
  --view_dir /your_data_root/kubric-multiview/train/1/view_4 \
  --v2e_py /your_home/v2e/v2e.py \
  --fps 24 \
  --pos 0.20 \
  --neg 0.20 \
  --refractory 0.001 \
  --timestamp_resolution 0.003 \
  --slomo_ckpt /your_home/v2e/input/SuperSloMo39.ckpt \
  --overwrite
```

### DVS Outputs

After conversion, `view_4` and `view_5` will additionally contain:

- `events.txt`
- `events.npz`
- `event.npz`
- `v2e.log`

The canonical event file consumed by the current loader is:

```bash
events.npz
```

## Recommended End-to-End Commands

Training split:

```bash
cd /your_home/mer-tracker

bash data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 100 6

SCENE_START=1 SCENE_END=100 \
bash data_generation/kubric/dvs/process_dataset.sh
```

Test split:

```bash
cd /your_home/mer-tracker

SPLIT=test bash data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 20 6

SCENE_START=1 SCENE_END=20 \
bash data_generation/kubric/dvs/process_dataset_test.sh
```
