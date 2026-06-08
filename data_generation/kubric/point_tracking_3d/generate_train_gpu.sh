#!/usr/bin/env bash
# 在宿主机上批量跑 Kubric multi-view point tracking 数据生成。
#
# 代码从当前仓库挂载到容器中的 /workspace；
# 数据输出挂载到容器中的 /data/kubric-multiview。
#
# 用法:
#   ./data_generation/kubric/point_tracking_3d/generate_train_gpu.sh [SEED_START] [SEED_END] [N_CAMERAS]
# 默认: 只跑 seed=1, n_cameras=6
# 例:   ./data_generation/kubric/point_tracking_3d/generate_train_gpu.sh 1 100 6
#
# 可通过环境变量覆盖:
#   HOST_REPO_ROOT=/path/to/repo
#   HOST_OUTPUT_ROOT=/data1/cyq/kubric-mv-self/datasets/kubric-multiview
#   SPLIT=train
#   DOCKER_IMAGE=...

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

HOST_REPO_ROOT="${HOST_REPO_ROOT:-${REPO_ROOT}}"
HOST_OUTPUT_ROOT="${HOST_OUTPUT_ROOT:-/data1/cyq/kubric-mv-self/datasets/kubric-multiview}"
SPLIT="${SPLIT:-train}"
DOCKER_IMAGE="${DOCKER_IMAGE:-franorajic/nvidia-pytorch-blender-kubric:0.2}"
DOCKER_CMD="${DOCKER_CMD:-sudo docker}"
JOB_OUT_IN_CONTAINER="/data/kubric-multiview/${SPLIT}"
OBJECTS_SPLIT="${OBJECTS_SPLIT:-${SPLIT}}"
BACKGROUNDS_SPLIT="${BACKGROUNDS_SPLIT:-${SPLIT}}"

SEED_START="${1:-1}"
SEED_END="${2:-1}"
N_CAMERAS="${3:-6}"

echo "PWD: $(pwd)"
echo "STARTING AT $(date)"
echo "HOST_REPO_ROOT=${HOST_REPO_ROOT} -> /workspace"
echo "HOST_OUTPUT_ROOT=${HOST_OUTPUT_ROOT} -> /data/kubric-multiview"
echo "SEEDS ${SEED_START}-${SEED_END}  N_CAMERAS=${N_CAMERAS}  SPLIT=${SPLIT}"
echo "OBJECTS_SPLIT=${OBJECTS_SPLIT}  BACKGROUNDS_SPLIT=${BACKGROUNDS_SPLIT}"

mkdir -p "${HOST_OUTPUT_ROOT}/${SPLIT}"

for SEED in $(seq "${SEED_START}" "${SEED_END}"); do
  echo "--- seed=${SEED} ---"
  ${DOCKER_CMD} run --gpus all --rm \
    -v "${HOST_REPO_ROOT}:/workspace" \
    -v "${HOST_OUTPUT_ROOT}:/data/kubric-multiview" \
    -w /workspace \
    "${DOCKER_IMAGE}" \
    bash -lc "export PYTHONPATH=\"/workspace:\${PYTHONPATH}\" && \
      python data_generation/kubric/point_tracking_3d/worker.py \
        --kubasic_assets /workspace/assets/KuBasic/KuBasic.json \
        --gso_assets /workspace/assets/GSO/GSO.json \
        --hdri_assets /workspace/assets/HDRI_haven/HDRI_haven.json \
        --objects_split ${OBJECTS_SPLIT} \
        --backgrounds_split ${BACKGROUNDS_SPLIT} \
        --job-dir ${JOB_OUT_IN_CONTAINER}/${SEED} \
        --seed ${SEED} \
        --n_cameras ${N_CAMERAS}"
done

echo "FINISHED at $(date)"
