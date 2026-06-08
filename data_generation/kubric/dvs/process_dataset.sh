#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 激活conda环境
echo "▶ 激活conda环境: v2e"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || {
    echo "❌ 无法找到conda，请确保conda已安装并配置"
    exit 1
}
conda activate v2e
if [[ "$CONDA_DEFAULT_ENV" != "v2e" ]]; then
    echo "❌ 无法激活v2e环境，请确保环境存在"
    exit 1
fi
echo "✅ 已激活conda环境: $CONDA_DEFAULT_ENV"

# 默认路径统一使用当前仓库中的脚本，以及 /data1/cyq 下的数据和模型文件。
DATASET_ROOT="${DATASET_ROOT:-/data1/cyq/kubric-mv-self/datasets/kubric-multiview/train}"
BATCH_PY="${BATCH_PY:-${SCRIPT_DIR}/v2e_batch_one.py}"
V2E_PY="${V2E_PY:-/data1/cyq/v2e/v2e.py}"
SLOMO_CKPT="${SLOMO_CKPT:-/data1/cyq/v2e/input/SuperSloMo39.ckpt}"

# 运行参数（可按需调整）
PYTHON_BIN="${PYTHON_BIN:-python3}"
FPS="${FPS:-24}"
POS_THRES="${POS_THRES:-0.20}"
NEG_THRES="${NEG_THRES:-0.20}"
REFRACTORY="${REFRACTORY:-0.001}"          # 秒（1ms）
TS_RES="${TS_RES:-0.003}"                   # 时间分辨率（秒）；越小越细（更慢）
OVERWRITE="${OVERWRITE:-1}"                 # 1=覆盖已有 dvs.aedat；0=跳过

# 彻底 headless（防 GUI/显示相关报错）
unset DISPLAY
export MPLBACKEND=Agg

# 基础校验
[[ -d "$DATASET_ROOT" ]] || { echo "❌ DATASET_ROOT 不存在：$DATASET_ROOT"; exit 1; }
[[ -f "$BATCH_PY"    ]] || { echo "❌ BATCH_PY 不存在：$BATCH_PY"; exit 1; }
[[ -f "$V2E_PY"      ]] || { echo "❌ V2E_PY 不存在：$V2E_PY"; exit 1; }
[[ -f "$SLOMO_CKPT"  ]] || { echo "❌ SLOMO_CKPT 不存在：$SLOMO_CKPT"; exit 1; }

echo "▶ 开始批处理：DATASET_ROOT=$DATASET_ROOT"
processed=0
skipped=0
SCENE_START="${SCENE_START:-1}"
SCENE_END="${SCENE_END:-100}"
VIEW_START="${VIEW_START:-4}"
VIEW_END="${VIEW_END:-5}"

for scene_id in $(seq "${SCENE_START}" "${SCENE_END}"); do
  for view_id in $(seq "${VIEW_START}" "${VIEW_END}"); do
    VIEW_DIR="${DATASET_ROOT}/${scene_id}/view_${view_id}"
    if [[ ! -d "$VIEW_DIR" ]]; then
      echo "⚠️  跳过：目录不存在 $VIEW_DIR"
      ((skipped++)) || true
      continue
    fi

    echo "——— 场景 ${scene_id} · 视角 view_${view_id} ———"
    LOG_FILE="${VIEW_DIR}/v2e.log"

    # 组装命令
    cmd=( "$PYTHON_BIN" "$BATCH_PY"
      --view_dir "$VIEW_DIR"
      --v2e_py "$V2E_PY"
      --fps "$FPS"
      --pos "$POS_THRES"
      --neg "$NEG_THRES"
      --refractory "$REFRACTORY"
      --timestamp_resolution "$TS_RES"
      --slomo_ckpt "$SLOMO_CKPT"
    )
    if [[ "$OVERWRITE" == "1" ]]; then
      cmd+=( --overwrite )
    fi

    echo "cmd: ${cmd[*]}"
    # 记录日志到各自 view 目录
    if "${cmd[@]}" 2>&1 | tee -a "$LOG_FILE"; then
      ((processed++)) || true
    else
      echo "❌ 处理失败：$VIEW_DIR （详见 $LOG_FILE）"
    fi
  done
done

echo "✅ 完成：成功 $processed 个；跳过/不存在 $skipped 个。"
