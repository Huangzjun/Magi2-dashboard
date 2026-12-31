#!/usr/bin/env bash
# Reusable one-command MAGI-2 LightX2V batch evaluation & comparison runner.
#
# Reuses the optimized LightX2V stack (`LightX2V-magi2-s19`, container
# `lightx2v-magi2`) and supports zero-copy overlay merging of Route B Student
# LoRA checkpoints (`student_lora_stepXXXXX.safetensors`) before 8-NPU inference.
#
# Examples:
#   # 1. Run 16-step Teacher baseline on all 12 benchmark prompts (BF16 lossless):
#   bash pipeline/run_compare.sh \
#     --run-id teacher_16s_bf16 \
#     --label "Teacher 16-step (BF16)" \
#     --role teacher --mode bf16 --steps 16 --seconds 5
#
#   # 2. Run 8-step Distilled Student checkpoint (auto zero-copy LoRA merge!):
#   bash pipeline/run_compare.sh \
#     --run-id student_step0500_8s_bf16 \
#     --label "Student Step 500 (8-step BF16)" \
#     --role student --mode bf16 --steps 8 --seconds 5 \
#     --checkpoint-step 500 \
#     --lora-path ../magi2_distill/run_b1_8npu_w8a16/student_lora_step00500.safetensors \
#     --ref-run teacher_16s_bf16
#
#   # 3. Quick 3-prompt smoke check with online MXFP8 + RainFusion:
#   bash pipeline/run_compare.sh \
#     --run-id smoke_mxfp8 \
#     --mode mxfp8 --steps 8 --seconds 5 \
#     --prompt-ids P01_lipsync_cafe,P06_wok_flames_kitchen,P10_chinese_peking_opera

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONTAINER="${LIGHTX2V_CONTAINER:-zijun-lightx2v}"
VLLM_CONTAINER="${VLLM_CONTAINER:-zijun-magi2-omni}"
METRICS_CONTAINER="${METRICS_CONTAINER:-zijun-magi2-omni}"
SRC_DIR="${LIGHTX2V_SRC_DIR:-/workspace/src/LightX2V-magi2-s19}"
VLLM_SRC_DIR="${VLLM_SRC_DIR:-}"
BASE_MODEL="${BASE_MODEL:-/mnt/share/weight/MAGI-2}"
MERGE_CACHE_ROOT="${MERGE_CACHE_ROOT:-/mnt/share/h00944024/magi2_eval_dashboard/merged_cache}"
PROMPTS_JSON="${PROMPTS_JSON:-${REPO_DIR}/prompts/benchmark_12_magi2.json}"
TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-${REPO_DIR}/text_cache_12_magi2}"
MASTER_PORT="${MASTER_PORT:-29820}"
NPROC="${NPROC:-8}"
VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-}"
ENGINE="${ENGINE:-auto}"
MOE_CHUNK_ROWS="${MOE_CHUNK_ROWS:-32768}"
DLO_RESIDENT_LAYERS="${DLO_RESIDENT_LAYERS:-5}"
DLO_CACHE_GIB="${DLO_CACHE_GIB:-16}"
PIN_CPU_MEMORY="${PIN_CPU_MEMORY:-1}"
MAGI2_MHC_FUSION="${MAGI2_MHC_FUSION:-0}"
DISABLE_MC2="${DISABLE_MC2:-1}"

RUN_ID=""
LABEL=""
ROLE="candidate"
MODE="bf16"
STEPS="16"
SECONDS_LEN="5.0"
VIDEO_SHIFT="7.0"
AUDIO_SHIFT="3.0"
RESOLUTION="720p"
LORA_PATH=""
CHECKPOINT_STEP=""
REF_RUN=""
PROMPT_IDS=""
NOTES=""
SKIP_EXISTING="1"
MAKE_WEB_MP4="1"
SKIP_DASHBOARD="0"
FORCE="0"
DRY_RUN="0"

usage() {
  sed -n '2,28p' "$0"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --role) ROLE="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seconds) SECONDS_LEN="$2"; shift 2 ;;
    --video-shift) VIDEO_SHIFT="$2"; shift 2 ;;
    --audio-shift) AUDIO_SHIFT="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --lora-path) LORA_PATH="$2"; shift 2 ;;
    --checkpoint-step) CHECKPOINT_STEP="$2"; shift 2 ;;
    --ref-run) REF_RUN="$2"; shift 2 ;;
    --prompt-ids) PROMPT_IDS="$2"; shift 2 ;;
    --notes) NOTES="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --devices) VISIBLE_DEVICES="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --moe-chunk-rows) MOE_CHUNK_ROWS="$2"; shift 2 ;;
    --no-skip-existing) SKIP_EXISTING="0"; shift ;;
    --no-web-mp4) MAKE_WEB_MP4="0"; shift ;;
    --skip-dashboard) SKIP_DASHBOARD="1"; shift ;;
    --force) FORCE="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

if [[ -z "${RUN_ID}" ]]; then
  echo "ERROR: --run-id is required." >&2
  usage
fi

case "${MODE}" in
  bf16)
    if [[ "${NPROC}" == "4" ]]; then
      CONFIG_JSON="${REPO_DIR}/configs/lightx2v_bf16_fast_4npu.json"
    else
      CONFIG_JSON="${REPO_DIR}/configs/lightx2v_bf16_fast.json"
    fi
    ;;
  mxfp8) CONFIG_JSON="${REPO_DIR}/configs/lightx2v_mxfp8_online.json" ;;
  mixed) CONFIG_JSON="${REPO_DIR}/configs/lightx2v_mixed_online.json" ;;
  *) echo "ERROR: --mode must be one of bf16 | mxfp8 | mixed (got ${MODE})" >&2; exit 1 ;;
esac

LABEL="${LABEL:-${RUN_ID} (${STEPS}-step ${MODE})}"
OUT_DIR="${REPO_DIR}/runs/${RUN_ID}"
mkdir -p "${OUT_DIR}"

if [[ "${ENGINE}" == "auto" ]]; then
  if [[ "${NPROC}" == "4" ]]; then
    ENGINE="vllm_omni"
  else
    ENGINE="lightx2v"
  fi
fi
if [[ "${ENGINE}" == "vllm_omni" ]]; then
  CONTAINER="${VLLM_CONTAINER}"
fi

# Detect whether we are already inside the container or on the host.
IN_CONTAINER="0"
if [[ -f /.dockerenv ]] || [[ -d "${SRC_DIR}" ]]; then
  IN_CONTAINER="1"
fi

run_in_env() {
  if [[ "${IN_CONTAINER}" == "1" ]]; then
    bash -lc "$1"
  else
    docker exec -i "${CONTAINER}" bash -lc "$1"
  fi
}

# Safety check: do not collide with an active 8-NPU training job unless --force.
if [[ "${FORCE}" != "1" && "${DRY_RUN}" != "1" ]]; then
  if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info 2>/dev/null | grep -qiE "train_magi2|python.*distill"; then
      echo "ERROR: Detected active NPU training process! Aborting to avoid OOM/collision. Pass --force to override." >&2
      exit 2
    fi
  fi
fi

MODEL_PATH="${BASE_MODEL}"
if [[ -n "${LORA_PATH}" ]]; then
  MERGED_DIR="${MERGE_CACHE_ROOT}/${RUN_ID}"
  if [[ -f "${MERGED_DIR}/base/model.safetensors.index.json" && "${DRY_RUN}" != "1" ]]; then
    echo "[run_compare] Reusing existing merged overlay checkpoint: ${MERGED_DIR}"
    MODEL_PATH="${MERGED_DIR}"
  else
    echo "[run_compare] Zero-copy overlay merge: ${LORA_PATH} -> ${MERGED_DIR}"
    MERGE_CMD="python3 '${REPO_DIR}/pipeline/merge_lora_checkpoint.py' \
      --base-model '${BASE_MODEL}' \
      --lora-path '${LORA_PATH}' \
      --output-dir '${MERGED_DIR}'"
    if [[ "${DRY_RUN}" == "1" ]]; then
      MERGE_CMD="${MERGE_CMD} --dry-run"
      echo "[dry-run] ${MERGE_CMD}"
      run_in_env "${MERGE_CMD}"
    else
      run_in_env "${MERGE_CMD}"
      MODEL_PATH="${MERGED_DIR}"
    fi
  fi
fi

EXTRA_ARGS=""
if [[ -n "${CHECKPOINT_STEP}" ]]; then EXTRA_ARGS+=" --checkpoint-step ${CHECKPOINT_STEP}"; fi
if [[ -n "${PROMPT_IDS}" ]]; then EXTRA_ARGS+=" --prompt-ids '${PROMPT_IDS}'"; fi
if [[ -n "${NOTES}" ]]; then EXTRA_ARGS+=" --notes '${NOTES}'"; fi
if [[ "${SKIP_EXISTING}" == "1" ]]; then EXTRA_ARGS+=" --skip-existing"; fi

if [[ "${ENGINE}" == "vllm_omni" ]]; then
  VLLM_PIN_ARG=""
  if [[ "${PIN_CPU_MEMORY}" == "1" ]]; then
    VLLM_PIN_ARG="--pin-cpu-memory"
  fi
  VLLM_MC2_ARG=""
  if [[ "${DISABLE_MC2}" == "1" ]]; then
    VLLM_MC2_ARG="--disable-mc2"
  fi
  INFER_CMD="set -euo pipefail
MINDIESD_OPS=/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd/ops/vendors
if [ -d \"\${MINDIESD_OPS}/aie_ascendc\" ]; then
  export ASCEND_CUSTOM_OPP_PATH=\"\${MINDIESD_OPS}/customize_transformer:\${MINDIESD_OPS}/aie_ascendc:\${MINDIESD_OPS}/customize:\${ASCEND_CUSTOM_OPP_PATH:-}\"
  export LD_LIBRARY_PATH=\"\${MINDIESD_OPS}/customize_transformer/op_api/lib:\${MINDIESD_OPS}/aie_ascendc/op_api/lib:\${LD_LIBRARY_PATH:-}\"
fi
if [ -n '${VLLM_SRC_DIR}' ]; then
  export PYTHONPATH='${VLLM_SRC_DIR}':\"\${PYTHONPATH:-}\"
fi
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export VLLM_TARGET_DEVICE=npu
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export HCCL_ALGO='allgather:mesh'
export GLOO_SOCKET_IFNAME=lo
export MAGI2_MHC_FUSION='${MAGI2_MHC_FUSION}'
export MAGI2_BASE_MHC_FUSION='${MAGI2_MHC_FUSION}'
if [ -n '${VISIBLE_DEVICES}' ]; then
  export ASCEND_RT_VISIBLE_DEVICES='${VISIBLE_DEVICES}'
fi
cd '${OUT_DIR}'
NUMA_PREFIX=''
if command -v numactl >/dev/null 2>&1; then
  NUMA_PREFIX='numactl --interleave=all'
fi
\${NUMA_PREFIX} torchrun --nproc_per_node='${NPROC}' --master_port='${MASTER_PORT}' \
  '${REPO_DIR}/pipeline/batch_infer_vllm_omni.py' \
  --model-path '${MODEL_PATH}' \
  --prompts-json '${PROMPTS_JSON}' \
  --text-cache-dir '${TEXT_CACHE_DIR}' \
  --output-dir '${OUT_DIR}' \
  --run-id '${RUN_ID}' \
  --label '${LABEL}' \
  --role '${ROLE}' \
  --mode '${MODE}' \
  --infer-steps '${STEPS}' \
  --seconds '${SECONDS_LEN}' \
  --video-shift '${VIDEO_SHIFT}' \
  --audio-shift '${AUDIO_SHIFT}' \
  --moe-chunk-rows '${MOE_CHUNK_ROWS}' \
  --dlo-resident-layers '${DLO_RESIDENT_LAYERS}' \
  --dlo-cache-gib '${DLO_CACHE_GIB}' \
  ${VLLM_PIN_ARG} \
  ${VLLM_MC2_ARG} \
  ${EXTRA_ARGS}"
else
  INFER_CMD="set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [ -d /usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd_s13_backup_20261227/ops/vendors/aie_ascendc ]; then
  export ASCEND_CUSTOM_OPP_PATH=\"/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd/ops/vendors/aie_ascendc:/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd_s13_backup_20261227/ops/vendors/aie_ascendc:\${ASCEND_CUSTOM_OPP_PATH:-}\"
  export LD_LIBRARY_PATH=\"/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd/ops/vendors/aie_ascendc/op_api/lib:/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd_s13_backup_20261227/ops/vendors/aie_ascendc/op_api/lib:\${LD_LIBRARY_PATH:-}\"
fi
export PYTHONPATH='${SRC_DIR}':\"\${PYTHONPATH:-}\"
export PYTHONDONTWRITEBYTECODE=1
export PLATFORM=ascend_npu
export DTYPE=BF16
if [ -n '${VISIBLE_DEVICES}' ]; then
  export ASCEND_RT_VISIBLE_DEVICES='${VISIBLE_DEVICES}'
fi
export OMP_NUM_THREADS=\${MAGI2_OMP_NUM_THREADS:-32}
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=14400
export HCCL_NPU_SOCKET_PORT_RANGE=\${HCCL_NPU_SOCKET_PORT_RANGE:-auto}
cd '${OUT_DIR}'
NUMA_PREFIX=''
if command -v numactl >/dev/null 2>&1; then
  NUMA_PREFIX='numactl --interleave=all'
fi
\${NUMA_PREFIX} torchrun --nproc_per_node='${NPROC}' --master_port='${MASTER_PORT}' \
  '${REPO_DIR}/pipeline/batch_infer_lightx2v.py' \
  --model-path '${MODEL_PATH}' \
  --config-json '${CONFIG_JSON}' \
  --prompts-json '${PROMPTS_JSON}' \
  --output-dir '${OUT_DIR}' \
  --run-id '${RUN_ID}' \
  --label '${LABEL}' \
  --role '${ROLE}' \
  --mode '${MODE}' \
  --infer-steps '${STEPS}' \
  --seconds '${SECONDS_LEN}' \
  --resolution '${RESOLUTION}' \
  --video-shift '${VIDEO_SHIFT}' \
  --audio-shift '${AUDIO_SHIFT}' \
  ${EXTRA_ARGS}"
fi

echo "[run_compare] Mode=${MODE} | Steps=${STEPS} | Seconds=${SECONDS_LEN} | Out=${OUT_DIR}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Would execute inside container (${CONTAINER}):"
  echo "${INFER_CMD}"
  exit 0
fi

run_in_env "${INFER_CMD}" 2>&1 | tee "${OUT_DIR}/infer.log"

# Compute objective metrics + 2x2 contact sheets + compact web MP4s
METRIC_CMD="python3 '${REPO_DIR}/pipeline/compute_metrics.py' --run-dir '${OUT_DIR}'"
if [[ -n "${REF_RUN}" && -d "${REPO_DIR}/runs/${REF_RUN}" ]]; then
  METRIC_CMD+=" --ref-dir '${REPO_DIR}/runs/${REF_RUN}'"
fi
if [[ "${MAKE_WEB_MP4}" == "1" ]]; then
  METRIC_CMD+=" --make-web-mp4"
fi
echo "[run_compare] Computing metrics & contact sheets..."
if [[ "${IN_CONTAINER}" == "1" ]]; then
  bash -lc "${METRIC_CMD}"
else
  docker exec -i "${METRICS_CONTAINER}" bash -lc "${METRIC_CMD}"
fi

if [[ "${SKIP_DASHBOARD}" != "1" ]]; then
  echo "[run_compare] Rebuilding GitHub Pages dashboard data..."
  python3 "${REPO_DIR}/pipeline/build_dashboard_data.py" --prompts-json "${PROMPTS_JSON}"
fi

echo "[run_compare] Complete! Run 'bash pipeline/publish_pages.sh' to push updates to GitHub Pages."
