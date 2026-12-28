#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# canary_v2: minimal 4-cell ETH/UCY Stage-3 retrain on the lab RTX 4080.
#   2 held-out scenes (eth, zara1) x 2 arms (agent_off, trimodal_full)
#
# Changes vs historical Arm A/B (recorded per run by tools/canary_v2_verify.py):
#   * USE_VIDEO_GATING: True (SDD parity)
#   * OPTIMIZATION.NUM_EPOCHS: 64 (baseline budget; periodic + best checkpoints)
#   * Opt-in temporal-embargo validation: ±190 raw frames, contiguous per-scene
#     held-out frame block (VAL_SPLIT_MODE=block, VAL_BLOCK_INDEX=5,
#     VAL_EMBARGO_SCOPE=scene) — removes 19/20-frame overlap leakage
#   * Segregated cfg/eth_ucy/cor_fm_canary_v2.yml + results_canary_v2 root +
#     canary_v2_* exp names; historical runs and reports/ are never written to.
#
# Usage (on the lab host, from repo root):
#   bash scripts/run_canary_v2.sh
#   DRY_RUN=1 bash scripts/run_canary_v2.sh        # print commands only
#   EVAL_ONLY=1 bash scripts/run_canary_v2.sh      # re-run test eval + audit
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/home/efrei_stage/Desktop/tu-clausthal/datasets}"
CROP_CACHE_DIR="${CROP_CACHE_DIR:-cache/ethucy_crops_96}"
VIDEO_FEATURES_ROOT="${VIDEO_FEATURES_ROOT:-features/resnet18}"
CANARY_CFG="${CANARY_CFG:-cfg/eth_ucy/cor_fm_canary_v2.yml}"
HISTORY_ROOT="${HISTORY_ROOT:-results_eth_ucy/cor_fm}"
DRY_RUN="${DRY_RUN:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
CROP_CACHE_BYPASS="${CROP_CACHE_BYPASS:-1}"

cd "$REPO_ROOT"
mkdir -p results_canary_v2

common_flags=(
  --cfg "$CANARY_CFG"
  --data_root "$DATA_ROOT"
  --crop_cache_dir "$CROP_CACHE_DIR"
  --video_features_root "$VIDEO_FEATURES_ROOT"
  --diversity-weight 0.1
  --diversity-margin 0.25
  --sampling_steps 10
  --seed 42
  --batch_size 32
  --eval_batch_size 128
  --checkpt_freq 5
  --max_num_ckpts 5
  --epochs 64
  --amp fp16
  --num_workers 2
  --prefetch_factor 2
)
if [[ "$CROP_CACHE_BYPASS" == "1" ]]; then
  common_flags+=(--ignore-crop-video-mtime)
fi

run_cmd() {
  echo "---------------------------------------------------------------------"
  echo "[canary_v2] $*"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[canary_v2] (dry-run — command not executed)"
    return 0
  fi
  "$@"
}

run_cell() {
  local scene="$1" arm="$2"
  local video_mode history_arm history_dir exp_name run_dir ckpt

  if [[ "$arm" == "agent_off" ]]; then
    video_mode="off"
    history_arm="stage3_eth_agent_off"
  else
    video_mode="full"
    history_arm="stage3_eth_trimodal_full"
  fi
  history_dir="${HISTORY_ROOT}/${history_arm}_${scene}_cc_div0.1_dm0.25_ETH_ho${scene}_agent_vm${video_mode}_C96_BS32_EP150"
  exp_name="canary_v2_${scene}_${arm}"

  # Resolve the exact generated run dir (Config appends an auto tag to exp_name).
  # Training creates it; when EVAL_ONLY=1 it must already exist.
  if [[ "$EVAL_ONLY" == "1" || "$DRY_RUN" == "1" ]]; then
    local matches=( results_canary_v2/cor_fm_canary_v2/${exp_name}_* )
    if [[ "${#matches[@]}" -eq 1 && -d "${matches[0]}" ]]; then
      run_dir="${matches[0]}"
    else
      run_dir="<results_canary_v2/cor_fm_canary_v2/${exp_name}_*>"
    fi
    ckpt="${run_dir}/models/checkpoint_best.pt"
  fi

  echo "====================================================================="
  echo "[canary_v2] cell: scene=${scene} arm=${arm} (global_video_mode=${video_mode})"
  echo "[canary_v2] history: ${history_dir}"
  echo "====================================================================="

  if [[ "$EVAL_ONLY" != "1" ]]; then
    run_cmd "$PYTHON_BIN" fm_eth_agent.py \
      "${common_flags[@]}" \
      --exp_name "$exp_name" \
      --subset "$scene" \
      --global_video_mode "$video_mode"

    if [[ "$DRY_RUN" != "1" ]]; then
      local matches=( results_canary_v2/cor_fm_canary_v2/${exp_name}_* )
      if [[ "${#matches[@]}" -ne 1 || ! -d "${matches[0]}" ]]; then
        echo "[canary_v2] ERROR: expected exactly one run dir for ${exp_name}, found ${#matches[@]}" >&2
        return 4
      fi
      run_dir="${matches[0]}"
      ckpt="${run_dir}/models/checkpoint_best.pt"
    fi
  fi

  if [[ "$DRY_RUN" != "1" && ! -f "$ckpt" ]]; then
    echo "[canary_v2] ERROR: missing checkpoint ${ckpt}" >&2
    return 4
  fi

  # Test eval: seed=42, K=20 (config k_preds/denoising_head_preds), 10 Euler
  # steps, writes log/eval_test_metrics.csv into the SAME segregated run dir.
  run_cmd "$PYTHON_BIN" fm_eth_agent.py \
    "${common_flags[@]}" \
    --exp_name "$exp_name" \
    --subset "$scene" \
    --global_video_mode "$video_mode" \
    --eval_only --ckpt "$ckpt"

  # Strict audit: partial=0, failed_batches=0, num_trajs=147 (eth)/2090 (zara1),
  # provenance, norm_bounds parity and exact config diff vs historical Arm A/B.
  run_cmd "$PYTHON_BIN" tools/canary_v2_verify.py "$run_dir" \
    --history "$history_dir"
  echo "[canary_v2] metrics (4.8s horizon):"
  run_cmd "$PYTHON_BIN" tools/parse_eval_csv.py "${run_dir}/log/eval_test_metrics.csv" --status test
}

run_cell eth agent_off
run_cell eth trimodal_full
run_cell zara1 agent_off
run_cell zara1 trimodal_full

echo "[canary_v2] all 4 cells completed."
