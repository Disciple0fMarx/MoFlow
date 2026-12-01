#!/usr/bin/env bash
# Standalone, resumable remote-GPU pipeline for the ETH/UCY full-frame study.
#
# Four stages:
#   1. rebuild + preflight exact P=8 video features
#   2. train/evaluate all 15 seed-42 LOSO arms
#   3. generate top-5 Grad-CAM synchronized figures
#   4. package and checksum eth_ucy_outputs/
#
# The only required external input is the strict TU-Clausthal raw root, supplied
# with --data-dir or the ETH_UCY_DATA_DIR environment variable.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ -f "$REPO_DIR/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$REPO_DIR/.venv/bin/activate"
fi

PYTHON="${PYTHON:-python}"
DATA_DIR="${ETH_UCY_DATA_DIR:-${TU_CLAUSTHAL_ROOT:-${DATA_DIR:-}}}"
FEATURES_ROOT="${FEATURES_ROOT:-$REPO_DIR/features/resnet18}"
OUT_ROOT="${OUT_ROOT:-$REPO_DIR/results_eth_ucy/loso_5x5}"
PACKAGE_OUT="${PACKAGE_OUT:-$REPO_DIR/eth_ucy_outputs}"
CFG="${CFG:-cfg/eth_ucy/cor_fm.yml}"
FIGURES_DIR_LOCAL="${FIGURES_DIR:-$OUT_ROOT/figures}"
LOGS_DIR="${LOGS_DIR:-$OUT_ROOT/logs}"
EPOCHS="${EPOCHS:-64}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
FEATURE_PROFILE="full_frame"
ALL_SCENES="eth,hotel,univ,zara1,zara2"
ALL_MODES="off,static,full"
SCENES="${SCENES:-$ALL_SCENES}"
MODES="${MODES:-$ALL_MODES}"
VARIANT="${VARIANT:-}"
DIVERSITY_WEIGHT="${DIVERSITY_WEIGHT:-}"
DIVERSITY_MARGIN="${DIVERSITY_MARGIN:-}"

SKIP_FEATURES=0
SKIP_TRAINING=0
SKIP_GRADCAM=0
SKIP_PACKAGE=0
RETRAIN=0
GATE=0

usage() {
  cat <<'USAGE'
Usage: scripts/run_remote_fullframe_pipeline.sh [options]

Options:
  --data-dir PATH          Strict TU-Clausthal raw root (or set ETH_UCY_DATA_DIR)
  --features-root PATH     Rebuilt feature cache (default: features/resnet18)
  --out-root PATH          Results root (default: results_eth_ucy/loso_5x5)
  --package-out PATH       Package directory (default: eth_ucy_outputs)
  --cfg PATH               MoFlow config (default: cfg/eth_ucy/cor_fm.yml)
  --epochs N               Training epochs (default: 64)
  --batch-size N           Training batch size (default: 32)
  --eval-batch-size N      Evaluation batch size (default: 64)
  --seed N                 Seed for all arms (default: 42)
  --device NAME            Feature encoder device (default: cuda)
  --scenes LIST            Comma scenes, e.g. zara2,eth (default: all five)
  --modes LIST             Comma modes, e.g. full (default: off,static,full)
  --variant TAG            Checkpoint/metrics namespace, e.g. pooled, pooled_div
  --diversity-weight F     Override OPTIMIZATION.LOSS_WEIGHTS['div']
  --diversity-margin F     Override OPTIMIZATION.DIVERSITY_MARGIN
  --gate                   Fast gate: zara2+eth full, variant pooled, retrain,
                           skip features/Grad-CAM/package, run Phase 0 eval
  --skip-features          Reuse an already rebuilt/preflighted cache
  --skip-training          Reuse existing checkpoints/metrics
  --skip-gradcam           Skip top-5 Grad-CAM figure generation
  --skip-package           Skip eth_ucy_outputs packaging
  --retrain                Ignore CSV resume and retrain selected arms
  -h, --help               Show this help

Environment aliases: ETH_UCY_DATA_DIR, TU_CLAUSTHAL_ROOT, DATA_DIR,
FEATURES_ROOT, OUT_ROOT, PACKAGE_OUT, CFG, EPOCHS, BATCH_SIZE,
EVAL_BATCH_SIZE, SEED, DEVICE, SCENES, MODES, VARIANT,
DIVERSITY_WEIGHT, DIVERSITY_MARGIN, PYTHON.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --data-dir) DATA_DIR="${2:?--data-dir needs a path}"; shift 2 ;;
    --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
    --features-root) FEATURES_ROOT="${2:?--features-root needs a path}"; shift 2 ;;
    --features-root=*) FEATURES_ROOT="${1#*=}"; shift ;;
    --out-root) OUT_ROOT="${2:?--out-root needs a path}"; shift 2 ;;
    --out-root=*) OUT_ROOT="${1#*=}"; shift ;;
    --package-out) PACKAGE_OUT="${2:?--package-out needs a path}"; shift 2 ;;
    --package-out=*) PACKAGE_OUT="${1#*=}"; shift ;;
    --cfg) CFG="${2:?--cfg needs a path}"; shift 2 ;;
    --cfg=*) CFG="${1#*=}"; shift ;;
    --epochs) EPOCHS="${2:?--epochs needs a number}"; shift 2 ;;
    --epochs=*) EPOCHS="${1#*=}"; shift ;;
    --batch-size) BATCH_SIZE="${2:?--batch-size needs a number}"; shift 2 ;;
    --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
    --eval-batch-size) EVAL_BATCH_SIZE="${2:?--eval-batch-size needs a number}"; shift 2 ;;
    --eval-batch-size=*) EVAL_BATCH_SIZE="${1#*=}"; shift ;;
    --seed) SEED="${2:?--seed needs a number}"; shift 2 ;;
    --seed=*) SEED="${1#*=}"; shift ;;
    --device) DEVICE="${2:?--device needs a name}"; shift 2 ;;
    --device=*) DEVICE="${1#*=}"; shift ;;
    --scenes) SCENES="${2:?--scenes needs a comma-separated list}"; shift 2 ;;
    --scenes=*) SCENES="${1#*=}"; shift ;;
    --modes) MODES="${2:?--modes needs a comma-separated list}"; shift 2 ;;
    --modes=*) MODES="${1#*=}"; shift ;;
    --variant) VARIANT="${2:?--variant needs a name}"; shift 2 ;;
    --variant=*) VARIANT="${1#*=}"; shift ;;
    --diversity-weight) DIVERSITY_WEIGHT="${2:?--diversity-weight needs a number}"; shift 2 ;;
    --diversity-weight=*) DIVERSITY_WEIGHT="${1#*=}"; shift ;;
    --diversity-margin) DIVERSITY_MARGIN="${2:?--diversity-margin needs a number}"; shift 2 ;;
    --diversity-margin=*) DIVERSITY_MARGIN="${1#*=}"; shift ;;
    --gate) GATE=1; shift ;;
    --skip-features) SKIP_FEATURES=1; shift ;;
    --skip-training) SKIP_TRAINING=1; shift ;;
    --skip-gradcam) SKIP_GRADCAM=1; shift ;;
    --skip-package) SKIP_PACKAGE=1; shift ;;
    --retrain) RETRAIN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$GATE" -eq 1 ]; then
  SCENES="zara2,eth"
  MODES="full"
  RETRAIN=1
  SKIP_FEATURES=1
  SKIP_GRADCAM=1
  SKIP_PACKAGE=1
  if [ -z "$VARIANT" ]; then
    VARIANT="pooled"
  fi
fi

FULL_MATRIX=0
if [ "$SCENES" = "$ALL_SCENES" ] && [ "$MODES" = "$ALL_MODES" ] && [ -z "$VARIANT" ]; then
  FULL_MATRIX=1
fi
if [ "$FULL_MATRIX" -eq 0 ] && [ -z "$VARIANT" ]; then
  VARIANT="selected"
fi

if [ -z "$DATA_DIR" ]; then
  echo "[ERROR] provide --data-dir or set ETH_UCY_DATA_DIR" >&2
  usage >&2
  exit 2
fi
if [ ! -d "$DATA_DIR" ]; then
  echo "[ERROR] data directory does not exist: $DATA_DIR" >&2
  exit 2
fi
for required in \
  ETH/seq_eth/obsmat.txt ETH/seq_eth/H.txt ETH/seq_eth/video.avi \
  ETH/seq_hotel/obsmat.txt ETH/seq_hotel/H.txt ETH/seq_hotel/video.avi \
  UCY/students03/obsmat.txt UCY/students03/H.txt UCY/students03/video.avi \
  UCY/zara01/obsmat.txt UCY/zara01/H.txt UCY/zara01/video.avi \
  UCY/zara02/obsmat.txt UCY/zara02/H.txt UCY/zara02/video.avi; do
  if [ ! -f "$DATA_DIR/$required" ]; then
    echo "[ERROR] missing strict TU-Clausthal asset: $DATA_DIR/$required" >&2
    exit 2
  fi
done

DATA_DIR="$(cd "$DATA_DIR" && pwd)"
FEATURES_ROOT="$(mkdir -p "$FEATURES_ROOT" && cd "$FEATURES_ROOT" && pwd)"
OUT_ROOT="$(mkdir -p "$OUT_ROOT" && cd "$OUT_ROOT" && pwd)"
PACKAGE_OUT="$(cd "$REPO_DIR" && mkdir -p "$(dirname "$PACKAGE_OUT")" && mkdir -p "$PACKAGE_OUT" && cd "$PACKAGE_OUT" && pwd)"
FIGURES_DIR_LOCAL="$(mkdir -p "$FIGURES_DIR_LOCAL" && cd "$FIGURES_DIR_LOCAL" && pwd)"
LOGS_DIR="$(mkdir -p "$LOGS_DIR" && cd "$LOGS_DIR" && pwd)"

export PIPELINE_DATA_DIR="$DATA_DIR"
export PIPELINE_FEATURES_ROOT="$FEATURES_ROOT"
export PIPELINE_OUT_ROOT="$OUT_ROOT"
export PIPELINE_PACKAGE_OUT="$PACKAGE_OUT"
export PIPELINE_CFG="$CFG"
export PIPELINE_FIGURES_DIR="$FIGURES_DIR_LOCAL"
export PIPELINE_LOGS_DIR="$LOGS_DIR"
export PIPELINE_SEED="$SEED"
export PIPELINE_EPOCHS="$EPOCHS"
export PIPELINE_BATCH_SIZE="$BATCH_SIZE"
export PIPELINE_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
export PIPELINE_DEVICE="$DEVICE"
export PIPELINE_FEATURE_PROFILE="$FEATURE_PROFILE"
export PIPELINE_SKIP_FEATURES="$SKIP_FEATURES"
export PIPELINE_SKIP_TRAINING="$SKIP_TRAINING"
export PIPELINE_SKIP_GRADCAM="$SKIP_GRADCAM"
export PIPELINE_SKIP_PACKAGE="$SKIP_PACKAGE"
export PIPELINE_RETRAIN="$RETRAIN"
export PIPELINE_SCENES="$SCENES"
export PIPELINE_MODES="$MODES"
export PIPELINE_VARIANT="$VARIANT"
export PIPELINE_DIVERSITY_WEIGHT="$DIVERSITY_WEIGHT"
export PIPELINE_DIVERSITY_MARGIN="$DIVERSITY_MARGIN"
export PIPELINE_GATE="$GATE"
export PIPELINE_FULL_MATRIX="$FULL_MATRIX"

"$PYTHON" - <<'PY' > "$OUT_ROOT/pipeline_manifest.json"
import json
import os
from datetime import datetime, timezone

payload = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "data_root": os.environ["PIPELINE_DATA_DIR"],
    "features_root": os.environ["PIPELINE_FEATURES_ROOT"],
    "out_root": os.environ["PIPELINE_OUT_ROOT"],
    "package_out": os.environ["PIPELINE_PACKAGE_OUT"],
    "cfg": os.environ["PIPELINE_CFG"],
    "figures_dir": os.environ["PIPELINE_FIGURES_DIR"],
    "logs_dir": os.environ["PIPELINE_LOGS_DIR"],
    "seed": int(os.environ["PIPELINE_SEED"]),
    "epochs": int(os.environ["PIPELINE_EPOCHS"]),
    "batch_size": int(os.environ["PIPELINE_BATCH_SIZE"]),
    "eval_batch_size": int(os.environ["PIPELINE_EVAL_BATCH_SIZE"]),
    "device": os.environ["PIPELINE_DEVICE"],
    "preprocess_profile": os.environ["PIPELINE_FEATURE_PROFILE"],
    "skip_features": os.environ["PIPELINE_SKIP_FEATURES"] == "1",
    "skip_training": os.environ["PIPELINE_SKIP_TRAINING"] == "1",
    "skip_gradcam": os.environ["PIPELINE_SKIP_GRADCAM"] == "1",
    "skip_package": os.environ["PIPELINE_SKIP_PACKAGE"] == "1",
    "retrain": os.environ["PIPELINE_RETRAIN"] == "1",
    "scenes": os.environ["PIPELINE_SCENES"].split(","),
    "modes": os.environ["PIPELINE_MODES"].split(","),
    "variant": os.environ["PIPELINE_VARIANT"],
    "diversity_weight": os.environ["PIPELINE_DIVERSITY_WEIGHT"] or None,
    "diversity_margin": os.environ["PIPELINE_DIVERSITY_MARGIN"] or None,
    "gate": os.environ["PIPELINE_GATE"] == "1",
    "full_matrix": os.environ["PIPELINE_FULL_MATRIX"] == "1",
}
print(json.dumps(payload, indent=2, sort_keys=True))
PY

echo "=== Stage 1/4: exact full-frame feature rebuild + preflight ==="
echo "DATA_DIR=$DATA_DIR"
echo "FEATURES_ROOT=$FEATURES_ROOT"
if [ "$SKIP_FEATURES" -eq 0 ]; then
  "$PYTHON" -m scripts.rebuild_ethucy_features \
    --frames-root "$DATA_DIR" \
    --out "$FEATURES_ROOT" \
    --purge \
    --preprocess-profile "$FEATURE_PROFILE" \
    --device "$DEVICE" \
    2>&1 | tee "$LOGS_DIR/feature_rebuild.log"
else
  echo "[skip-features] reusing existing cache at $FEATURES_ROOT"
fi
"$PYTHON" scripts/preflight_eth_ucy_features.py \
  --out "$FEATURES_ROOT" \
  --expected-total 2778 \
  --report "$LOGS_DIR/feature_preflight.json" \
  2>&1 | tee "$LOGS_DIR/feature_preflight.log"

echo "=== Stage 2/4: deterministic seed-$SEED training + LOSO evaluation ==="
if [ "$SKIP_TRAINING" -eq 0 ]; then
  MATRIX_CMD=(
    "$PYTHON" scripts/run_eth_ucy_loso_matrix.py
    --cfg "$CFG"
    --data-dir "$DATA_DIR"
    --features-root "$FEATURES_ROOT"
    --out-root "$OUT_ROOT"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --eval-batch-size "$EVAL_BATCH_SIZE"
    --seed "$SEED"
    --scenes "$SCENES"
    --modes "$MODES"
  )
  if [ -n "$VARIANT" ]; then
    MATRIX_CMD+=(--variant "$VARIANT")
  fi
  if [ -n "$DIVERSITY_WEIGHT" ]; then
    MATRIX_CMD+=(--diversity-weight "$DIVERSITY_WEIGHT")
  fi
  if [ -n "$DIVERSITY_MARGIN" ]; then
    MATRIX_CMD+=(--diversity-margin "$DIVERSITY_MARGIN")
  fi
  if [ "$RETRAIN" -eq 1 ]; then
    MATRIX_CMD+=(--retrain)
  fi
  "${MATRIX_CMD[@]}" 2>&1 | tee "$LOGS_DIR/loso_matrix${VARIANT:+_$VARIANT}.log"
else
  echo "[skip-training] reusing checkpoints/metrics under $OUT_ROOT"
fi

if [ "$FULL_MATRIX" -eq 1 ]; then
  "$PYTHON" scripts/build_eth_ucy_reports.py \
    --out-root "$OUT_ROOT" \
    --data-root "$DATA_DIR" \
    --features-root "$FEATURES_ROOT" \
    --seed "$SEED" \
    2>&1 | tee "$LOGS_DIR/reports.log"
else
  echo "[filtered-run] skipping 15-arm report builder"
fi

# Gate runs always emit the Phase 0 smoothness + 11x4 metric table.
PHASE0_ENABLED=0
if [ "$FULL_MATRIX" -eq 0 ]; then
  PHASE0_ENABLED=1
fi
if [ "$PHASE0_ENABLED" -eq 1 ]; then
  PHASE0_SCENES="${SCENES//,/ }"
  PHASE0_MODES="${MODES//,/ }"
  for scene in $PHASE0_SCENES; do
    case "$scene" in
      eth|zara2) ;;
      *) echo "[phase0] skipping unsupported scene '$scene'"; PHASE0_ENABLED=0 ;;
    esac
  done
fi
if [ "$PHASE0_ENABLED" -eq 1 ]; then
  "$PYTHON" tools/eval_eth_phase0.py \
    --cfg "$CFG" \
    --ckpt-dir "$OUT_ROOT/checkpoints" \
    --data-dir "$DATA_DIR" \
    --features-root "$FEATURES_ROOT" \
    --scenes $PHASE0_SCENES \
    --modes $PHASE0_MODES \
    --probes baseline \
    --arm-tag "$VARIANT" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --seed "$SEED" \
    --out "$OUT_ROOT/phase0_gate_${VARIANT}.csv" \
    2>&1 | tee "$LOGS_DIR/phase0_gate_${VARIANT}.log"
fi

echo "=== Stage 3/4: full-frame top-5 Grad-CAM figures ==="
if [ "$FULL_MATRIX" -eq 0 ]; then
  SKIP_GRADCAM=1
fi
if [ "$SKIP_GRADCAM" -eq 0 ]; then
  "$PYTHON" tools/generate_synchronized_comparisons_eth_ucy.py \
    --cfg "$CFG" \
    --ckpt-dir "$OUT_ROOT/checkpoints" \
    --cor-fm-root results_eth_ucy/cor_fm \
    --data-dir "$DATA_DIR" \
    --video-features-root "$FEATURES_ROOT" \
    --out-dir "$FIGURES_DIR_LOCAL" \
    --metrics-csv "$OUT_ROOT/per_agent_metrics.csv" \
    --top-k-candidates 5 \
    --min-window-sep 5 \
    --require-gradcam \
    --preprocess-profile "$FEATURE_PROFILE" \
    --device "$DEVICE" \
    --seed "$SEED" \
    2>&1 | tee "$LOGS_DIR/gradcam_top5.log"
else
  echo "[skip-gradcam] using existing figures at $FIGURES_DIR_LOCAL"
fi

echo "=== Stage 4/4: package and verify eth_ucy_outputs/ ==="
if [ "$FULL_MATRIX" -eq 0 ]; then
  SKIP_PACKAGE=1
fi
if [ "$SKIP_PACKAGE" -eq 0 ]; then
  "$PYTHON" scripts/package_eth_ucy_outputs.py \
    --out-root "$OUT_ROOT" \
    --out "$PACKAGE_OUT" \
    --cfg "$CFG" \
    --data-root "$DATA_DIR" \
    --features-root "$FEATURES_ROOT" \
    --figures-dir "$FIGURES_DIR_LOCAL" \
    --logs-dir "$LOGS_DIR" \
    --seed "$SEED" \
    --preprocess-profile "$FEATURE_PROFILE" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --eval-batch-size "$EVAL_BATCH_SIZE" \
    2>&1 | tee "$LOGS_DIR/package.log"
else
  echo "[skip-package] package left unchanged at $PACKAGE_OUT"
fi

echo "COMPLETE: $PACKAGE_OUT"
