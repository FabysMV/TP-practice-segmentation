#!/usr/bin/env bash
# Builds the submission zip in the parent folder.
# Only the two provided checkpoints are included; every other .pth is left out.
# Usage: bash make_zip.sh
set -euo pipefail

cd "$(dirname "$0")"
NAME="TP-practice-segmentation"
ZIP="$(cd .. && pwd)/${NAME}.zip"
WEIGHTS=(
  "output_HourGlass_64_4_aug_seed1/best_model.pth"
  "output_UNet_64_4_aug_seed1/best_model.pth"
)

missing=0
for w in "${WEIGHTS[@]}"; do
  if [[ ! -f "$w" ]]; then
    echo "[WARN] missing checkpoint: $w (bring it from the cluster)"
    missing=1
  fi
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
ROOTDIR="$STAGE/$NAME"
DEST="$ROOTDIR/src"   # everything except the report goes in src/
mkdir -p "$DEST"

# report at the top level
cp main.pdf "$ROOTDIR/"

# documentation and code
cp main.tex README.md requirements.txt \
   train.py predict.py run_exp.py aggregate_results.py dataset_stats.py "$DEST/"
mkdir -p "$DEST/model"
cp model/config.py model/dataset.py model/network.py "$DEST/model/"

# figures, results and logs (no checkpoints)
cp -r figures results_plots logs dataset_stats "$DEST/"
rsync -a --exclude='*.pth' --exclude='__pycache__' --exclude='.DS_Store' \
  ablations output_* "$DEST/"

# the two provided checkpoints
for w in "${WEIGHTS[@]}"; do
  [[ -f "$w" ]] && cp "$w" "$DEST/$w"
done

rm -f "$ZIP"
(cd "$STAGE" && zip -qr "$ZIP" "$NAME")
echo "Created $ZIP ($(du -h "$ZIP" | cut -f1))"
[[ $missing -eq 0 ]] || echo "[WARN] the zip does not contain all the provided checkpoints"
