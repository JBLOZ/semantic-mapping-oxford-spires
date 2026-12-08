#!/usr/bin/env bash
# Versión B: Mac (Apple Silicon) con GPU Metal (MPS), sin ROS. Reproduce el pipeline completo.
#   ./run_mac.sh                      -> SegFormer-B2, 1 de cada 10 imágenes, secuencia entera
#   BACKEND=hybrid STRIDE=5 ./run_mac.sh   -> YOLO+SAM2 encima de SegFormer (más lento, mejores objetos)
set -euo pipefail
cd "$(dirname "$0")"
SEQ=${SEQ:-2024-03-18-christ-church-02}
BACKEND=${BACKEND:-segformer}
STRIDE=${STRIDE:-10}
OUT=${OUT:-outputs/cc02}
D=data/sequences/$SEQ

[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
PY=.venv/bin/python
[ -d "$D/raw/cam0" ] || $PY scripts/download_sequence.py --sequence "$SEQ" --out data   # ~11 GB

$PY -c "import torch;print('MPS disponible:', torch.backends.mps.is_available())"
$PY scripts/01_segment_images.py --seq_dir "$D" --backend "$BACKEND" --stride "$STRIDE" --preview_every 0 --out "$OUT/seg"
$PY scripts/make_previews.py --seg_dir "$OUT/seg" --image_dir "$D/raw" --every 25
$PY scripts/02_build_semantic_map.py --clouds "$D/processed/vilens-slam/undist-clouds" \
    --poses "$D/processed/trajectory/gt-tum.txt" --seg_dir "$OUT/seg" --image_dir "$D/raw" --out "$OUT/map"
$PY scripts/03_visualize.py --map "$OUT/map/semantic_map.ply" --bev
echo "Listo: $OUT/map/semantic_map.ply, $OUT/map/overlays/, $OUT/seg/cam*/preview/"
