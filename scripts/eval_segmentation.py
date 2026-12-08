"""Sin verdad terreno 2D: mide cuánto coincide SegFormer-B0 (ROS/CPU) con B2 (referencia) y sus tiempos en el Mac."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.labels import NAMES, NUM_CLASSES  # noqa: E402
from semantic_mapping.segmenters import build_segmenter  # noqa: E402

root = Path("data/sequences/2024-03-18-christ-church-02/raw")
files = [f for c in range(3) for f in sorted((root / f"cam{c}").glob("*.jpg"))[::390]]
cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
times = {}
segs = {}
for b in ("b0", "b2"):
    segs[b] = build_segmenter("segformer", model=f"nvidia/segformer-{b}-finetuned-cityscapes-1024-1024")
    times[b] = []
for f in files:
    rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
    lab = {}
    for b, s in segs.items():
        t = time.perf_counter()
        lab[b] = s(rgb)[0]
        times[b].append(time.perf_counter() - t)
    np.add.at(cm, (lab["b2"].ravel(), lab["b0"].ravel()), 1)
iou = {NAMES[i]: round(float(cm[i, i] / (cm[i].sum() + cm[:, i].sum() - cm[i, i])), 3)
       for i in range(1, NUM_CLASSES) if cm[i].sum() > 0.001 * cm.sum()}
res = {"images": len(files), "pixel_agreement": round(float(np.trace(cm) / cm.sum()), 3),
       "iou_b0_vs_b2": iou, "mean_iou": round(float(np.mean(list(iou.values()))), 3),
       "ms_per_image": {b: round(1000 * float(np.median(v))) for b, v in times.items()}}
Path("outputs/seg_eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
print(res)
