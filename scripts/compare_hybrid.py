"""Compara SegFormer solo con el modo híbrido (SegFormer + YOLO11 + SAM 2) y genera la figura de la memoria."""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.labels import NAME_TO_ID, colorize  # noqa: E402
from semantic_mapping.segmenters import HybridSegmenter, build_segmenter  # noqa: E402

Path("models").mkdir(exist_ok=True)
sf = build_segmenter("segformer")
inst = build_segmenter("yolo_sam", yolo_weights="models/yolo11x-seg.pt", sam_weights="models/sam2.1_b.pt")
root = Path("data/sequences/2024-03-18-christ-church-02/raw")
files = [f for c in range(3) for f in sorted((root / f"cam{c}").glob("*.jpg"))[::390]]
rows, times, changed, total = [], [], 0, 0
px = {k: {"segformer": 0, "hybrid": 0} for k in ("vehicle", "person")}
for f in files:
    rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
    a, ac = sf(rgb)
    t = time.perf_counter()
    b, _ = HybridSegmenter(lambda _: (a, ac), inst)(rgb)
    times.append(time.perf_counter() - t)
    changed += int((a != b).sum())
    total += a.size
    for k in px:
        px[k]["segformer"] += int((a == NAME_TO_ID[k]).sum())
        px[k]["hybrid"] += int((b == NAME_TO_ID[k]).sum())
    rows.append((int((a != b).sum()), f.name, rgb, a, b))
res = {"images": len(files), "pixels_changed_pct": round(100 * changed / total, 2), "pixels": px,
       "extra_ms_median": round(1000 * float(np.median(times)))}
Path("outputs/hybrid_eval.json").write_text(json.dumps(res, indent=2))
print(res)
rows.sort(key=lambda r: -r[0])
fig, ax = plt.subplots(3, 3, figsize=(10, 7.8))
for i, (_, _, rgb, a, b) in enumerate(rows[:3]):
    for j, (im, title) in enumerate([(rgb, "imagen"), (a, "SegFormer"), (b, "híbrido YOLO+SAM 2")]):
        if j:
            im = (0.4 * rgb + 0.6 * colorize(im)).astype(np.uint8)
        ax[i, j].imshow(cv2.resize(im, (720, 540)))
        ax[i, j].axis("off")
        if i == 0:
            ax[i, j].set_title(title)
plt.tight_layout()
plt.savefig("memoria/figuras/hibrido.png", dpi=170)
