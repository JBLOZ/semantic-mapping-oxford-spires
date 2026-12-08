"""Regenera las vistas (original | segmentación + leyenda) a partir de las etiquetas ya guardadas,
sin volver a segmentar.

  python scripts/make_previews.py --seg_dir outputs/cc02/seg --image_dir data/sequences/<seq>/raw --every 10
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.labels import CLASSES, colorize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_dir", required=True)
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    for cam in sorted(Path(args.seg_dir).glob("cam*")):
        labs = sorted(cam.glob("*_label.png"))[:: args.every]
        (cam / "preview").mkdir(exist_ok=True)
        for p in labs:
            stem = p.name.replace("_label.png", "")
            img = cv2.imread(str(Path(args.image_dir) / cam.name / f"{stem}.jpg"))
            if img is None:
                continue
            lab = cv2.imread(str(p), 0)
            vis = cv2.addWeighted(img, 0.45, colorize(lab)[..., ::-1], 0.55, 0)
            for i, (_, name, rgb) in enumerate(CLASSES[1:]):  # leyenda
                y = 30 + i * 28
                cv2.rectangle(vis, (10, y - 18), (34, y + 4), rgb[::-1], -1)
                cv2.putText(vis, name, (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(str(cam / "preview" / f"{stem}.jpg"), cv2.resize(cv2.hconcat([img, vis]), None, fx=0.5, fy=0.5))
    print("Previews regeneradas")


if __name__ == "__main__":
    main()
