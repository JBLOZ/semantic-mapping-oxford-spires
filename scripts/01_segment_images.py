"""Paso 1: segmentación semántica 2D de las imágenes de las 3 cámaras con un modelo fundacional.

Guarda, por cada imagen, <stem>_label.png (uint8, clases unificadas) y <stem>_conf.png (uint8, conf*255).
Así el paso 2 (proyección) no depende del modelo y se puede repetir rápido cambiando parámetros.

Ejemplo:
  python scripts/01_segment_images.py --seq_dir data/sequences/2024-03-18-christ-church-02 \
      --backend hybrid --stride 5 --out outputs/christ-church-02/seg
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.io_utils import IMAGE_EXTS, list_stamped  # noqa: E402
from semantic_mapping.labels import colorize  # noqa: E402
from semantic_mapping.segmenters import build_segmenter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", help="carpeta de la secuencia (usa raw/cam0, raw/cam1, raw/cam2)")
    ap.add_argument("--cam_dirs", nargs="+", help="alternativa: carpetas de imágenes explícitas")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="hybrid", choices=["segformer", "yolo", "yolo_sam", "grounded_sam", "hybrid"])
    ap.add_argument("--model", default="nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
                    help="modelo HF de segmentación semántica (segformer/hybrid)")
    ap.add_argument("--yolo_weights", default="yolo11x-seg.pt")
    ap.add_argument("--sam_weights", default="sam2.1_b.pt")
    ap.add_argument("--stride", type=int, default=1, help="procesar 1 de cada N imágenes")
    ap.add_argument("--device", default=None)
    ap.add_argument("--preview_every", type=int, default=50, help="guardar una vista coloreada cada N imágenes (0=nunca)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.cam_dirs:
        cam_dirs = [Path(c) for c in args.cam_dirs]
    else:
        assert args.seq_dir, "indica --seq_dir o --cam_dirs"
        cam_dirs = [Path(args.seq_dir) / "raw" / f"cam{i}" for i in range(3)]
    for c in cam_dirs:
        assert c.is_dir(), f"No existe {c}"

    seg = build_segmenter(args.backend, device=args.device, model=args.model,
                          yolo_weights=args.yolo_weights, sam_weights=args.sam_weights)
    out = Path(args.out)
    for cam_dir in cam_dirs:
        _, files = list_stamped(cam_dir, IMAGE_EXTS)
        files = files[:: args.stride]
        dst = out / cam_dir.name
        (dst / "preview").mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(tqdm(files, desc=f"{cam_dir.name} [{args.backend}]")):
            lab_p, conf_p = dst / f"{f.stem}_label.png", dst / f"{f.stem}_conf.png"
            if lab_p.exists() and not args.overwrite:
                continue
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lab, conf = seg(rgb)
            cv2.imwrite(str(lab_p), lab.astype(np.uint8))
            cv2.imwrite(str(conf_p), np.clip(conf * 255, 0, 255).astype(np.uint8))
            if args.preview_every and i % args.preview_every == 0:
                col = colorize(lab)[..., ::-1]
                vis = cv2.addWeighted(bgr, 0.5, col, 0.5, 0)
                cv2.imwrite(str(dst / "preview" / f"{f.stem}.jpg"), np.hstack([bgr, vis]))
    print(f"Hecho. Etiquetas en {out}")


if __name__ == "__main__":
    main()
