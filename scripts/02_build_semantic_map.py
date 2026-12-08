"""Paso 2: proyecta las etiquetas 2D sobre las nubes LiDAR y construye el mapa semántico 3D global.

Para cada scan:
  1. Lleva sus puntos al mundo con la pose LIO interpolada en el instante del scan.
  2. Para cada cámara busca la imagen segmentada más cercana en tiempo y, con la pose en el instante
     de la imagen (compensa el movimiento entre scan e imagen), transforma los puntos a la cámara.
  3. Proyecta con el modelo fisheye, descarta puntos ocluidos con un z-buffer y lee etiqueta + confianza.
  4. Acumula votos (voxel, clase) ponderados por confianza y distancia en el mapa global.
Al final, cada voxel toma la clase más votada y se propagan etiquetas a voxels nunca vistos por las cámaras.

Ejemplo:
  python scripts/02_build_semantic_map.py --config configs/oxford_spires.yaml \
      --clouds data/sequences/2024-03-18-christ-church-02/processed/vilens-slam/undist-clouds \
      --poses  data/sequences/2024-03-18-christ-church-02/processed/trajectory/gt-tum.txt \
      --seg_dir outputs/christ-church-02/seg \
      --image_dir data/sequences/2024-03-18-christ-church-02/raw \
      --out outputs/christ-church-02/map
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.calib import load_config  # noqa: E402
from semantic_mapping.fusion import SemanticVoxelMap, voxel_downsample  # noqa: E402
from semantic_mapping.io_utils import (IMAGE_EXTS, Trajectory, list_stamped, nearest, read_pcd_xyz,  # noqa: E402
                                       timestamp_from_name, transform, write_ply)
from semantic_mapping.labels import NAMES, NUM_CLASSES, PALETTE, UNLABELED, colorize  # noqa: E402
from semantic_mapping.pipeline import ScanLabeler, SegIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "oxford_spires.yaml"))
    ap.add_argument("--clouds", required=True, help="carpeta con un .pcd por scan (nombre con timestamp)")
    ap.add_argument("--poses", required=True, help="trayectoria TUM de la odometría LIO (o GT)")
    ap.add_argument("--seg_dir", required=True, help="salida del paso 1 (subcarpetas cam0, cam1, cam2)")
    ap.add_argument("--image_dir", default=None, help="carpeta raw/ con cam0..2 (solo para overlays)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1, help="usar 1 de cada N scans")
    ap.add_argument("--max_scans", type=int, default=0)
    ap.add_argument("--overlays", type=int, default=10, help="nº de imágenes de depuración con la proyección")
    ap.add_argument("--cloud_frame", default=None, help="sobrescribe clouds.frame del config")
    ap.add_argument("--pose_frame", default=None, help="sobrescribe poses.frame del config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    fcfg = cfg["fusion"]
    cloud_frame = args.cloud_frame or cfg["clouds"]["frame"]
    pose_frame = args.pose_frame or cfg["poses"]["frame"]
    max_gap = cfg["poses"].get("max_time_diff", 0.1)
    max_img_dt = cfg["projection"].get("max_image_time_diff", 0.05)

    traj = Trajectory(args.poses)
    labeler = ScanLabeler(cfg, pose_frame)
    sensor = labeler.sensor
    T_P_cloud = None if cloud_frame == "world" else sensor.T(pose_frame, cloud_frame)
    segs = {c.label: SegIndex(Path(args.seg_dir) / c.folder) for c in sensor.cameras}
    for c in sensor.cameras:
        print(f"{c.label} ({c.folder}): {len(segs[c.label])} imágenes segmentadas")
    assert any(len(s) for s in segs.values()), "No hay etiquetas 2D: ejecuta antes el paso 1"
    raw_imgs = {}
    if args.image_dir:
        for c in sensor.cameras:
            d = Path(args.image_dir) / c.folder
            if d.is_dir():
                raw_imgs[c.label] = list_stamped(d, IMAGE_EXTS)

    cloud_stamps, cloud_files = list_stamped(args.clouds, (".pcd",))
    sel = list(range(0, len(cloud_files), args.stride))
    if args.max_scans:
        sel = sel[: args.max_scans]
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    overlay_ids = set(np.linspace(0, len(sel) - 1, args.overlays).astype(int).tolist()) if args.overlays else set()

    vmap = SemanticVoxelMap(fcfg["voxel_size"], fcfg.get("consolidate_every", 25))
    stats = {"scans_used": 0, "scans_no_pose": 0, "points": 0, "points_labeled": 0}
    t0 = time.time()

    for n, si in enumerate(tqdm(sel, desc="scans")):
        t = cloud_stamps[si]
        pts = read_pcd_xyz(cloud_files[si])
        if len(pts) == 0:
            continue
        if cloud_frame == "world":
            pts_w = pts
        else:
            T_W_P = traj.pose(t, max_gap)
            if T_W_P is None:
                stats["scans_no_pose"] += 1
                continue
            pts_w = transform(T_W_P @ T_P_cloud, pts)
        pts_w = voxel_downsample(pts_w, fcfg.get("scan_voxel_size", 0.05))[0]

        def get_seg(cam_label, t_scan):
            si_ = segs[cam_label]
            if len(si_) == 0:
                return None
            j, dt = nearest(si_.stamps, t_scan)
            if dt > max_img_dt:
                return None
            lab_img, conf_img = si_.get(j)
            return si_.stamps[j], lab_img, conf_img

        def on_cam(cam, t_img, u, v, l):
            if n in overlay_ids and cam.label in raw_imgs:
                rst, rfiles = raw_imgs[cam.label]
                k, _ = nearest(rst, t_img)
                img = cv2.imread(str(rfiles[k]))
                if img is not None:
                    col = PALETTE[l][:, ::-1].tolist()
                    for x, y, c in zip(u, v, col):
                        cv2.circle(img, (int(x), int(y)), 2, c, -1)
                    cv2.imwrite(str(out / "overlays" / f"{cam.folder}_{t:.6f}.jpg"), img)

        labels, weights = labeler.label(pts_w, t, traj, get_seg, on_cam)

        vmap.add_scan(pts_w, labels, weights)
        stats["scans_used"] += 1
        stats["points"] += len(pts_w)
        stats["points_labeled"] += int((labels > 0).sum())

    print("Fusionando y propagando etiquetas...")
    res = vmap.finalize(fcfg.get("propagate_radius", 0.0), fcfg.get("propagate_k", 8))
    lab = res["label"]
    write_ply(out / "semantic_map.ply", res["xyz"], colorize(lab), lab, res["confidence"], res["n_obs"])
    conf_rgb = (cv2.applyColorMap((res["confidence"] * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS)
                .reshape(-1, 3)[:, ::-1])
    write_ply(out / "confidence_map.ply", res["xyz"], conf_rgb, lab, res["confidence"], res["n_obs"])
    np.savez_compressed(out / "semantic_map.npz", **res)

    nvox = len(lab)
    counts = np.bincount(lab, minlength=NUM_CLASSES)
    summary = {
        **stats,
        "voxels": nvox,
        "voxel_size": fcfg["voxel_size"],
        "labeled_voxels_direct": int(((lab != UNLABELED) & ~res["propagated"]).sum()),
        "labeled_voxels_propagated": int(res["propagated"].sum()),
        "unlabeled_voxels": int((lab == UNLABELED).sum()),
        "mean_confidence_direct": float(res["confidence"][(lab > 0) & ~res["propagated"]].mean()) if nvox else 0,
        "classes": {NAMES[i]: {"voxels": int(counts[i]), "percent": round(100 * counts[i] / max(nvox, 1), 2)}
                    for i in range(NUM_CLASSES)},
        "observations_per_camera": labeler.hits,
        "seconds": round(time.time() - t0, 1),
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nMapa guardado en {out / 'semantic_map.ply'}")


if __name__ == "__main__":
    main()
