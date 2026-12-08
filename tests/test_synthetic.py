"""Test de extremo a extremo con una escena sintética (no necesita el dataset ni modelos).

Crea una calle con suelo, dos fachadas, un coche y un árbol; simula un recorrido con trayectoria TUM,
scans LiDAR en el frame 'base' e imágenes de etiquetas "perfectas" renderizadas con la calibración real
de Oxford Spires. Ejecuta el paso 2 y comprueba que el mapa 3D recupera las clases correctas.

  python tests/test_synthetic.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from semantic_mapping.calib import Sensor, inv_T, load_config  # noqa: E402
from semantic_mapping.io_utils import read_ply, transform, write_pcd_xyz  # noqa: E402
from semantic_mapping.labels import NAME_TO_ID  # noqa: E402
from semantic_mapping.projection import ProjParams, visible_projection  # noqa: E402

rng = np.random.default_rng(0)


def scene():
    pts, lab = [], []

    def add(p, name):
        pts.append(p)
        lab.append(np.full(len(p), NAME_TO_ID[name], np.uint8))

    g = rng.uniform([-5, -6, 0], [45, 6, 0], (60000, 3)); add(g, "ground")
    for y in (-6, 6):  # fachadas
        w = rng.uniform([-5, y, 0], [45, y, 12], (50000, 3)); add(w, "building")
    car = rng.uniform([14, 1.5, 0], [18.5, 3.3, 1.5], (8000, 3)); add(car, "vehicle")
    th = np.linspace(0, 2 * np.pi, 4000)
    tree = np.c_[28 + 1.5 * np.cos(th) * rng.uniform(0, 1, 4000), -3 + 1.5 * np.sin(th) * rng.uniform(0, 1, 4000),
                 rng.uniform(2, 5, 4000)]; add(tree, "vegetation")
    sign = rng.uniform([35, 4.0, 2.0], [35.1, 4.8, 2.8], (1500, 3)); add(sign, "traffic_sign")
    return np.concatenate(pts), np.concatenate(lab)


def main():
    cfg = load_config(ROOT / "configs" / "oxford_spires.yaml")
    sensor = Sensor(cfg)
    P, L = scene()
    tmp = Path(tempfile.mkdtemp())
    (tmp / "clouds").mkdir()
    times = 1710000000.0 + np.arange(0, 20, 0.1)  # 10 Hz, 20 s, avanzando 1.5 m/s por la calle
    with open(tmp / "traj.txt", "w") as f:
        for t in np.arange(times[0] - 0.5, times[-1] + 0.5, 0.01):
            x = 1.5 * (t - times[0])
            yaw = 0.05 * np.sin(0.3 * (t - times[0]))
            q = Rotation.from_euler("z", yaw).as_quat()
            f.write(f"{t:.6f} {x} 0.2 1.6 {q[0]} {q[1]} {q[2]} {q[3]}\n")
    from semantic_mapping.io_utils import Trajectory
    traj = Trajectory(tmp / "traj.txt")
    pp = ProjParams(zbuffer_kernel=0, image_border=0, max_depth=80)
    for i, t in enumerate(times):
        T_WB = traj.pose(t)
        Pb = transform(inv_T(T_WB), P)
        d = np.linalg.norm(Pb, axis=1)
        m = d < 40
        sub = rng.choice(np.nonzero(m)[0], min(20000, m.sum()), replace=False)
        sec, ns = divmod(round(t * 1e9), 10**9)
        write_pcd_xyz(tmp / "clouds" / f"cloud_{sec}_{ns:09d}.pcd", Pb[sub] + rng.normal(0, 0.01, (len(sub), 3)))
        if i % 2 == 0:  # imágenes a 5 Hz, con 10 ms de desfase respecto al LiDAR
            ti = t + 0.01
            T_WBi = traj.pose(ti)
            for cam in sensor.cameras:
                Pc = transform(sensor.T(cam.label, "base") @ inv_T(T_WBi), P)
                idx, u, v, dd = visible_projection(Pc, cam, pp)
                img = np.zeros((cam.height, cam.width), np.uint8)
                order = np.argsort(-dd)
                for a, b, l in zip(u[order], v[order], L[idx][order]):
                    cv2.circle(img, (int(a), int(b)), 6, int(l), -1)
                img[img == 0] = NAME_TO_ID["sky"]
                d_ = tmp / "seg" / cam.folder
                d_.mkdir(parents=True, exist_ok=True)
                sec, ns = divmod(round(ti * 1e9), 10**9)
                cv2.imwrite(str(d_ / f"{sec}.{ns:09d}_label.png"), img)
                cv2.imwrite(str(d_ / f"{sec}.{ns:09d}_conf.png"), np.full_like(img, 230))
    cmd = [sys.executable, str(ROOT / "scripts" / "02_build_semantic_map.py"), "--clouds", str(tmp / "clouds"),
           "--poses", str(tmp / "traj.txt"), "--seg_dir", str(tmp / "seg"), "--out", str(tmp / "map"),
           "--overlays", "0"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    m = read_ply(tmp / "map" / "semantic_map.ply")
    xyz = np.stack([m["x"], m["y"], m["z"]], 1)
    from scipy.spatial import cKDTree
    _, nn = cKDTree(P).query(xyz)
    gt = L[nn]
    lab = m["label"]
    ok = lab > 0
    acc = (lab[ok] == gt[ok]).mean()
    print(f"voxels {len(lab)}, etiquetados {ok.mean():.1%}, acierto en etiquetados {acc:.1%}")
    names = {v: k for k, v in NAME_TO_ID.items()}
    for c in np.unique(gt):
        s = gt == c
        print(f"  {names[c]:<13s} recall {np.mean(lab[s] == c):.1%}  (n={s.sum()})")
    print(json.load(open(tmp / "map" / "summary.json"))["classes"])
    assert acc > 0.9, "la proyección no recupera bien las clases"
    print("OK ->", tmp)


if __name__ == "__main__":
    main()
