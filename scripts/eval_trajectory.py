"""Error de la odometría LIO frente a gt-tum: ATE (tras alinear SE3), error relativo por tramos y figuras."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.calib import Sensor, load_config  # noqa: E402
from semantic_mapping.io_utils import Trajectory  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--est", default="outputs/lio/trajectory_lio.txt")
ap.add_argument("--gt", default="data/sequences/2024-03-18-christ-church-02/processed/trajectory/gt-tum.txt")
ap.add_argument("--out", default="outputs/lio")
a = ap.parse_args()

T_B_L = Sensor(load_config("configs/oxford_spires.yaml")).T("base", "lidar")
est, gt = Trajectory(a.est), Trajectory(a.gt)
t, E, G = [], [], []
for ti in est.t:
    Tg = gt.pose(ti, 0.1)
    if Tg is not None:
        t.append(ti)
        E.append(est.pose(ti, 0.2))
        G.append(Tg @ T_B_L)          # LIO estima la pose del LiDAR; la referencia es la de 'base'
E, G = np.array(E), np.array(G)
pe, pg = E[:, :3, 3], G[:, :3, 3]
U, _, Vt = np.linalg.svd((pg - pg.mean(0)).T @ (pe - pe.mean(0)))
R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
al = (pe - pe.mean(0)) @ R.T + pg.mean(0)
err = np.linalg.norm(al - pg, axis=1)
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pg, axis=0), axis=1))])

rel = []
j = 0
for i in range(len(t)):               # error de traslación relativo en tramos de 10 m
    while j < len(t) and dist[j] - dist[i] < 10:
        j += 1
    if j == len(t):
        break
    De, Dg = np.linalg.inv(E[i]) @ E[j], np.linalg.inv(G[i]) @ G[j]
    rel.append(np.linalg.norm((np.linalg.inv(Dg) @ De)[:3, 3]))

res = {"poses": len(t), "duration_s": round(t[-1] - t[0], 1), "length_m": round(float(dist[-1]), 1),
       "ate_rmse_m": round(float(np.sqrt((err ** 2).mean())), 3), "ate_mean_m": round(float(err.mean()), 3),
       "ate_max_m": round(float(err.max()), 3), "rpe_10m_mean_m": round(float(np.mean(rel)), 3)}
out = Path(a.out)
(out / "metrics.json").write_text(json.dumps(res, indent=2))
print(res)
plt.figure(figsize=(6, 5))
plt.plot(pg[:, 0], pg[:, 1], "k", label="referencia (gt-tum)")
plt.plot(al[:, 0], al[:, 1], "r--", label="rko_lio (alineada)")
plt.axis("equal"); plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.legend(); plt.tight_layout()
plt.savefig(out / "trajectory.png", dpi=200)
plt.figure(figsize=(6, 2.8))
plt.plot(dist, err); plt.xlabel("distancia recorrida [m]"); plt.ylabel("error [m]"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out / "ate.png", dpi=200)
