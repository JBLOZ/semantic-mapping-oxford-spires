"""Paso 3: visualización del mapa semántico.

  - Vista 3D interactiva con Open3D (si está instalado).
  - Imágenes para la memoria: vista cenital (BEV) por clase y por confianza, y gráfico de distribución.

Ejemplo:
  python scripts/03_visualize.py --map outputs/christ-church-02/map/semantic_map.ply --bev --show
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.io_utils import read_ply  # noqa: E402
from semantic_mapping.labels import NAMES, NUM_CLASSES, PALETTE  # noqa: E402


def bev(xyz, rgb, path, title, res=0.2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(xyz[:, 2])  # los puntos altos tapan a los bajos (vista desde arriba)
    xyz, rgb = xyz[order], rgb[order]
    fig, ax = plt.subplots(figsize=(12, 12), dpi=150)
    ax.scatter(xyz[:, 0], xyz[:, 1], c=rgb / 255.0, s=0.15, linewidths=0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    return fig, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--show", action="store_true", help="abrir visor 3D de Open3D")
    ap.add_argument("--bev", action="store_true", help="guardar vistas cenitales PNG")
    ap.add_argument("--hide", nargs="*", default=["unlabeled"], help="clases a ocultar en el visor")
    ap.add_argument("--min_conf", type=float, default=0.0)
    args = ap.parse_args()

    d = read_ply(args.map)
    xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    lab = d["label"].astype(int)
    conf = d.get("confidence", np.ones(len(xyz)))
    keep = ~np.isin(lab, [NAMES.index(h) for h in args.hide if h in NAMES]) & (conf >= args.min_conf)
    print(f"{len(xyz)} voxels, mostrando {keep.sum()}")
    for i in range(NUM_CLASSES):
        print(f"  {i:2d} {NAMES[i]:<13s} {np.sum(lab == i):>9d}")

    out = Path(args.map).parent
    if args.bev:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        fig, ax = bev(xyz[keep], PALETTE[lab[keep]].astype(float), None, "Mapa semántico (vista cenital)")
        present = [i for i in range(1, NUM_CLASSES) if np.any(lab[keep] == i)]
        ax.legend(handles=[Patch(color=PALETTE[i] / 255.0, label=NAMES[i]) for i in present], loc="upper right")
        fig.savefig(out / "bev_semantic.png", bbox_inches="tight")
        plt.close(fig)

        cmap = plt.get_cmap("viridis")
        fig, ax = bev(xyz[keep], cmap(conf[keep])[:, :3] * 255, None, "Confianza de la etiqueta por voxel")
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=ax, fraction=0.03, label="confianza")
        fig.savefig(out / "bev_confidence.png", bbox_inches="tight")
        plt.close(fig)

        counts = np.bincount(lab, minlength=NUM_CLASSES)[1:]
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
        ax.bar(NAMES[1:], counts, color=PALETTE[1:] / 255.0, edgecolor="k")
        ax.set_ylabel("nº de voxels")
        ax.set_title("Distribución de clases en el mapa 3D")
        plt.xticks(rotation=30, ha="right")
        fig.savefig(out / "class_distribution.png", bbox_inches="tight")
        plt.close(fig)
        print(f"Imágenes guardadas en {out}")

    if args.show:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz[keep])
        pcd.colors = o3d.utility.Vector3dVector(PALETTE[lab[keep]] / 255.0)
        o3d.visualization.draw_geometries([pcd], window_name="Mapa semántico 3D")


if __name__ == "__main__":
    main()
