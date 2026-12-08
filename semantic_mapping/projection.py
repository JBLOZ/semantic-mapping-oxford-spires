"""Proyección de puntos 3D a las cámaras fisheye con gestión de oclusiones (z-buffer)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calib import Camera


@dataclass
class ProjParams:
    min_depth: float = 0.5
    max_depth: float = 50.0
    zbuffer_scale: float = 0.25
    zbuffer_kernel: int = 5
    occlusion_tol_rel: float = 0.05
    occlusion_tol_abs: float = 0.3
    image_border: int = 20

    @classmethod
    def from_cfg(cls, d: dict) -> "ProjParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def project_points(pts_cam: np.ndarray, cam: Camera) -> np.ndarray:
    """Proyecta puntos ya expresados en el frame de la cámara. Devuelve (N, 2) píxeles (u, v)."""
    if len(pts_cam) == 0:
        return np.zeros((0, 2))
    obj = pts_cam.reshape(-1, 1, 3).astype(np.float64)
    rvec = np.zeros((3, 1))
    tvec = np.zeros((3, 1))
    if cam.model == "OPENCV_FISHEYE":
        uv, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, cam.K, cam.D)
    elif cam.model in ("OPENCV", "PINHOLE"):
        D = cam.D if cam.model == "OPENCV" else np.zeros(4)
        uv, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, D)
    else:
        raise ValueError(f"Modelo de cámara no soportado: {cam.model}")
    return uv.reshape(-1, 2)


def visible_projection(pts_cam: np.ndarray, cam: Camera, p: ProjParams):
    """Devuelve (idx, u, v, depth) de los puntos visibles (dentro de imagen, FOV, rango y no ocluidos)."""
    depth = np.linalg.norm(pts_cam, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        angle = np.arccos(np.clip(pts_cam[:, 2] / depth, -1, 1))
    ok = (pts_cam[:, 2] > 0) & (angle < np.deg2rad(cam.fov_deg / 2)) & (depth > p.min_depth) & (depth < p.max_depth)
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return idx, np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    uv = project_points(pts_cam[idx], cam)
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    b = p.image_border
    inside = (u >= b) & (u < cam.width - b) & (v >= b) & (v < cam.height - b)
    idx, u, v, d = idx[inside], u[inside], v[inside], depth[idx][inside]

    # --- oclusiones: z-buffer a baja resolución + filtro de mínimo para rellenar huecos del LiDAR disperso
    if len(idx) and p.zbuffer_kernel > 0:
        s = p.zbuffer_scale
        zh, zw = max(1, int(cam.height * s)), max(1, int(cam.width * s))
        zu = np.clip((u * s).astype(np.int64), 0, zw - 1)
        zv = np.clip((v * s).astype(np.int64), 0, zh - 1)
        zbuf = np.full(zh * zw, np.inf, dtype=np.float32)
        np.minimum.at(zbuf, zv * zw + zu, d.astype(np.float32))
        zbuf = zbuf.reshape(zh, zw)
        k = int(p.zbuffer_kernel)
        if k > 1:
            finite = np.where(np.isfinite(zbuf), zbuf, 1e6).astype(np.float32)
            zbuf = cv2.erode(finite, np.ones((k, k), np.uint8))  # erode = mínimo local
        zmin = zbuf[zv, zu]
        vis = d <= zmin * (1 + p.occlusion_tol_rel) + p.occlusion_tol_abs
        idx, u, v, d = idx[vis], u[vis], v[vis], d[vis]
    return idx, u, v, d
