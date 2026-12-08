"""Núcleo compartido (sin ROS): etiqueta los puntos de un scan LiDAR con las segmentaciones 2D.

Lo usan tanto el script por lotes de Mac (scripts/02_build_semantic_map.py) como el nodo ROS 2
(ros2_ws/src/semantic_mapping_ros), de modo que el algoritmo es idéntico en ambas versiones.
"""
from __future__ import annotations

from typing import Callable

from pathlib import Path

import cv2
import numpy as np

from .calib import Sensor, inv_T
from .io_utils import Trajectory, nearest, timestamp_from_name, transform
from .projection import ProjParams, visible_projection

# get_seg(cam_label, t_scan) -> (t_imagen, etiquetas HxW uint8, confianza HxW float32) | None
SegProvider = Callable[[str, float], "tuple[float, np.ndarray, np.ndarray] | None"]


class ScanLabeler:
    def __init__(self, cfg: dict, pose_frame: str | None = None):
        self.sensor = Sensor(cfg)
        self.pp = ProjParams.from_cfg(cfg["projection"])
        self.fcfg = cfg["fusion"]
        self.pose_frame = pose_frame or cfg["poses"]["frame"]
        self.max_gap = cfg["poses"].get("max_time_diff", 0.1)
        self.T_cam_P = {c.label: self.sensor.T(c.label, self.pose_frame) for c in self.sensor.cameras}
        self.hits = {c.label: 0 for c in self.sensor.cameras}

    def label(self, pts_w: np.ndarray, t: float, traj: Trajectory, get_seg: SegProvider, on_cam=None):
        """Devuelve (labels uint8, weights float32) por punto. `on_cam(cam, t_img, u, v, l)` es opcional (overlays)."""
        labels = np.zeros(len(pts_w), np.uint8)
        weights = np.zeros(len(pts_w), np.float32)
        for cam in self.sensor.cameras:
            seg = get_seg(cam.label, t)
            if seg is None:
                continue
            t_img, lab_img, conf_img = seg
            T_W_P_img = traj.pose(t_img, self.max_gap)
            if T_W_P_img is None:
                continue
            pts_c = transform(self.T_cam_P[cam.label] @ inv_T(T_W_P_img), pts_w)
            idx, u, v, d = visible_projection(pts_c, cam, self.pp)
            if len(idx) == 0:
                continue
            if lab_img.shape[:2] != (cam.height, cam.width):  # segmentado a otra resolución
                sx, sy = lab_img.shape[1] / cam.width, lab_img.shape[0] / cam.height
                uu, vv = (u * sx).astype(int), (v * sy).astype(int)
            else:
                uu, vv = u, v
            l = lab_img[vv, uu]
            w = conf_img[vv, uu]
            if self.fcfg.get("distance_weighting", True):
                w = w / (1.0 + d / 10.0)
            w = np.where(w >= self.fcfg.get("min_confidence", 0.0), w, 0)
            better = w > weights[idx]  # si varias cámaras ven el punto, gana la observación más fiable
            labels[idx[better]] = l[better]
            weights[idx[better]] = w[better]
            self.hits[cam.label] += int((l > 0).sum())
            if on_cam is not None:
                on_cam(cam, t_img, u, v, l)
        return labels, weights


class SegIndex:
    """Índice de etiquetas 2D (salida del paso 1) para una cámara, con caché pequeña."""

    def __init__(self, folder: Path):
        files = sorted(folder.glob("*_label.png"))
        self.stamps = np.array([timestamp_from_name(f.name.replace("_label", "")) for f in files])
        self.files = files
        order = np.argsort(self.stamps)
        self.stamps, self.files = self.stamps[order], [files[i] for i in order]
        self._cache = {}

    def __len__(self):
        return len(self.files)

    def get(self, i):
        if i not in self._cache:
            if len(self._cache) > 16:
                self._cache.pop(next(iter(self._cache)))
            lab = cv2.imread(str(self.files[i]), cv2.IMREAD_UNCHANGED)
            conf = cv2.imread(str(self.files[i]).replace("_label.png", "_conf.png"), cv2.IMREAD_UNCHANGED)
            conf = conf.astype(np.float32) / 255.0 if conf is not None else np.ones_like(lab, np.float32)
            self._cache[i] = (lab, conf)
        return self._cache[i]
