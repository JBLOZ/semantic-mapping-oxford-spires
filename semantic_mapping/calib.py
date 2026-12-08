"""Calibración del sensor Frontier de Oxford Spires y árbol de transformaciones entre frames."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def T_from_xyz_qxyzw(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    assert v.shape == (7,), f"se esperaban 7 valores (x y z qx qy qz qw), hay {v.shape}"
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()  # scipy usa (x, y, z, w)
    T[:3, 3] = v[:3]
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    R = T[:3, :3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti


@dataclass
class Camera:
    label: str
    folder: str
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int
    model: str
    fov_deg: float


class FrameTree:
    """Grafo no dirigido de transformaciones rígidas. get(a, b) devuelve T_a_b."""

    def __init__(self):
        self.edges: dict[str, dict[str, np.ndarray]] = {}

    def add(self, parent: str, child: str, T_parent_child: np.ndarray):
        self.edges.setdefault(parent, {})[child] = T_parent_child
        self.edges.setdefault(child, {})[parent] = inv_T(T_parent_child)

    def get(self, target: str, source: str) -> np.ndarray:
        if target == source:
            return np.eye(4)
        # BFS desde target acumulando T_target_x
        queue = deque([(target, np.eye(4))])
        seen = {target}
        while queue:
            node, T_t_node = queue.popleft()
            for nb, T_node_nb in self.edges.get(node, {}).items():
                if nb in seen:
                    continue
                T_t_nb = T_t_node @ T_node_nb
                if nb == source:
                    return T_t_nb
                seen.add(nb)
                queue.append((nb, T_t_nb))
        raise KeyError(f"No hay cadena de transformaciones entre '{target}' y '{source}'")


class Sensor:
    def __init__(self, cfg: dict):
        s = cfg["sensor"]
        self.tree = FrameTree()
        self.tree.add("base", "lidar", T_from_xyz_qxyzw(s["T_base_lidar_t_xyz_q_xyzw"]))
        self.cameras: list[Camera] = []
        for c in s["cameras"]:
            fx, fy, cx, cy = c["intrinsics"]
            cam = Camera(
                label=c["label"],
                folder=c.get("folder", c["label"]),
                K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
                D=np.asarray(c["extra_params"], dtype=np.float64),
                width=int(c["image_width"]),
                height=int(c["image_height"]),
                model=c.get("camera_model", s.get("camera_model", "OPENCV_FISHEYE")),
                fov_deg=float(s.get("camera_fov", 160.0)),
            )
            self.cameras.append(cam)
            # T_cam_lidar: lidar -> cámara
            self.tree.add(cam.label, "lidar", T_from_xyz_qxyzw(c["T_cam_lidar_t_xyz_q_xyzw"]))
            if "T_cam_imu_t_xyz_q_xyzw" in c:
                self.tree.add(cam.label, "imu", T_from_xyz_qxyzw(c["T_cam_imu_t_xyz_q_xyzw"]))

    def T(self, target: str, source: str) -> np.ndarray:
        return self.tree.get(target, source)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
