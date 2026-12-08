"""Lectura/escritura: nubes PCD, PLY etiquetados, trayectorias TUM y timestamps en nombres de fichero."""
from __future__ import annotations

import re
from bisect import bisect_left
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------- timestamps
def timestamp_from_name(path: str | Path) -> float:
    """'cloud_1710338123_123456789.pcd' o '1710338123.123456789.jpg' -> 1710338123.123456789"""
    nums = re.findall(r"\d+", Path(path).stem)
    if not nums:
        raise ValueError(f"No hay timestamp en el nombre {path}")
    if len(nums) == 1:
        return float(nums[0]) / (1e9 if len(nums[0]) > 12 else 1.0)  # ns o s
    return float(nums[-2]) + float("0." + nums[-1])


def list_stamped(folder: str | Path, exts) -> tuple[np.ndarray, list[Path]]:
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in exts]
    pairs = sorted((timestamp_from_name(p), p) for p in files)
    return np.array([t for t, _ in pairs]), [p for _, p in pairs]


def nearest(stamps: np.ndarray, t: float) -> tuple[int, float]:
    i = bisect_left(stamps, t)
    cands = [j for j in (i - 1, i) if 0 <= j < len(stamps)]
    j = min(cands, key=lambda k: abs(stamps[k] - t))
    return j, abs(stamps[j] - t)


# ----------------------------------------------------------------------------- PCD
_PCD_TYPES = {("F", 4): np.float32, ("F", 8): np.float64, ("U", 1): np.uint8, ("U", 2): np.uint16,
              ("U", 4): np.uint32, ("I", 1): np.int8, ("I", 2): np.int16, ("I", 4): np.int32,
              ("U", 8): np.uint64, ("I", 8): np.int64}


def read_pcd_xyz(path: str | Path) -> np.ndarray:
    """Lee XYZ de un .pcd (ascii / binary / binary_compressed). Usa open3d si está disponible."""
    try:
        import open3d as o3d  # noqa: F401
        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        if len(pts):
            return pts[np.isfinite(pts).all(1)]
    except ImportError:
        pass
    return _read_pcd_numpy(path)


def _read_pcd_numpy(path) -> np.ndarray:
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            header[key.upper()] = vals
            if key.upper() == "DATA":
                break
        data = f.read()
    fields = header["FIELDS"]
    sizes = [int(s) for s in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    n = int(header["POINTS"][0])
    fmt = header["DATA"][0].lower()
    dtype = np.dtype([(f if c == 1 else f, _PCD_TYPES[(t, s)], (c,) if c > 1 else ())
                      for f, s, t, c in zip(fields, sizes, types, counts)])
    if fmt == "ascii":
        arr = np.loadtxt(data.decode().splitlines(), ndmin=2)
        idx = [fields.index(k) for k in "xyz"]
        pts = arr[:, idx]
    elif fmt == "binary":
        rec = np.frombuffer(data[: n * dtype.itemsize], dtype=dtype, count=n)
        pts = np.stack([rec[k] for k in "xyz"], 1).astype(np.float64)
    elif fmt == "binary_compressed":
        import struct
        csize, usize = struct.unpack("II", data[:8])
        raw = _lzf_decompress(data[8 : 8 + csize], usize)
        cols, off = {}, 0
        for fld, s, t, c in zip(fields, sizes, types, counts):
            nbytes = n * s * c
            cols[fld] = np.frombuffer(raw[off : off + nbytes], dtype=_PCD_TYPES[(t, s)])
            off += nbytes
        pts = np.stack([cols[k] for k in "xyz"], 1).astype(np.float64)
    else:
        raise ValueError(f"Formato PCD no soportado: {fmt}")
    return pts[np.isfinite(pts).all(1)]


def _lzf_decompress(src: bytes, out_len: int) -> bytes:
    out = bytearray()
    i = 0
    while i < len(src):
        ctrl = src[i]
        i += 1
        if ctrl < 32:
            out += src[i : i + ctrl + 1]
            i += ctrl + 1
        else:
            length = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += src[i]
                i += 1
            ref -= src[i]
            i += 1
            for _ in range(length + 2):
                out.append(out[ref])
                ref += 1
    assert len(out) == out_len
    return bytes(out)


def write_pcd_xyz(path: str | Path, pts: np.ndarray):
    pts = np.asarray(pts, dtype=np.float32)
    header = (f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
              f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(pts.tobytes())


# ----------------------------------------------------------------------------- PLY
def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray, label: np.ndarray | None = None,
              confidence: np.ndarray | None = None, n_obs: np.ndarray | None = None):
    """PLY binario con color + campos escalares (label, confidence, n_obs). Se abre en CloudCompare/Open3D/MeshLab."""
    n = len(xyz)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if label is not None:
        fields.append(("label", "u1"))
    if confidence is not None:
        fields.append(("confidence", "<f4"))
    if n_obs is not None:
        fields.append(("n_obs", "<f4"))
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if label is not None:
        arr["label"] = label
    if confidence is not None:
        arr["confidence"] = confidence
    if n_obs is not None:
        arr["n_obs"] = n_obs
    ply_t = {"<f4": "float", "u1": "uchar"}
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    header += "".join(f"property {ply_t[t]} {name}\n" for name, t in fields) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(arr.tobytes())


def read_ply(path: str | Path) -> dict:
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, t, name = line.split()
                props.append((name, {"float": "<f4", "uchar": "u1"}[t]))
            elif line == "end_header":
                break
        arr = np.frombuffer(f.read(), dtype=props, count=n)
    return {name: arr[name] for name, _ in props}


# ----------------------------------------------------------------------------- trayectorias
class Trajectory:
    """Trayectoria TUM (t x y z qx qy qz qw) con interpolación lineal + SLERP."""

    def __init__(self, path: str | Path):
        rows = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                vals = line.replace(",", " ").split()
                if len(vals) < 8:
                    continue
                rows.append([float(v) for v in vals[:8]])
        self._set(np.array(sorted(rows)), path)

    def _set(self, a: np.ndarray, src="") -> None:
        assert len(a) >= 2, f"Trayectoria vacía o inválida: {src}"
        self.t = a[:, 0]
        self.xyz = a[:, 1:4]
        self.rot = Rotation.from_quat(a[:, 4:8])
        self._slerp = Slerp(self.t, self.rot)

    @classmethod
    def from_array(cls, a: np.ndarray) -> "Trajectory":
        """a: N×8 (t x y z qx qy qz qw); lo usa el nodo ROS 2 al acumular mensajes /odom."""
        obj = cls.__new__(cls)
        obj._set(a[np.argsort(a[:, 0])], "array")
        return obj

    def pose(self, t: float, max_gap: float = 0.1) -> np.ndarray | None:
        """T_world_frame en el instante t, o None si t está fuera o hay un hueco grande."""
        if t < self.t[0] - 1e-6 or t > self.t[-1] + 1e-6:
            return None
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        t0, t1 = self.t[i - 1], self.t[i]
        if min(abs(t - t0), abs(t1 - t)) > max_gap:
            return None
        a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        T = np.eye(4)
        T[:3, :3] = self._slerp([np.clip(t, self.t[0], self.t[-1])]).as_matrix()[0]
        T[:3, 3] = (1 - a) * self.xyz[i - 1] + a * self.xyz[i]
        return T


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]
