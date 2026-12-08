"""Conversiones numpy <-> mensajes ROS 2 estándar (sin cv_bridge, para evitar conflictos de ABI con numpy)."""
import numpy as np
from sensor_msgs.msg import Image, PointCloud2, PointField

_ENC = {"bgr8": (np.uint8, 3), "rgb8": (np.uint8, 3), "mono8": (np.uint8, 1)}


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def sec_to_stamp(msg_stamp, t: float):
    msg_stamp.sec = int(t)
    msg_stamp.nanosec = int(round((t - int(t)) * 1e9))
    if msg_stamp.nanosec >= 1_000_000_000:
        msg_stamp.sec += 1
        msg_stamp.nanosec -= 1_000_000_000


def image_to_msg(arr: np.ndarray, t: float, frame_id: str, encoding: str) -> Image:
    msg = Image()
    sec_to_stamp(msg.header.stamp, t)
    msg.header.frame_id = frame_id
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = encoding
    msg.step = int(arr.strides[0])
    msg.data = np.ascontiguousarray(arr).tobytes()
    return msg


def msg_to_image(msg: Image) -> np.ndarray:
    dtype, ch = _ENC[msg.encoding]
    a = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.step // (dtype().itemsize), )[:, : msg.width * ch]
    return a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)


# xyz float32 + rgb (empaquetado en float32, como espera RViz) + confianza + etiqueta
_SEM_DTYPE = np.dtype({"names": ["x", "y", "z", "rgb", "confidence", "label"],
                       "formats": ["<f4", "<f4", "<f4", "<f4", "<f4", "u1"],
                       "offsets": [0, 4, 8, 12, 16, 20], "itemsize": 24})
_XYZ_DTYPE = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 12})


def _fields(spec):
    return [PointField(name=n, offset=o, datatype=d, count=1) for n, o, d in spec]


def cloud_to_msg(xyz, t: float, frame_id: str, rgb=None, confidence=None, label=None) -> PointCloud2:
    msg = PointCloud2()
    sec_to_stamp(msg.header.stamp, t)
    msg.header.frame_id = frame_id
    msg.height, msg.width = 1, len(xyz)
    msg.is_bigendian, msg.is_dense = False, True
    if rgb is None:
        arr = np.empty(len(xyz), _XYZ_DTYPE)
        msg.fields = _fields([("x", 0, 7), ("y", 4, 7), ("z", 8, 7)])
    else:
        arr = np.zeros(len(xyz), _SEM_DTYPE)
        packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
        arr["rgb"] = packed.view(np.float32)
        arr["confidence"] = confidence
        arr["label"] = label
        msg.fields = _fields([("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("rgb", 12, 7), ("confidence", 16, 7),
                              ("label", 20, 2)])
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    msg.point_step = arr.dtype.itemsize
    msg.row_step = msg.point_step * msg.width
    msg.data = arr.tobytes()
    return msg


def msg_to_xyz(msg: PointCloud2) -> np.ndarray:
    """Lee x,y,z (float32) de un PointCloud2 con cualquier layout."""
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
    return np.stack([buf[:, off[a]:off[a] + 4].copy().view("<f4")[:, 0] for a in "xyz"], 1).astype(np.float64)


_RAW_DTYPE = np.dtype({"names": ["x", "y", "z", "timestamp"], "formats": ["<f4", "<f4", "<f4", "<f8"],
                       "offsets": [0, 4, 8, 16], "itemsize": 24})


def read_raw_pcd(path) -> np.ndarray:
    """Scan en bruto de Oxford Spires (PCD binario de 48 bytes por punto, con timestamp por punto)."""
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline()
            if line.startswith(b"POINTS"):
                n = int(line.split()[1])
            if line.startswith(b"DATA"):
                break
        buf = f.read(n * 48)
    src = np.dtype({"names": ["x", "y", "z", "timestamp"], "formats": ["<f4", "<f4", "<f4", "<f8"],
                    "offsets": [0, 4, 8, 24], "itemsize": 48})
    return np.frombuffer(buf, src, count=len(buf) // 48)


def raw_cloud_to_msg(a: np.ndarray, t: float, frame_id: str) -> PointCloud2:
    out = np.zeros(len(a), _RAW_DTYPE)
    for k in _RAW_DTYPE.names:
        out[k] = a[k]
    msg = PointCloud2()
    sec_to_stamp(msg.header.stamp, t)
    msg.header.frame_id = frame_id
    msg.height, msg.width = 1, len(out)
    msg.is_bigendian, msg.is_dense = False, True
    msg.fields = _fields([("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("timestamp", 16, 8)])
    msg.point_step, msg.row_step = 24, 24 * len(out)
    msg.data = out.tobytes()
    return msg
