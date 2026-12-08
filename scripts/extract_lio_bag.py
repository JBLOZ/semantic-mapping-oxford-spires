"""Extrae la salida de un LIO (FAST-LIO / FAST-LIO-SLAM / LIO-SAM...) grabada en un rosbag (ROS1 .bag o ROS2)
a los formatos que usa el pipeline: un .pcd por scan + trayectoria TUM. No necesita ROS instalado
(usa la librería `rosbags`).

Grabación típica con FAST-LIO mientras reproduces la secuencia de Oxford Spires:
  ros2 bag record /Odometry /cloud_registered_body      (ROS2)
  rosbag record /Odometry /cloud_registered_body         (ROS1)

Después:
  python scripts/extract_lio_bag.py --bag fastlio_christchurch02 --out data/lio/christ-church-02 \
      --odom_topic /Odometry --cloud_topic /cloud_registered_body

Y en el paso 2 usa  --clouds data/lio/christ-church-02/clouds --poses data/lio/christ-church-02/lio_tum.txt
con  --cloud_frame imu --pose_frame imu  (FAST-LIO expresa todo en el frame del IMU que le pasas).
Si grabas /cloud_registered (ya en el mundo) usa --cloud_frame world.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_mapping.io_utils import write_pcd_xyz  # noqa: E402

_PF = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def pc2_to_xyz(msg) -> np.ndarray:
    fields = {f.name: f for f in msg.fields}
    dt = np.dtype({"names": ["x", "y", "z"],
                   "formats": [np.dtype(_PF[fields[k].datatype]).newbyteorder(">" if msg.is_bigendian else "<")
                               for k in "xyz"],
                   "offsets": [fields[k].offset for k in "xyz"],
                   "itemsize": msg.point_step})
    n = msg.width * msg.height
    arr = np.frombuffer(bytes(msg.data), dtype=dt, count=n)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    return pts[np.isfinite(pts).all(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--odom_topic", default="/Odometry")
    ap.add_argument("--cloud_topic", default="/cloud_registered_body")
    args = ap.parse_args()

    from rosbags.highlevel import AnyReader

    out = Path(args.out)
    (out / "clouds").mkdir(parents=True, exist_ok=True)
    n_c = n_o = 0
    with AnyReader([Path(args.bag)]) as reader, open(out / "lio_tum.txt", "w") as ftum:
        conns = [c for c in reader.connections if c.topic in (args.odom_topic, args.cloud_topic)]
        assert conns, f"No se encuentran los topics. Disponibles: {[c.topic for c in reader.connections]}"
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            st = msg.header.stamp
            sec, nsec = st.sec, st.nanosec
            if conn.topic == args.odom_topic:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                ftum.write(f"{sec}.{nsec:09d} {p.x} {p.y} {p.z} {q.x} {q.y} {q.z} {q.w}\n")
                n_o += 1
            else:
                write_pcd_xyz(out / "clouds" / f"cloud_{sec}_{nsec:09d}.pcd", pc2_to_xyz(msg))
                n_c += 1
    print(f"{n_o} poses -> {out / 'lio_tum.txt'}\n{n_c} nubes -> {out / 'clouds'}")


if __name__ == "__main__":
    main()
