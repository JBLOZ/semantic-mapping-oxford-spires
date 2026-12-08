"""Nodo 1/3 — dataset_player: reproduce una secuencia de Oxford Spires como si fuera el robot.

Publica (con los timestamps originales, acelerados/frenados por `rate`):
  /cam0/image_raw, /cam1/image_raw, /cam2/image_raw   sensor_msgs/Image   (fisheye, bgr8)
  /lidar/points                                        sensor_msgs/PointCloud2  (frame base)
  /odom + TF map->base                                 nav_msgs/Odometry (trayectoria TUM: GT o LIO)
  /dataset/finished                                    std_msgs/Bool (latched) al terminar

Con `lio:=true` (por defecto en el launch) NO usa la trayectoria ni las nubes preprocesadas: publica los
sensores en bruto para que rko_lio estime la odometría:
  /imu/data    sensor_msgs/Imu          (400 Hz, frame imu)
  /lidar/raw   sensor_msgs/PointCloud2  (frame lidar, x y z + timestamp float64 por punto)
"""
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, Imu, PointCloud2
from std_msgs.msg import Bool
from tf2_ros import TransformBroadcaster

from semantic_mapping.io_utils import IMAGE_EXTS, Trajectory, list_stamped, read_pcd_xyz

from .ros_utils import cloud_to_msg, image_to_msg, raw_cloud_to_msg, read_raw_pcd, sec_to_stamp


class DatasetPlayer(Node):
    def __init__(self):
        super().__init__("dataset_player")
        p = self.declare_parameter
        seq = p("seq_dir", "/data/sequences/2024-03-18-christ-church-02").value
        self.clouds_dir = p("clouds_dir", "").value or f"{seq}/processed/vilens-slam/undist-clouds"
        self.poses = p("poses_file", "").value or f"{seq}/processed/trajectory/gt-tum.txt"
        self.img_stride = p("img_stride", 10).value      # 1 de cada N imágenes (20 Hz -> 2 Hz con 10)
        self.rate = p("rate", 0.25).value                # factor de tiempo real (CPU lenta: 0.1-0.3)
        self.start = p("start_offset", 0.0).value        # s desde el inicio de la secuencia
        self.duration = p("duration", 120.0).value       # s de secuencia a reproducir (0 = toda)
        self.frame = p("base_frame", "base").value

        self.lio = p("lio", False).value

        qos = QoSProfile(depth=50)
        self.pub_img = [self.create_publisher(Image, f"/cam{i}/image_raw", qos) for i in range(3)]
        self.pub_pc = self.create_publisher(PointCloud2, "/lidar/points", qos)
        self.pub_odom = self.create_publisher(Odometry, "/odom", qos)
        self.pub_fin = self.create_publisher(Bool, "/dataset/finished",
                                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf = TransformBroadcaster(self)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", QoSProfile(depth=2000))
        self.pub_raw = self.create_publisher(PointCloud2, "/lidar/raw", qos)

        traj = Trajectory(self.poses)
        cs, cf = list_stamped(self.clouds_dir, (".pcd",))
        t0 = max(traj.t[0], cs[0]) + self.start
        t1 = t0 + self.duration if self.duration > 0 else traj.t[-1]
        ev = []  # (t, tipo, dato)
        if self.lio:
            imu = np.loadtxt(f"{seq}/raw/imu.csv", delimiter=",", skiprows=1)
            for t, row in zip(imu[:, 0] + imu[:, 1] * 1e-9, imu[:, 2:]):
                if t0 - 0.2 <= t <= t1 + 0.2:
                    ev.append((t, "imu", row))
            for t, f in zip(*list_stamped(f"{seq}/raw/lidar-clouds", (".pcd",))):
                if t0 <= t <= t1:
                    ev.append((t, "raw", f))
        else:
            for t, xyz, q in zip(traj.t, traj.xyz, traj.rot.as_quat()):
                if t0 <= t <= t1:
                    ev.append((t, "odom", (xyz, q)))
            for t, f in zip(cs, cf):
                if t0 <= t <= t1:
                    ev.append((t, "cloud", f))
        for i in range(3):
            ts, fs = list_stamped(Path(seq) / "raw" / f"cam{i}", IMAGE_EXTS)
            for t, f in list(zip(ts, fs))[:: self.img_stride]:
                if t0 <= t <= t1:
                    ev.append((t, f"img{i}", f))
        ev.sort(key=lambda e: e[0])
        self.ev, self.k, self.t0, self.done = ev, 0, t0, False
        self.wall0 = time.time() + 3.0   # margen para que los demás nodos se descubran antes del primer scan
        self.get_logger().info(f"{len(ev)} eventos en {t1 - t0:.0f} s de secuencia, rate={self.rate}")
        self.create_timer(0.01, self.tick)

    def tick(self):
        now = (time.time() - self.wall0) * self.rate
        while self.k < len(self.ev) and self.ev[self.k][0] - self.t0 <= now:
            t, kind, data = self.ev[self.k]
            self.k += 1
            if kind == "imu":
                m = Imu()
                sec_to_stamp(m.header.stamp, t)
                m.header.frame_id = "imu"
                a, w = m.linear_acceleration, m.angular_velocity
                a.x, a.y, a.z, w.x, w.y, w.z = map(float, data)
                self.pub_imu.publish(m)
            elif kind == "raw":
                self.pub_raw.publish(raw_cloud_to_msg(read_raw_pcd(data), t, "lidar"))
            elif kind == "odom":
                self._odom(t, *data)
            elif kind == "cloud":
                self.pub_pc.publish(cloud_to_msg(read_pcd_xyz(data), t, self.frame))
            else:
                i = int(kind[3])
                img = cv2.imread(str(data), cv2.IMREAD_COLOR)
                if img is not None:
                    self.pub_img[i].publish(image_to_msg(img, t, f"cam{i}", "bgr8"))
        if self.k >= len(self.ev) and not self.done:
            self.done = True  # el nodo sigue vivo para que el mensaje latched llegue a nodos tardíos
            self.pub_fin.publish(Bool(data=True))
            self.get_logger().info("Secuencia terminada")

    def _odom(self, t, xyz, q):
        m = Odometry()
        sec_to_stamp(m.header.stamp, t)
        m.header.frame_id, m.child_frame_id = "map", self.frame
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = map(float, xyz)
        (m.pose.pose.orientation.x, m.pose.pose.orientation.y,
         m.pose.pose.orientation.z, m.pose.pose.orientation.w) = map(float, q)
        self.pub_odom.publish(m)
        tf = TransformStamped()
        tf.header = m.header
        tf.child_frame_id = self.frame
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, xyz)
        tf.transform.rotation = m.pose.pose.orientation
        self.tf.sendTransform(tf)


def main():
    rclpy.init()
    node = DatasetPlayer()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        rclpy.try_shutdown()
