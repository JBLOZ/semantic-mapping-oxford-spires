"""Nodo 3/3 — semantic_mapper_node: proyecta las etiquetas 2D sobre la nube LiDAR y fusiona el mapa 3D.

Suscribe  /lidar/points   PointCloud2     nube de cada scan (frame base)
          /odom           nav_msgs/Odometry   pose del robot (GT o LIO) -> se interpola por SLERP
          /camN/semantic, /camN/confidence    salida del nodo de segmentación
          /dataset/finished   std_msgs/Bool
Publica   /semantic_map   PointCloud2 (x y z rgb confidence label), frame map, cada `publish_period` s
          /semantic_overlay Image: última imagen con los puntos LiDAR proyectados (comprobación de calibración)
Servicio  ~/save_map      std_srvs/Trigger -> escribe semantic_map.ply, confidence_map.ply, summary.json en `out_dir`
Reutiliza el núcleo sin ROS de `semantic_mapping` (ScanLabeler + SemanticVoxelMap).
"""
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from semantic_mapping.calib import load_config
from semantic_mapping.fusion import SemanticVoxelMap, voxel_downsample
from semantic_mapping.io_utils import Trajectory, transform, write_ply
from semantic_mapping.labels import NAMES, NUM_CLASSES, PALETTE, UNLABELED, colorize
from semantic_mapping.pipeline import ScanLabeler

from .ros_utils import cloud_to_msg, image_to_msg, msg_to_image, msg_to_xyz, stamp_to_sec


class SemanticMapper(Node):
    def __init__(self):
        super().__init__("semantic_mapper_node")
        p = self.declare_parameter
        cfg_path = p("config", "/opt/oxford-mvp/configs/oxford_spires.yaml").value
        self.out_dir = Path(p("out_dir", "/outputs/ros_run").value)
        self.publish_period = p("publish_period", 5.0).value
        self.max_wait = p("max_wait", 40.0).value     # s de pared que esperamos las etiquetas de un scan
        self.save_on_finish = p("save_on_finish", True).value
        self.exit_on_finish = p("exit_on_finish", True).value   # apaga el launch al guardar el mapa final
        cloud_frame = p("cloud_frame", "base").value
        self.cfg = load_config(cfg_path)
        self.fcfg = self.cfg["fusion"]
        pose_frame = p("pose_frame", "").value or None          # con rko_lio: "lidar"
        odom_topic = p("odom_topic", "/odom").value
        cloud_topic = p("cloud_topic", "/lidar/points").value
        self.min_scan_dt = p("min_scan_period", 0.0).value      # s; procesa como mucho un scan cada N s
        self.last_scan_t = 0.0
        self.labeler = ScanLabeler(self.cfg, pose_frame)
        dt = p("max_image_time_diff", 0.0).value  # 0 = usar el del YAML; con 2 imágenes/s conviene ~0.26 (la pose compensa el movimiento)
        self.max_img_dt = dt if dt > 0 else self.cfg["projection"].get("max_image_time_diff", 0.05)
        self.T_P_cloud = self.labeler.sensor.T(self.labeler.pose_frame, cloud_frame)
        self.vmap = SemanticVoxelMap(self.fcfg["voxel_size"], self.fcfg.get("consolidate_every", 25))

        self.odom = []                                   # filas (t x y z qx qy qz qw)
        self._traj, self._traj_n = None, 0
        self.seg = {i: deque(maxlen=60) for i in range(3)}   # (t, label, conf)
        self._pend_conf = {}
        self.clouds = deque()                            # (t, xyz, wall_recibido)
        self.finished = False
        self.stats = {"scans_used": 0, "scans_no_pose": 0, "points": 0, "points_labeled": 0}
        self.t_start = time.time()

        q = QoSProfile(depth=200)
        self.create_subscription(Odometry, odom_topic, self.on_odom, q)
        self.create_subscription(PointCloud2, cloud_topic, self.on_cloud, q)
        for i in range(3):
            self.create_subscription(Image, f"/cam{i}/semantic", lambda m, i=i: self.on_sem(i, m), q)
            self.create_subscription(Image, f"/cam{i}/confidence", lambda m, i=i: self.on_conf(i, m), q)
        self.create_subscription(Bool, "/dataset/finished", self.on_finished,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_map = self.create_publisher(PointCloud2, "/semantic_map", 1)
        self.pub_ov = self.create_publisher(Image, "/semantic_overlay", 1)
        self.create_service(Trigger, "~/save_map", self.srv_save)
        self.create_timer(0.5, self.process)
        self.create_timer(self.publish_period, self.publish_map)
        self.last_overlay = 0.0

    # ------------------------------------------------------------------ entrada
    def on_odom(self, m: Odometry):
        o, q = m.pose.pose.position, m.pose.pose.orientation
        self.odom.append([stamp_to_sec(m.header.stamp), o.x, o.y, o.z, q.x, q.y, q.z, q.w])

    def on_cloud(self, m: PointCloud2):
        t = stamp_to_sec(m.header.stamp)
        if t - self.last_scan_t < self.min_scan_dt:
            return
        self.last_scan_t = t
        self.clouds.append((t, msg_to_xyz(m), time.time()))

    def on_sem(self, i, m: Image):
        t = stamp_to_sec(m.header.stamp)
        conf = self._pend_conf.pop((i, round(t, 6)), None)
        self.seg[i].append([t, msg_to_image(m).copy(), conf])

    def on_conf(self, i, m: Image):
        t = stamp_to_sec(m.header.stamp)
        c = msg_to_image(m).astype(np.float32) / 255.0
        for s in self.seg[i]:
            if abs(s[0] - t) < 1e-6:
                s[2] = c
                return
        self._pend_conf[(i, round(t, 6))] = c

    def on_finished(self, m: Bool):
        self.finished = bool(m.data)

    # ------------------------------------------------------------------ proceso
    def _trajectory(self):
        if self._traj is None or len(self.odom) != self._traj_n:
            self._traj = Trajectory.from_array(np.array(self.odom))
            self._traj_n = len(self.odom)
        return self._traj

    def _ready(self, t, wall):
        """¿Han llegado ya las imágenes segmentadas de t±dt de todas las cámaras (o se agotó la espera)?"""
        if time.time() - wall > self.max_wait or self.finished:
            return True
        for i in range(3):
            if not self.seg[i] or self.seg[i][-1][0] < t + self.max_img_dt:
                return False
        return True

    def _get_seg(self, cam_label, t):
        i = [c.label for c in self.labeler.sensor.cameras].index(cam_label)
        best = min(self.seg[i], key=lambda s: abs(s[0] - t), default=None)
        if best is None or abs(best[0] - t) > self.max_img_dt or best[2] is None:
            return None
        return best[0], best[1], best[2]

    def process(self):
        if len(self.odom) < 2:
            return
        while self.clouds and self._ready(self.clouds[0][0], self.clouds[0][2]):
            t, pts, _ = self.clouds.popleft()
            traj = self._trajectory()
            T_W_P = traj.pose(t, self.labeler.max_gap)
            if T_W_P is None or len(pts) == 0:
                self.stats["scans_no_pose"] += 1
                continue
            pts_w = voxel_downsample(transform(T_W_P @ self.T_P_cloud, pts), self.fcfg.get("scan_voxel_size", 0.05))[0]
            overlay = {}

            def on_cam(cam, t_img, u, v, l, overlay=overlay):
                overlay[cam.label] = (t_img, u, v, l)

            labels, weights = self.labeler.label(pts_w, t, traj, self._get_seg, on_cam)
            self.vmap.add_scan(pts_w, labels, weights)
            self.stats["scans_used"] += 1
            self.stats["points"] += len(pts_w)
            self.stats["points_labeled"] += int((labels > 0).sum())
            self.get_logger().info(f"scan {self.stats['scans_used']}: {int((labels > 0).sum())}/{len(pts_w)} puntos etiquetados")
            if time.time() - self.last_overlay > 2.0:
                self._publish_overlay(overlay)
        if self.finished and not self.clouds and self.save_on_finish and self.stats["scans_used"]:
            self.save_on_finish = False
            self.save()
            self.get_logger().info("Fin de secuencia: mapa guardado")
            if self.exit_on_finish:
                raise SystemExit

    def _publish_overlay(self, overlay):
        if not overlay:
            return
        cam_label, (t_img, u, v, l) = next(iter(overlay.items()))
        i = [c.label for c in self.labeler.sensor.cameras].index(cam_label)
        s = min(self.seg[i], key=lambda s: abs(s[0] - t_img))
        img = (colorize(s[1])[..., ::-1] * 0.3).astype(np.uint8)   # fondo atenuado para que se vean los puntos
        for x, y, c in zip(u[::3], v[::3], PALETTE[l][::3][:, ::-1].tolist()):
            cv2.circle(img, (int(x), int(y)), 3, c, -1)
        self.pub_ov.publish(image_to_msg(cv2.resize(img, None, fx=0.5, fy=0.5), t_img, cam_label, "bgr8"))
        self.last_overlay = time.time()

    # ------------------------------------------------------------------ salida
    def publish_map(self):
        if self.vmap.n_scans == 0:
            return
        res = self.vmap.finalize(0.0)  # sin propagación en vivo (es lo caro)
        keep = res["label"] != UNLABELED
        msg = cloud_to_msg(res["xyz"][keep], time.time(), "map", colorize(res["label"][keep]),
                           res["confidence"][keep], res["label"][keep])
        self.pub_map.publish(msg)

    def save(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        res = self.vmap.finalize(self.fcfg.get("propagate_radius", 0.0), self.fcfg.get("propagate_k", 8))
        lab = res["label"]
        write_ply(self.out_dir / "semantic_map.ply", res["xyz"], colorize(lab), lab, res["confidence"], res["n_obs"])
        counts = np.bincount(lab, minlength=NUM_CLASSES)
        summary = {**self.stats, "voxels": len(lab), "seconds": round(time.time() - self.t_start, 1),
                   "classes": {NAMES[i]: {"voxels": int(counts[i]), "percent": round(100 * counts[i] / max(len(lab), 1), 2)}
                               for i in range(NUM_CLASSES)}, "observations_per_camera": self.labeler.hits}
        np.savetxt(self.out_dir / "trajectory.txt", np.array(self.odom), fmt="%.9f")
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        return str(self.out_dir / "semantic_map.ply")

    def srv_save(self, _req, resp):
        resp.message = self.save()
        resp.success = True
        return resp


def main():
    rclpy.init()
    node = SemanticMapper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        rclpy.try_shutdown()
