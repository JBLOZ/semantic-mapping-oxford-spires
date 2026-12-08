"""Nodo 2/3 — segmentation_node: segmentación semántica 2D con un modelo fundacional.

Suscribe  /camN/image_raw        sensor_msgs/Image (bgr8)
Publica   /camN/semantic         sensor_msgs/Image (mono8, id de clase unificada)
          /camN/confidence       sensor_msgs/Image (mono8, confianza*255)
          /camN/semantic_viz     sensor_msgs/Image (bgr8, imagen + máscara coloreada, para RViz/rqt)
Parámetros: backend (segformer|yolo|yolo_sam|grounded_sam|hybrid), model, device (auto|cpu|cuda|mps).
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image

from semantic_mapping.labels import colorize
from semantic_mapping.segmenters import build_segmenter

from .ros_utils import image_to_msg, msg_to_image, stamp_to_sec


class SegmentationNode(Node):
    def __init__(self):
        super().__init__("segmentation_node")
        backend = self.declare_parameter("backend", "segformer").value
        model = self.declare_parameter("model", "nvidia/segformer-b0-finetuned-cityscapes-1024-1024").value
        device = self.declare_parameter("device", "auto").value
        self.publish_viz = self.declare_parameter("publish_viz", True).value
        self.seg = build_segmenter(backend, device=None if device == "auto" else device, model=model)
        self.get_logger().info(f"Backend {backend} ({model}) listo")
        qos = QoSProfile(depth=200)  # el modelo es más lento que la reproducción: cola grande
        self.pubs = {}
        for i in range(3):
            self.pubs[i] = {k: self.create_publisher(Image, f"/cam{i}/{k}", qos) for k in ("semantic", "confidence", "semantic_viz")}
            self.create_subscription(Image, f"/cam{i}/image_raw", lambda m, i=i: self.on_image(i, m), qos)

    def on_image(self, i, msg: Image):
        bgr = msg_to_image(msg)
        lab, conf = self.seg(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t = stamp_to_sec(msg.header.stamp)
        lab = lab.astype(np.uint8)
        self.pubs[i]["semantic"].publish(image_to_msg(lab, t, msg.header.frame_id, "mono8"))
        self.pubs[i]["confidence"].publish(image_to_msg(np.clip(conf * 255, 0, 255).astype(np.uint8), t, msg.header.frame_id, "mono8"))
        if self.publish_viz:
            viz = cv2.addWeighted(bgr, 0.5, colorize(lab)[..., ::-1], 0.5, 0)
            self.pubs[i]["semantic_viz"].publish(image_to_msg(cv2.resize(viz, None, fx=0.5, fy=0.5), t, msg.header.frame_id, "bgr8"))


def main():
    rclpy.init()
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
