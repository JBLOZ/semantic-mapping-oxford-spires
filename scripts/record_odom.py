"""Guarda /rko_lio/odom en formato TUM (se ejecuta dentro del contenedor, lo usa eval_lio.sh)."""
import sys

import rclpy
from nav_msgs.msg import Odometry

rclpy.init()
node = rclpy.create_node("record_odom")
out = open(sys.argv[1], "w", buffering=1)


def cb(m):
    p, q, s = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    out.write(f"{s.sec}.{s.nanosec:09d} {p.x} {p.y} {p.z} {q.x} {q.y} {q.z} {q.w}\n")


node.create_subscription(Odometry, "/rko_lio/odom", cb, 1000)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
