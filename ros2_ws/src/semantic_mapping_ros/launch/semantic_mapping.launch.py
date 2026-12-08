"""Lanza el sistema completo: player + segmentación + mapa semántico (+ RViz opcional)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def setup(context):
    share = get_package_share_directory("semantic_mapping_ros")
    params = os.path.join(share, "config", "params.yaml")
    arg = lambda n: LaunchConfiguration(n).perform(context)
    lio = arg("lio").lower() == "true"
    mapper_over = {"exit_on_finish": arg("exit_on_finish").lower() == "true", "out_dir": arg("out_dir")}
    if lio:  # pose y scans corregidos de rko_lio (frame lidar)
        mapper_over.update(odom_topic="/rko_lio/odom", cloud_topic="/rko_lio/frame", pose_frame="lidar",
                           cloud_frame="lidar", min_scan_period=1.0)
    mapper = Node(package="semantic_mapping_ros", executable="semantic_mapper_node", output="screen",
                  parameters=[params, mapper_over])
    actions = [
        Node(package="semantic_mapping_ros", executable="segmentation_node", parameters=[params], output="screen"),
        mapper,
        RegisterEventHandler(OnProcessExit(target_action=mapper, on_exit=[EmitEvent(event=Shutdown())])),
        Node(package="semantic_mapping_ros", executable="dataset_player", output="screen",
             parameters=[params, {"rate": float(arg("rate")), "duration": float(arg("duration")), "lio": lio}]),
    ]
    if lio:
        actions.insert(0, Node(package="rko_lio", executable="online_node", output="screen",
                               parameters=[os.path.join(share, "config", "rko_lio.yaml")]))
    if arg("rviz").lower() == "true":
        actions.append(Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(share, "config", "semantic.rviz")]))
    return actions


def generate_launch_description():
    defaults = {"rviz": "false", "exit_on_finish": "true", "rate": "0.25", "duration": "60.0",
                "lio": "true", "out_dir": "/outputs/ros_run"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=setup)])
