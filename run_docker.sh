#!/usr/bin/env bash
# Versión A: UN comando para reproducir todo en Docker + ROS 2 (CPU).
#   ./run_docker.sh                 -> 60 s de secuencia, resultado en outputs/ros_run/semantic_map.ply
#   DURATION=0 RATE=0.5 ./run_docker.sh   -> toda la secuencia, más rápido
set -euo pipefail
cd "$(dirname "$0")"
docker compose build
./scripts/fetch_data.sh
docker compose run --rm semantic_mapping_ros bash -lc \
  "source /opt/ws/install/setup.bash && ros2 launch semantic_mapping_ros semantic_mapping.launch.py rate:=${RATE:-0.25} duration:=${DURATION:-60.0}"
echo "Resultado: outputs/ros_run/semantic_map.ply  y  summary.json"
