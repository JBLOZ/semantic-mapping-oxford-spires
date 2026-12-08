#!/usr/bin/env bash
# Odometría rko_lio sobre toda la secuencia (~7 min) y error frente a la trayectoria de referencia.
set -euo pipefail
cd "$(dirname "$0")"
docker compose build
./scripts/fetch_data.sh
docker compose run --rm -v "$PWD/scripts:/scripts:ro" semantic_mapping_ros bash -c '
  source /opt/ws/install/setup.bash
  mkdir -p /outputs/lio
  S=/opt/ws/install/semantic_mapping_ros/share/semantic_mapping_ros/config
  ros2 run rko_lio online_node --ros-args --params-file $S/rko_lio.yaml >/outputs/lio/rko.log 2>&1 &
  python3 /scripts/record_odom.py /outputs/lio/trajectory_lio.txt &
  ros2 run semantic_mapping_ros dataset_player --ros-args -p lio:=true -p duration:=0.0 -p rate:='"${RATE:-1.5}"' -p img_stride:=100000 >/outputs/lio/player.log 2>&1 &
  until grep -q "Secuencia terminada" /outputs/lio/player.log; do sleep 5; done
  sleep 10'
.venv/bin/python scripts/eval_trajectory.py
