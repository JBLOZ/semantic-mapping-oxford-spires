#!/usr/bin/env bash
# Igual que run_docker.sh pero viendo RViz en vivo por VNC (en Mac: app Compartir Pantalla, contraseña "ros").
# El mapa sigue publicado al terminar; Ctrl+C para salir.
set -euo pipefail
cd "$(dirname "$0")"
docker compose build
./scripts/fetch_data.sh
echo ">>> Abre en otra terminal:  open vnc://localhost:5900   (contraseña: ros)"
docker compose run --rm -p 127.0.0.1:5900:5900 semantic_mapping_ros bash -c "
  Xvfb :1 -screen 0 1600x900x24 >/dev/null 2>&1 &
  sleep 2
  x11vnc -display :1 -passwd ros -forever -shared -quiet >/dev/null 2>&1 &
  source /opt/ws/install/setup.bash
  DISPLAY=:1 ros2 launch semantic_mapping_ros semantic_mapping.launch.py rviz:=true exit_on_finish:=false rate:=${RATE:-0.25} duration:=${DURATION:-60.0}"
